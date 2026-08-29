"""股票池服务。"""

from __future__ import annotations

import io
import json
import os
import re
import stat
import tempfile
from threading import Lock

import pandas as pd
from loguru import logger

from src.data_layer.universe import (
    get_default_universe,
    list_pools,
    load_default_universe_frame,
)
from src.utils.paths import UNIVERSE_DIR

_POOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
_A_SHARE_CODE_RE = re.compile(
    r"^(?:00[0-3]|30[01]|60[0135]|68[89]|[489][0-9]{2})[0-9]{3}\.(?:SH|SZ|BJ)$"
)
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_MAX_POOL_ROWS = 10_000
_MAX_POOL_COLUMNS = 32
_REGISTRY_LOCK = Lock()


class UniverseUploadError(ValueError):
    """Raised when a local Web pool cannot be registered without ambiguity."""


def _list_csvs() -> list[dict]:
    out: list[dict] = []
    if not UNIVERSE_DIR.exists():
        return out
    for p in sorted(UNIVERSE_DIR.glob("*.csv")):
        if p.is_symlink():
            logger.warning(f"跳过符号链接股票池 CSV 文件 {p}")
            continue
        try:
            df = pd.read_csv(p)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"跳过无法读取的股票池 CSV 文件 {p}: {exc}")
            continue
        out.append(
            {
                "name": p.stem,
                "path": str(p),
                "filename": p.name,
                "n_stocks": len(df),
                "columns": list(df.columns),
            }
        )
    return out


async def list_all() -> dict:
    """返回所有已注册股票池 + 默认池明细。"""
    default = get_default_universe()
    default_frame = load_default_universe_frame()
    rows: list[dict] = []
    if not default_frame.empty:
        for _, r in default_frame.iterrows():
            rows.append(
                {
                    "ts_code": str(r.get("ts_code", "")),
                    "name": str(r.get("name", "")),
                    "industry": str(r.get("industry", "")),
                    "note": str(r.get("note", "")),
                }
            )
    return {
        "default_pool": default,
        "default_rows": rows,
        "pools": list_pools(),  # 多逻辑池
        "available_files": _list_csvs(),
        "selection_policy": "PER_RUN_EXPLICIT",
    }


async def get_one(name: str) -> dict:
    """获取单个逻辑池的明细。"""
    from src.data_layer.universe import get_pool_frame

    try:
        frame = get_pool_frame(name)
    except (ValueError, FileNotFoundError) as exc:
        return {"ok": False, "error": str(exc)}
    rows: list[dict] = []
    for _, r in frame.iterrows():
        rows.append(
            {
                "ts_code": str(r.get("ts_code", "")),
                "name": str(r.get("name", "")),
                "industry": str(r.get("industry", "")),
                "note": str(r.get("note", "")),
            }
        )
    return {"ok": True, "name": name, "n_stocks": len(rows), "rows": rows}


def _decode_csv(content: bytes) -> str:
    if not content:
        raise UniverseUploadError("CSV 不能为空")
    if len(content) > _MAX_UPLOAD_BYTES:
        raise UniverseUploadError("CSV 超过 10 MiB 本机上传上限")
    if b"\x00" in content:
        raise UniverseUploadError("CSV 含 NUL 字节")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return content.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise UniverseUploadError("CSV 必须是 UTF-8 或 GB18030 编码") from exc


def _validated_frame(content: bytes) -> pd.DataFrame:
    text = _decode_csv(content)
    try:
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise UniverseUploadError(f"CSV 解析失败: {exc}") from exc
    if not 1 <= len(frame) <= _MAX_POOL_ROWS:
        raise UniverseUploadError(f"股票池行数必须位于 1~{_MAX_POOL_ROWS}")
    if not 1 <= len(frame.columns) <= _MAX_POOL_COLUMNS:
        raise UniverseUploadError(f"CSV 列数必须位于 1~{_MAX_POOL_COLUMNS}")
    if len(set(frame.columns)) != len(frame.columns):
        raise UniverseUploadError("CSV 列名不得重复")
    if "ts_code" not in frame.columns:
        raise UniverseUploadError("CSV 必须包含 ts_code 列")
    normalized = frame["ts_code"].astype(str).str.strip().str.upper()
    invalid = sorted({code for code in normalized if _A_SHARE_CODE_RE.fullmatch(code) is None})
    if invalid:
        preview = ", ".join(invalid[:5])
        raise UniverseUploadError(f"存在非 A 股 Tushare 代码: {preview}")
    duplicates = sorted(normalized[normalized.duplicated()].unique().tolist())
    if duplicates:
        raise UniverseUploadError(f"ts_code 不得重复: {', '.join(duplicates[:5])}")
    frame = frame.copy()
    frame["ts_code"] = normalized
    return frame


def _load_registry(path) -> dict:
    if not path.exists():
        return {"pools": {}}
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise UniverseUploadError("pools.json 必须是唯一普通文件且不得为符号链接")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UniverseUploadError("pools.json 无法安全读取") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("pools"), dict):
        raise UniverseUploadError("pools.json 结构非法")
    return payload


def _replace_registry(path, payload: dict) -> None:
    fd, temporary_name = tempfile.mkstemp(prefix=".pools-", suffix=".tmp", dir=path.parent)
    temporary = path.parent / os.path.basename(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


async def upload_csv(
    content: bytes,
    filename: str,
    *,
    pool_name: str,
    description: str = "",
) -> dict:
    """Validate and register a create-only local pool for explicit per-run selection."""
    if _POOL_NAME_RE.fullmatch(pool_name) is None:
        raise UniverseUploadError("pool_name 必须为小写字母开头的字母/数字/下划线，最长 48 位")
    if (
        not filename
        or filename != os.path.basename(filename)
        or not filename.lower().endswith(".csv")
    ):
        raise UniverseUploadError("上传文件必须是无路径的 .csv 文件")
    if len(description) > 160 or any(ord(character) < 32 for character in description):
        raise UniverseUploadError("description 最长 160 字且不得包含控制字符")
    frame = _validated_frame(content)

    with _REGISTRY_LOCK:
        if UNIVERSE_DIR.is_symlink():
            raise UniverseUploadError("UNIVERSE_DIR 不得为符号链接")
        UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
        target = UNIVERSE_DIR / f"{pool_name}.csv"
        registry_path = UNIVERSE_DIR / "pools.json"
        if target.exists() or target.is_symlink():
            raise UniverseUploadError(f"股票池 {pool_name!r} 已存在；上传不会覆盖")
        payload = _load_registry(registry_path)
        pools = payload["pools"]
        if pool_name in pools:
            raise UniverseUploadError(f"逻辑池 {pool_name!r} 已注册；上传不会覆盖")

        normalized_csv = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(target, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(normalized_csv)
                handle.flush()
                os.fsync(handle.fileno())
            pools[pool_name] = {
                "file": target.name,
                "description": description.strip() or "本机 Web 上传的自定义股票池",
                "tags": ["自定义"],
            }
            _replace_registry(registry_path, payload)
        except BaseException:
            target.unlink(missing_ok=True)
            raise

    return {
        "ok": True,
        "name": pool_name,
        "filename": target.name,
        "n_stocks": len(frame),
        "columns": list(frame.columns),
        "selection_policy": "PER_RUN_EXPLICIT",
        "message": "上传并注册完成；请在生成、回测或 M6 页面逐次选择该股票池",
    }
