"""股票池（universe）管理。

支持：
- **多个逻辑池**：blue_chip / growth / finance / default 等命名池，由
  ``data/universe/pools.json`` 注册，每个池对应一个 CSV。
- **"无股票池"** 选项：调用方不传 pool 时，runner 加载默认 universe 作为候选，
  由策略自选股；若策略也没有自选股能力则报错。
- 从 CSV 加载临时池（自定义上传 / 用户选择）。
"""

from __future__ import annotations

import json
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.paths import UNIVERSE_DIR


class UnsafeUniversePath(ValueError):
    """Raised when a registered or Web-provided pool path is unsafe."""


def resolve_universe_csv_path(
    path: Path | str,
    *,
    allow_absolute: bool = False,
    require_exists: bool = True,
    require_csv: bool = True,
) -> Path:
    """Resolve a regular, non-symlinked file confined to ``UNIVERSE_DIR``.

    This is intentionally separate from :func:`load_universe_from_csv`: the
    latter remains the generic loader for explicit local CLI paths.  Registered
    pools and Web input must instead go through this confinement boundary.
    """
    if not isinstance(path, (str, Path)):
        raise UnsafeUniversePath("股票池路径必须是字符串或 Path")

    raw_text = str(path)
    candidate = Path(path)
    if not raw_text.strip() or raw_text in {".", ".."}:
        raise UnsafeUniversePath("股票池路径必须指定 UNIVERSE_DIR 内的文件")
    if ".." in candidate.parts:
        raise UnsafeUniversePath("股票池路径不允许父目录遍历")
    if candidate.is_absolute() and not allow_absolute:
        raise UnsafeUniversePath("股票池路径必须相对于 UNIVERSE_DIR")
    if UNIVERSE_DIR.is_symlink():
        raise UnsafeUniversePath("UNIVERSE_DIR 不能是符号链接")

    if candidate.is_absolute():
        try:
            relative = candidate.relative_to(UNIVERSE_DIR)
        except ValueError as exc:
            raise UnsafeUniversePath("股票池路径必须位于 UNIVERSE_DIR 内") from exc
    else:
        relative = candidate

    current = UNIVERSE_DIR
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise UnsafeUniversePath("股票池路径不允许经过符号链接")

    root_resolved = UNIVERSE_DIR.resolve(strict=False)
    resolved = (UNIVERSE_DIR / relative).resolve(strict=False)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise UnsafeUniversePath("股票池路径离开了 UNIVERSE_DIR") from exc

    if require_exists and not resolved.exists():
        raise FileNotFoundError(f"股票池文件不存在: {resolved}")
    if resolved.exists() and not resolved.is_file():
        raise UnsafeUniversePath("股票池路径必须是普通文件")
    if require_csv and resolved.suffix.lower() != ".csv":
        raise UnsafeUniversePath("股票池文件必须是 .csv")
    return resolved


# ============= 通用加载 =============


def load_universe_from_csv(path: Path | str) -> list[str]:
    """从 CSV 加载股票代码列表。CSV 必须含 ``ts_code`` 列。"""
    df = pd.read_csv(path)
    if "ts_code" not in df.columns:
        raise ValueError(f"CSV 缺少 ts_code 列: {path}")
    return df["ts_code"].dropna().astype(str).tolist()


def load_universe_frame_from_csv(path: Path | str) -> pd.DataFrame:
    """从 CSV 加载完整 DataFrame（含 name / industry / note 等元数据列）。"""
    return pd.read_csv(path)


# ============= 多池管理 =============


def _load_pools_metadata() -> dict[str, dict[str, Any]]:
    """读取 ``data/universe/pools.json``，返回 ``{name: {file, description, tags}}``。

    源码工作区优先从仓库读；安装态回退到包内副本 ``src/data_layer/resources/pools.json``。
    """
    repo_path = resolve_universe_csv_path("pools.json", require_exists=False, require_csv=False)
    if repo_path.exists():
        return json.loads(repo_path.read_text(encoding="utf-8")).get("pools", {})
    packaged = files("src.data_layer").joinpath("resources/pools.json")
    if not packaged.is_file():
        return {}
    with as_file(packaged) as p:
        return json.loads(Path(p).read_text(encoding="utf-8")).get("pools", {})


def list_pools() -> list[dict[str, Any]]:
    """列出所有已注册的逻辑股票池。

    Returns:
        ``[{"name": str, "file": str, "description": str, "tags": [str],
            "n_stocks": int, "path": str}, ...]``
    """
    metadata = _load_pools_metadata()
    out: list[dict[str, Any]] = []
    for name, meta in metadata.items():
        csv_path = resolve_universe_csv_path(meta["file"], require_exists=False)
        n_stocks = 0
        try:
            df = pd.read_csv(csv_path)
            n_stocks = len(df)
        except Exception:  # noqa: BLE001
            n_stocks = 0
        out.append(
            {
                "name": name,
                "file": meta.get("file", ""),
                "description": meta.get("description", ""),
                "tags": meta.get("tags", []),
                "n_stocks": n_stocks,
                "path": str(csv_path),
            }
        )
    return out


def get_pool(name: str) -> list[str]:
    """按名字获取股票池 codes。池子不存在时抛 ``ValueError``。"""
    metadata = _load_pools_metadata()
    if name not in metadata:
        raise ValueError(f"未知股票池: {name}, 可选: {list(metadata.keys())}")
    csv_path = resolve_universe_csv_path(metadata[name]["file"])
    return load_universe_from_csv(csv_path)


def get_pool_frame(name: str) -> pd.DataFrame:
    """按名字获取股票池明细 DataFrame。"""
    metadata = _load_pools_metadata()
    if name not in metadata:
        raise ValueError(f"未知股票池: {name}")
    csv_path = resolve_universe_csv_path(metadata[name]["file"])
    return load_universe_frame_from_csv(csv_path)


# ============= 默认池 =============


def load_default_universe_frame() -> pd.DataFrame:
    """加载默认股票池明细。

    源码工作区优先使用 ``data/universe/default.csv``；安装为 wheel 后，
    回退到包内只读副本 ``src/data_layer/resources/default.csv``。
    """
    default = resolve_universe_csv_path("default.csv", require_exists=False)
    if default.exists():
        frame = pd.read_csv(default)
    else:
        packaged = files("src.data_layer").joinpath("resources/default.csv")
        if not packaged.is_file():
            raise FileNotFoundError(f"默认股票池不存在: {default}，包内副本也不可用")
        with as_file(packaged) as packaged_path:
            frame = pd.read_csv(packaged_path)

    if "ts_code" not in frame.columns:
        raise ValueError("默认股票池 CSV 缺少 ts_code 列")
    return frame


def get_default_universe() -> list[str]:
    """返回默认股票池的证券代码（即 ``default`` 池的 codes）。"""
    frame = load_default_universe_frame()
    return frame["ts_code"].dropna().astype(str).tolist()


# ============= 解析入口 =============


def resolve_pool(
    *,
    pool_name: str | None = None,
    pool_csv: str | None = None,
) -> list[str] | None:
    """统一解析 pool 参数。

    - ``pool_csv`` 优先：直接读 CSV。
    - 否则 ``pool_name``：按名字查 pools.json。
    - 都没传：返回 ``None``，表示"未指定"——由调用方决定走默认还是报错。

    Returns:
        池子代码列表，或 ``None``（未指定）。
    """
    if pool_csv:
        p = resolve_universe_csv_path(pool_csv, allow_absolute=True)
        return load_universe_from_csv(p)
    if pool_name:
        return get_pool(pool_name)
    return None
