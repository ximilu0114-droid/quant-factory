"""股票池服务。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger

from src.data_layer.universe import (
    get_default_universe,
    list_pools,
    load_default_universe_frame,
    load_universe_from_csv,
)
from src.utils.paths import UNIVERSE_DIR
from src.web.services._data_access import block_m0_data_write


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


async def upload_csv(content: bytes, filename: str) -> dict:
    """保存上传的 CSV 到 UNIVERSE_DIR，做基本校验。"""
    block_m0_data_write(operation="universe.upload")
    target = UNIVERSE_DIR / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("gbk", errors="replace")
    target.write_text(text, encoding="utf-8")
    try:
        df = pd.read_csv(target)
    except Exception as exc:  # noqa: BLE001
        target.unlink(missing_ok=True)
        return {"ok": False, "error": f"CSV 解析失败: {exc}"}
    if "ts_code" not in df.columns:
        target.unlink(missing_ok=True)
        return {"ok": False, "error": "CSV 必须包含 ts_code 列"}
    return {
        "ok": True,
        "path": str(target),
        "filename": filename,
        "n_stocks": len(df),
        "columns": list(df.columns),
    }


async def set_active(payload: dict) -> dict:
    """切换默认股票池：path 或 name。"""
    block_m0_data_write(operation="universe.set_active")
    name = payload.get("name")
    path = payload.get("path")
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"股票池文件不存在: {path}")
        codes = load_universe_from_csv(str(p))
        return {"ok": True, "path": str(p), "n_stocks": len(codes), "pool": codes}
    if name:
        from src.data_layer.universe import get_pool

        codes = get_pool(name)
        return {"ok": True, "name": name, "n_stocks": len(codes), "pool": codes}
    raise ValueError("path 或 name 必填")
