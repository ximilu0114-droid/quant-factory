"""股票池（universe）管理。

支持：
- 从 CSV 读取手动股票池
- 从 Tushare 拉指数成分股
- 按条件筛选（市值/ROE/PE/行业等）
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from src.utils.paths import UNIVERSE_DIR


def load_universe_from_csv(path: Path | str) -> list[str]:
    """从 CSV 加载股票代码列表。

    CSV 必须含 `ts_code` 列。
    """
    df = pd.read_csv(path)
    if "ts_code" not in df.columns:
        raise ValueError(f"CSV 缺少 ts_code 列: {path}")
    return df["ts_code"].dropna().astype(str).tolist()


def list_universes() -> list[Path]:
    """列出 universe 目录下的所有 CSV。"""
    return sorted(p for p in UNIVERSE_DIR.glob("*.csv"))


def get_default_universe() -> list[str]:
    """加载默认股票池（data/universe/stock_pool.csv）。"""
    default = UNIVERSE_DIR / "stock_pool.csv"
    if not default.exists():
        raise FileNotFoundError(f"默认股票池不存在: {default}")
    return load_universe_from_csv(default)
