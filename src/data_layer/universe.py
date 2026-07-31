"""股票池（universe）管理。

支持：
- 从 CSV 读取手动股票池
- 从 Tushare 拉指数成分股
- 按条件筛选（市值/ROE/PE/行业等）
"""
from __future__ import annotations

from importlib.resources import as_file, files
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


def load_default_universe_frame() -> pd.DataFrame:
    """加载默认股票池明细。

    源码工作区优先使用 ``data/universe/stock_pool.csv``；安装为 wheel 后，
    回退到包内只读副本，避免默认 CLI 依赖仓库目录结构。
    """
    default = UNIVERSE_DIR / "stock_pool.csv"
    if default.exists():
        frame = pd.read_csv(default)
    else:
        packaged = files("src.data_layer").joinpath("resources/stock_pool.csv")
        if not packaged.is_file():
            raise FileNotFoundError(f"默认股票池不存在: {default}，包内副本也不可用")
        with as_file(packaged) as packaged_path:
            frame = pd.read_csv(packaged_path)

    if "ts_code" not in frame.columns:
        raise ValueError("默认股票池 CSV 缺少 ts_code 列")
    return frame


def get_default_universe() -> list[str]:
    """返回默认股票池的证券代码。"""
    frame = load_default_universe_frame()
    return frame["ts_code"].dropna().astype(str).tolist()
