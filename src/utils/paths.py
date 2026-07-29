"""项目路径常量。

所有数据/报告/缓存路径都通过这里取，避免硬编码。
"""
from __future__ import annotations

from pathlib import Path

from .tushare_client import get_project_root

PROJECT_ROOT: Path = get_project_root()

# 数据层
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
QLIB_DIR: Path = DATA_DIR / "qlib"
UNIVERSE_DIR: Path = DATA_DIR / "universe"

# 报告层
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
BACKTEST_REPORTS_DIR: Path = REPORTS_DIR / "backtest"
SIM_LIVE_REPORTS_DIR: Path = REPORTS_DIR / "sim_live"

# 日志
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# 缓存（拉数中间状态、调度锁等）
CACHE_DIR: Path = PROJECT_ROOT / ".cache"


def ensure_dirs() -> None:
    """确保所有目录存在。"""
    for d in [
        DATA_DIR,
        RAW_DIR,
        QLIB_DIR,
        UNIVERSE_DIR,
        REPORTS_DIR,
        BACKTEST_REPORTS_DIR,
        SIM_LIVE_REPORTS_DIR,
        LOGS_DIR,
        CACHE_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
