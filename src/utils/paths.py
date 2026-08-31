"""运行时路径常量。

所有数据/报告/缓存路径都通过这里取，避免硬编码。源码工作区默认使用仓库根；
安装态默认使用当前工作目录，也可通过 ``QUANT_FACTORY_HOME`` 显式指定。
"""

from __future__ import annotations

from pathlib import Path

from .tushare_client import get_project_root

PROJECT_ROOT: Path = get_project_root()

# 数据层
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
QLIB_DIR: Path = DATA_DIR / "qlib"
DEV_SNAPSHOTS_DIR: Path = DATA_DIR / "snapshots" / "dev"
UNIVERSE_DIR: Path = DATA_DIR / "universe"
EXPERIMENTS_DIR: Path = DATA_DIR / "experiments"
EXPERIMENT_REGISTRY_PATH: Path = EXPERIMENTS_DIR / "registry.sqlite3"
FORWARD_DIR: Path = DATA_DIR / "forward"
FORWARD_LEDGER_PATH: Path = FORWARD_DIR / "observations.sqlite3"
WEB_STATE_DIR: Path = DATA_DIR / "web"
WEB_JOB_REGISTRY_PATH: Path = WEB_STATE_DIR / "jobs.sqlite3"
WEB_REPORT_TRASH_DIR: Path = WEB_STATE_DIR / "report-trash"
WEB_RUNTIME_SETTINGS_PATH: Path = WEB_STATE_DIR / "runtime-settings.json"
PRODUCTIZATION_DIR: Path = DATA_DIR / "productization"
CANDIDATE_LIFECYCLE_PATH: Path = PRODUCTIZATION_DIR / "candidate-lifecycle.sqlite3"
LIFECYCLE_TRUST_POLICY_PATH: Path = PRODUCTIZATION_DIR / "lifecycle-trust-policy.json"
FROZEN_CANDIDATES_DIR: Path = PRODUCTIZATION_DIR / "frozen-candidates"
LOCKED_RECEIPTS_DIR: Path = PRODUCTIZATION_DIR / "locked-receipts"
EXPORT_CANDIDATES_DIR: Path = PRODUCTIZATION_DIR / "export-candidates"
CLEAN_REPLAYS_DIR: Path = PRODUCTIZATION_DIR / "clean-replays"

# 报告层
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
BACKTEST_REPORTS_DIR: Path = REPORTS_DIR / "backtest"
SIM_LIVE_REPORTS_DIR: Path = REPORTS_DIR / "sim_live"

# 日志
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# 缓存（拉数中间状态、调度锁等）
CACHE_DIR: Path = PROJECT_ROOT / ".cache"
INGEST_STAGING_DIR: Path = CACHE_DIR / "ingest"
TUSHARE_RATE_LIMIT_PATH: Path = CACHE_DIR / "tushare-rate-limit.state"


def ensure_dirs() -> None:
    """确保所有目录存在。"""
    for d in [
        DATA_DIR,
        RAW_DIR,
        QLIB_DIR,
        DEV_SNAPSHOTS_DIR,
        UNIVERSE_DIR,
        EXPERIMENTS_DIR,
        FORWARD_DIR,
        WEB_STATE_DIR,
        WEB_REPORT_TRASH_DIR,
        PRODUCTIZATION_DIR,
        FROZEN_CANDIDATES_DIR,
        LOCKED_RECEIPTS_DIR,
        EXPORT_CANDIDATES_DIR,
        CLEAN_REPLAYS_DIR,
        REPORTS_DIR,
        BACKTEST_REPORTS_DIR,
        SIM_LIVE_REPORTS_DIR,
        LOGS_DIR,
        CACHE_DIR,
        INGEST_STAGING_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
