"""数据模块服务。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger

from src.data_access import DevDataSession
from src.utils.paths import UNIVERSE_DIR
from src.web import jobs
from src.web.services._data_access import block_m0_data_write, require_dev_data_session

# ============= 状态 =============


def _parquet_dir_status(
    data_session: DevDataSession,
    relative_dir: Path,
) -> dict:
    raw_root = data_session.raw_root()
    subdir = raw_root / relative_dir
    if subdir.is_symlink():
        # The gateway rejects the link and records the denial.
        data_session.raw_resource(relative_dir)
    if not subdir.exists():
        return {"exists": False, "rows": 0, "files": 0, "first_date": "", "last_date": ""}
    authorized_dir = data_session.raw_resource(relative_dir)
    files = list(authorized_dir.glob("*.parquet"))
    if not files:
        return {"exists": True, "rows": 0, "files": 0, "first_date": "", "last_date": ""}
    rows_total = 0
    first_date = None
    last_date = None
    for f in files:
        authorized_file = data_session.raw_resource(relative_dir / f.name)
        try:
            df = pd.read_parquet(authorized_file, columns=["trade_date"])
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"跳过无法读取的状态文件 {authorized_file}: {exc}")
            continue
        if "trade_date" in df.columns and not df.empty:
            f_min = df["trade_date"].min()
            f_max = df["trade_date"].max()
            if first_date is None or f_min < first_date:
                first_date = f_min
            if last_date is None or f_max > last_date:
                last_date = f_max
            rows_total += len(df)
    return {
        "exists": True,
        "rows": rows_total,
        "files": len(files),
        "first_date": str(first_date) if first_date is not None else "",
        "last_date": str(last_date) if last_date is not None else "",
    }


def _qlib_status(data_session: DevDataSession) -> dict:
    qlib_root = data_session.qlib_root()
    instruments_relative = Path("instruments")
    calendar_relative = Path("calendars") / "day.txt"
    instruments_dir = qlib_root / instruments_relative
    cal_file = qlib_root / calendar_relative
    cal_days = 0
    if cal_file.exists() or cal_file.is_symlink():
        authorized_calendar = data_session.qlib_resource(calendar_relative)
        cal_days = sum(1 for line in authorized_calendar.open(encoding="utf-8") if line.strip())
    inst_count = 0
    if instruments_dir.exists() or instruments_dir.is_symlink():
        authorized_dir = data_session.qlib_resource(instruments_relative)
        for file_path in authorized_dir.glob("*.txt"):
            authorized_file = data_session.qlib_resource(instruments_relative / file_path.name)
            inst_count += sum(1 for line in authorized_file.open(encoding="utf-8") if line.strip())
    return {
        "exists": True,
        "instruments": inst_count,
        "calendar_days": cal_days,
    }


async def status(*, data_session: DevDataSession | None = None) -> dict:
    session = require_dev_data_session(data_session, operation="data.status")
    raw_root = session.raw_root()
    qlib_root = session.qlib_root()
    return {
        "raw": str(raw_root),
        "qlib": str(qlib_root),
        "raw_daily": _parquet_dir_status(session, Path("daily")),
        "raw_adj_factor": _parquet_dir_status(session, Path("adj_factor")),
        "raw_daily_basic": _parquet_dir_status(session, Path("daily_basic")),
        "raw_st_status": _parquet_dir_status(session, Path("st_status")),
        "raw_trade_cal": _parquet_dir_status(session, Path("trade_cal")),
        "qlib_data": _qlib_status(session),
        "universe_dir": str(UNIVERSE_DIR),
    }


# ============= 拉数 =============


async def pull(
    job: jobs.Job,
    *,
    tables: list[str] | None = None,
    start: str = "",
    end: str = "",
    pool_csv: str = "",
    **_: dict,
) -> dict:
    """拒绝 Web 拉数：当前 gateway 只有可审计的读 permit。"""
    block_m0_data_write(operation="data.pull")


# ============= Qlib 转换 =============


async def convert(
    job: jobs.Job,
    *,
    pool_csv: str = "",
    clean: bool = False,
    allow_calendar_fallback: bool = False,
    **_: dict,
) -> dict:
    """拒绝 Web 转换：当前 gateway 没有写 permit，且 clean 可删除数据。"""
    block_m0_data_write(operation="data.convert")
