"""Parquet → Qlib bin 格式转换。

Qlib 0.9.7 期望的目录结构:
    <provider_uri>/
        calendars/day.txt                  # 每行一个交易日 (YYYY-MM-DD)
        instruments/all.txt                 # TSV: instrument, start, end
        features/<instrument_lower>/<field_lower>.day.bin

bin 文件结构:
    - float32 数组
    - 第 0 个元素: 起始索引（calendar 中的位置）
    - 第 1..N 个元素: 每个交易日对应的数据
    - calendar 中没数据的日期填 NaN
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.paths import QLIB_DIR, RAW_DIR


def _load_daily() -> pd.DataFrame:
    """读取 daily Parquet，统一日期格式。"""
    p = RAW_DIR / "daily" / "all.parquet"
    if not p.exists():
        raise FileNotFoundError(f"未找到 {p}，先跑 python -m cli.data pull --table daily")
    df = pd.read_parquet(p)
    df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
    return df


def _load_adj_factor() -> pd.DataFrame:
    p = RAW_DIR / "adj_factor" / "all.parquet"
    if not p.exists():
        raise FileNotFoundError(f"未找到 {p}")
    df = pd.read_parquet(p)
    df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
    return df


def _load_daily_basic() -> pd.DataFrame:
    p = RAW_DIR / "daily_basic" / "all.parquet"
    if not p.exists():
        raise FileNotFoundError(f"未找到 {p}")
    df = pd.read_parquet(p)
    df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
    return df


def _build_calendar(daily: pd.DataFrame) -> list[str]:
    """从所有交易日构建排序去重的日历（YYYY-MM-DD 字符串）。"""
    cal = pd.DatetimeIndex(sorted(daily["trade_date"].unique()))
    return [d.strftime("%Y-%m-%d") for d in cal]


def _build_instruments(daily: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """每只股票的起止日期。"""
    res = {}
    for code, sub in daily.groupby("ts_code"):
        start = sub["trade_date"].min().strftime("%Y-%m-%d")
        end = sub["trade_date"].max().strftime("%Y-%m-%d")
        res[code] = (start, end)
    return res


def _build_features_matrix(
    daily_for_field: pd.DataFrame,
    field: str,
    calendar: list[str],
) -> np.ndarray:
    """构造一个 (len(calendar),) 的 float32 数组，calendar 中没数据的位置填 NaN。

    daily_for_field 必须含 ts_code, trade_date, field 列。
    """
    if daily_for_field.empty:
        return np.full(len(calendar), np.nan, dtype="<f4")

    # 用 multiindex 加速查找
    sub = daily_for_field[["ts_code", "trade_date", field]].dropna(subset=[field])
    # 对每只股票构造 series
    cal_idx = pd.DatetimeIndex(pd.to_datetime(calendar))
    out = np.full(len(calendar), np.nan, dtype="<f4")

    for code, s in sub.groupby("ts_code"):
        s = s.set_index("trade_date")[field].sort_index()
        # 重新索引到完整日历
        s = s.reindex(cal_idx)
        # 找该股票在 calendar 中的有效范围
        valid = ~s.isna()
        if not valid.any():
            continue
        first = int(np.argmax(valid.values))
        last = len(cal_idx) - int(np.argmax(valid.values[::-1])) - 1
        # 写入 out 对应位置
        out[first:last + 1] = s.values[first:last + 1].astype("float32")

    return out


def _write_bin(
    instrument: str,
    field: str,
    data: np.ndarray,
    calendar: list[str],
    provider_uri: Path,
) -> None:
    """把 data 写到 features/<inst>/<field>.day.bin。

    第一个 float32 是起始索引，后面是 data 数组。
    """
    # 找非 NaN 的第一个和最后一个
    if np.all(np.isnan(data)):
        logger.debug(f"  {instrument} {field}: 全部 NaN，跳过")
        return

    valid = ~np.isnan(data)
    start = int(np.argmax(valid))
    end = len(data) - int(np.argmax(valid[::-1])) - 1
    sliced = data[start:end + 1]

    # Qlib bin: float32 数组，第一个是 start index
    arr = np.hstack([np.array([start], dtype="<f4"), sliced.astype("<f4")]).astype("<f4")

    inst_dir = provider_uri / "features" / instrument.lower()
    inst_dir.mkdir(parents=True, exist_ok=True)
    bin_path = inst_dir / f"{field.lower()}.day.bin"
    arr.tofile(bin_path)


def _write_calendar(calendar: list[str], provider_uri: Path) -> None:
    cal_dir = provider_uri / "calendars"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "day.txt").write_text("\n".join(calendar) + "\n", encoding="utf-8")


def _write_instruments(
    instruments: dict[str, tuple[str, str]],
    provider_uri: Path,
) -> None:
    inst_dir = provider_uri / "instruments"
    inst_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for code, (s, e) in sorted(instruments.items()):
        lines.append(f"{code}\t{s}\t{e}")
    (inst_dir / "all.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert(
    *,
    pool: Iterable[str] | None = None,
    fields: list[str] | None = None,
    target_dir: Path | None = None,
    clean: bool = False,
) -> dict:
    """把 Parquet 数据转成 Qlib bin 格式。

    Args:
        pool: 限制股票池，None = 用所有 daily 里有的股票
        fields: 要写入的字段列表，None = 默认 [open, high, low, close, volume, amount, adj_factor]
        target_dir: 输出目录，None = data/qlib
        clean: True = 先清空 target_dir

    Returns:
        转换报告 dict
    """
    target_dir = Path(target_dir) if target_dir else QLIB_DIR
    if clean and target_dir.exists():
        logger.info(f"清空 {target_dir}")
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    daily = _load_daily()
    if pool is not None:
        pool = set(pool)
        daily = daily[daily["ts_code"].isin(pool)]
        if daily.empty:
            raise ValueError(f"pool 在 daily 中无数据: {pool}")

    calendar = _build_calendar(daily)
    instruments = _build_instruments(daily)
    logger.info(f"交易日历: {len(calendar)} 天, 股票: {len(instruments)}")

    _write_calendar(calendar, target_dir)
    _write_instruments(instruments, target_dir)

    if fields is None:
        # 注意：bin 里字段名是最终名，Qlib 通过 $field 引用。
        # 我们的 vol 列在 daily 里叫 "vol"，但 Qlib 期望 "volume"，所以下面重命名映射。
        fields = ["open", "high", "low", "close", "volume", "amount"]
        # daily_basic 里有 PE/PB 等基本面
        if (RAW_DIR / "daily_basic" / "all.parquet").exists():
            fields.extend(["turnover_rate", "pe", "pe_ttm", "pb", "total_mv", "circ_mv"])
        # 复权因子
        if (RAW_DIR / "adj_factor" / "all.parquet").exists():
            fields.append("adj_factor")

    # 准备每个 field 的数据
    daily_basic = _load_daily_basic() if (RAW_DIR / "daily_basic" / "all.parquet").exists() else pd.DataFrame()
    adj = _load_adj_factor() if (RAW_DIR / "adj_factor" / "all.parquet").exists() else pd.DataFrame()

    field_frames = {
        "open": daily,
        "high": daily,
        "low": daily,
        "close": daily,
        "volume": daily.rename(columns={"vol": "volume"}),  # Qlib 期望的字段名
        "amount": daily,  # amount 在 daily 里有
    }
    if not daily_basic.empty:
        for f in ("turnover_rate", "turnover_rate_f", "volume_ratio", "pe", "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio", "total_mv", "circ_mv"):
            if f in daily_basic.columns:
                field_frames[f] = daily_basic
    if not adj.empty:
        field_frames["adj_factor"] = adj

    written = []
    skipped = []
    for field in fields:
        if field not in field_frames:
            logger.warning(f"字段 {field} 无数据源，跳过")
            skipped.append(field)
            continue
        df = field_frames[field]
        if pool is not None:
            df = df[df["ts_code"].isin(pool)]
        for code in sorted(df["ts_code"].unique()):
            sub = df[df["ts_code"] == code]
            arr = _build_features_matrix(sub, field, calendar)
            _write_bin(code, field, arr, calendar, target_dir)
        written.append(field)
        logger.info(f"  ✅ {field}: 写入 {len(instruments)} 只股票")

    report = {
        "target_dir": str(target_dir),
        "calendar_days": len(calendar),
        "calendar_start": calendar[0],
        "calendar_end": calendar[-1],
        "instruments": list(instruments.keys()),
        "fields_written": written,
        "fields_skipped": skipped,
    }
    logger.info(
        f"✅ Qlib bin 转换完成: {len(calendar)} 天 × {len(instruments)} 股 × {len(written)} 字段"
    )
    return report
