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


def _build_calendar(
    daily: pd.DataFrame,
    *,
    allow_daily_fallback: bool = False,
) -> list[str]:
    """用官方开市日构建日历，保留股票池全体停牌的交易日。"""
    daily_dates = pd.DatetimeIndex(
        pd.to_datetime(daily["trade_date"], errors="coerce").dropna().unique()
    ).normalize().sort_values()
    if daily_dates.empty:
        raise ValueError("daily 没有有效 trade_date")

    calendar_path = RAW_DIR / "trade_cal" / "all.parquet"
    if calendar_path.exists():
        frame = pd.read_parquet(calendar_path)
        date_column = next(
            (
                name
                for name in ("cal_date", "trade_date", "date")
                if name in frame.columns
            ),
            None,
        )
        if date_column is None:
            raise ValueError(f"{calendar_path} 缺少日期列")
        if "is_open" in frame.columns:
            is_open = pd.to_numeric(frame["is_open"], errors="coerce").fillna(0)
            frame = frame[is_open.eq(1)]
        parsed = pd.to_datetime(
            frame[date_column].astype(str),
            format="%Y%m%d",
            errors="coerce",
        )
        official = pd.DatetimeIndex(parsed.dropna()).normalize().unique().sort_values()
        if official.empty:
            raise ValueError("trade_cal 没有有效开市日")
        # 使用缓存中的完整官方区间，不按窄股票池 daily 的首尾裁切；否则池内
        # 全体在区间首尾停牌/退市时，那些交易日仍会被静默删除。
        cal = official
        missing_daily_dates = daily_dates.difference(official)
        if not missing_daily_dates.empty:
            preview = ", ".join(
                day.strftime("%Y-%m-%d") for day in missing_daily_dates[:5]
            )
            raise ValueError(f"daily 含 trade_cal 未标为开市的日期: {preview}")
    elif allow_daily_fallback:
        logger.warning(
            "缺少官方 trade_cal，显式降级为 daily 日期并集；"
            "股票池全体停牌日可能丢失"
        )
        cal = daily_dates
    else:
        raise FileNotFoundError(
            f"未找到 {calendar_path}；先拉取 trade_cal，"
            "或显式启用 allow_daily_fallback（低置信度）"
        )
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


def _resolve_calendar_update(
    calendar: list[str],
    provider_uri: Path,
) -> list[str]:
    """保证增量转换不改变既有 bin 的日期索引。"""
    path = provider_uri / "calendars" / "day.txt"
    features_dir = provider_uri / "features"
    if not path.exists():
        if features_dir.exists() and any(features_dir.iterdir()):
            raise RuntimeError("目标目录有 feature bin 但缺少 calendar；请使用 clean 全量重建")
        return calendar

    existing = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not existing:
        raise RuntimeError("既有 calendar 为空；请使用 clean 全量重建")
    if existing == calendar:
        return existing

    existing_index = pd.DatetimeIndex(pd.to_datetime(existing, errors="raise"))
    new_index = pd.DatetimeIndex(pd.to_datetime(calendar, errors="raise"))
    # 新转换只是既有日期范围的子集时，沿用完整旧日历。
    if new_index.difference(existing_index).empty:
        return existing

    extra_dates = new_index.difference(existing_index)
    # 只允许在尾部追加；向前扩历或在中间补日会改变旧 bin 的 start index/位置。
    if (extra_dates > existing_index.max()).all():
        merged = existing_index.union(extra_dates).sort_values()
        return [day.strftime("%Y-%m-%d") for day in merged]
    raise RuntimeError(
        "新交易日历会向前扩展或在既有区间插入日期，旧 feature bin 将错位；"
        "请使用 clean 全量重建"
    )


def _load_existing_instruments(
    provider_uri: Path,
) -> dict[str, tuple[str, str]]:
    path = provider_uri / "instruments" / "all.txt"
    if not path.exists():
        return {}
    instruments: dict[str, tuple[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise RuntimeError(f"无法解析既有 instruments 行: {line!r}")
        instruments[parts[0]] = (parts[1], parts[2])
    return instruments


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
    allow_calendar_fallback: bool = False,
) -> dict:
    """把 Parquet 数据转成 Qlib bin 格式。

    Args:
        pool: 限制股票池，None = 用所有 daily 里有的股票
        fields: 要写入的字段列表，None = 默认行情字段 + factor/adj_factor
        target_dir: 输出目录，None = data/qlib
        clean: True = 先清空 target_dir
        allow_calendar_fallback: 缺少官方日历时显式使用 daily 日期并集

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

    calendar = _build_calendar(
        daily,
        allow_daily_fallback=allow_calendar_fallback,
    )
    calendar = _resolve_calendar_update(calendar, target_dir)
    converted_instruments = _build_instruments(daily)
    instruments = {
        **_load_existing_instruments(target_dir),
        **converted_instruments,
    }
    logger.info(
        f"交易日历: {len(calendar)} 天, "
        f"本次股票: {len(converted_instruments)}, 目录股票: {len(instruments)}"
    )

    _write_calendar(calendar, target_dir)
    _write_instruments(instruments, target_dir)

    if fields is None:
        # 注意：bin 里字段名是最终名，Qlib 通过 $field 引用。
        # 我们的 vol 列在 daily 里叫 "vol"，但 Qlib 期望 "volume"，所以下面重命名映射。
        fields = ["open", "high", "low", "close", "pre_close", "volume", "amount"]
        # daily_basic 里有 PE/PB 等基本面
        if (RAW_DIR / "daily_basic" / "all.parquet").exists():
            fields.extend(["turnover_rate", "pe", "pe_ttm", "pb", "total_mv", "circ_mv"])
        # 复权因子
        if (RAW_DIR / "adj_factor" / "all.parquet").exists():
            # factor 是回测层标准字段；adj_factor 保留用于兼容 Qlib/历史脚本。
            fields.extend(["factor", "adj_factor"])

    # 准备每个 field 的数据
    daily_basic = _load_daily_basic() if (RAW_DIR / "daily_basic" / "all.parquet").exists() else pd.DataFrame()
    adj = _load_adj_factor() if (RAW_DIR / "adj_factor" / "all.parquet").exists() else pd.DataFrame()

    field_frames = {
        "open": daily,
        "high": daily,
        "low": daily,
        "close": daily,
        "pre_close": daily,
        "volume": daily.rename(columns={"vol": "volume"}),  # Qlib 期望的字段名
        "amount": daily,  # amount 在 daily 里有
    }
    if not daily_basic.empty:
        for f in ("turnover_rate", "turnover_rate_f", "volume_ratio", "pe", "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio", "total_mv", "circ_mv"):
            if f in daily_basic.columns:
                field_frames[f] = daily_basic
    if not adj.empty:
        field_frames["factor"] = adj.rename(columns={"adj_factor": "factor"})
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
        logger.info(f"  ✅ {field}: 写入 {len(converted_instruments)} 只股票")

    report = {
        "target_dir": str(target_dir),
        "calendar_days": len(calendar),
        "calendar_start": calendar[0],
        "calendar_end": calendar[-1],
        "calendar_source": (
            "tushare_trade_cal"
            if (RAW_DIR / "trade_cal" / "all.parquet").exists()
            else "daily_union_fallback"
        ),
        "instruments": list(instruments.keys()),
        "converted_instruments": list(converted_instruments.keys()),
        "fields_written": written,
        "fields_skipped": skipped,
    }
    logger.info(
        f"✅ Qlib bin 转换完成: {len(calendar)} 天 × "
        f"{len(converted_instruments)} 股 × {len(written)} 字段"
    )
    return report
