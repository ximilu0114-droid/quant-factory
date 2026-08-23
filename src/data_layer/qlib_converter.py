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

import hashlib
import json
import os
import re
import shutil
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from src.data_access import (
    UNSEALED_DEMO_PROTOCOL,
    AccessPurpose,
    DataAccessDenied,
    DataPlane,
    DateWindow,
    RunDataContext,
    SnapshotObjectProvenance,
)
from src.utils.paths import QLIB_DIR, RAW_DIR

_A_SHARE_CODE_RE = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
_STAGED_TRANSFORM_VERSION = "qlib-daily-v1"
_STAGED_TUSHARE_TABLES = frozenset(
    {
        "stock_basic",
        "trade_cal",
        "daily",
        "adj_factor",
        "daily_basic",
        "stk_limit",
        "suspend_d",
        "index_daily",
        "index_weight",
        "dividend",
    }
)


class StagedConversionError(DataAccessDenied):
    """An isolated RAW → Qlib conversion failed closed."""


@dataclass(frozen=True, slots=True)
class StagedQlibConversion:
    """Fresh Qlib root plus provenance ready for snapshot publication."""

    qlib_root: Path
    report: dict[str, object]
    provenance: tuple[SnapshotObjectProvenance, ...]


def assert_conversion_available() -> None:
    """Permanently reject in-place conversion of the legacy mutable cache."""
    raise DataAccessDenied(
        "legacy 原地 Qlib 转换入口永久关闭；" "请使用 staged converter 生成全新 snapshot tree"
    )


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
    calendar_path = RAW_DIR / "trade_cal" / "all.parquet"
    trade_cal = pd.read_parquet(calendar_path) if calendar_path.exists() else None
    return _build_calendar_from_frame(
        daily,
        trade_cal=trade_cal,
        source_label=str(calendar_path),
        allow_daily_fallback=allow_daily_fallback,
    )


def _build_calendar_from_frame(
    daily: pd.DataFrame,
    *,
    trade_cal: pd.DataFrame | None,
    source_label: str,
    allow_daily_fallback: bool = False,
) -> list[str]:
    """Build a deterministic market calendar from an explicit source frame."""
    daily_dates = (
        pd.DatetimeIndex(pd.to_datetime(daily["trade_date"], errors="coerce").dropna().unique())
        .normalize()
        .sort_values()
    )
    if daily_dates.empty:
        raise ValueError("daily 没有有效 trade_date")

    if trade_cal is not None:
        frame = trade_cal.copy()
        date_column = next(
            (name for name in ("cal_date", "trade_date", "date") if name in frame.columns),
            None,
        )
        if date_column is None:
            raise ValueError(f"{source_label} 缺少日期列")
        if "is_open" in frame.columns:
            is_open = pd.to_numeric(frame["is_open"], errors="coerce").fillna(0)
            frame = frame[is_open.eq(1)]
        raw_dates = frame[date_column]
        if pd.api.types.is_datetime64_any_dtype(raw_dates):
            parsed = pd.to_datetime(raw_dates, errors="coerce")
        else:
            normalized_dates = raw_dates.astype("string").str.replace("-", "", regex=False)
            parsed = pd.to_datetime(
                normalized_dates,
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
            preview = ", ".join(day.strftime("%Y-%m-%d") for day in missing_daily_dates[:5])
            raise ValueError(f"daily 含 trade_cal 未标为开市的日期: {preview}")
    elif allow_daily_fallback:
        logger.warning("缺少官方 trade_cal，显式降级为 daily 日期并集；" "股票池全体停牌日可能丢失")
        cal = daily_dates
    else:
        raise FileNotFoundError(
            f"未找到 {source_label}；先拉取 trade_cal，"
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
        out[first : last + 1] = s.values[first : last + 1].astype("float32")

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
    sliced = data[start : end + 1]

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
        line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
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
        "新交易日历会向前扩展或在既有区间插入日期，旧 feature bin 将错位；" "请使用 clean 全量重建"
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


def convert_staged(
    *,
    context: RunDataContext,
    source_raw_root: str | Path,
    target_qlib_root: str | Path,
    raw_provenance: Iterable[SnapshotObjectProvenance],
    window: DateWindow,
    pool: Iterable[str] | None = None,
    fields: Iterable[str] | None = None,
) -> StagedQlibConversion:
    """Convert isolated response shards into a brand-new Qlib staging root.

    This is the M1 write-side conversion primitive.  It never reads the legacy
    ``RAW_DIR``, never updates an existing Qlib tree, and never accepts a
    ``clean`` flag.  The legacy :func:`convert` entry point remains blocked.
    """
    _validate_staged_context(context)
    if not isinstance(window, DateWindow):
        raise StagedConversionError("window 必须是完整 DateWindow")

    raw_root = _resolve_staged_raw_root(source_raw_root)
    raw_parent_identity = _directory_identity(raw_root.parent)
    raw_root_identity = _directory_identity(raw_root)
    qlib_root = _create_staged_qlib_root(target_qlib_root, raw_root=raw_root)
    qlib_root_identity = _directory_identity(qlib_root)
    try:
        _assert_directory_identity(raw_root.parent, raw_parent_identity, "source_raw_root parent")
        _assert_directory_identity(raw_root, raw_root_identity, "source_raw_root")
        normalized_provenance = _validate_raw_provenance(raw_root, raw_provenance)
        raw_set_hash, raw_identity_hash = _raw_source_state(raw_root)
        daily = _read_staged_table(
            raw_root,
            "daily",
            required_columns={"ts_code", "trade_date"},
            key_columns=("ts_code", "trade_date"),
        )
        trade_cal = _read_staged_table(
            raw_root,
            "trade_cal",
            required_columns={"cal_date", "exchange", "is_open"},
            key_columns=("exchange", "cal_date"),
            optional_key_columns={"exchange"},
        )
        _assert_table_window(daily, "trade_date", window, table="daily")
        _assert_table_window(trade_cal, "cal_date", window, table="trade_cal")

        selected_pool = _normalize_staged_pool(pool)
        if selected_pool is not None:
            missing_codes = sorted(set(selected_pool) - set(daily["ts_code"]))
            if missing_codes:
                raise StagedConversionError(f"pool 在 staged daily 缺少股票: {missing_codes[:3]}")
            daily = daily[daily["ts_code"].isin(selected_pool)].copy()

        calendar = _build_calendar_from_frame(
            daily,
            trade_cal=trade_cal,
            source_label="staged raw/trade_cal",
            allow_daily_fallback=False,
        )
        instruments = _build_instruments(daily)
        if not instruments:
            raise StagedConversionError("staged daily 未生成任何 instrument")

        _assert_directory_identity(qlib_root, qlib_root_identity, "target_qlib_root")
        _write_calendar(calendar, qlib_root)
        _assert_directory_identity(qlib_root, qlib_root_identity, "target_qlib_root")
        _write_instruments(instruments, qlib_root)

        daily_basic = _read_staged_table(
            raw_root,
            "daily_basic",
            required_columns={"ts_code", "trade_date"},
            key_columns=("ts_code", "trade_date"),
            required=False,
        )
        adj = _read_staged_table(
            raw_root,
            "adj_factor",
            required_columns={"ts_code", "trade_date"},
            key_columns=("ts_code", "trade_date"),
            required=False,
        )
        stk_limit = _read_staged_table(
            raw_root,
            "stk_limit",
            required_columns={
                "ts_code",
                "trade_date",
                "pre_close",
                "up_limit",
                "down_limit",
            },
            key_columns=("ts_code", "trade_date"),
            required=False,
        )
        for table_name, frame in (
            ("daily_basic", daily_basic),
            ("adj_factor", adj),
            ("stk_limit", stk_limit),
        ):
            if not frame.empty:
                _assert_table_window(frame, "trade_date", window, table=table_name)
                if selected_pool is not None:
                    frame.drop(
                        frame.index[~frame["ts_code"].isin(selected_pool)],
                        inplace=True,
                    )
                extra_codes = sorted(set(frame["ts_code"]) - set(instruments))
                if extra_codes:
                    raise StagedConversionError(
                        f"{table_name} 含 daily/instruments 外股票: {extra_codes[:3]}"
                    )

        limit_reference_validation = _validate_staged_limit_prices(stk_limit, daily=daily)
        field_frames = _staged_field_frames(
            daily,
            daily_basic=daily_basic,
            adj=adj,
            stk_limit=stk_limit,
        )
        selected_fields = _normalize_staged_fields(fields, field_frames=field_frames)
        _validate_ohlc_consistency(daily)
        written: list[str] = []
        for field in selected_fields:
            frame = field_frames[field].copy()
            if field not in frame.columns:
                raise StagedConversionError(f"字段 {field} 的 staged 数据列不存在")
            frame[field] = _validated_numeric_field(frame[field], field)
            for code in sorted(frame["ts_code"].dropna().unique()):
                sub = frame[frame["ts_code"].eq(code)]
                values = _build_features_matrix(sub, field, calendar)
                _assert_float32_finite(values, field=field, instrument=code)
                _assert_directory_identity(qlib_root, qlib_root_identity, "target_qlib_root")
                _write_bin(code, field, values, calendar, qlib_root)
            written.append(field)

        if not list((qlib_root / "features").rglob("*.day.bin")):
            raise StagedConversionError("staged conversion 未生成任何 feature bin")

        final_raw_set_hash, final_raw_identity_hash = _raw_source_state(raw_root)
        if (final_raw_set_hash, final_raw_identity_hash) != (
            raw_set_hash,
            raw_identity_hash,
        ):
            raise StagedConversionError("staged raw tree 在 conversion 期间发生变化")
        _assert_directory_identity(raw_root, raw_root_identity, "source_raw_root")
        _assert_directory_identity(raw_root.parent, raw_parent_identity, "source_raw_root parent")
        _assert_directory_identity(qlib_root, qlib_root_identity, "target_qlib_root")
        qlib_set_hash, _ = _raw_source_state(qlib_root)
        qlib_provenance = _build_qlib_provenance(
            context=context,
            qlib_root=qlib_root,
            raw_provenance=normalized_provenance,
            calendar=calendar,
            fields=written,
            pool=selected_pool,
            raw_set_hash=raw_set_hash,
            qlib_set_hash=qlib_set_hash,
            limit_reference_validation=limit_reference_validation,
        )
        report: dict[str, object] = {
            "target_dir": str(qlib_root),
            "calendar_days": len(calendar),
            "calendar_start": calendar[0],
            "calendar_end": calendar[-1],
            "calendar_source": "staged_tushare_trade_cal",
            "instruments": sorted(instruments),
            "fields_written": written,
            "raw_source_set_hash": raw_set_hash,
            "qlib_content_set_hash": qlib_set_hash,
            "transform_version": _STAGED_TRANSFORM_VERSION,
            "limit_reference_validation": limit_reference_validation,
        }
        return StagedQlibConversion(
            qlib_root=qlib_root,
            report=report,
            provenance=qlib_provenance,
        )
    except StagedConversionError:
        _remove_new_staging_root(qlib_root, expected_identity=qlib_root_identity)
        raise
    except Exception as exc:
        _remove_new_staging_root(qlib_root, expected_identity=qlib_root_identity)
        raise StagedConversionError(
            f"staged Qlib conversion 失败: {type(exc).__name__}: {exc}"
        ) from exc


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
    assert_conversion_available()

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
    daily_basic = (
        _load_daily_basic()
        if (RAW_DIR / "daily_basic" / "all.parquet").exists()
        else pd.DataFrame()
    )
    adj = (
        _load_adj_factor() if (RAW_DIR / "adj_factor" / "all.parquet").exists() else pd.DataFrame()
    )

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
        for f in (
            "turnover_rate",
            "turnover_rate_f",
            "volume_ratio",
            "pe",
            "pe_ttm",
            "pb",
            "ps",
            "ps_ttm",
            "dv_ratio",
            "total_mv",
            "circ_mv",
        ):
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


def _validate_staged_context(context: RunDataContext) -> None:
    if not isinstance(context, RunDataContext):
        raise StagedConversionError("context 必须是 RunDataContext")
    if context.plane is not DataPlane.DEV or context.purpose is not AccessPurpose.INGEST:
        raise StagedConversionError("staged conversion 必须使用 DEV/INGEST context")
    if context.protocol_hash == UNSEALED_DEMO_PROTOCOL:
        raise StagedConversionError("staged conversion 要求完整 protocol/provenance hash")


def _resolve_staged_raw_root(value: str | Path) -> Path:
    raw_root = _absolute_path(value, "source_raw_root")
    _reject_symlink_components(raw_root)
    if not raw_root.is_dir():
        raise StagedConversionError("source_raw_root 必须是已存在目录")
    _assert_private_staging_directory(raw_root.parent, "source_raw_root parent")
    _assert_private_staging_directory(raw_root, "source_raw_root")
    legacy_raw = _absolute_path(RAW_DIR, "legacy RAW_DIR")
    if raw_root == legacy_raw or _contains_path(legacy_raw, raw_root):
        raise StagedConversionError("staged conversion 禁止读取 legacy RAW_DIR")
    return raw_root


def _create_staged_qlib_root(value: str | Path, *, raw_root: Path) -> Path:
    requested = _absolute_path(value, "target_qlib_root")
    if os.path.lexists(requested):
        raise StagedConversionError("target_qlib_root 必须是全新、尚不存在的目录")
    parent = requested.parent
    _reject_symlink_components(parent)
    if not parent.is_dir():
        raise StagedConversionError("target_qlib_root 的父目录必须已存在")
    _assert_private_staging_directory(parent, "target_qlib_root parent")

    legacy_raw = _absolute_path(RAW_DIR, "legacy RAW_DIR")
    legacy_qlib = _absolute_path(QLIB_DIR, "legacy QLIB_DIR")
    if any(
        requested == legacy or _contains_path(legacy, requested)
        for legacy in (legacy_raw, legacy_qlib)
    ):
        raise StagedConversionError("staged conversion 禁止写入 legacy RAW_DIR/QLIB_DIR")
    if requested == raw_root or _contains_path(raw_root, requested):
        raise StagedConversionError("target_qlib_root 不得位于 source_raw_root 内")

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        parent_descriptor = os.open(parent, flags)
    except OSError as exc:
        raise StagedConversionError("无法安全打开 target_qlib_root parent") from exc
    try:
        parent_before = _directory_stat_identity(os.fstat(parent_descriptor))
        if parent_before[:2] != _directory_identity(parent):
            raise StagedConversionError("target_qlib_root parent 在创建前发生替换")
        os.mkdir(requested.name, mode=0o700, dir_fd=parent_descriptor)
        parent_after = _directory_stat_identity(os.fstat(parent_descriptor))
        if (
            parent_after[:2] != parent_before[:2]
            or _directory_identity(parent) != parent_before[:2]
        ):
            raise StagedConversionError("target_qlib_root parent 在创建期间发生替换")
    except OSError as exc:
        raise StagedConversionError(f"无法创建 target_qlib_root: {exc}") from exc
    finally:
        os.close(parent_descriptor)
    return requested


def _validate_raw_provenance(
    raw_root: Path,
    provenance: Iterable[SnapshotObjectProvenance],
) -> tuple[SnapshotObjectProvenance, ...]:
    if isinstance(provenance, (str, bytes, dict)):
        raise StagedConversionError("raw_provenance 必须是对象序列")
    items = tuple(provenance)
    if not items or any(not isinstance(item, SnapshotObjectProvenance) for item in items):
        raise StagedConversionError("raw_provenance 必须完整且类型正确")

    files = _inventory_regular_files(raw_root)
    file_paths = {path.relative_to(raw_root).as_posix() for path in files}
    declared_paths: set[str] = set()
    for item in items:
        if item.root_id != "raw":
            raise StagedConversionError("raw_provenance 的 root_id 必须为 raw")
        if item.relative_path in declared_paths:
            raise StagedConversionError("raw_provenance 路径不得重复")
        declared_paths.add(item.relative_path)
        first_component = Path(item.relative_path).parts[0]
        if first_component not in _STAGED_TUSHARE_TABLES:
            raise StagedConversionError(
                f"raw provenance 路径不是允许的 Tushare 表: {item.relative_path}"
            )
        expected_source = f"tushare.{first_component}"
        if item.source != expected_source:
            raise StagedConversionError(f"raw provenance source/path 不一致: {item.relative_path}")
    if declared_paths != file_paths:
        missing = sorted(file_paths - declared_paths)
        extra = sorted(declared_paths - file_paths)
        raise StagedConversionError(
            f"raw provenance 必须与文件一一对应 (missing={missing[:3]}, extra={extra[:3]})"
        )
    return tuple(sorted(items, key=lambda item: item.relative_path))


def _read_staged_table(
    raw_root: Path,
    table: str,
    *,
    required_columns: set[str],
    key_columns: tuple[str, ...],
    optional_key_columns: set[str] | None = None,
    required: bool = True,
) -> pd.DataFrame:
    table_root = raw_root / table
    if not table_root.exists():
        if required:
            raise StagedConversionError(f"staged raw 缺少 {table} 目录")
        return pd.DataFrame()
    _reject_symlink_components(table_root)
    if not table_root.is_dir():
        raise StagedConversionError(f"staged raw {table} 必须是目录")
    paths = _inventory_regular_files(table_root)
    if not paths:
        if required:
            raise StagedConversionError(f"staged raw {table} 没有 response shard")
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    expected_schema: frozenset[str] | None = None
    for path in paths:
        if path.suffix.lower() != ".parquet":
            raise StagedConversionError(f"staged raw 只允许 parquet shard: {path.name}")
        frame = _read_stable_parquet(path)
        columns = [str(column) for column in frame.columns]
        lowered = [column.lower() for column in columns]
        if len(lowered) != len(set(lowered)):
            raise StagedConversionError(f"response shard 字段名重复/大小写冲突: {path.name}")
        if columns != lowered:
            raise StagedConversionError(f"response shard 字段名必须为规范小写: {path.name}")
        missing = sorted(required_columns - set(columns))
        if missing:
            raise StagedConversionError(f"{table} response 缺少字段: {missing}")
        schema = frozenset(columns)
        if expected_schema is None:
            expected_schema = schema
        elif schema != expected_schema:
            raise StagedConversionError(f"{table} response shards schema 不一致")
        frames.append(frame)

    merged = pd.concat(frames, ignore_index=True)
    if merged.empty:
        if required:
            raise StagedConversionError(f"staged raw {table} 合并后仍无响应数据")
        return merged
    if "ts_code" in merged.columns:
        merged["ts_code"] = merged["ts_code"].astype(str).str.upper()
        invalid_codes = sorted(
            code for code in merged["ts_code"].unique() if _A_SHARE_CODE_RE.fullmatch(code) is None
        )
        if invalid_codes:
            raise StagedConversionError(f"{table}.ts_code 含非法 A 股代码: {invalid_codes[:3]}")
    for date_column in ("trade_date", "cal_date"):
        if date_column in merged.columns:
            merged[date_column] = _parse_staged_dates(merged[date_column], table, date_column)

    optional = optional_key_columns or set()
    effective_keys = [
        column for column in key_columns if column in merged.columns or column not in optional
    ]
    if merged.duplicated(effective_keys).any():
        raise StagedConversionError(f"{table} response shards 含重复主键")
    if table == "trade_cal":
        if "exchange" in merged.columns and not merged["exchange"].astype(str).eq("SSE").all():
            raise StagedConversionError("trade_cal 仅允许 SSE 日历")
        if "is_open" in merged.columns:
            is_open = pd.to_numeric(merged["is_open"], errors="coerce")
            if is_open.isna().any() or not is_open.eq(1).all():
                raise StagedConversionError("staged trade_cal 只允许 is_open=1")
    return merged.sort_values(effective_keys).reset_index(drop=True)


def _parse_staged_dates(series: pd.Series, table: str, column: str) -> pd.Series:
    values = series.astype("string").str.strip().str.replace("-", "", regex=False)
    if values.isna().any() or values.eq("").any():
        raise StagedConversionError(f"{table}.{column} 不得为空")
    try:
        return pd.to_datetime(values, format="%Y%m%d", errors="raise")
    except (TypeError, ValueError) as exc:
        raise StagedConversionError(f"{table}.{column} 含非法日期") from exc


def _assert_table_window(
    frame: pd.DataFrame,
    column: str,
    window: DateWindow,
    *,
    table: str,
) -> None:
    observed_start = frame[column].min().date()
    observed_end = frame[column].max().date()
    if observed_start < window.start or observed_end > window.end:
        raise StagedConversionError(
            f"{table} response 日期越出请求窗口: {observed_start}..{observed_end}"
        )


def _normalize_staged_pool(pool: Iterable[str] | None) -> tuple[str, ...] | None:
    if pool is None:
        return None
    if isinstance(pool, (str, bytes)):
        raise StagedConversionError("pool 必须是股票代码序列")
    codes = tuple(sorted({str(code).strip().upper() for code in pool}))
    if not codes:
        raise StagedConversionError("pool 不得为空")
    invalid = [code for code in codes if _A_SHARE_CODE_RE.fullmatch(code) is None]
    if invalid:
        raise StagedConversionError(f"pool 含非法 A 股代码: {invalid[:3]}")
    return codes


def _staged_field_frames(
    daily: pd.DataFrame,
    *,
    daily_basic: pd.DataFrame,
    adj: pd.DataFrame,
    stk_limit: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    frames = {
        "open": daily,
        "high": daily,
        "low": daily,
        "close": daily,
        "pre_close": daily,
        "volume": daily.rename(columns={"vol": "volume"}),
        "amount": daily,
    }
    if not daily_basic.empty:
        for field in (
            "turnover_rate",
            "turnover_rate_f",
            "volume_ratio",
            "pe",
            "pe_ttm",
            "pb",
            "ps",
            "ps_ttm",
            "dv_ratio",
            "total_mv",
            "circ_mv",
        ):
            if field in daily_basic.columns:
                frames[field] = daily_basic
    if not adj.empty:
        if "adj_factor" not in adj.columns:
            raise StagedConversionError("adj_factor response 缺少 adj_factor 字段")
        frames["factor"] = adj.rename(columns={"adj_factor": "factor"})
        frames["adj_factor"] = adj
    if not stk_limit.empty:
        frames["up_limit"] = stk_limit
        frames["down_limit"] = stk_limit
    return frames


def _normalize_staged_fields(
    fields: Iterable[str] | None,
    *,
    field_frames: dict[str, pd.DataFrame],
) -> list[str]:
    if fields is None:
        selected = ["open", "high", "low", "close", "pre_close", "volume", "amount"]
        selected.extend(
            field
            for field in (
                "turnover_rate",
                "pe",
                "pe_ttm",
                "pb",
                "total_mv",
                "circ_mv",
                "factor",
                "adj_factor",
                "up_limit",
                "down_limit",
            )
            if field in field_frames
        )
    else:
        if isinstance(fields, (str, bytes)):
            raise StagedConversionError("fields 必须是字段序列")
        selected = [str(field).strip().lower() for field in fields]
    if not selected or any(not field for field in selected):
        raise StagedConversionError("fields 不得为空")
    if len(selected) != len(set(selected)):
        raise StagedConversionError("fields 不得重复")
    unknown = [field for field in selected if field not in field_frames]
    if unknown:
        raise StagedConversionError(f"字段没有 staged 数据源: {unknown}")
    return selected


def _build_qlib_provenance(
    *,
    context: RunDataContext,
    qlib_root: Path,
    raw_provenance: tuple[SnapshotObjectProvenance, ...],
    calendar: list[str],
    fields: list[str],
    pool: tuple[str, ...] | None,
    raw_set_hash: str,
    qlib_set_hash: str,
    limit_reference_validation: dict[str, object],
) -> tuple[SnapshotObjectProvenance, ...]:
    available_at = max(item.available_at for item in raw_provenance)
    fetched_at = max(item.fetched_at for item in raw_provenance)
    as_of = max(item.as_of for item in raw_provenance)
    event_time = DateWindow(calendar[0], calendar[-1])
    request = {
        "transform": _STAGED_TRANSFORM_VERSION,
        "snapshot_id": context.snapshot_id,
        "window": event_time.to_dict(),
        "fields": list(fields),
        "pool": list(pool) if pool is not None else "ALL_STAGED_DAILY",
        "raw_source_set_hash": raw_set_hash,
        "qlib_content_set_hash": qlib_set_hash,
        "limit_reference_validation": limit_reference_validation,
    }
    return tuple(
        SnapshotObjectProvenance(
            root_id="qlib",
            relative_path=path.relative_to(qlib_root).as_posix(),
            source=f"quantfactory.{_STAGED_TRANSFORM_VERSION}",
            event_time=event_time,
            available_at=available_at,
            fetched_at=fetched_at,
            as_of=as_of,
            request=request,
        )
        for path in _inventory_regular_files(qlib_root)
    )


def _validated_numeric_field(series: pd.Series, field: str) -> pd.Series:
    try:
        converted = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as exc:
        raise StagedConversionError(f"字段 {field} 含非数值") from exc
    finite = converted.dropna().to_numpy(dtype="float64")
    if not finite.size or not np.isfinite(finite).all():
        raise StagedConversionError(f"字段 {field} 没有有限数值或包含 Infinity")
    if (np.abs(finite) > np.finfo(np.float32).max).any():
        raise StagedConversionError(f"字段 {field} 超出 float32 有限范围")

    complete_fields = {
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "factor",
        "adj_factor",
        "up_limit",
        "down_limit",
    }
    if field in complete_fields and converted.isna().any():
        raise StagedConversionError(f"字段 {field} 不得含空值")
    if (
        field
        in {
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "factor",
            "adj_factor",
            "up_limit",
            "down_limit",
        }
        and (converted <= 0).any()
    ):
        raise StagedConversionError(f"字段 {field} 必须大于 0")
    if field in {"volume", "amount"} and (converted < 0).any():
        raise StagedConversionError(f"字段 {field} 不得为负数")
    return converted


def _validate_staged_limit_prices(
    frame: pd.DataFrame,
    *,
    daily: pd.DataFrame,
) -> dict[str, object]:
    """Validate official limits without pretending optional ``pre_close`` is complete.

    Tushare documents ``up_limit`` and ``down_limit`` as the authoritative daily
    limit prices while ``pre_close`` is an optional output.  A same-day sealed
    ``daily.pre_close`` is used only as an independent cross-check.  Missing both
    references is preserved as an explicit diagnostic instead of fabricating a
    reference price or discarding the provider-observed limits.
    """
    if frame.empty:
        return {
            "row_count": 0,
            "provider_pre_close_observed_count": 0,
            "daily_pre_close_fallback_count": 0,
            "unmatched_reference_count": 0,
            "unmatched_reference_sample": [],
            "policy": "OFFICIAL_LIMITS_WITH_REFERENCE_WHEN_AVAILABLE",
        }
    required = {"pre_close", "up_limit", "down_limit"}
    if not required.issubset(frame.columns):
        raise StagedConversionError("stk_limit response 缺少 up_limit/down_limit")
    working = frame.reset_index(drop=True)
    limits = working[["up_limit", "down_limit"]].apply(pd.to_numeric, errors="coerce")
    if limits.isna().any().any() or not np.isfinite(limits.to_numpy(dtype="float64")).all():
        raise StagedConversionError("stk_limit up_limit/down_limit 含空值或非有限值")

    raw_pre_close = working["pre_close"]
    reference = pd.to_numeric(raw_pre_close, errors="coerce")
    observed = ~raw_pre_close.isna()
    invalid_observed = observed & (~np.isfinite(reference) | reference.le(0))
    if invalid_observed.any():
        raise StagedConversionError("stk_limit 非空 pre_close 必须为有限正数")

    missing = ~observed
    fallback_count = 0
    unmatched_keys: list[dict[str, str]] = []
    if missing.any():
        daily_required = {"ts_code", "trade_date", "pre_close"}
        if not daily_required.issubset(daily.columns):
            raise StagedConversionError("stk_limit 缺失 pre_close 时必须有 sealed daily.pre_close")
        daily_reference = daily[["ts_code", "trade_date", "pre_close"]].copy()
        daily_reference["daily_pre_close"] = pd.to_numeric(
            daily_reference.pop("pre_close"), errors="coerce"
        )
        missing_keys = working.loc[missing, ["ts_code", "trade_date"]].copy()
        matched = missing_keys.merge(
            daily_reference,
            on=["ts_code", "trade_date"],
            how="left",
            validate="one_to_one",
        )
        fallback = matched["daily_pre_close"]
        matched_reference = fallback.notna()
        finite_fallback = fallback.loc[matched_reference].to_numpy(dtype="float64")
        if not np.isfinite(finite_fallback).all() or fallback.loc[matched_reference].le(0).any():
            raise StagedConversionError("sealed daily.pre_close 必须为有限正数")
        missing_positions = np.flatnonzero(missing.to_numpy())
        matched_positions = missing_positions[matched_reference.to_numpy()]
        reference.iloc[matched_positions] = fallback.loc[matched_reference].to_numpy()
        fallback_count = int(matched_reference.sum())
        unmatched = matched.loc[~matched_reference, ["ts_code", "trade_date"]]
        unmatched_count = int((~matched_reference).sum())
        unmatched_keys = [
            {
                "ts_code": str(row.ts_code),
                "trade_date": pd.Timestamp(row.trade_date).date().isoformat(),
            }
            for row in unmatched.head(20).itertuples(index=False)
        ]
    else:
        unmatched_count = 0

    comparable = reference.notna()
    invalid = limits["down_limit"].gt(limits["up_limit"])
    invalid |= comparable & limits["down_limit"].gt(reference)
    invalid |= comparable & limits["up_limit"].lt(reference)
    if (limits <= 0).any().any() or invalid.any():
        raise StagedConversionError("stk_limit 必须满足 0 < down_limit <= pre_close <= up_limit")
    return {
        "row_count": len(working),
        "provider_pre_close_observed_count": int(observed.sum()),
        "daily_pre_close_fallback_count": fallback_count,
        "unmatched_reference_count": unmatched_count,
        "unmatched_reference_sample": unmatched_keys,
        "policy": "OFFICIAL_LIMITS_WITH_REFERENCE_WHEN_AVAILABLE",
    }


def _assert_float32_finite(values: np.ndarray, *, field: str, instrument: str) -> None:
    finite_values = values[~np.isnan(values)]
    if finite_values.size == 0:
        return
    limit = np.finfo(np.float32).max
    if not np.isfinite(finite_values).all() or (np.abs(finite_values) > limit).any():
        raise StagedConversionError(f"{instrument}.{field} 超出 float32 有限范围")
    cast = finite_values.astype("<f4")
    if not np.isfinite(cast).all():
        raise StagedConversionError(f"{instrument}.{field} 转为 float32 后非有限")


def _validate_ohlc_consistency(daily: pd.DataFrame) -> None:
    required = {"open", "high", "low", "close"}
    if not required.issubset(daily.columns):
        return
    prices = daily[sorted(required)].apply(pd.to_numeric, errors="coerce")
    if prices.isna().any().any() or not np.isfinite(prices.to_numpy(dtype="float64")).all():
        raise StagedConversionError("daily OHLC 含空值或非有限值")
    if (prices <= 0).any().any():
        raise StagedConversionError("daily OHLC 必须大于 0")
    upper_body = prices[["open", "close"]].max(axis=1)
    lower_body = prices[["open", "close"]].min(axis=1)
    invalid = prices["high"].lt(upper_body) | prices["low"].gt(lower_body)
    invalid |= prices["high"].lt(prices["low"])
    if invalid.any():
        raise StagedConversionError("daily OHLC 不满足 low <= open/close <= high")


def _raw_source_state(raw_root: Path) -> tuple[str, str]:
    files = _inventory_regular_files(raw_root)
    content_objects: list[dict[str, object]] = []
    identity_objects: list[dict[str, object]] = []
    identities: dict[str, tuple[int, ...]] = {}
    for path in files:
        relative = path.relative_to(raw_root).as_posix()
        digest, identity = _stable_file_digest(path)
        identities[relative] = identity
        content_objects.append({"path": relative, "sha256": digest, "size": identity[2]})
        identity_objects.append({"path": relative, "identity": list(identity)})

    final_files = _inventory_regular_files(raw_root)
    final_paths = {path.relative_to(raw_root).as_posix(): path for path in final_files}
    if set(final_paths) != set(identities):
        raise StagedConversionError("staged raw tree 在 hash 期间发生变化")
    for relative, expected in identities.items():
        if _path_identity(final_paths[relative]) != expected:
            raise StagedConversionError("staged raw object 在 hash 后发生变化")

    content_payload = json.dumps(
        content_objects,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    identity_payload = json.dumps(
        identity_objects,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return (
        hashlib.sha256(content_payload.encode("utf-8")).hexdigest(),
        hashlib.sha256(identity_payload.encode("utf-8")).hexdigest(),
    )


def _read_stable_parquet(path: Path) -> pd.DataFrame:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise StagedConversionError(f"无法安全打开 staged parquet: {path.name}") from exc
    try:
        before = os.fstat(descriptor)
        _assert_regular_file_stat(before, path)
        with os.fdopen(descriptor, "rb", closefd=True) as stream:
            descriptor = -1
            frame = pd.read_parquet(stream)
            after = os.fstat(stream.fileno())
        if _stat_identity(before) != _stat_identity(after):
            raise StagedConversionError(f"staged parquet 在读取期间发生变化: {path.name}")
        return frame
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _stable_file_digest(path: Path) -> tuple[str, tuple[int, ...]]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise StagedConversionError(f"无法安全 hash staged object: {path.name}") from exc
    try:
        before = os.fstat(descriptor)
        _assert_regular_file_stat(before, path)
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(descriptor)
        if _stat_identity(before) != _stat_identity(after):
            raise StagedConversionError(f"staged object 在 hash 期间发生变化: {path.name}")
        return digest.hexdigest(), _stat_identity(after)
    finally:
        os.close(descriptor)


def _path_identity(path: Path) -> tuple[int, ...]:
    try:
        item_stat = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise StagedConversionError(f"staged object identity 读取失败: {path.name}") from exc
    _assert_regular_file_stat(item_stat, path)
    return _stat_identity(item_stat)


def _assert_regular_file_stat(item_stat: os.stat_result, path: Path) -> None:
    if not stat.S_ISREG(item_stat.st_mode) or item_stat.st_nlink != 1:
        raise StagedConversionError(f"staging tree 只允许唯一 regular file: {path.name}")


def _stat_identity(item_stat: os.stat_result) -> tuple[int, ...]:
    return (
        item_stat.st_dev,
        item_stat.st_ino,
        item_stat.st_size,
        item_stat.st_mtime_ns,
        item_stat.st_ctime_ns,
        item_stat.st_nlink,
        item_stat.st_mode,
    )


def _inventory_regular_files(root: Path) -> tuple[Path, ...]:
    files: list[Path] = []
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        for name in sorted(directory_names):
            child = directory_path / name
            if child.is_symlink() or not child.is_dir():
                raise StagedConversionError("staging tree 禁止 symlink/非目录节点")
        for name in sorted(file_names):
            child = directory_path / name
            if child.is_symlink() or not child.is_file():
                raise StagedConversionError("staging tree 只允许 regular files")
            if child.stat().st_nlink != 1:
                raise StagedConversionError("staging tree 禁止 hardlink")
            files.append(child)
    return tuple(sorted(files, key=lambda path: path.relative_to(root).as_posix()))


def _absolute_path(value: str | Path, field: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise StagedConversionError(f"{field} 必须是路径")
    text = os.fspath(value)
    if not text or "\x00" in text:
        raise StagedConversionError(f"{field} 路径非法")
    lexical = Path(os.path.abspath(os.path.expanduser(text)))
    _reject_untrusted_symlink_components(lexical)
    return lexical.resolve(strict=False)


def _reject_symlink_components(path: Path) -> None:
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        if current.is_symlink():
            raise StagedConversionError(f"staging path 禁止 symlink: {current}")


def _reject_untrusted_symlink_components(path: Path) -> None:
    """Allow only root-owned OS compatibility links such as macOS ``/var``."""
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        if not os.path.lexists(current):
            break
        item_stat = current.lstat()
        if stat.S_ISLNK(item_stat.st_mode) and item_stat.st_uid != 0:
            raise StagedConversionError(f"staging path 禁止用户可控 symlink: {current}")


def _assert_private_staging_directory(path: Path, field: str) -> None:
    item_stat = path.stat(follow_symlinks=False)
    if item_stat.st_uid != os.geteuid():
        raise StagedConversionError(f"{field} 必须由当前 OS 用户持有")
    if item_stat.st_mode & 0o022:
        raise StagedConversionError(f"{field} 不得 group/world writable")


def _directory_identity(path: Path) -> tuple[int, int]:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise StagedConversionError(f"无法安全打开 staging directory: {path}") from exc
    try:
        item_stat = os.fstat(descriptor)
        if not stat.S_ISDIR(item_stat.st_mode):
            raise StagedConversionError(f"staging path 不是目录: {path}")
        return item_stat.st_dev, item_stat.st_ino
    finally:
        os.close(descriptor)


def _directory_stat_identity(item_stat: os.stat_result) -> tuple[int, int, int, int]:
    if not stat.S_ISDIR(item_stat.st_mode):
        raise StagedConversionError("staging directory fd 类型已改变")
    return (
        item_stat.st_dev,
        item_stat.st_ino,
        item_stat.st_uid,
        item_stat.st_mode,
    )


def _assert_directory_identity(
    path: Path,
    expected: tuple[int, int],
    field: str,
) -> None:
    if _directory_identity(path) != expected:
        raise StagedConversionError(f"{field} 在 conversion 期间发生替换")


def _contains_path(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def _remove_new_staging_root(root: Path, *, expected_identity: tuple[int, int]) -> None:
    if not os.path.lexists(root):
        return
    if root.is_symlink():
        raise StagedConversionError("拒绝清理已被替换为 symlink 的 staging root")
    if _directory_identity(root) != expected_identity:
        raise StagedConversionError("拒绝删除已被替换的 staging root")
    shutil.rmtree(root)
