"""Strict, non-mixing metric partitions for research evidence."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

import numpy as np
import pandas as pd

from src.evaluation.metrics import _turnover, _validated_level_series, compute_metrics

_SCORING_PARTITIONS = ("development", "window_oos", "locked_oos", "forward")


class PartitionMetricsError(ValueError):
    """A metric partition is ambiguous, overlapping, or incompatible."""


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _normalized_dates(index: object, *, label: str) -> pd.DatetimeIndex:
    try:
        result = pd.DatetimeIndex(pd.to_datetime(index, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise PartitionMetricsError(f"{label} 日期索引无效") from exc
    if result.tz is not None:
        raise PartitionMetricsError(f"{label} 日期索引不得带时区")
    result = result.normalize()
    if result.has_duplicates or not result.is_monotonic_increasing:
        raise PartitionMetricsError(f"{label} 日期必须唯一且严格递增")
    return result


@dataclass(frozen=True, slots=True)
class MetricPartition:
    """An exact close-to-close return-date set; ranges are never inferred."""

    name: str
    dates: tuple[date, ...]

    def __post_init__(self) -> None:
        if self.name not in _SCORING_PARTITIONS:
            raise PartitionMetricsError(f"partition name 必须是 {list(_SCORING_PARTITIONS)} 之一")
        if not self.dates:
            raise PartitionMetricsError(f"partition {self.name} 不得为空")
        if any(not isinstance(item, date) for item in self.dates):
            raise PartitionMetricsError(f"partition {self.name} 必须显式提供 date")
        if tuple(sorted(set(self.dates))) != self.dates:
            raise PartitionMetricsError(f"partition {self.name} 日期必须唯一且递增")


@dataclass(frozen=True, slots=True)
class PartitionMetricResult:
    """One explicit partition result or a visible missing marker."""

    name: str
    status: str
    session_count: int
    first_session: str | None
    last_session: str | None
    dates_hash: str | None
    metrics: Mapping[str, float | int | None]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "status": self.status,
            "session_count": self.session_count,
            "first_session": self.first_session,
            "last_session": self.last_session,
            "dates_hash": self.dates_hash,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True, slots=True)
class PartitionedMetricsReport:
    """Full-sample metrics plus isolated research scoring partitions."""

    partitions: tuple[PartitionMetricResult, ...]
    risk_free_rate: float
    trading_days_per_year: int
    benchmark_provided: bool
    report_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.partitioned-metrics.v1",
            "risk_free_rate": self.risk_free_rate,
            "trading_days_per_year": self.trading_days_per_year,
            "benchmark_provided": self.benchmark_provided,
            "partitions": [item.to_dict() for item in self.partitions],
            "report_hash": self.report_hash,
        }


def _metric_values(report: object) -> dict[str, float | int | None]:
    result: dict[str, float | int | None] = {}
    for name, value in report.to_dict().items():
        if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
            result[name] = None
        elif isinstance(value, np.integer):
            result[name] = int(value)
        else:
            result[name] = value
    return result


def _trade_date(trade: object) -> date:
    raw = getattr(trade, "date", None)
    try:
        timestamp = pd.Timestamp(raw)
    except (TypeError, ValueError) as exc:
        raise PartitionMetricsError("trade 缺少有效 date") from exc
    if pd.isna(timestamp) or timestamp.tzinfo is not None:
        raise PartitionMetricsError("trade date 无效或带时区")
    return timestamp.date()


def compute_partitioned_metrics(
    nav: pd.Series,
    *,
    partitions: Sequence[MetricPartition],
    benchmark: pd.Series | None,
    trades: Sequence[object] = (),
    risk_free_rate: float,
    trading_days_per_year: int,
) -> PartitionedMetricsReport:
    """Compute each scored partition independently without inferred date ranges."""
    if not isinstance(nav, pd.Series):
        raise PartitionMetricsError("nav 必须是 pandas.Series")
    if len(nav) < 2:
        raise PartitionMetricsError("nav 必须至少包含期初净值和一个收益日")
    nav_dates = _normalized_dates(nav.index, label="nav")
    normalized_nav = nav.copy()
    normalized_nav.index = nav_dates
    try:
        normalized_nav = _validated_level_series(normalized_nav, label="nav")
    except (TypeError, ValueError) as exc:
        raise PartitionMetricsError(str(exc)) from exc
    if benchmark is not None:
        if not isinstance(benchmark, pd.Series):
            raise PartitionMetricsError("benchmark 必须是 pandas.Series 或 None")
        benchmark_dates = _normalized_dates(benchmark.index, label="benchmark")
        if not benchmark_dates.equals(nav_dates):
            raise PartitionMetricsError("benchmark 必须与 nav 使用完全相同的交易日历")
        normalized_benchmark = benchmark.copy()
        normalized_benchmark.index = benchmark_dates
        try:
            normalized_benchmark = _validated_level_series(normalized_benchmark, label="benchmark")
        except (TypeError, ValueError) as exc:
            raise PartitionMetricsError(str(exc)) from exc
    else:
        normalized_benchmark = None
    if isinstance(trading_days_per_year, bool) or not isinstance(trading_days_per_year, int):
        raise PartitionMetricsError("trading_days_per_year 必须是显式正整数")
    if trading_days_per_year <= 0:
        raise PartitionMetricsError("trading_days_per_year 必须是显式正整数")
    if isinstance(risk_free_rate, bool) or not isinstance(risk_free_rate, (int, float)):
        raise PartitionMetricsError("risk_free_rate 必须是显式有限数")
    if not math.isfinite(float(risk_free_rate)) or float(risk_free_rate) <= -1:
        raise PartitionMetricsError("risk_free_rate 必须是大于 -1 的有限数")

    definitions = tuple(partitions)
    names = [item.name for item in definitions]
    if len(names) != len(set(names)):
        raise PartitionMetricsError("partition name 不得重复")
    scored_date_set = set(nav_dates[1:].date)
    seen: dict[date, str] = {}
    by_name: dict[str, MetricPartition] = {}
    for definition in definitions:
        if not isinstance(definition, MetricPartition):
            raise PartitionMetricsError("partitions 必须全部是 MetricPartition")
        missing = set(definition.dates) - scored_date_set
        if missing:
            raise PartitionMetricsError(
                f"partition {definition.name} 含不可评分的收益日期: "
                + ", ".join(item.isoformat() for item in sorted(missing)[:5])
            )
        for item in definition.dates:
            if item in seen:
                raise PartitionMetricsError(
                    f"partition {definition.name} 与 {seen[item]} 重叠: {item.isoformat()}"
                )
            seen[item] = definition.name
        by_name[definition.name] = definition

    trade_rows = tuple(trades)
    trade_dates = tuple(_trade_date(item) for item in trade_rows)
    full_returns = normalized_nav.pct_change(fill_method=None)
    full_benchmark_returns = (
        normalized_benchmark.pct_change(fill_method=None)
        if normalized_benchmark is not None
        else None
    )

    def evaluate(name: str, dates: tuple[date, ...]) -> PartitionMetricResult:
        positions = np.flatnonzero(np.isin(nav_dates.date.astype(object), dates))
        selected_returns = full_returns.iloc[positions]
        if selected_returns.isna().any():
            raise PartitionMetricsError(f"partition {name} 含无法计算的收益日")
        selected_nav = pd.Series(
            np.concatenate(
                (
                    np.array([1.0]),
                    np.cumprod(1.0 + selected_returns.to_numpy(dtype=float)),
                )
            ),
            index=pd.RangeIndex(len(selected_returns) + 1),
            dtype=float,
        )
        if full_benchmark_returns is not None:
            selected_benchmark_returns = full_benchmark_returns.iloc[positions]
            if selected_benchmark_returns.isna().any():
                raise PartitionMetricsError(f"partition {name} 含无法计算的基准收益日")
            selected_benchmark = pd.Series(
                np.concatenate(
                    (
                        np.array([1.0]),
                        np.cumprod(1.0 + selected_benchmark_returns.to_numpy(dtype=float)),
                    )
                ),
                index=selected_nav.index,
                dtype=float,
            )
        else:
            selected_benchmark = None
        date_set = set(dates)
        selected_trades = [
            trade
            for trade, trade_day in zip(trade_rows, trade_dates, strict=True)
            if trade_day in date_set
        ]
        metrics = compute_metrics(
            selected_nav,
            benchmark=selected_benchmark,
            risk_free_rate=float(risk_free_rate),
            trading_days_per_year=trading_days_per_year,
        )
        # Return paths are rebased to 1, while trade amounts remain in account currency.
        # Retain the existing average-NAV turnover convention using observed balances
        # on exactly the selected dates plus their opening level; never fill date gaps.
        account_positions = np.concatenate(([positions[0] - 1], positions))
        metrics.turnover = _turnover(
            selected_trades,
            len(selected_returns),
            float(normalized_nav.iloc[account_positions].mean()),
            trading_days_per_year,
        )
        encoded_dates = [item.isoformat() for item in dates]
        return PartitionMetricResult(
            name=name,
            status="COMPUTED",
            session_count=len(dates),
            first_session=encoded_dates[0],
            last_session=encoded_dates[-1],
            dates_hash=_canonical_hash(encoded_dates),
            metrics=_metric_values(metrics),
        )

    full_dates = tuple(nav_dates[1:].date)
    results = [evaluate("full_sample", full_dates)]
    for name in _SCORING_PARTITIONS:
        definition = by_name.get(name)
        if definition is None:
            results.append(
                PartitionMetricResult(
                    name=name,
                    status="NOT_PROVIDED",
                    session_count=0,
                    first_session=None,
                    last_session=None,
                    dates_hash=None,
                    metrics={},
                )
            )
        else:
            results.append(evaluate(name, definition.dates))
    payload = {
        "schema_version": "quantfactory.partitioned-metrics.v1",
        "risk_free_rate": float(risk_free_rate),
        "trading_days_per_year": trading_days_per_year,
        "benchmark_provided": normalized_benchmark is not None,
        "partitions": [item.to_dict() for item in results],
    }
    return PartitionedMetricsReport(
        partitions=tuple(results),
        risk_free_rate=float(risk_free_rate),
        trading_days_per_year=trading_days_per_year,
        benchmark_provided=normalized_benchmark is not None,
        report_hash=_canonical_hash(payload),
    )


__all__ = [
    "MetricPartition",
    "PartitionMetricResult",
    "PartitionMetricsError",
    "PartitionedMetricsReport",
    "compute_partitioned_metrics",
]
