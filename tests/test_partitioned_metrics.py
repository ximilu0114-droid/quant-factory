from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from src.evaluation.metrics import compute_metrics
from src.evaluation.partitioned import (
    MetricPartition,
    PartitionMetricsError,
    compute_partitioned_metrics,
)


def _series() -> tuple[pd.Series, pd.Series]:
    dates = pd.date_range("2025-01-02", periods=8, freq="D")
    nav = pd.Series([100, 101, 102, 101, 103, 104, 103, 106], index=dates, dtype=float)
    benchmark = pd.Series(
        [100, 100.5, 101, 101.5, 102, 102.5, 103, 103.5],
        index=dates,
        dtype=float,
    )
    return nav, benchmark


def test_partitions_are_computed_separately_and_missing_stays_visible() -> None:
    nav, benchmark = _series()
    report = compute_partitioned_metrics(
        nav,
        benchmark=benchmark,
        partitions=(
            MetricPartition("development", tuple(item.date() for item in nav.index[1:4])),
            MetricPartition("window_oos", tuple(item.date() for item in nav.index[4:6])),
            MetricPartition("forward", tuple(item.date() for item in nav.index[6:])),
        ),
        trades=(
            SimpleNamespace(date=nav.index[0], amount=100.0),
            SimpleNamespace(date=nav.index[6], amount=200.0),
        ),
        risk_free_rate=0.0,
        trading_days_per_year=244,
    )

    payload = report.to_dict()
    by_name = {item["name"]: item for item in payload["partitions"]}
    assert by_name["full_sample"]["session_count"] == 7
    assert by_name["development"]["session_count"] == 3
    assert by_name["window_oos"]["session_count"] == 2
    assert by_name["locked_oos"]["status"] == "NOT_PROVIDED"
    assert by_name["locked_oos"]["metrics"] == {}
    assert by_name["forward"]["metrics"]["turnover"] > 0
    assert len(report.report_hash) == 64


def test_overlapping_scoring_partitions_are_rejected() -> None:
    nav, benchmark = _series()
    shared = nav.index[2].date()

    with pytest.raises(PartitionMetricsError, match="重叠"):
        compute_partitioned_metrics(
            nav,
            benchmark=benchmark,
            partitions=(
                MetricPartition("development", (nav.index[1].date(), shared)),
                MetricPartition("window_oos", (shared, nav.index[3].date())),
            ),
            risk_free_rate=0.0,
            trading_days_per_year=244,
        )


def test_partition_dates_are_exact_and_never_range_expanded() -> None:
    nav, benchmark = _series()
    dates = (nav.index[1].date(), nav.index[3].date(), nav.index[7].date())
    report = compute_partitioned_metrics(
        nav,
        benchmark=benchmark,
        partitions=(MetricPartition("window_oos", dates),),
        risk_free_rate=0.0,
        trading_days_per_year=244,
    )

    item = next(row for row in report.partitions if row.name == "window_oos")
    assert item.session_count == 3
    assert item.first_session == "2025-01-03"
    assert item.last_session == "2025-01-09"


def test_benchmark_calendar_must_match_nav_exactly() -> None:
    nav, benchmark = _series()

    with pytest.raises(PartitionMetricsError, match="完全相同"):
        compute_partitioned_metrics(
            nav,
            benchmark=benchmark.iloc[:-1],
            partitions=(),
            risk_free_rate=0.0,
            trading_days_per_year=244,
        )


@pytest.mark.parametrize(
    "partition",
    [
        MetricPartition("development", (date(2025, 1, 3),)),
        MetricPartition("locked_oos", (date(2025, 1, 4),)),
    ],
)
def test_same_definition_replays_same_hash(partition: MetricPartition) -> None:
    nav, benchmark = _series()
    first = compute_partitioned_metrics(
        nav,
        benchmark=benchmark,
        partitions=(partition,),
        risk_free_rate=0.02,
        trading_days_per_year=244,
    )
    second = compute_partitioned_metrics(
        nav.copy(),
        benchmark=benchmark.copy(),
        partitions=(partition,),
        risk_free_rate=0.02,
        trading_days_per_year=244,
    )

    assert first == second


def test_full_sample_turnover_matches_account_currency_metrics() -> None:
    nav, benchmark = _series()
    trades = [SimpleNamespace(date=nav.index[3], amount=25.0)]
    report = compute_partitioned_metrics(
        nav,
        benchmark=benchmark,
        partitions=(),
        trades=trades,
        risk_free_rate=0.0,
        trading_days_per_year=244,
    )
    expected = compute_metrics(nav, trades=trades, risk_free_rate=0.0)
    assert report.partitions[0].metrics["turnover"] == pytest.approx(expected.turnover)


def test_partition_turnover_is_invariant_to_account_currency_scale() -> None:
    nav, benchmark = _series()
    definition = MetricPartition("window_oos", tuple(nav.index[[1, 3, 7]].date))
    results = []
    for scale in (1.0, 10_000.0):
        report = compute_partitioned_metrics(
            nav * scale,
            benchmark=benchmark,
            partitions=(definition,),
            trades=[SimpleNamespace(date=nav.index[3], amount=25.0 * scale)],
            risk_free_rate=0.0,
            trading_days_per_year=244,
        )
        item = next(row for row in report.partitions if row.name == "window_oos")
        results.append(item.metrics["turnover"])
    assert results[0] == pytest.approx(results[1])
    # The selected observed balances retain their currency, including the opening level.
    expected = 25.0 / 2 / nav.iloc[[0, 1, 3, 7]].mean() / (3 / 244)
    assert results[0] == pytest.approx(expected)


@pytest.mark.parametrize("label", ["nav", "benchmark"])
@pytest.mark.parametrize("invalid", [-1.0, 0.0, float("inf"), float("nan")])
def test_invalid_original_levels_cannot_be_hidden_by_rebasing(label, invalid) -> None:
    nav, benchmark = _series()
    levels = nav if label == "nav" else benchmark
    levels[:] = invalid
    with pytest.raises(PartitionMetricsError, match="有限|大于 0"):
        compute_partitioned_metrics(
            nav,
            benchmark=benchmark,
            partitions=(),
            risk_free_rate=0.0,
            trading_days_per_year=244,
        )


@pytest.mark.parametrize("length", [0, 1])
def test_partition_metrics_require_an_observed_return(length: int) -> None:
    nav, benchmark = _series()
    with pytest.raises(PartitionMetricsError, match="至少"):
        compute_partitioned_metrics(
            nav.iloc[:length],
            benchmark=benchmark.iloc[:length],
            partitions=(),
            risk_free_rate=0.0,
            trading_days_per_year=244,
        )
