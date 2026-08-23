from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    compute_daily_returns_pivot,
    compute_metrics,
    compute_monthly_returns,
)


def test_compute_metrics_uses_return_intervals_and_configured_trading_days() -> None:
    dates = pd.bdate_range("2025-01-02", periods=245)
    nav = pd.Series(
        100 * np.power(1.10, np.arange(245) / 244),
        index=dates,
    )

    report = compute_metrics(nav, risk_free_rate=0.0)

    assert report.total_return == pytest.approx(0.10)
    assert report.annual_return == pytest.approx(0.10)


def test_compute_metrics_applies_one_annualisation_basis_to_turnover() -> None:
    dates = pd.bdate_range("2025-01-02", periods=11)
    nav = pd.Series(100.0, index=dates)
    trades = [SimpleNamespace(amount=50.0), SimpleNamespace(amount=50.0)]

    report = compute_metrics(
        nav,
        trades=trades,
        risk_free_rate=0.0,
        trading_days_per_year=250,
    )

    # 100 总成交额 / 2 / 100 平均净值，再按 10 个收益区间年化。
    assert report.turnover == pytest.approx(12.5)


def test_monthly_returns_carry_december_close_into_january() -> None:
    nav = pd.Series(
        [100.0, 110.0, 121.0],
        index=pd.to_datetime(["2024-12-02", "2024-12-31", "2025-01-31"]),
    )

    monthly = compute_monthly_returns(nav)

    assert monthly.columns.tolist() == list(range(1, 13))
    assert monthly.loc[2024, 12] == pytest.approx(0.10)
    assert monthly.loc[2025, 1] == pytest.approx(0.10)


def test_compute_metrics_rejects_invalid_annualisation_settings() -> None:
    nav = pd.Series([100.0, 101.0], index=pd.date_range("2025-01-01", periods=2))

    with pytest.raises(ValueError, match="trading_days_per_year"):
        compute_metrics(nav, trading_days_per_year=0)


def test_benchmark_metrics_are_not_reported_as_real_zero_when_missing() -> None:
    nav = pd.Series(
        [100.0, 101.0, 102.0],
        index=pd.date_range("2025-01-01", periods=3),
    )

    report = compute_metrics(nav, benchmark=None)

    assert np.isnan(report.information_ratio)
    assert np.isnan(report.beta)
    assert np.isnan(report.alpha)


def test_degenerate_ratios_are_not_reported_as_real_zero() -> None:
    nav = pd.Series(100.0, index=pd.date_range("2025-01-01", periods=3))

    report = compute_metrics(nav, risk_free_rate=0.0)

    assert report.volatility == pytest.approx(0.0)
    assert report.win_rate == pytest.approx(0.0)
    assert np.isnan(report.sharpe)
    assert np.isnan(report.calmar)
    assert np.isnan(report.profit_loss_ratio)


@pytest.mark.parametrize(
    ("nav", "message"),
    [
        (pd.Series([100.0, np.nan]), "有限数值"),
        (pd.Series([100.0, 0.0]), "大于 0"),
        (
            pd.Series([100.0, 101.0], index=pd.to_datetime(["2025-01-01"] * 2)),
            "索引不得重复",
        ),
    ],
)
def test_metrics_reject_bad_nav_instead_of_silently_dropping_rows(
    nav: pd.Series,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_metrics(nav)


def test_invalid_benchmark_levels_fail_instead_of_shortening_alignment() -> None:
    dates = pd.date_range("2025-01-01", periods=3)
    nav = pd.Series([100.0, 101.0, 102.0], index=dates)
    benchmark = pd.Series([100.0, np.nan, 103.0], index=dates)

    with pytest.raises(ValueError, match="基准.*有限数值"):
        compute_metrics(nav, benchmark=benchmark)


def test_benchmark_calendar_mismatch_fails_instead_of_using_inner_join() -> None:
    nav = pd.Series(
        [100.0, 101.0, 102.0],
        index=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
    )
    benchmark = pd.Series(
        [100.0, 101.0],
        index=pd.to_datetime(["2025-01-01", "2025-01-03"]),
    )

    with pytest.raises(ValueError, match="完全相同"):
        compute_metrics(nav, benchmark=benchmark)


def test_single_observation_does_not_fabricate_annualised_statistics() -> None:
    nav = pd.Series([100.0], index=pd.to_datetime(["2025-01-01"]))

    report = compute_metrics(nav)

    assert report.total_return == pytest.approx(0.0)
    assert report.max_drawdown == pytest.approx(0.0)
    assert np.isnan(report.annual_return)
    assert np.isnan(report.sharpe)
    assert np.isnan(report.volatility)


def test_daily_return_pivot_uses_explicit_no_fill_semantics() -> None:
    nav = pd.Series(
        [100.0, 101.0, 102.0],
        index=pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"]),
    )

    pivot = compute_daily_returns_pivot(nav)

    assert pivot.loc[(2025, 1), 3] == pytest.approx(0.01)
    assert pivot.loc[(2025, 1), 6] == pytest.approx(102.0 / 101.0 - 1.0)
