from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import compute_metrics, compute_monthly_returns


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
