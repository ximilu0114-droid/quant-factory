from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.attribution import (
    CASH_LABEL,
    RECEIVABLE_LABEL,
    RESIDUAL_LABEL,
    brinson_decomposition,
    compute_industry_contribution,
    compute_industry_exposure,
)


def test_industry_exposure_uses_total_nav_and_keeps_cash_visible() -> None:
    date = pd.Timestamp("2025-01-02")
    nav = pd.Series([1_000.0], index=[date])
    holdings = [
        {
            "date": date,
            "nav": 1_000.0,
            "cash": 500.0,
            "value_A": 400.0,
            "value_B": 100.0,
        }
    ]

    result = compute_industry_exposure(
        holdings,
        nav,
        industry_map={"A": "科技", "B": "银行"},
    )

    assert result.loc[date, "科技"] == pytest.approx(0.4)
    assert result.loc[date, "银行"] == pytest.approx(0.1)
    assert result.loc[date, CASH_LABEL] == pytest.approx(0.5)
    assert result.loc[date].sum() == pytest.approx(1.0)


def test_industry_exposure_keeps_corporate_action_receivable_separate() -> None:
    date = pd.Timestamp("2025-01-02")
    nav = pd.Series([1_000.0], index=[date])
    holdings = [
        {
            "date": date,
            "nav": 1_000.0,
            "cash": 100.0,
            "corporate_action_receivable": 50.0,
            "value_A": 850.0,
        }
    ]

    result = compute_industry_exposure(
        holdings,
        nav,
        industry_map={"A": "科技"},
    )

    assert result.loc[date, "科技"] == pytest.approx(0.85)
    assert result.loc[date, CASH_LABEL] == pytest.approx(0.10)
    assert result.loc[date, RECEIVABLE_LABEL] == pytest.approx(0.05)
    assert result.loc[date].sum() == pytest.approx(1.0)


def test_industry_contribution_is_return_contribution_not_market_value_change() -> None:
    dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
    nav = pd.Series([1_000.0, 1_008.0], index=dates)
    holdings = [
        {
            "date": dates[0],
            "nav": 1_000.0,
            "cash": 900.0,
            "shares_A": 10,
            "value_A": 100.0,
        },
        {
            "date": dates[1],
            "nav": 1_008.0,
            "cash": 788.0,
            "shares_A": 20,
            "value_A": 220.0,
        },
    ]

    result = compute_industry_contribution(
        holdings,
        nav,
        industry_map={"A": "科技"},
    )

    # 前一日 10 股从 10 元涨到 11 元，贡献 10 / 1000，而非市值变化 120 / 1000。
    assert result.loc[dates[1], "科技"] == pytest.approx(0.01)
    assert result.loc[dates[1], RESIDUAL_LABEL] == pytest.approx(-0.002)
    assert result.loc[dates[1]].sum() == pytest.approx(0.008)


def test_brinson_keeps_industries_unique_to_portfolio_or_benchmark() -> None:
    date = pd.Timestamp("2025-01-02")
    port_weights = pd.DataFrame({"科技": [1.0]}, index=[date])
    bench_weights = pd.DataFrame({"银行": [1.0]}, index=[date])
    port_returns = pd.DataFrame({"科技": [0.10]}, index=[date])
    bench_returns = pd.DataFrame({"银行": [0.05]}, index=[date])

    result = brinson_decomposition(
        port_weights,
        bench_weights,
        port_returns,
        bench_returns,
    )

    assert result.loc[date, "total"] == pytest.approx(0.05)
    assert result.loc[date, "total"] == pytest.approx(0.10 - 0.05)
