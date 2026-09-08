"""Explicit risk measurements on invented quotes; no research data authority."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace

import pandas as pd
import pytest

from src.backtest.research_risk import (
    ResearchRiskBlockedError,
    ResearchRiskPolicy,
    risk_measurement_contract_from_dict,
    validate_research_executed_fills,
    validate_research_target_weights,
)
from src.backtest.runner import DailyBacktestRunner, hash_backtest_ledger_payload
from tests.test_backtest_runner import DateTargets, FakeExchange, make_quotes, zero_cost_config


def measurement_dict():
    return {
        "schema_version": "quantfactory.research-risk-measurement.v1",
        "target_exposure": "SUBMITTED_LONG_ONLY_TARGET_WEIGHTS",
        "daily_turnover": "TWO_SIDED_TRADED_VALUE_OVER_PRETRADE_NAV",
        "annual_turnover": "CALENDAR_YEAR_SUM_OF_DAILY_TWO_SIDED_RATIOS",
        "nav_basis": "PREVIOUS_SESSION_CLOSE_NAV_OR_INITIAL_CASH",
        "liquidity_average": "FULL_PREVIOUS_N_MARKET_SESSIONS_ARITHMETIC_MEAN",
        "liquidity_amount_unit": "TUSHARE_THOUSAND_CNY",
        "liquidity_scope": "EACH_EXECUTED_SECURITY_DAY",
        "participation": "PER_FILL_SHARES_OVER_CAUSAL_REFERENCE_VOLUME",
    }


def risk_policy(**changes):
    values = {
        "gross_exposure_cap": 0.8,
        "single_name_weight_cap": 0.5,
        "daily_turnover_cap": 0.5,
        "annual_turnover_cap": 0.9,
        "min_avg_daily_amount": 500_000.0,
        "max_participation_rate": 0.5,
    }
    return ResearchRiskPolicy(**(values | changes))


@pytest.fixture
def measured_run():
    dates = ["2023-12-26", "2023-12-27", "2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03"]
    quotes = make_quotes(dates, opens=[10.0] * 6, closes=[10.0] * 6, volumes=[100_000.0] * 6)
    quotes.index = pd.MultiIndex.from_arrays(
        [quotes.index.get_level_values("datetime"), ["000001.SZ"] * 6],
        names=["datetime", "instrument"],
    )
    quotes["$amount"] = 1_000.0  # TuShare thousands of CNY, not CNY.
    costs = zero_cost_config(
        volume_participation=0.5, volume_lookback_sessions=2, volume_unit_multiplier=100.0
    )
    result = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({dates[2]: {"000001.SZ": 0.4}}, {}),
        init_cash=1_000_000.0,
        cost_cfg=costs,
        start_date=dates[2],
        end_date=dates[-1],
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    ).run()
    assert [trade.side for trade in result.trades] == ["buy", "sell"]
    return {
        "ledger_payload": result.ledger_payload,
        "expected_ledger_hash": result.ledger_hash,
        "policy": risk_policy(),
        "cost_config": costs,
        "measurement_contract": risk_measurement_contract_from_dict(measurement_dict()),
        "quote_df": quotes,
        "market_sessions": list(pd.to_datetime(dates)),
    }


def test_measurement_contract_has_no_missing_unknown_or_implicit_modes():
    value = measurement_dict()
    parsed = risk_measurement_contract_from_dict(value)
    assert parsed.to_dict() == value
    assert parsed.content_hash == risk_measurement_contract_from_dict(dict(value)).content_hash
    for name in value:
        with pytest.raises(ResearchRiskBlockedError, match="fields"):
            risk_measurement_contract_from_dict({k: v for k, v in value.items() if k != name})
    with pytest.raises(ResearchRiskBlockedError, match="fields"):
        risk_measurement_contract_from_dict(value | {"auto": True})
    with pytest.raises(ResearchRiskBlockedError, match="nav_basis"):
        risk_measurement_contract_from_dict(value | {"nav_basis": "CURRENT_DAY_CLOSE"})


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -0.1, "TBD-USER"])
def test_policy_does_not_coerce_invalid_numbers(bad):
    with pytest.raises(ResearchRiskBlockedError):
        risk_policy(daily_turnover_cap=bad)


def test_policy_preserves_protocol_annual_range_and_positive_liquidity_requirements():
    # validation.py permits annual turnover above one; types.py's old comment is
    # not the operational validation rule and must not narrow owner values.
    assert risk_policy(annual_turnover_cap=2.5).annual_turnover_cap == 2.5
    for values in ({"min_avg_daily_amount": 0}, {"max_participation_rate": 0}):
        with pytest.raises(ResearchRiskBlockedError):
            risk_policy(**values)


def test_targets_reject_excess_without_clipping_or_mutating():
    contract = risk_measurement_contract_from_dict(measurement_dict())
    targets = {"000001.SZ": 0.5, "000002.SZ": 0.3}
    validate_research_target_weights(
        targets, policy=risk_policy(), measurement_contract=contract, allowed_codes=set(targets)
    )
    assert targets == {"000001.SZ": 0.5, "000002.SZ": 0.3}
    for bad, message in (
        ({"000001.SZ": 0.500000001}, "single_name_weight_cap"),
        ({"000001.SZ": 0.5, "000002.SZ": 0.4}, "gross_exposure_cap"),
        ({"000001.SZ": True}, "target_weight"),
        ({"000001.SZ": -0.1}, "target_weight"),
        ({"000003.SZ": 0.1}, "unknown_target_security"),
    ):
        original = dict(bad)
        with pytest.raises(ResearchRiskBlockedError, match=message):
            validate_research_target_weights(
                bad, policy=risk_policy(), measurement_contract=contract, allowed_codes=set(targets)
            )
        assert bad == original
    with pytest.raises(ResearchRiskBlockedError, match="measurement_contract_required"):
        validate_research_target_weights(
            {}, policy=risk_policy(), measurement_contract=None, allowed_codes=set(targets)
        )


def test_real_runner_turnover_uses_full_two_sided_trades_and_resets_only_calendar_year(
    measured_run,
):
    report = validate_research_executed_fills(**measured_run).to_dict()
    assert report["ledger_hash"] == measured_run["expected_ledger_hash"]
    assert [row["two_sided_turnover"] for row in report["daily"]] == [0.0, 0.4, 0.4, 0.0]
    assert report["annual"] == {"2023": 0.4, "2024": 0.4}
    assert report["liquidity"][0]["average_daily_amount_cny"] == 1_000_000.0
    assert report["participation"][0]["reference_volume_shares"] == 10_000_000.0
    assert report["participation"][0]["participation_rate"] == 0.004


@pytest.mark.parametrize(
    "policy,message",
    [
        (risk_policy(daily_turnover_cap=0.39), "daily_turnover_cap"),
        (risk_policy(annual_turnover_cap=0.39), "annual_turnover_cap"),
        (risk_policy(min_avg_daily_amount=1_000_001), "min_avg_daily_amount"),
    ],
)
def test_executed_limits_fail_closed(measured_run, policy, message):
    with pytest.raises(ResearchRiskBlockedError, match=message):
        validate_research_executed_fills(**(measured_run | {"policy": policy}))


def test_ledger_hash_and_cost_binding_cannot_be_stripped(measured_run):
    corrupted = deepcopy(measured_run["ledger_payload"])
    corrupted["trades"].pop()
    with pytest.raises(ResearchRiskBlockedError, match="ledger_hash_mismatch"):
        validate_research_executed_fills(**(measured_run | {"ledger_payload": corrupted}))
    with pytest.raises(ResearchRiskBlockedError, match="ledger_cost_config_mismatch"):
        validate_research_executed_fills(
            **(
                measured_run
                | {"cost_config": replace(measured_run["cost_config"], volume_lookback_sessions=1)}
            )
        )
    changed = deepcopy(measured_run["ledger_payload"])
    changed["trades"][0]["amount"] -= 1.0
    with pytest.raises(ResearchRiskBlockedError, match="fill_amount_mismatch"):
        validate_research_executed_fills(
            **(
                measured_run
                | {
                    "ledger_payload": changed,
                    "expected_ledger_hash": hash_backtest_ledger_payload(changed),
                }
            )
        )


def test_liquidity_does_not_use_execution_day_or_silently_fill_missing_history(measured_run):
    quotes = measured_run["quote_df"].copy()
    quotes.loc[(pd.Timestamp("2023-12-29"), "000001.SZ"), "$amount"] = 1e20
    one_buy = deepcopy(measured_run["ledger_payload"])
    # The extremely large execution-day amount cannot repair the two historical zeros.
    quotes.loc[(slice(None, pd.Timestamp("2023-12-28")), "000001.SZ"), "$amount"] = 0.0
    with pytest.raises(ResearchRiskBlockedError, match="min_avg_daily_amount"):
        validate_research_executed_fills(
            **(measured_run | {"quote_df": quotes, "ledger_payload": one_buy})
        )
    quotes = measured_run["quote_df"].drop((pd.Timestamp("2023-12-28"), "000001.SZ"))
    with pytest.raises(ResearchRiskBlockedError, match="market_calendar|liquidity_history"):
        validate_research_executed_fills(**(measured_run | {"quote_df": quotes}))
    quotes = measured_run["quote_df"].copy()
    quotes.loc[(pd.Timestamp("2023-12-28"), "000001.SZ"), "$amount"] = float("nan")
    with pytest.raises(ResearchRiskBlockedError, match="liquidity_history"):
        validate_research_executed_fills(**(measured_run | {"quote_df": quotes}))


def test_participation_reproduces_causal_last_valid_volume_not_current_volume(measured_run):
    quotes = measured_run["quote_df"].copy()
    quotes.loc[(pd.Timestamp("2023-12-28"), "000001.SZ"), "$volume"] = 0.0
    quotes.loc[(pd.Timestamp("2023-12-27"), "000001.SZ"), "$volume"] = 1_000.0
    report = validate_research_executed_fills(**(measured_run | {"quote_df": quotes})).to_dict()
    assert report["participation"][0]["reference_session"] == "2023-12-27"
    assert report["participation"][0]["participation_rate"] == 0.4
    quotes.loc[(pd.Timestamp("2023-12-27"), "000001.SZ"), "$volume"] = 700.0
    with pytest.raises(ResearchRiskBlockedError, match="max_participation_rate"):
        validate_research_executed_fills(**(measured_run | {"quote_df": quotes}))


def test_unsupported_volume_mode_is_not_approved_by_absence_of_trades(measured_run):
    payload = deepcopy(measured_run["ledger_payload"])
    costs = replace(measured_run["cost_config"], volume_reference="open_auction")
    payload["cost_config"] = asdict(costs)
    with pytest.raises(ResearchRiskBlockedError, match="participation_reference_not_certified"):
        validate_research_executed_fills(
            **(
                measured_run
                | {
                    "cost_config": costs,
                    "ledger_payload": payload,
                    "expected_ledger_hash": hash_backtest_ledger_payload(payload),
                }
            )
        )


def test_missing_daily_session_cannot_reset_denominator_or_annual_budget(measured_run):
    payload = deepcopy(measured_run["ledger_payload"])
    payload["daily"].pop(1)
    with pytest.raises(ResearchRiskBlockedError, match="daily_calendar_incomplete"):
        validate_research_executed_fills(
            **(
                measured_run
                | {
                    "ledger_payload": payload,
                    "expected_ledger_hash": hash_backtest_ledger_payload(payload),
                }
            )
        )


def test_full_authenticated_calendar_can_extend_beyond_materialized_run_window(measured_run):
    extended = [
        pd.Timestamp("2023-12-25"),
        *measured_run["market_sessions"],
        pd.Timestamp("2024-01-04"),
    ]
    report = validate_research_executed_fills(
        **(measured_run | {"market_sessions": extended})
    ).to_dict()
    assert report["annual"] == {"2023": 0.4, "2024": 0.4}


def test_narrow_history_cannot_substitute_fewer_sessions_for_explicit_lookback(measured_run):
    quotes = measured_run["quote_df"].loc[(slice(pd.Timestamp("2023-12-28"), None), slice(None)), :]
    with pytest.raises(ResearchRiskBlockedError, match="liquidity_history"):
        validate_research_executed_fills(**(measured_run | {"quote_df": quotes}))


def _rerun(measured_run, quotes, *, costs=None):
    costs = costs or measured_run["cost_config"]
    dates = sorted(quotes.index.get_level_values("datetime").unique())
    result = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({dates[2].date().isoformat(): {"000001.SZ": 0.4}}, {}),
        init_cash=1_000_000.0,
        cost_cfg=costs,
        start_date=dates[2],
        end_date=dates[-1],
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    ).run()
    return measured_run | {
        "ledger_payload": result.ledger_payload,
        "expected_ledger_hash": result.ledger_hash,
        "quote_df": quotes,
        "cost_config": costs,
        "market_sessions": dates,
    }


def test_pretrade_nav_never_uses_execution_days_closing_price(measured_run):
    quotes = measured_run["quote_df"].copy()
    quotes.loc[(pd.Timestamp("2023-12-29"), "000001.SZ"), "$close"] = 20.0
    report = validate_research_executed_fills(**_rerun(measured_run, quotes)).to_dict()
    assert report["daily"][1]["pretrade_nav"] == 1_000_000.0
    assert report["daily"][1]["two_sided_turnover"] == 0.4
    assert report["daily"][2]["pretrade_nav"] == 1_400_000.0
    assert report["daily"][2]["two_sided_turnover"] == 400_000.0 / 1_400_000.0


def test_fees_are_excluded_from_traded_value_but_reduce_next_days_nav(measured_run):
    costs = replace(measured_run["cost_config"], commission_min=10.0)
    report = validate_research_executed_fills(
        **_rerun(measured_run, measured_run["quote_df"], costs=costs)
    ).to_dict()
    assert report["daily"][1]["two_sided_traded_value_cny"] == 400_000.0
    assert report["daily"][2]["pretrade_nav"] == 999_990.0
    assert report["daily"][2]["two_sided_turnover"] == 400_000.0 / 999_990.0


def test_same_calendar_year_counts_buys_and_sells_without_annualizing(measured_run):
    quotes = measured_run["quote_df"].copy()
    quotes.index = pd.MultiIndex.from_arrays(
        [pd.bdate_range("2024-01-02", periods=6), ["000001.SZ"] * 6],
        names=["datetime", "instrument"],
    )
    arguments = _rerun(measured_run, quotes)
    report = validate_research_executed_fills(**arguments).to_dict()
    assert report["annual"] == {"2024": 0.8}
    with pytest.raises(ResearchRiskBlockedError, match="annual_turnover_cap:2024"):
        validate_research_executed_fills(
            **(arguments | {"policy": risk_policy(annual_turnover_cap=0.79)})
        )


def test_splitting_orders_does_not_evade_explicit_daily_aggregate_participation(measured_run):
    payload = deepcopy(measured_run["ledger_payload"])
    # Divide a real 40,000-share buy into two explicit 20,000-share fills. Total
    # traded cash, shares and daily accounting are unchanged. This is invented
    # input for the arithmetic contract; its new hash grants no authority.
    split_trade = dict(payload["trades"][0])
    split_trade["shares"] //= 2
    split_trade["amount"] /= 2
    split_trade["total_cost"] /= 2
    payload["trades"][0:1] = [dict(split_trade), dict(split_trade)]
    split_order = dict(payload["orders"][0])
    split_order["desired_shares"] //= 2
    split_order["dealt_shares"] //= 2
    payload["orders"][0:1] = [dict(split_order), dict(split_order)]
    quotes = measured_run["quote_df"].copy()
    quotes.loc[(pd.Timestamp("2023-12-28"), "000001.SZ"), "$volume"] = 400.0
    arguments = measured_run | {
        "ledger_payload": payload,
        "expected_ledger_hash": hash_backtest_ledger_payload(payload),
        "quote_df": quotes,
    }
    report = validate_research_executed_fills(**arguments).to_dict()
    assert [row["participation_rate"] for row in report["participation"][:2]] == [0.5, 0.5]
    contract = risk_measurement_contract_from_dict(
        measurement_dict()
        | {
            "participation": "DAILY_TWO_SIDED_SHARES_OVER_CAUSAL_REFERENCE_VOLUME",
        }
    )
    with pytest.raises(ResearchRiskBlockedError, match="max_participation_rate"):
        validate_research_executed_fills(**(arguments | {"measurement_contract": contract}))


def test_owner_selected_wrong_volume_unit_does_not_change_source_fact(measured_run):
    payload = deepcopy(measured_run["ledger_payload"])
    costs = replace(measured_run["cost_config"], volume_unit_multiplier=1000.0)
    payload["cost_config"] = asdict(costs)
    with pytest.raises(ResearchRiskBlockedError, match="tushare_volume_unit_mismatch"):
        validate_research_executed_fills(
            **(
                measured_run
                | {
                    "cost_config": costs,
                    "ledger_payload": payload,
                    "expected_ledger_hash": hash_backtest_ledger_payload(payload),
                }
            )
        )
