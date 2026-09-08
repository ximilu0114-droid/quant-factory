"""Cash paid during suspension must not inflate an unadjusted stale stock mark."""

from dataclasses import replace
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from src.backtest.a_share_rules import MarketDataState
from src.backtest.corporate_action_events import ExplicitCorporateActionInstruction
from src.backtest.runner import DailyBacktestRunner, hash_backtest_ledger_payload
from src.backtest.suspended_action_references import (
    DevSuspendedActionReference,
    SuspendedActionReferenceError,
    hash_suspended_action_reference_schedule,
    hash_suspended_reference_action,
)
from tests.test_backtest_runner import DateTargets, FakeExchange, make_quotes, zero_cost_config
from tests.test_certified_execution_controller import controller  # noqa: F401


def inputs(*, net=1.0, reference_cash="1", pay_date="2024-01-05"):
    action = ExplicitCorporateActionInstruction(
        action_id="cash-during-full-suspension",
        code="AAA",
        record_date="2024-01-04",
        ex_date="2024-01-05",
        source_hash="c" * 64,
        net_cash_per_share=net,
        cash_available_session=pay_date,
    )
    reference = DevSuspendedActionReference(
        action_id=action.action_id,
        action_hash=hash_suspended_reference_action(action),
        code=action.code,
        ex_date=action.ex_date,
        last_trade_session="2024-01-03",
        previous_close="10",
        gross_cash_per_share="1",
        reference_cash_per_share=reference_cash,
        reference_stock_ratio_per_share="0",
        suspension_sessions=("2024-01-04", "2024-01-05"),
        snapshot_id="synthetic-suspended-dev",
        manifest_hash="a" * 64,
        diagnostic_hash="b" * 64,
        source_hash="d" * 64,
    )
    return action, reference


def runner(*, action=None, reference=None, enabled=True, sell=False, end="2024-01-08", **kwargs):
    default_action, default_reference = inputs()
    action = action or default_action
    reference = reference or default_reference
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"],
        opens=[10, 10, np.nan, np.nan, np.nan, 9],
        closes=[10, 10, np.nan, np.nan, np.nan, 9],
        volumes=[1000, 1000, 0, 0, 0, 1000],
        pre_closes=[10, 10, np.nan, np.nan, np.nan, 9],
        suspended=[False, False, True, True, True, False],
        market_states=[
            MarketDataState.ACTIVE,
            MarketDataState.ACTIVE,
            MarketDataState.SUSPENDED,
            MarketDataState.SUSPENDED,
            MarketDataState.SUSPENDED,
            MarketDataState.ACTIVE,
        ],
    )
    quotes["market_state_known"] = True
    exchange = FakeExchange(quotes)
    exchange.data_manifest = {"snapshot_id": reference.snapshot_id, "manifest_hash": "a" * 64}
    targets = {"2024-01-02": {"AAA": 1.0}}
    if sell:
        targets["2024-01-04"] = {}
    return DailyBacktestRunner(
        exchange=exchange,
        strategy=DateTargets(targets, None),
        init_cash=1000,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="explicit",
        use_adjusted_signal_prices=False,
        explicit_corporate_actions=(action,),
        dev_suspended_action_references=(reference,) if enabled else (),
        end_date=end,
        **kwargs,
    )


@pytest.mark.parametrize("pay_date", ["2024-01-05", "2024-01-08"])
def test_ten_to_nine_plus_one_cash_preserves_nav_and_seals_reference(pay_date):
    action, reference = inputs(pay_date=pay_date)
    backtest = runner(action=action, reference=reference)
    result = backtest.run()
    assert result.daily["nav"].eq(1000).all()
    assert result.final_value == 1000
    assert backtest.cash == 100
    assert backtest.holdings == {"AAA": 100}
    assert backtest._last_valid_close["AAA"] == 10
    assert backtest._last_valid_close_date["AAA"] == pd.Timestamp("2024-01-03")
    audit = [
        item for item in result.corporate_actions if item.event_type == "dev_suspended_ex_date_mark"
    ]
    assert len(audit) == 1
    event = audit[0]
    assert event.previous_close == 10 and event.current_pre_close == 9
    assert event.source_hash == reference.source_hash
    assert event.derivation.endswith(backtest.dev_suspended_action_reference_schedule_hash)
    assert event.cash_adjustment == event.receivable_adjustment == 0
    assert event.stock_receivable_adjustment == event.stock_delivery_adjustment == 0
    assert result.ledger_hash == hash_backtest_ledger_payload(result.ledger_payload)


def test_repeated_marks_never_deduct_cash_twice_or_refresh_real_quote_age():
    backtest = runner()
    backtest.run()
    original_record_count = len(backtest.corporate_actions)
    for _ in range(5):
        assert backtest._mark_price("AAA", pd.Timestamp("2024-01-05")) == 9
        assert backtest._mark_price("AAA", pd.Timestamp("2024-01-08")) == 9
    assert len(backtest.corporate_actions) == original_record_count
    assert backtest.cash == 100
    assert backtest._last_valid_close_date["AAA"] == pd.Timestamp("2024-01-03")


def test_suspended_reference_does_not_manufacture_a_tradeable_bar():
    backtest = runner(sell=True, end="2024-01-09")
    result = backtest.run()
    assert [(item.date.strftime("%Y-%m-%d"), item.side) for item in result.trades] == [
        ("2024-01-03", "buy"),
    ]
    ex_date_order = next(item for item in result.orders if item.date == pd.Timestamp("2024-01-05"))
    assert ex_date_order.status == "rejected" and ex_date_order.reason == "suspended"
    assert ex_date_order.dealt_shares == 0
    assert backtest.cash == 100
    assert backtest.holdings == {"AAA": 100}
    assert backtest._mark_price("AAA", pd.Timestamp("2024-01-09")) == 9
    assert backtest._last_valid_close_date["AAA"] == pd.Timestamp("2024-01-09")
    assert np.isnan(backtest.exchange.quote_df.loc[(pd.Timestamp("2024-01-05"), "AAA"), "$close"])


def test_cash_event_does_not_reset_existing_stale_mark_limit():
    backtest = runner(max_stale_mark_sessions=2)
    with pytest.raises(RuntimeError, match="连续 3 个交易日"):
        backtest.run()
    assert backtest.cash == 100  # Ex-date age 2 passed; next stale session must fail.
    assert backtest._last_valid_close_date["AAA"] == pd.Timestamp("2024-01-03")


def test_missing_explicit_suspended_reference_blocks_before_cash_is_paid():
    backtest = runner(enabled=False)
    with pytest.raises(RuntimeError, match="显式停牌除息参考估值"):
        backtest.run()
    assert backtest.cash == 0
    assert backtest.corporate_action_receivable == 0


def test_gross_entitlement_net_cash_and_differential_reference_are_independent():
    action, reference = inputs(net=0.9, reference_cash="0.8")
    backtest = runner(action=action, reference=reference)
    result = backtest.run()
    assert backtest.cash == 90
    assert backtest._mark_price("AAA", pd.Timestamp("2024-01-08")) == 9.2
    assert result.final_value == pytest.approx(1010)
    assert reference.gross_cash_per_share == Decimal(1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("$close", 10),
        ("$open", 10),
        ("$volume", 1),
        ("market_state_code", int(MarketDataState.UNKNOWN_NO_QUOTE)),
        ("market_state_code", int(MarketDataState.DELISTED)),
        ("market_state_known", False),
        ("suspended", False),
    ],
)
def test_explicit_source_suspension_cannot_override_actual_bar_or_state(field, value):
    backtest = runner()
    backtest.exchange.quote_df.loc[(pd.Timestamp("2024-01-04"), "AAA"), field] = value
    with pytest.raises(SuspendedActionReferenceError, match="contradicts actual"):
        backtest.run()


def test_reference_requires_every_suspended_session_and_exact_previous_close():
    _, reference = inputs()
    with pytest.raises(SuspendedActionReferenceError, match="every market session"):
        runner(
            reference=replace(reference, suspension_sessions=(pd.Timestamp("2024-01-05"),))
        ).run()
    with pytest.raises(SuspendedActionReferenceError, match="last traded close"):
        runner(reference=replace(reference, previous_close=Decimal("10.01"))).run()


def test_reference_uses_exact_float32_source_match_without_fuzzy_tolerance():
    _, reference = inputs()
    reference = replace(reference, previous_close=Decimal("10.1"))
    backtest = runner(reference=reference)
    quotes = backtest.exchange.quote_df
    encoded = float(np.float32(10.1))
    quotes.loc[(pd.Timestamp("2024-01-03"), "AAA"), "$close"] = encoded
    backtest.run()
    assert backtest._mark_price("AAA", pd.Timestamp("2024-01-08")) == encoded - 1
    wrong = runner(reference=reference)
    wrong.exchange.quote_df.loc[(pd.Timestamp("2024-01-03"), "AAA"), "$close"] = float(
        np.nextafter(np.float32(10.1), np.float32(np.inf), dtype=np.float32)
    )
    with pytest.raises(SuspendedActionReferenceError, match="last traded close"):
        wrong.run()


@pytest.mark.parametrize(
    "field", ["action_hash", "source_hash", "diagnostic_hash", "manifest_hash"]
)
def test_schedule_identity_binds_action_and_all_source_hashes(field):
    _, reference = inputs()
    changed = replace(reference, **{field: "e" * 64})
    assert hash_suspended_action_reference_schedule(
        (reference,)
    ) != hash_suspended_action_reference_schedule((changed,))
    if field == "action_hash":
        with pytest.raises(SuspendedActionReferenceError, match="exact action"):
            runner(reference=changed)
    elif field == "manifest_hash":
        with pytest.raises(SuspendedActionReferenceError, match="snapshot differs"):
            runner(reference=changed).run()


def test_suspended_reference_never_grants_formal_research_access(controller):  # noqa: F811
    backtest = runner()
    backtest.exchange.data_session = controller.kwargs["session"]
    with pytest.raises(SuspendedActionReferenceError, match="formal research"):
        backtest.run()


@pytest.mark.parametrize(
    "changes",
    [
        {"reference_cash_per_share": "0"},
        {"reference_cash_per_share": "2"},
        {"reference_stock_ratio_per_share": "0.1"},
        {"previous_close": "NaN"},
        {"last_trade_session": "2024-01-05"},
        {"suspension_sessions": []},
        {"source_hash": "invalid"},
    ],
)
def test_unsupported_reference_terms_fail_closed(changes):
    _, reference = inputs()
    with pytest.raises(SuspendedActionReferenceError):
        replace(reference, **changes)
