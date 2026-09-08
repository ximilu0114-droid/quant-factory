"""Explicit source revisions never manufacture dividend cash or extra shares."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from src.backtest.corporate_action_events import ExplicitCorporateActionInstruction
from src.backtest.factor_revisions import (
    FactorRevisionError,
    FactorRevisionInstruction,
    hash_factor_revision_schedule,
)
from src.backtest.runner import DailyBacktestRunner, hash_backtest_ledger_payload
from tests.test_backtest_runner import DateTargets, FakeExchange, make_quotes, zero_cost_config
from tests.test_certified_execution_controller import controller  # noqa: F401


def revision(**changes):
    return FactorRevisionInstruction(
        **{
            "code": "AAA",
            "previous_session": "2024-06-24",
            "session": "2024-06-25",
            "previous_factor": "1.001",
            "current_factor": "1.0015",
            "previous_close": "10",
            "official_pre_close": "10",
            "snapshot_id": "synthetic-factor-dev",
            "manifest_hash": "a" * 64,
            "diagnostic_hash": "b" * 64,
            "source_hash": "c" * 64,
            **changes,
        }
    )


def runner(*, instructions=None, float32=False, target=True, changes=None, identity=None):
    forward = revision()
    reverse = revision(
        previous_session="2024-06-25",
        session="2024-06-26",
        previous_factor="1.0015",
        current_factor="1.001",
        source_hash="d" * 64,
    )
    instructions = (forward, reverse) if instructions is None else instructions
    quotes = make_quotes(
        ["2024-06-21", "2024-06-24", "2024-06-25", "2024-06-26"],
        opens=[10.0] * 4,
        closes=[10.0] * 4,
        factors=[1.001, 1.001, 1.0015, 1.001],
        pre_closes=[10.0] * 4,
    )
    quotes["factor_observed"] = True
    quotes["pre_close_observed"] = True
    quotes["pre_close_derived"] = False
    if float32:
        for field in ("$factor", "$close", "$pre_close"):
            quotes[field] = quotes[field].astype("float32").astype(float)
    if changes:
        for (day, field), value in changes.items():
            quotes.loc[(pd.Timestamp(day), "AAA"), field] = value
    exchange = FakeExchange(quotes)
    exchange.data_manifest = (
        identity
        if identity is not None
        else {"snapshot_id": "synthetic-factor-dev", "manifest_hash": "a" * 64}
    )
    return DailyBacktestRunner(
        exchange=exchange,
        strategy=DateTargets({"2024-06-21": {"AAA": 1.0}} if target else {}, None),
        init_cash=1000,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="explicit",
        use_adjusted_signal_prices=False,
        dev_factor_revisions=instructions,
    )


@pytest.mark.parametrize("float32", [False, True])
def test_explicit_revision_keeps_economic_ledger_unchanged_and_seals_schedule(float32):
    backtest = runner(float32=float32)
    result = backtest.run()
    assert result.daily["nav"].eq(1000.0).all()
    assert result.holdings[-1]["shares_AAA"] == 100
    assert result.total_corporate_action_cash == 0
    assert result.total_corporate_action_receivable == 0
    assert len(result.corporate_actions) == 2
    for event in result.corporate_actions:
        assert event.event_type == "source_factor_revision"
        assert event.derivation.endswith(backtest.dev_factor_revision_schedule_hash)
        assert event.shares == 100
        assert (
            event.cash_adjustment
            == event.receivable_adjustment
            == event.stock_receivable_adjustment
            == event.stock_delivery_adjustment
            == 0
        )
    assert result.ledger_payload["schema_version"] == 3
    assert result.ledger_hash == hash_backtest_ledger_payload(result.ledger_payload)
    assert backtest.explicit_corporate_actions == ()


def test_default_explicit_path_still_blocks_factor_change_without_source_revision():
    with pytest.raises(RuntimeError, match="显式公司行动日程无对应事件"):
        runner(instructions=()).run()


@pytest.mark.parametrize(
    "field,value",
    [
        ("official_pre_close", "9.99999999"),
        ("current_factor", "1.001"),
        ("previous_factor", True),
        ("current_factor", "NaN"),
        ("current_factor", "-1"),
        ("previous_session", "2024-06-25"),
        ("session", "2024-06-25T15:00:00"),
        ("manifest_hash", "unknown"),
        ("diagnostic_hash", ""),
        ("source_hash", None),
    ],
)
def test_ambiguous_or_economic_change_cannot_be_called_a_source_revision(field, value):
    with pytest.raises(FactorRevisionError):
        revision(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("pre_close_observed", False),
        ("pre_close_derived", True),
        ("factor_observed", False),
        ("$pre_close", 9.99),
        ("$factor", 1.0014),
    ],
)
def test_runtime_requires_observed_matching_source_values(field, value):
    with pytest.raises(FactorRevisionError, match="observed|execution quote"):
        runner(changes={("2024-06-25", field): value}).run()


def test_adjacent_float32_value_is_not_accepted_as_a_numeric_tolerance():
    near = float(np.nextafter(np.float32(1.0015), np.float32(2.0)))
    with pytest.raises(FactorRevisionError, match="execution quote"):
        runner(float32=True, changes={("2024-06-25", "$factor"): near}).run()


def test_missing_observation_flags_are_not_treated_as_true():
    backtest = runner()
    backtest.exchange.quote_df = backtest.exchange.quote_df.drop(columns="pre_close_observed")
    with pytest.raises(FactorRevisionError, match="observed"):
        backtest.run()


def test_all_declared_in_window_revisions_are_checked_even_without_holdings():
    with pytest.raises(FactorRevisionError, match="execution quote"):
        runner(target=False, changes={("2024-06-25", "$factor"): 2.0}).run()


@pytest.mark.parametrize(
    "identity",
    [
        {"snapshot_id": "wrong", "manifest_hash": "a" * 64},
        {"snapshot_id": "synthetic-factor-dev", "manifest_hash": "f" * 64},
        {
            "snapshot_id": "synthetic-factor-dev",
            "manifest_hash": "a" * 64,
            "research_data_certification": {},
        },
    ],
)
def test_revision_cannot_cross_snapshot_or_formal_research_identity(identity):
    with pytest.raises(FactorRevisionError, match="snapshot|unverified"):
        runner(identity=identity).run()


def test_revision_cannot_overlap_an_actual_financial_event():
    prepared = runner()
    event = ExplicitCorporateActionInstruction(
        action_id="real-cash",
        code="AAA",
        record_date="2024-06-24",
        ex_date="2024-06-25",
        source_hash="e" * 64,
        net_cash_per_share=0.01,
        cash_available_session="2024-06-25",
    )
    with pytest.raises(FactorRevisionError, match="economic corporate action"):
        DailyBacktestRunner(
            exchange=prepared.exchange,
            strategy=prepared.strategy,
            corporate_action_mode="explicit",
            explicit_corporate_actions=(event,),
            dev_factor_revisions=prepared.dev_factor_revisions,
        )


def test_revision_schedule_hash_binds_every_source_identity_and_rejects_duplicates():
    original = revision()
    assert original.previous_factor == Decimal("1.001")
    assert original.to_dict()["trust"] == "DEMO_UNVERIFIED"
    first = hash_factor_revision_schedule((original,))
    for field in ("manifest_hash", "diagnostic_hash", "source_hash"):
        assert hash_factor_revision_schedule((replace(original, **{field: "f" * 64}),)) != first
    with pytest.raises(FactorRevisionError, match="duplicate"):
        hash_factor_revision_schedule((original, original))
    with pytest.raises(FactorRevisionError, match="tuple"):
        hash_factor_revision_schedule([original])


def test_wrong_previous_market_session_is_not_accepted():
    with pytest.raises(FactorRevisionError, match="actual previous"):
        runner(instructions=(revision(previous_session="2024-06-21"),)).run()


def test_real_research_session_cannot_use_dev_factor_revisions(controller):  # noqa: F811
    backtest = runner()
    backtest.exchange.data_session = controller.kwargs["session"]
    with pytest.raises(FactorRevisionError, match="formal research"):
        backtest.run()


def test_instruction_hash_preserves_decimal_digits_beyond_context_precision():
    first = revision(current_factor="1.001500000000000000000000000000000001")
    second = revision(current_factor="1.001500000000000000000000000000000002")
    assert first.instruction_hash != second.instruction_hash
    assert first.to_dict()["current_factor"] == "1.001500000000000000000000000000000001"
