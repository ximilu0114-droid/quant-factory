"""Synthetic daily-NAV validation uses real workers and the shared account kernel."""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import pandas as pd
import pytest

from src.backtest.a_share_rules import MarketDataState
from src.backtest.costs import CostConfig
from src.backtest.signals import StrategyExecutionError
from src.experiments import (
    TemporalStrategyContract,
    WalkForwardDesignError,
    build_nested_walk_forward_schedule,
    evaluate_nested_walk_forward,
)
from src.optimization.nested_opt import (
    NestedOptimizationContext,
    _ChronologicalDailyNAVExecution,
    optimize_nested_grid,
)
from src.optimization.param_opt import IntRange, StrategySpec
from src.strategy_factory.artifact import build_strategy_artifact
from src.strategy_factory.strict_runtime import StrictRuntimePolicy
from tests.test_backtest_runner import FakeExchange, make_quotes
from tests.test_nested_opt import _session, _Strategy

MAC = pytest.mark.skipif(sys.platform != "darwin", reason="strict backend requires macOS Seatbelt")


def _contract(**kwargs):
    return TemporalStrategyContract(
        **{
            "max_signal_lookback_sessions": 1,
            "label_span_sessions": 0,
            "max_holding_sessions": None,
            "execution_delay_sessions": 1,
            "validation_mode": "CHRONOLOGICAL_DAILY_NAV",
            "state_contract": "STATELESS_VERIFIED",
            **kwargs,
        }
    )


def _schedule(calendar=None, *, oos_sessions=2):
    calendar = pd.bdate_range("2024-01-02", periods=10) if calendar is None else calendar
    return build_nested_walk_forward_schedule(
        calendar,
        contract=_contract(),
        train_sessions=2,
        validation_sessions=1,
        oos_sessions=oos_sessions,
        expanding_train=False,
    )


def _artifact(*, mutable=False, signal_exit=False):
    code = """class SignalExit:
    def __init__(self, x=1):
        self.x = x
    def generate_target(self, trade_date, current_holdings, history, cash):
        if self.x == 0 or history["$close"].iloc[-1] <= 0:
            return {}
        return {"AAA": 1.0}
"""
    if mutable:
        code = code.replace("        if self.x == 0", "        self.x += 1\n        if self.x == 0")
    if signal_exit:
        code = code.replace('history["$close"].iloc[-1] <= 0', 'history["$close"].iloc[-1] > 11')
    payload = {
        "schema_version": 1,
        "form": "class",
        "code": code,
        "contract": {
            "required_fields": ["$close"],
            "max_signal_lookback_sessions": 1,
            "signal_time": "close",
            "execution_time": "next_open",
            "rebalance_every_sessions": 1,
            "max_holding_sessions": None,
            "selection_count": 1,
            "parameter_constraints": {"x": {"type": "integer", "minimum": 0, "maximum": 1}},
        },
    }
    return build_strategy_artifact(
        json.dumps(payload),
        expected_form="class",
        backend="mock",
        model="synthetic",
        prompt="SYNTHETIC_TEST_ONLY",
        selection_limit=1,
    )


def _execution(*, suspended_last=False, mutable=False):
    schedule = _schedule()
    calendar = schedule.sessions
    suspended = [False] * len(calendar)
    suspended[-1] = suspended_last
    exchange = FakeExchange(
        make_quotes(
            [day.date().isoformat() for day in calendar],
            opens=[10.0] * len(calendar),
            closes=[10.0] * len(calendar),
            volumes=[0.0 if value else 1_000_000.0 for value in suspended],
            suspended=suspended,
            market_states=[
                MarketDataState.SUSPENDED if value else MarketDataState.ACTIVE
                for value in suspended
            ],
        )
    )
    context = NestedOptimizationContext(
        pool=("AAA",),
        start=calendar[1].date().isoformat(),
        end=calendar[-1].date().isoformat(),
        cost_cfg=CostConfig(
            commission_rate=0,
            commission_min=0,
            stamp_tax_rate=0,
            stamp_tax_mode="fixed",
            transfer_fee_rate=0,
            transfer_fee_mode="fixed",
            slippage_rate=0,
            enforce_board_lot_rules=False,
        ),
        data_session=_session(calendar[0].date(), calendar[-1].date()),
        init_cash=10_000,
    )
    return _ChronologicalDailyNAVExecution(
        artifact=_artifact(mutable=mutable),
        policy=StrictRuntimePolicy(15, 10, 1024**3, 1_000_000, 1_000_000, 64, 0),
        context=context,
        exchange=exchange,
        schedule=schedule,
        candidates={"hold": {"x": 1}, "exit": {"x": 0}},
        objective="annual_return",
    )


@pytest.mark.parametrize("holding", [None, 1, 1000])
def test_daily_nav_gaps_do_not_depend_on_a_positions_eventual_exit(holding):
    contract = _contract(max_holding_sessions=holding)
    assert contract.purge_sessions == contract.embargo_sessions == 1
    assert contract.to_dict()["max_holding_sessions"] == holding
    assert contract.to_dict()["terminal_positions"] == "MARK_AT_CLOSE; NEVER_FORCE_LIQUIDATE"


def test_legacy_contract_serialization_remains_byte_for_byte_compatible():
    contract = TemporalStrategyContract(3, 1, 2, 1)
    assert contract.to_dict() == {
        "max_signal_lookback_sessions": 3,
        "label_span_sessions": 1,
        "max_holding_sessions": 2,
        "execution_delay_sessions": 1,
        "warmup_sessions": 3,
        "purge_sessions": 3,
        "embargo_sessions": 3,
        "derivation": "max(label_span,max_holding)+execution_delay",
    }
    with pytest.raises(WalkForwardDesignError, match="max_holding_sessions"):
        TemporalStrategyContract(3, 0, None, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"state_contract": None},
        {"state_contract": "PERSISTENT_MEMORY"},
        {"label_span_sessions": 1},
        {"execution_delay_sessions": 2},
        {"max_holding_sessions": 0},
        {"max_holding_sessions": True},
        {"validation_mode": "UNKNOWN"},
    ],
)
def test_daily_nav_unsupported_memory_labels_or_timing_fail_closed(kwargs):
    with pytest.raises(WalkForwardDesignError):
        _contract(**kwargs)


def test_daily_nav_requires_contiguous_oos_and_owned_execution_callbacks():
    with pytest.raises(WalkForwardDesignError, match="连续 OOS"):
        build_nested_walk_forward_schedule(
            pd.bdate_range("2024-01-02", periods=30),
            contract=_contract(),
            train_sessions=2,
            validation_sessions=1,
            oos_sessions=2,
            step_sessions=3,
            expanding_train=False,
        )
    with pytest.raises(WalkForwardDesignError, match="平台持有"):
        evaluate_nested_walk_forward(
            _schedule(),
            candidate_ids=["x"],
            score_candidate=lambda *_: 1,
            run_oos=lambda *_: pd.Series(dtype=float),
        )


def test_daily_nav_requires_real_artifact_and_runtime_before_data_read(monkeypatch):
    execution = _execution()
    monkeypatch.setattr(
        "src.optimization.nested_opt.load_sealed_market_calendar",
        lambda *_a, **_kw: pytest.fail("must reject before reading data"),
    )
    spec = StrategySpec(
        "synthetic", _Strategy, {"x": IntRange(0, 1)}, temporal_contract=_contract()
    )
    with pytest.raises(WalkForwardDesignError, match="不可变 StrategyArtifact"):
        optimize_nested_grid(
            spec,
            execution.context,
            grid={"x": [1]},
            objective="annual_return",
            train_sessions=2,
            validation_sessions=1,
            oos_sessions=2,
            expanding_train=False,
        )


@MAC
def test_train_cutoff_cannot_observe_future_validation_prices_or_trade_outcomes(monkeypatch):
    execution = _execution()
    fold = execution.schedule.folds[0]
    baseline = execution.score_candidate("hold", fold.train, "train")
    training_evidence = execution.scored_runs[-1]
    # Dramatically change only future values. Existing open holdings must not
    # import their eventual sale/value into the sealed training score.
    quotes = execution.exchange.quote_df
    future = quotes.index.get_level_values("datetime") > fold.train[-1]
    for field in ("$close", "$open", "$adj_close", "$adj_open"):
        quotes.loc[future, field] = 1000.0
    assert execution.score_candidate("hold", fold.train, "train") == baseline
    assert execution.scored_runs[-1]["ledger_hash"] == training_evidence["ledger_hash"]
    assert training_evidence["terminal_account"]["shares_AAA"] > 0
    assert training_evidence["sell_fills"] == 0
    assert training_evidence["trade_outcomes_used"] is False
    import src.experiments.temporal_validation as observations

    original = observations.compute_metrics

    def nav_only(*args, **kwargs):
        assert "trades" not in kwargs
        return original(*args, **kwargs)

    monkeypatch.setattr(observations, "compute_metrics", nav_only)
    # The jump occurred in the intervening purge session; validation must use
    # its own previous-close base rather than importing earlier gains.
    assert execution.score_candidate("hold", fold.validation, "validation") == baseline
    validation = execution.scored_runs[-1]
    assert validation["replay_start"] == fold.train[0].date().isoformat()
    assert validation["score_initial_nav"] == 1_000_000.0
    assert validation["verified_prefix_decision_hashes"]


@MAC
def test_oos_switch_keeps_old_orders_and_suspended_position_without_fake_liquidation():
    execution = _execution(suspended_last=True)
    first, second = execution.schedule.folds
    initial = execution.run_oos("hold", first.oos)
    assert execution.scored_runs[-1]["buy_fills"] == 1
    assert execution.scored_runs[-1]["terminal_account"]["shares_AAA"] == 1000
    execution.run_oos("exit", second.oos)
    evidence = execution.scored_runs[-1]
    assert execution.stitched.loc[initial.index].equals(initial)
    assert evidence["buy_fills"] == 1  # No new account, cash injection, or repeated purchase.
    assert evidence["sell_fills"] == 0  # The attempted next-open exit is suspended.
    assert evidence["terminal_account"]["shares_AAA"] == 1000
    assert evidence["terminal_liquidation"] is False
    assert evidence["verified_prefix_decision_hashes"]
    assert execution.evidence()["candidate_activation"][1]["first_decision_close"] == (
        second.oos[0].date().isoformat()
    )


@MAC
def test_subsequent_oos_price_changes_do_not_change_already_scored_prefix():
    execution = _execution()
    first, second = execution.schedule.folds
    initial = execution.run_oos("hold", first.oos)
    quotes = execution.exchange.quote_df
    future = quotes.index.get_level_values("datetime") >= second.oos[0]
    for field in ("$close", "$open", "$adj_close", "$adj_open"):
        quotes.loc[future, field] = 20.0
    later = execution.run_oos("hold", second.oos)
    assert execution.stitched.loc[initial.index].equals(initial)
    assert later.iloc[0] == 1.0
    assert execution.scored_runs[-1]["buy_fills"] == 1


@MAC
def test_signal_based_exit_is_executed_without_a_fixed_holding_deadline():
    execution = _execution()
    execution.artifact = _artifact(signal_exit=True)
    first, second = execution.schedule.folds
    execution.run_oos("hold", first.oos)
    quotes = execution.exchange.quote_df
    future = quotes.index.get_level_values("datetime") >= second.oos[0]
    for field in ("$close", "$open", "$adj_close", "$adj_open"):
        quotes.loc[future, field] = 20.0
    execution.run_oos("hold", second.oos)
    evidence = execution.scored_runs[-1]
    assert evidence["buy_fills"] == evidence["sell_fills"] == 1
    assert evidence["terminal_account"].get("shares_AAA", 0) == 0
    assert evidence["terminal_account"]["cash"] == 20_000
    assert execution.artifact.contract.max_holding_sessions is None


@MAC
def test_old_candidates_frozen_buy_executes_before_new_candidates_first_close():
    execution = _execution()
    execution.schedule = _schedule(oos_sessions=1)
    first, second = execution.schedule.folds[:2]
    execution.run_oos("hold", first.oos)
    assert execution.scored_runs[-1]["buy_fills"] == 0
    frozen = execution.oos_decisions[0]
    assert frozen.theoretical_orders[0].side == "buy"
    assert frozen.theoretical_orders[0].desired_shares == 1000
    execution.run_oos("exit", second.oos)
    evidence = execution.scored_runs[-1]
    assert evidence["buy_fills"] == 1
    assert evidence["sell_fills"] == 0
    assert evidence["terminal_account"]["shares_AAA"] == 1000
    assert evidence["terminal_account"]["frozen_AAA"] == 1000
    assert evidence["verified_prefix_decision_hashes"] == [frozen.decision_hash]


@MAC
def test_mutated_previously_scored_oos_ledger_cannot_be_replaced():
    execution = _execution()
    first, second = execution.schedule.folds
    execution.run_oos("hold", first.oos)
    quotes = execution.exchange.quote_df
    prefix = quotes.index.get_level_values("datetime") == first.oos[-1]
    quotes.loc[prefix, "$close"] = 11.0
    quotes.loc[prefix, "$adj_close"] = 11.0
    with pytest.raises(ValueError, match="forward replay"):
        execution.run_oos("exit", second.oos)
    assert len(execution.selected) == 1


@MAC
def test_strict_worker_rejects_persistent_strategy_memory_for_unbounded_holding():
    execution = _execution(mutable=True)
    with pytest.raises(StrategyExecutionError, match="stateless|state|STATELESS"):
        execution.score_candidate("hold", execution.schedule.folds[0].train, "train")


@MAC
def test_optimize_nested_grid_wires_daily_nav_artifact_execution_and_evidence(monkeypatch):
    execution = _execution()
    from src.data_layer.market_calendar import SealedMarketCalendar

    calendar = SealedMarketCalendar(
        snapshot_id="synthetic",
        manifest_hash="b" * 64,
        window=execution.context.data_session.window,
        sessions=tuple(day.date() for day in execution.schedule.sessions),
        calendar_hash="c" * 64,
    )
    monkeypatch.setattr(
        "src.optimization.nested_opt.load_sealed_market_calendar", lambda *_a, **_kw: calendar
    )
    monkeypatch.setattr(
        "src.optimization.nested_opt._build_exchange", lambda *_a: execution.exchange
    )
    spec = StrategySpec(
        "synthetic", _Strategy, {"x": IntRange(0, 1)}, temporal_contract=_contract()
    )
    result = optimize_nested_grid(
        spec,
        execution.context,
        grid={"x": [1]},
        objective="annual_return",
        train_sessions=2,
        validation_sessions=1,
        oos_sessions=2,
        expanding_train=False,
        strategy_artifact=execution.artifact,
        strict_runtime_policy=execution.policy,
    )
    report = result.to_dict()
    assert report["schema_version"] == "quantfactory.nested-grid-result.v2"
    assert len(report["temporal_evidence"]["runs"]) == len(result.schedule.folds) * 3
    assert report["temporal_evidence"]["artifact_hash"] == execution.artifact.artifact_hash
    assert report["temporal_evidence_hash"]
    assert report["result_hash"] != result.evaluation.result_hash
    assert report["promotion_allowed"] is False
    changed = replace(result, temporal_evidence={**result.temporal_evidence, "changed": True})
    assert changed.to_dict()["result_hash"] != report["result_hash"]
