from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.backtest.costs import CostConfig
from src.backtest.runner import Strategy
from src.data_access import AccessPurpose, DateWindow, DevDataSession
from src.data_layer.market_calendar import SealedMarketCalendar
from src.experiments import ExperimentRegistry, TemporalStrategyContract, WalkForwardDesignError
from src.optimization.nested_opt import (
    ExactSessionBacktest,
    NestedOptimizationContext,
    _run_exact_sessions,
    optimize_nested_grid,
)
from src.optimization.param_opt import IntRange, StrategySpec


class _Strategy(Strategy):
    def __init__(self, x: int) -> None:
        self.x = x

    def generate_target(self, trade_date, current_holdings, history, cash):
        return {}


def _session(first: date, last: date) -> DevDataSession:
    session = object.__new__(DevDataSession)
    object.__setattr__(session, "window", DateWindow(first, last))
    object.__setattr__(
        session,
        "context",
        SimpleNamespace(
            snapshot_id="sealed-snapshot", protocol_hash="a" * 64, purpose=AccessPurpose.DEMO
        ),
    )
    return session


def _contract() -> TemporalStrategyContract:
    return TemporalStrategyContract(
        max_signal_lookback_sessions=3,
        label_span_sessions=1,
        max_holding_sessions=2,
        execution_delay_sessions=1,
    )


def _calendar() -> SealedMarketCalendar:
    sessions = tuple(
        timestamp.date() for timestamp in pd.bdate_range("2024-01-02", periods=30).delete([4, 11])
    )
    window = DateWindow(sessions[0], sessions[-1])
    return SealedMarketCalendar(
        snapshot_id="sealed-snapshot",
        manifest_hash="b" * 64,
        window=window,
        sessions=sessions,
        calendar_hash="c" * 64,
    )


def _spec(*, contract: TemporalStrategyContract | None = None) -> StrategySpec:
    return StrategySpec(
        name="declared-strategy",
        strategy_cls=_Strategy,
        space={"x": IntRange(1, 2)},
        temporal_contract=contract,
    )


def _context(calendar: SealedMarketCalendar) -> NestedOptimizationContext:
    return NestedOptimizationContext(
        pool=("000001.SZ",),
        start=calendar.sessions[3].isoformat(),
        end=calendar.sessions[-1].isoformat(),
        cost_cfg=CostConfig(),
        data_session=_session(calendar.sessions[0], calendar.sessions[-1]),
    )


def test_nested_grid_requires_strategy_declared_timing_before_data_read(monkeypatch) -> None:
    called = False

    def forbidden(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("calendar must not be read")

    monkeypatch.setattr("src.optimization.nested_opt.load_sealed_market_calendar", forbidden)
    calendar = _calendar()
    with pytest.raises(WalkForwardDesignError, match="temporal_contract"):
        optimize_nested_grid(
            _spec(),
            _context(calendar),
            grid={"x": [1, 2]},
            objective="sharpe",
            train_sessions=6,
            validation_sessions=3,
            oos_sessions=2,
            expanding_train=True,
        )
    assert called is False


def test_nested_grid_uses_sealed_calendar_selects_then_stitches_oos(monkeypatch) -> None:
    calendar = _calendar()
    context = _context(calendar)
    calls: list[tuple[int, tuple[pd.Timestamp, ...]]] = []
    monkeypatch.setattr(
        "src.optimization.nested_opt.load_sealed_market_calendar",
        lambda *_args, **_kwargs: calendar,
    )
    monkeypatch.setattr("src.optimization.nested_opt._build_exchange", lambda *_args: object())

    def fake_run(_spec, params, _context, _exchange, sessions):
        calls.append((params["x"], sessions))
        value = 0.01 if params["x"] == 2 else -0.01
        return ExactSessionBacktest(
            metrics={"sharpe": float(params["x"])},
            returns=pd.Series(value, index=sessions),
        )

    monkeypatch.setattr("src.optimization.nested_opt._run_exact_sessions", fake_run)
    result = optimize_nested_grid(
        _spec(contract=_contract()),
        context,
        grid={"x": [1, 2]},
        objective="sharpe",
        train_sessions=6,
        validation_sessions=3,
        oos_sessions=2,
        expanding_train=True,
    )

    assert result.calendar.calendar_hash == calendar.calendar_hash
    assert result.schedule.scoring_start == pd.Timestamp(context.start)
    assert result.schedule.folds[0].train_warmup == tuple(pd.to_datetime(calendar.sessions[:3]))
    assert all(
        result.candidates[fold.selected_candidate_id]["x"] == 2 for fold in result.evaluation.folds
    )
    expected_oos = tuple(session for fold in result.schedule.folds for session in fold.oos)
    assert tuple(result.evaluation.stitched_oos_returns.index) == expected_oos
    assert (result.evaluation.stitched_oos_returns == 0.01).all()
    assert all(
        set(sessions).isdisjoint(fold.oos)
        for fold in result.schedule.folds
        for _x, sessions in calls
        if sessions in (fold.train, fold.validation)
    )
    assert result.to_dict()["promotion_allowed"] is False


def test_nested_grid_registry_binds_schedule_candidates_and_oos(
    monkeypatch,
    tmp_path: Path,
) -> None:
    calendar = _calendar()
    context = _context(calendar)
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    monkeypatch.setattr(
        "src.optimization.nested_opt.load_sealed_market_calendar",
        lambda *_args, **_kwargs: calendar,
    )
    monkeypatch.setattr("src.optimization.nested_opt._build_exchange", lambda *_args: object())
    monkeypatch.setattr(
        "src.optimization.nested_opt._run_exact_sessions",
        lambda _spec, params, _context, _exchange, sessions: ExactSessionBacktest(
            metrics={"sharpe": float(params["x"])},
            returns=pd.Series(0.005, index=sessions),
        ),
    )

    result = optimize_nested_grid(
        _spec(contract=_contract()),
        context,
        grid={"x": [1, 2]},
        objective="sharpe",
        train_sessions=6,
        validation_sessions=3,
        oos_sessions=2,
        expanding_train=False,
        experiment_registry=registry,
        experiment_context={"run_id": "nested-run"},
    )

    assert result.family_id is not None
    family = next(item for item in registry.families() if item.family_id == result.family_id)
    assert family.definition["schedule"]["schedule_hash"] == result.schedule.schedule_hash
    attempts = registry.attempts(result.family_id)
    assert len(attempts) == len(result.schedule.folds) * 8
    assert any(event.stage.endswith(".oos") for event in attempts)
    assert registry.verify() == len(attempts) + 1


def test_exact_session_runner_rejects_any_calendar_mismatch(monkeypatch) -> None:
    sessions = tuple(pd.to_datetime(["2024-01-02", "2024-01-04"]))
    fake_result = SimpleNamespace(
        daily=pd.DataFrame(
            {"nav": [1_000_000.0]},
            index=pd.to_datetime(["2024-01-02"]),
        ),
        trades=[],
        n_trades=0,
        n_days=1,
    )

    class FakeRunner:
        def __init__(self, **_kwargs):
            pass

        def run(self):
            return fake_result

    monkeypatch.setattr("src.optimization.nested_opt.DailyBacktestRunner", FakeRunner)
    calendar = _calendar()
    with pytest.raises(WalkForwardDesignError, match="索引与授权交易日 mask 不一致"):
        _run_exact_sessions(
            _spec(contract=_contract()),
            {"x": 1},
            _context(calendar),
            object(),
            sessions,
        )
