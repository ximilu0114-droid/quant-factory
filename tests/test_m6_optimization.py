from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.backtest.costs import CostConfig
from src.backtest.runner import Strategy
from src.data_access import AccessPurpose, DataPlane, DateWindow, DevDataSession, RunDataContext
from src.data_layer.benchmark import BenchmarkLevelObservation, SealedBenchmarkSeries
from src.experiments import ExperimentRegistry
from src.optimization import (
    MetricConstraint,
    MetricObjective,
    OptimizationBudget,
    OptimizationContractError,
    OptimizationRunContract,
    ParameterRelation,
    build_artifact_candidates,
    build_parameter_grid_candidates,
    freeze_optimization_candidate,
    optimization_result_from_dict,
    run_strategy_family_optimization,
)
from src.optimization.param_opt import BacktestContext, IntRange, StrategySpec
from src.strategy_factory.artifact import build_strategy_artifact

SHA_A = "a" * 64
SHA_B = "b" * 64


class ParameterStrategy(Strategy):
    def __init__(self, short_window: int, long_window: int) -> None:
        self.short_window = short_window
        self.long_window = long_window

    def generate_target(self, trade_date, current_holdings, history, cash):
        return {}


def _session(monkeypatch, tmp_path: Path) -> DevDataSession:
    session = object.__new__(DevDataSession)
    object.__setattr__(
        session,
        "context",
        RunDataContext(
            run_id="m6-adapter-run",
            actor="pytest",
            protocol_hash=SHA_A,
            snapshot_id="sealed-dev",
            plane=DataPlane.DEV,
            purpose=AccessPurpose.DEMO,
        ),
    )
    object.__setattr__(session, "window", DateWindow("2024-01-02", "2024-12-31"))
    object.__setattr__(session, "raw_permit", SimpleNamespace(snapshot_manifest_hash=SHA_B))
    object.__setattr__(session, "qlib_permit", SimpleNamespace(snapshot_manifest_hash=SHA_B))
    monkeypatch.setattr(DevDataSession, "raw_root", lambda _self: tmp_path / "raw")
    monkeypatch.setattr(DevDataSession, "qlib_root", lambda _self: tmp_path / "qlib")
    return session


def _context(monkeypatch, tmp_path: Path) -> BacktestContext:
    context = object.__new__(BacktestContext)
    context.pool = ["000001.SZ"]
    context.start = "2024-01-02"
    context.end = "2024-09-30"
    context.warmup_days = 20
    context.cost_cfg = CostConfig()
    context.data_session = _session(monkeypatch, tmp_path)
    context.point_in_time_universe = None
    context.exchange = object()
    context.train_end = "2024-06-28"
    context.valid_end = "2024-09-30"
    context.signal_price = "adjusted"
    context.corporate_actions = "none"
    context.unknown_st_policy = "assume_non_st"
    context.max_stale_mark_sessions = 20
    context.init_cash = 1_000_000.0
    return context


def _benchmark(context: BacktestContext) -> SealedBenchmarkSeries:
    return SealedBenchmarkSeries(
        snapshot_id=context.data_session.context.snapshot_id,
        manifest_hash=context.data_session.raw_permit.snapshot_manifest_hash,
        authorized_window=context.data_session.window,
        index_code="000300.SH",
        observations=(
            BenchmarkLevelObservation(date(2024, 1, 2), 100.0, 99.0),
            BenchmarkLevelObservation(date(2024, 1, 3), 101.0, 100.0),
            BenchmarkLevelObservation(date(2024, 1, 4), 100.5, 101.0),
        ),
        first_available_at=datetime(2024, 1, 3, tzinfo=UTC),
        last_available_at=datetime(2024, 1, 3, tzinfo=UTC),
        series_hash=SHA_A,
    )


def _run_contract(
    context: BacktestContext,
    benchmark: SealedBenchmarkSeries,
) -> OptimizationRunContract:
    return OptimizationRunContract(
        train_window=DateWindow("2024-01-02", "2024-06-28"),
        validation_window=DateWindow("2024-07-01", "2024-09-30"),
        cost_config=asdict(context.cost_cfg),
        benchmark=benchmark.optimization_identity(),
        strategy_family={"name": "mixed-m6-family", "definition_hash": SHA_B},
        seed=42,
    )


def _budget() -> OptimizationBudget:
    return OptimizationBudget(
        max_candidates=10,
        max_failures=3,
        max_wallclock_seconds=60,
        max_family_size=10,
        early_stop_patience=None,
    )


def _func_artifact():
    response = json.dumps(
        {
            "schema_version": 1,
            "form": "func",
            "code": "def factor_func(df):\n    return df['$close'].pct_change(periods=1)",
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": 1,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 1,
                "max_holding_sessions": None,
                "selection_count": 1,
                "parameter_constraints": {},
            },
        }
    )
    return build_strategy_artifact(
        response,
        expected_form="func",
        backend="minimax",
        model="MiniMax-M3",
        prompt="frozen",
        selection_limit=1,
    )


def _class_artifact():
    response = json.dumps(
        {
            "schema_version": 1,
            "form": "class",
            "code": (
                "class Generated(Strategy):\n"
                "    def __init__(self, lookback=2):\n"
                "        self.lookback = lookback\n"
                "    def generate_target(self, trade_date, current_holdings, history, cash):\n"
                "        _ = history['$close'].iloc[-self.lookback]\n"
                "        return {}\n"
            ),
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": 5,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 1,
                "max_holding_sessions": None,
                "selection_count": 1,
                "parameter_constraints": {
                    "lookback": {"type": "integer", "minimum": 1, "maximum": 5}
                },
            },
        }
    )
    return build_strategy_artifact(
        response,
        expected_form="class",
        backend="minimax",
        model="MiniMax-M3",
        prompt="frozen",
        selection_limit=1,
    )


def test_explicit_parameter_grid_builds_all_and_only_declared_candidates() -> None:
    spec = StrategySpec(
        name="parameter",
        strategy_cls=ParameterStrategy,
        space={"short_window": IntRange(2, 5), "long_window": IntRange(10, 20)},
    )
    candidates = build_parameter_grid_candidates(
        spec,
        {"short_window": [2, 5], "long_window": [10, 20]},
        max_candidates=4,
    )

    assert len(candidates) == 4
    assert {
        (item.candidate.parameters["short_window"], item.candidate.parameters["long_window"])
        for item in candidates
    } == {(2, 10), (2, 20), (5, 10), (5, 20)}
    assert all(isinstance(item.strategy_factory(), ParameterStrategy) for item in candidates)


def test_parameter_grid_rejects_budget_before_expansion(monkeypatch) -> None:
    spec = StrategySpec(
        name="parameter",
        strategy_cls=ParameterStrategy,
        space={"short_window": IntRange(1, 100), "long_window": IntRange(1, 100)},
    )

    def forbidden_product(*_args, **_kwargs):
        raise AssertionError("超预算网格不应开始展开")

    monkeypatch.setattr("src.optimization.m6.itertools.product", forbidden_product)
    with pytest.raises(OptimizationContractError, match="10000.*max_candidates=64"):
        build_parameter_grid_candidates(
            spec,
            {
                "short_window": list(range(1, 101)),
                "long_window": list(range(1, 101)),
            },
            max_candidates=64,
        )


def test_parameter_grid_requires_explicit_positive_work_budget() -> None:
    spec = StrategySpec(
        name="parameter",
        strategy_cls=ParameterStrategy,
        space={"short_window": IntRange(1, 2), "long_window": IntRange(3, 4)},
    )
    with pytest.raises(OptimizationContractError, match="max_candidates"):
        build_parameter_grid_candidates(
            spec,
            {"short_window": [1], "long_window": [3]},
            max_candidates=0,
        )


def test_artifact_candidates_require_explicit_parameter_values() -> None:
    artifact = _class_artifact()
    with pytest.raises(OptimizationContractError, match="显式提供"):
        build_artifact_candidates([artifact])
    with pytest.raises(Exception, match="越出边界"):
        build_artifact_candidates(
            [artifact],
            parameter_sets={artifact.artifact_hash: [{"lookback": 6}]},
        )

    candidates = build_artifact_candidates(
        [artifact],
        parameter_sets={artifact.artifact_hash: [{"lookback": 1}, {"lookback": 5}]},
    )
    assert len(candidates) == 2
    assert {item.candidate.parameters["lookback"] for item in candidates} == {1, 5}
    assert all(item.candidate.kind.value == "code_parameters" for item in candidates)


def test_parameter_and_ai_code_share_one_selection_and_registry(
    monkeypatch, tmp_path: Path
) -> None:
    from src.optimization import m6

    context = _context(monkeypatch, tmp_path)
    benchmark = _benchmark(context)
    parameter_spec = StrategySpec(
        name="parameter",
        strategy_cls=ParameterStrategy,
        space={"short_window": IntRange(2, 5), "long_window": IntRange(10, 20)},
    )
    parameter_candidates = build_parameter_grid_candidates(
        parameter_spec,
        {"short_window": [2], "long_window": [10]},
        max_candidates=1,
    )
    artifact_candidates = build_artifact_candidates([_func_artifact()])
    seen: list[tuple[str, str, str]] = []

    def fake_slice(strategy, _context, *, start, end, benchmark):
        assert benchmark is not None
        seen.append((type(strategy).__name__, start, end))
        score = 2.0 if type(strategy).__name__ == "FuncStrategy" else 1.0
        return {"score": score, "drawdown": -0.10, "turnover": 1.0}

    monkeypatch.setattr(m6, "_run_strategy_slice", fake_slice)
    registry = ExperimentRegistry(tmp_path / "m6.sqlite3")
    result = run_strategy_family_optimization(
        candidates=parameter_candidates + artifact_candidates,
        context=context,
        run_contract=_run_contract(context, benchmark),
        objective=MetricObjective("score", "maximize"),
        constraints=(
            MetricConstraint("drawdown", ">=", -0.20),
            MetricConstraint("turnover", "<=", 2.0),
        ),
        parameter_relations=(),
        budget=_budget(),
        benchmark=benchmark,
        experiment_registry=registry,
    )

    assert result.recommended_candidate_id == artifact_candidates[0].candidate.candidate_id
    assert {entry[0] for entry in seen} == {"ParameterStrategy", "FuncStrategy"}
    assert all(
        entry[1:] in {("2024-01-02", "2024-06-28"), ("2024-07-01", "2024-09-30")} for entry in seen
    )
    assert registry.candidate_count(result.family_id) == 2
    assert optimization_result_from_dict(result.to_dict()).result_hash == result.result_hash
    tampered = result.to_dict()
    tampered["stopped_reason"] = "tampered"
    with pytest.raises(OptimizationContractError, match="result_hash"):
        optimization_result_from_dict(tampered)
    assert {item.candidate.kind.value for item in parameter_candidates + artifact_candidates} == {
        "parameters",
        "code",
    }


def test_adapter_enforces_cost_identity_and_parameter_relation(monkeypatch, tmp_path: Path) -> None:
    from src.optimization import m6

    context = _context(monkeypatch, tmp_path)
    benchmark = _benchmark(context)
    spec = StrategySpec(
        name="parameter",
        strategy_cls=ParameterStrategy,
        space={"short_window": IntRange(2, 20), "long_window": IntRange(10, 20)},
    )
    candidates = build_parameter_grid_candidates(
        spec,
        {"short_window": [20], "long_window": [10]},
        max_candidates=1,
    )
    monkeypatch.setattr(
        m6,
        "_run_strategy_slice",
        lambda *_args, **_kwargs: {"score": 1.0},
    )
    result = run_strategy_family_optimization(
        candidates=candidates,
        context=context,
        run_contract=_run_contract(context, benchmark),
        objective=MetricObjective("score", "maximize"),
        constraints=(),
        parameter_relations=(ParameterRelation("short_window", "<", "long_window"),),
        budget=_budget(),
        benchmark=benchmark,
        experiment_registry=ExperimentRegistry(tmp_path / "relations.sqlite3"),
    )
    assert result.recommended_candidate_id is None
    assert result.outcomes[0].reason_code == "parameter_relation_failed"

    wrong = OptimizationRunContract(
        train_window=DateWindow("2024-01-02", "2024-06-28"),
        validation_window=DateWindow("2024-07-01", "2024-09-30"),
        cost_config={"different": True},
        benchmark=benchmark.optimization_identity(),
        strategy_family={"name": "x"},
        seed=42,
    )
    with pytest.raises(OptimizationContractError, match="cost_config"):
        run_strategy_family_optimization(
            candidates=candidates,
            context=context,
            run_contract=wrong,
            objective=MetricObjective("score", "maximize"),
            constraints=(),
            parameter_relations=(),
            budget=_budget(),
            benchmark=benchmark,
            experiment_registry=ExperimentRegistry(tmp_path / "wrong-cost.sqlite3"),
        )


def test_slice_metrics_use_the_manifest_bound_benchmark(monkeypatch, tmp_path: Path) -> None:
    from src.optimization import m6

    context = _context(monkeypatch, tmp_path)
    context.init_cash = 250_000.0
    benchmark = _benchmark(context)
    daily = pd.DataFrame(
        {"nav": [1_000_000.0, 1_020_000.0, 1_010_000.0]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    )
    backtest_result = SimpleNamespace(
        daily=daily,
        trades=[],
        n_trades=0,
        n_days=3,
    )

    runner_kwargs = {}

    class FakeRunner:
        def __init__(self, **kwargs) -> None:
            runner_kwargs.update(kwargs)

        def run(self):
            return backtest_result

    monkeypatch.setattr(m6, "DailyBacktestRunner", FakeRunner)
    traces: list[dict[str, object]] = []
    metrics = m6._run_strategy_slice(
        ParameterStrategy(2, 10),
        context,
        start="2024-01-02",
        end="2024-01-04",
        benchmark=benchmark,
        trace_sink=lambda trace: traces.append(dict(trace)),
    )

    assert math.isfinite(metrics["beta"])
    assert math.isfinite(metrics["information_ratio"])
    assert runner_kwargs["init_cash"] == 250_000.0
    assert traces == [
        {
            "schema_version": "quantfactory.m6-curve-trace.v1",
            "start": "2024-01-02",
            "end": "2024-01-04",
            "dates": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "portfolio_nav": [1.0, 1.02, 1.01],
            "benchmark_nav": [1.0, 1.01, 1.005],
            "n_trades": 0,
            "n_days": 3,
        }
    ]


def test_legacy_result_cannot_use_freeze_api(tmp_path: Path) -> None:
    with pytest.raises(OptimizationContractError, match="只有统一 M6"):
        freeze_optimization_candidate(
            SimpleNamespace(status="candidate_recommended"),
            candidate_id=SHA_A,
            approved_by="owner",
            approval_reference="approval",
            experiment_registry=ExperimentRegistry(tmp_path / "legacy.sqlite3"),
            experiment_context={"run_id": "legacy"},
        )
