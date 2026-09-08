"""Backtest adapters for the unified M6 bounded optimization orchestrator."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from src.backtest.runner import DailyBacktestRunner, Strategy
from src.backtest.signals import ClassStrategy, ExprStrategy, FuncStrategy
from src.data_layer.benchmark import SealedBenchmarkSeries
from src.evaluation.evidence import strategy_identity
from src.evaluation.metrics import compute_metrics
from src.experiments import ExperimentRegistry
from src.optimization.orchestrator import (
    CandidateEvaluation,
    ControlCallback,
    HumanControlDecision,
    MetricConstraint,
    MetricObjective,
    OptimizationBudget,
    OptimizationCandidate,
    OptimizationContractError,
    OptimizationResult,
    OptimizationRunContract,
    ParameterRelation,
    run_bounded_optimization,
)
from src.optimization.param_opt import (
    BacktestContext,
    Categorical,
    FloatRange,
    IntRange,
    StrategySpec,
)
from src.strategy_factory.artifact import StrategyArtifact, validate_strategy_parameters
from src.strategy_factory.validator import get_strategy_class_name

StrategyFactory = Callable[[], Strategy]
CurveTraceSink = Callable[[str, str, Mapping[str, object]], None]


@dataclass(frozen=True, slots=True)
class UnifiedStrategyCandidate:
    """A public immutable identity paired with a trusted local factory."""

    candidate: OptimizationCandidate
    strategy_factory: StrategyFactory = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, OptimizationCandidate):
            raise TypeError("candidate 必须是 OptimizationCandidate")
        if not callable(self.strategy_factory):
            raise TypeError("strategy_factory 必须可调用")


def _parameter_strategy_factory(
    spec: StrategySpec,
    parameters: Mapping[str, object],
) -> StrategyFactory:
    selected = dict(parameters)

    def factory() -> Strategy:
        return spec.strategy_cls(**selected, **spec.fixed_params)

    return factory


def _validate_grid_value(name: str, value: object, constraint: object) -> None:
    if isinstance(constraint, IntRange):
        if isinstance(value, bool) or not isinstance(value, int):
            raise OptimizationContractError(f"grid.{name} 必须是 int")
        if not constraint.low <= value <= constraint.high:
            raise OptimizationContractError(f"grid.{name} 越出搜索空间")
        return
    if isinstance(constraint, FloatRange):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise OptimizationContractError(f"grid.{name} 必须是数值")
        if not math.isfinite(float(value)) or not constraint.low <= float(value) <= constraint.high:
            raise OptimizationContractError(f"grid.{name} 越出搜索空间")
        return
    if isinstance(constraint, Categorical):
        if value not in constraint.choices:
            raise OptimizationContractError(f"grid.{name} 不在搜索空间")
        return
    raise OptimizationContractError(f"grid.{name} 搜索空间类型非法")


def build_parameter_grid_candidates(
    spec: StrategySpec,
    grid: Mapping[str, Sequence[object]],
    *,
    max_candidates: int,
) -> tuple[UnifiedStrategyCandidate, ...]:
    """Expand an explicit finite grid within a caller-declared work budget."""
    if not isinstance(spec, StrategySpec):
        raise TypeError("spec 必须是 StrategySpec")
    if (
        isinstance(max_candidates, bool)
        or not isinstance(max_candidates, int)
        or max_candidates < 1
    ):
        raise OptimizationContractError("max_candidates 必须是正整数")
    if set(grid) != set(spec.space):
        raise OptimizationContractError("grid 必须精确覆盖 StrategySpec.space")
    names = tuple(sorted(spec.space))
    values: list[tuple[object, ...]] = []
    for name in names:
        raw = grid[name]
        if isinstance(raw, (str, bytes)):
            raise OptimizationContractError(f"grid.{name} 必须是序列")
        items = tuple(raw)
        if not items:
            raise OptimizationContractError(f"grid.{name} 不得为空")
        for item in items:
            _validate_grid_value(name, item, spec.space[name])
        encoded = [repr(item) for item in items]
        if len(encoded) != len(set(encoded)):
            raise OptimizationContractError(f"grid.{name} 不得重复")
        values.append(items)

    combination_count = math.prod(len(items) for items in values)
    if combination_count > max_candidates:
        raise OptimizationContractError(
            f"参数网格需要 {combination_count} 个候选，" f"超过 max_candidates={max_candidates}"
        )

    strategy = strategy_identity(spec.strategy_cls, registry_name=spec.name)
    result: list[UnifiedStrategyCandidate] = []
    for combination in itertools.product(*values):
        parameters = dict(zip(names, combination, strict=True))
        candidate = OptimizationCandidate(
            kind="parameters",
            payload={
                "parameters": parameters,
                "strategy": strategy,
                "fixed_params": spec.fixed_params,
            },
        )

        result.append(
            UnifiedStrategyCandidate(
                candidate,
                _parameter_strategy_factory(spec, parameters),
            )
        )
    if len({item.candidate.candidate_id for item in result}) != len(result):
        raise OptimizationContractError("grid 产生重复候选")
    return tuple(result)


def _strategy_from_artifact(
    artifact: StrategyArtifact,
    parameters: Mapping[str, object],
) -> Strategy:
    selected = validate_strategy_parameters(artifact, parameters)
    contract = artifact.contract
    if artifact.form == "expr":
        strategy = ExprStrategy(
            artifact.code,
            top_n=contract.selection_count,
            rebalance_every_sessions=contract.rebalance_every_sessions,
        )
    elif artifact.form == "func":
        strategy = FuncStrategy(
            artifact.code,
            top_n=contract.selection_count,
            rebalance_every_sessions=contract.rebalance_every_sessions,
        )
    else:
        strategy = ClassStrategy(
            artifact.code,
            class_name=get_strategy_class_name(artifact.code),
            rebalance_every_sessions=contract.rebalance_every_sessions,
            selection_count=contract.selection_count,
            constructor_params=selected,
        )
    # M6/M7 must retain the same input boundary as the single-artifact adapter.
    # Without this identity _artifact_history_view returns the entire history.
    strategy.strategy_artifact = artifact
    strategy.strategy_parameters = selected
    return strategy


def _artifact_strategy_factory(
    artifact: StrategyArtifact,
    parameters: Mapping[str, object],
) -> StrategyFactory:
    selected = dict(parameters)

    def factory() -> Strategy:
        return _strategy_from_artifact(artifact, selected)

    return factory


def build_artifact_candidates(
    artifacts: Sequence[StrategyArtifact],
    *,
    parameter_sets: Mapping[str, Sequence[Mapping[str, object]]] | None = None,
) -> tuple[UnifiedStrategyCandidate, ...]:
    """Build code or linked code/parameter candidates from frozen artifacts."""
    supplied_sets = dict(parameter_sets or {})
    artifact_ids = [artifact.artifact_hash for artifact in artifacts]
    if len(artifact_ids) != len(set(artifact_ids)):
        raise OptimizationContractError("artifacts 不得重复")
    if set(supplied_sets) - set(artifact_ids):
        raise OptimizationContractError("parameter_sets 引用了未知 artifact")
    result: list[UnifiedStrategyCandidate] = []
    for artifact in artifacts:
        if not isinstance(artifact, StrategyArtifact):
            raise TypeError("artifacts 必须全部是 StrategyArtifact")
        has_parameters = bool(artifact.contract.parameter_constraints)
        raw_sets = supplied_sets.get(artifact.artifact_hash)
        if has_parameters and raw_sets is None:
            raise OptimizationContractError(
                "带参数 StrategyArtifact 必须显式提供 parameter_sets；平台不猜默认值"
            )
        if not has_parameters and raw_sets not in (None, (), []):
            raise OptimizationContractError("无参数 StrategyArtifact 不接受 parameter_sets")
        selected_sets = tuple(raw_sets or ({},))
        if not selected_sets:
            raise OptimizationContractError("parameter_sets 不得为空")
        for raw_parameters in selected_sets:
            parameters = validate_strategy_parameters(artifact, raw_parameters)
            kind = "code_parameters" if parameters else "code"
            payload: dict[str, object] = {
                "artifact_hash": artifact.artifact_hash,
                "artifact": artifact.to_dict(),
            }
            if parameters:
                payload["parameters"] = parameters
            candidate = OptimizationCandidate(kind=kind, payload=payload)

            result.append(
                UnifiedStrategyCandidate(
                    candidate,
                    _artifact_strategy_factory(artifact, parameters),
                )
            )
    if len({item.candidate.candidate_id for item in result}) != len(result):
        raise OptimizationContractError("artifacts/parameter_sets 产生重复候选")
    return tuple(result)


def _run_strategy_slice(
    strategy: Strategy,
    context: BacktestContext,
    *,
    start: str,
    end: str,
    benchmark: SealedBenchmarkSeries,
    trace_sink: Callable[[Mapping[str, object]], None] | None = None,
) -> dict[str, float]:
    runner = DailyBacktestRunner(
        exchange=context.exchange,
        strategy=strategy,
        init_cash=context.init_cash,
        cost_cfg=context.cost_cfg,
        start_date=start,
        end_date=end,
        use_adjusted_signal_prices=context.signal_price == "adjusted",
        corporate_action_mode=context.corporate_actions,  # type: ignore[arg-type]
        max_stale_mark_sessions=context.max_stale_mark_sessions,
        point_in_time_universe=context.point_in_time_universe,
    )
    result = runner.run()
    if result.daily.empty or len(result.daily) < 2:
        raise RuntimeError("候选回测没有足够交易日")
    benchmark_levels = benchmark.close_series()
    result_dates = pd.DatetimeIndex(result.daily.index)
    benchmark_dates = pd.DatetimeIndex(benchmark_levels.index)
    if result_dates.tz is not None:
        result_dates = result_dates.tz_convert(None)
    if benchmark_dates.tz is not None:
        benchmark_dates = benchmark_dates.tz_convert(None)
    result_dates = result_dates.normalize()
    benchmark_dates = benchmark_dates.normalize()
    benchmark_levels.index = benchmark_dates
    missing = result_dates.difference(benchmark_dates)
    if not missing.empty:
        raise RuntimeError(
            "benchmark 缺少候选回测交易日: "
            + ", ".join(item.strftime("%Y-%m-%d") for item in missing[:5])
        )
    selected_benchmark = benchmark_levels.reindex(result_dates)
    selected_benchmark.index = result.daily.index
    report = compute_metrics(
        result.daily["nav"],
        trades=result.trades,
        benchmark=selected_benchmark,
    )
    metrics = {
        **{name: float(value) for name, value in report.to_dict().items()},
        "n_trades": float(result.n_trades),
        "n_days": float(result.n_days),
    }
    if trace_sink is not None:
        portfolio = result.daily["nav"].astype(float)
        portfolio_base = float(portfolio.iloc[0])
        benchmark_base = float(selected_benchmark.iloc[0])
        if (
            not math.isfinite(portfolio_base)
            or not math.isfinite(benchmark_base)
            or portfolio_base == 0
            or benchmark_base == 0
        ):
            raise RuntimeError("候选或基准曲线无法归一化")
        normalized_portfolio = portfolio / portfolio_base
        normalized_benchmark = selected_benchmark.astype(float) / benchmark_base
        if not all(math.isfinite(float(value)) for value in normalized_portfolio):
            raise RuntimeError("候选净值曲线含非有限值")
        if not all(math.isfinite(float(value)) for value in normalized_benchmark):
            raise RuntimeError("基准净值曲线含非有限值")
        trace_sink(
            {
                "schema_version": "quantfactory.m6-curve-trace.v1",
                "start": start,
                "end": end,
                "dates": [item.strftime("%Y-%m-%d") for item in result_dates],
                "portfolio_nav": [float(value) for value in normalized_portfolio],
                "benchmark_nav": [float(value) for value in normalized_benchmark],
                "n_trades": result.n_trades,
                "n_days": result.n_days,
            }
        )
    return metrics


def run_strategy_family_optimization(
    *,
    candidates: Sequence[UnifiedStrategyCandidate],
    context: BacktestContext,
    run_contract: OptimizationRunContract,
    objective: MetricObjective,
    constraints: Sequence[MetricConstraint],
    parameter_relations: Sequence[ParameterRelation],
    budget: OptimizationBudget,
    benchmark: SealedBenchmarkSeries,
    experiment_registry: ExperimentRegistry,
    experiment_context: Mapping[str, Any] | object | None = None,
    campaign_revision_hash: str | None = None,
    control: ControlCallback | None = None,
    trace_sink: CurveTraceSink | None = None,
) -> OptimizationResult:
    """Run parameter and AI-code candidates through one selection implementation."""
    if not isinstance(context, BacktestContext):
        raise TypeError("context 必须是 BacktestContext")
    if context.data_session is None:
        raise OptimizationContractError("M6 需要 sealed DEV data_session")
    if campaign_revision_hash is not None:
        from src.optimization.campaign_binding import optimization_universe_identity

        universe = optimization_universe_identity(context.pool, context.point_in_time_universe)
        if (
            run_contract.to_dict()["strategy_family"].get("universe") != universe
            or sorted(context.exchange.codes) != universe["members"]
            or not set(context.exchange.quote.get_all_stock()) <= set(universe["members"])
        ):
            raise OptimizationContractError("campaign universe 与实际 exchange instruments 不一致")
    if not isinstance(benchmark, SealedBenchmarkSeries):
        raise OptimizationContractError("M6 需要 manifest-verified sealed benchmark")
    session_manifest_hash = context.data_session.raw_permit.snapshot_manifest_hash
    if (
        session_manifest_hash is None
        or benchmark.snapshot_id != context.data_session.context.snapshot_id
        or benchmark.manifest_hash != session_manifest_hash
        or benchmark.authorized_window != context.data_session.window
    ):
        raise OptimizationContractError("benchmark 与回测 data session 身份不一致")
    if dict(run_contract.benchmark) != benchmark.optimization_identity():
        raise OptimizationContractError("run_contract.benchmark 与已核验基准不一致")
    expected_cost = asdict(context.cost_cfg)
    if run_contract.cost_config != expected_cost:
        raise OptimizationContractError("run_contract.cost_config 与回测上下文不一致")
    execution_policy = run_contract.strategy_family.get("execution_policy")
    if isinstance(execution_policy, Mapping) and "init_cash" in execution_policy:
        bound_cash = execution_policy["init_cash"]
        if isinstance(bound_cash, bool) or not isinstance(bound_cash, (int, float)):
            raise OptimizationContractError("execution_policy.init_cash 必须是数值")
        if not math.isclose(float(bound_cash), context.init_cash, rel_tol=0.0, abs_tol=0.0):
            raise OptimizationContractError("run_contract.init_cash 与回测上下文不一致")
    if run_contract.train_window.start.isoformat() < context.start:
        raise OptimizationContractError("train window 早于回测上下文")
    if run_contract.validation_window.end.isoformat() > context.end:
        raise OptimizationContractError("validation window 晚于回测上下文")
    definitions = tuple(candidates)
    if not definitions:
        raise OptimizationContractError("统一策略候选不得为空")
    factories = {item.candidate.candidate_id: item.strategy_factory for item in definitions}
    if len(factories) != len(definitions):
        raise OptimizationContractError("统一策略候选不得重复")

    def evaluate(request) -> CandidateEvaluation:
        factory = factories[request.candidate.candidate_id]
        candidate_id = request.candidate.candidate_id
        train_kwargs: dict[str, object] = {
            "start": request.contract.train_window.start.isoformat(),
            "end": request.contract.train_window.end.isoformat(),
            "benchmark": benchmark,
        }
        validation_kwargs: dict[str, object] = {
            "start": request.contract.validation_window.start.isoformat(),
            "end": request.contract.validation_window.end.isoformat(),
            "benchmark": benchmark,
        }
        if trace_sink is not None:
            train_kwargs["trace_sink"] = lambda trace: trace_sink(candidate_id, "train", trace)
            validation_kwargs["trace_sink"] = lambda trace: trace_sink(
                candidate_id, "validation", trace
            )
        train = _run_strategy_slice(factory(), context, **train_kwargs)  # type: ignore[arg-type]
        validation = _run_strategy_slice(
            factory(), context, **validation_kwargs  # type: ignore[arg-type]
        )
        return CandidateEvaluation(train_metrics=train, validation_metrics=validation)

    return run_bounded_optimization(
        candidates=[item.candidate for item in definitions],
        evaluator=evaluate,
        data_session=context.data_session,
        run_contract=run_contract,
        objective=objective,
        constraints=constraints,
        parameter_relations=parameter_relations,
        budget=budget,
        experiment_registry=experiment_registry,
        experiment_context=experiment_context,
        campaign_revision_hash=campaign_revision_hash,
        control=control,
    )


__all__ = [
    "HumanControlDecision",
    "UnifiedStrategyCandidate",
    "build_artifact_candidates",
    "build_parameter_grid_candidates",
    "run_strategy_family_optimization",
]
