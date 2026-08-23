"""Sealed-data nested grid optimization with stitched out-of-sample returns."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner
from src.data_access import DevDataSession
from src.data_layer.index_universe import PointInTimeIndexUniverse
from src.data_layer.market_calendar import SealedMarketCalendar, load_sealed_market_calendar
from src.evaluation.evidence import normalize_metric_mapping, strategy_identity
from src.evaluation.metrics import compute_metrics
from src.experiments import (
    ExperimentRegistry,
    NestedWalkForwardResult,
    NestedWalkForwardSchedule,
    WalkForwardDesignError,
    build_nested_walk_forward_schedule,
    evaluate_nested_walk_forward,
)
from src.optimization.param_opt import (
    Categorical,
    FloatRange,
    IntRange,
    Objective,
    StrategySpec,
)


@dataclass(frozen=True, slots=True)
class NestedOptimizationContext:
    """Run settings that do not choose strategy timing or search parameters."""

    pool: tuple[str, ...]
    start: str
    end: str
    cost_cfg: CostConfig
    data_session: DevDataSession
    signal_price: str = "adjusted"
    corporate_actions: str = "strict"
    unknown_st_policy: str = "block"
    max_stale_mark_sessions: int = 20
    point_in_time_universe: PointInTimeIndexUniverse | None = None
    init_cash: float = 1_000_000.0

    def __post_init__(self) -> None:
        if not self.pool or any(not isinstance(code, str) or not code for code in self.pool):
            raise ValueError("pool 必须包含非空证券代码")
        if len(set(self.pool)) != len(self.pool):
            raise ValueError("pool 不得重复")
        if pd.Timestamp(self.start) > pd.Timestamp(self.end):
            raise ValueError("start 不能晚于 end")
        if not isinstance(self.data_session, DevDataSession):
            raise TypeError("nested optimization 需要显式 DevDataSession")
        if self.signal_price != "adjusted":
            raise ValueError("nested optimization 当前只认证 adjusted signal price")
        if self.corporate_actions not in ("factor_receivable", "strict", "none"):
            raise ValueError("未知 corporate_actions")
        if self.max_stale_mark_sessions < 0:
            raise ValueError("max_stale_mark_sessions 不得为负数")
        if not math.isfinite(self.init_cash) or self.init_cash <= 0:
            raise ValueError("init_cash 必须是有限正数")


@dataclass(frozen=True, slots=True)
class ExactSessionBacktest:
    """One fresh-portfolio evaluation over an exact contiguous session mask."""

    metrics: Mapping[str, float]
    returns: pd.Series


@dataclass(frozen=True, slots=True)
class NestedGridOptimizationResult:
    """Replayable nested selection and the only valid stitched OOS result."""

    calendar: SealedMarketCalendar
    schedule: NestedWalkForwardSchedule
    candidates: Mapping[str, Mapping[str, Any]]
    evaluation: NestedWalkForwardResult
    objective: Objective
    family_id: str | None

    def to_dict(self) -> dict[str, object]:
        metrics = normalize_metric_mapping(self.evaluation.stitched_metrics.to_dict())
        return {
            "schema_version": "quantfactory.nested-grid-result.v1",
            "calendar": self.calendar.to_dict(),
            "schedule": self.schedule.to_dict(),
            "candidates": {
                candidate_id: dict(params)
                for candidate_id, params in sorted(self.candidates.items())
            },
            "folds": [
                {
                    "fold_index": fold.fold_index,
                    "selected_candidate_id": fold.selected_candidate_id,
                    "selected_params": dict(self.candidates[fold.selected_candidate_id]),
                    "train_scores": dict(fold.train_scores),
                    "validation_scores": dict(fold.validation_scores),
                }
                for fold in self.evaluation.folds
            ],
            "objective": self.objective,
            "stitched_oos_metrics": metrics,
            "result_hash": self.evaluation.result_hash,
            "family_id": self.family_id,
            "credibility": "EXPERIMENTAL",
            "promotion_allowed": False,
        }


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_grid_value(name: str, value: object, constraint: object) -> None:
    if isinstance(constraint, IntRange):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"grid.{name} 必须是 int")
        if not constraint.low <= value <= constraint.high:
            raise ValueError(f"grid.{name}={value} 越出搜索空间")
        return
    if isinstance(constraint, FloatRange):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"grid.{name} 必须是数值")
        if not math.isfinite(float(value)) or not constraint.low <= float(value) <= constraint.high:
            raise ValueError(f"grid.{name}={value} 越出搜索空间")
        return
    if isinstance(constraint, Categorical):
        if value not in constraint.choices:
            raise ValueError(f"grid.{name}={value!r} 不在候选集合")
        return
    raise TypeError(f"{name}: 未知搜索空间类型 {type(constraint).__name__}")


def _grid_candidates(
    spec: StrategySpec,
    grid: Mapping[str, Sequence[Any]],
) -> dict[str, dict[str, Any]]:
    if set(grid) != set(spec.space):
        raise ValueError("nested grid 必须精确覆盖 StrategySpec.space 的全部参数")
    names = tuple(sorted(spec.space))
    value_lists: list[tuple[Any, ...]] = []
    for name in names:
        raw = grid[name]
        if isinstance(raw, (str, bytes)):
            raise TypeError(f"grid.{name} 必须是值序列")
        values = tuple(raw)
        if not values:
            raise ValueError(f"grid.{name} 不得为空")
        for value in values:
            _validate_grid_value(name, value, spec.space[name])
        if len({_canonical_hash(value) for value in values}) != len(values):
            raise ValueError(f"grid.{name} 不得包含重复值")
        value_lists.append(values)
    result: dict[str, dict[str, Any]] = {}
    for combination in itertools.product(*value_lists):
        params = dict(zip(names, combination, strict=True))
        candidate_id = _canonical_hash(params)
        if candidate_id in result:
            raise ValueError("grid 产生重复候选")
        result[candidate_id] = params
    return dict(sorted(result.items()))


def _build_exchange(
    context: NestedOptimizationContext,
    calendar: SealedMarketCalendar,
) -> FileFeatureExchange:
    return FileFeatureExchange(
        codes=list(context.pool),
        start_time=context.start,
        end_time=context.end,
        data_session=context.data_session,
        history_start_time=calendar.sessions[0].isoformat(),
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
        unknown_st_policy=context.unknown_st_policy,
    )


def _normalized_sessions(index: pd.Index) -> tuple[pd.Timestamp, ...]:
    values: list[pd.Timestamp] = []
    for raw in index:
        timestamp = pd.Timestamp(raw)
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert("Asia/Shanghai").tz_localize(None)
        values.append(timestamp.normalize())
    return tuple(values)


def _run_exact_sessions(
    spec: StrategySpec,
    params: Mapping[str, Any],
    context: NestedOptimizationContext,
    exchange: FileFeatureExchange,
    sessions: tuple[pd.Timestamp, ...],
) -> ExactSessionBacktest:
    if not sessions:
        raise WalkForwardDesignError("评分 session mask 不得为空")
    strategy = spec.strategy_cls(**dict(params), **spec.fixed_params)
    runner = DailyBacktestRunner(
        exchange=exchange,
        strategy=strategy,
        init_cash=context.init_cash,
        cost_cfg=context.cost_cfg,
        start_date=sessions[0],
        end_date=sessions[-1],
        use_adjusted_signal_prices=True,
        corporate_action_mode=context.corporate_actions,  # type: ignore[arg-type]
        max_stale_mark_sessions=context.max_stale_mark_sessions,
        point_in_time_universe=context.point_in_time_universe,
    )
    result = runner.run()
    if result.daily.empty or _normalized_sessions(result.daily.index) != sessions:
        raise WalkForwardDesignError("回测 daily 索引与授权交易日 mask 不一致")
    nav = pd.to_numeric(result.daily["nav"], errors="coerce").astype(float)
    if not nav.map(math.isfinite).all() or (nav <= 0).any():
        raise WalkForwardDesignError("回测 NAV 包含非有限值或非正数")
    seeded_nav = pd.Series([context.init_cash, *nav.tolist()], dtype=float)
    report = compute_metrics(seeded_nav, trades=result.trades)
    returns = nav.pct_change(fill_method=None)
    returns.iloc[0] = nav.iloc[0] / context.init_cash - 1.0
    returns.index = pd.DatetimeIndex(sessions)
    returns.name = "oos_return"
    metrics = {
        "total_return": float(report.total_return),
        "annual_return": float(report.annual_return),
        "max_drawdown": float(report.max_drawdown),
        "sharpe": float(report.sharpe),
        "calmar": float(report.calmar),
        "n_trades": int(result.n_trades),
        "n_days": int(result.n_days),
    }
    return ExactSessionBacktest(metrics=metrics, returns=returns)


def optimize_nested_grid(
    spec: StrategySpec,
    context: NestedOptimizationContext,
    *,
    grid: Mapping[str, Sequence[Any]],
    objective: Objective,
    train_sessions: int,
    validation_sessions: int,
    oos_sessions: int,
    step_sessions: int | None = None,
    expanding_train: bool,
    experiment_registry: ExperimentRegistry | None = None,
    experiment_context: Mapping[str, Any] | object | None = None,
) -> NestedGridOptimizationResult:
    """Select per fold without OOS access, then stitch only frozen-candidate OOS."""
    if spec.temporal_contract is None:
        raise WalkForwardDesignError("策略未声明 temporal_contract，禁止 nested optimization")
    if objective not in ("sharpe", "calmar", "annual_return"):
        raise ValueError("未知 objective")
    candidates = _grid_candidates(spec, grid)
    calendar = load_sealed_market_calendar(
        context.data_session,
        start=context.data_session.window.start,
        end=context.end,
    )
    schedule = build_nested_walk_forward_schedule(
        calendar.datetime_index(),
        contract=spec.temporal_contract,
        train_sessions=train_sessions,
        validation_sessions=validation_sessions,
        oos_sessions=oos_sessions,
        step_sessions=step_sessions,
        expanding_train=expanding_train,
        scoring_start=context.start,
    )
    exchange = _build_exchange(context, calendar)
    family_context = (
        context.data_session.context if experiment_context is None else experiment_context
    )
    family_id: str | None = None
    if experiment_registry is not None:
        family = experiment_registry.register_family(
            context=family_context,
            experiment_type="nested_grid_optimization",
            definition={
                "strategy": strategy_identity(spec.strategy_cls, registry_name=spec.name),
                "fixed_params": spec.fixed_params,
                "temporal_contract": spec.temporal_contract.to_dict(),
                "candidates": candidates,
                "objective": objective,
                "schedule": schedule.to_dict(),
                "calendar": calendar.to_dict(),
                "pool": sorted(context.pool),
                "cost_config": asdict(context.cost_cfg),
                "signal_price": context.signal_price,
                "corporate_actions": context.corporate_actions,
                "max_stale_mark_sessions": context.max_stale_mark_sessions,
                "point_in_time_universe": (
                    context.point_in_time_universe.diagnostics()
                    if context.point_in_time_universe is not None
                    else None
                ),
            },
        )
        family_id = family.family_id

    def score_candidate(
        candidate_id: str,
        sessions: tuple[pd.Timestamp, ...],
        _stage: str,
    ) -> float:
        result = _run_exact_sessions(
            spec,
            candidates[candidate_id],
            context,
            exchange,
            sessions,
        )
        return float(result.metrics[objective])

    def run_oos(candidate_id: str, sessions: tuple[pd.Timestamp, ...]) -> pd.Series:
        return _run_exact_sessions(
            spec,
            candidates[candidate_id],
            context,
            exchange,
            sessions,
        ).returns

    evaluation = evaluate_nested_walk_forward(
        schedule,
        candidate_ids=tuple(candidates),
        score_candidate=score_candidate,
        run_oos=run_oos,
        experiment_registry=experiment_registry,
        experiment_context=family_context if experiment_registry is not None else None,
        family_id=family_id,
    )
    return NestedGridOptimizationResult(
        calendar=calendar,
        schedule=schedule,
        candidates=candidates,
        evaluation=evaluation,
        objective=objective,
        family_id=family_id,
    )
