"""Sealed-data nested grid optimization with stitched out-of-sample returns."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any

import pandas as pd

from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner, FrozenCloseDecision, Strategy
from src.data_access import DateWindow, DevDataSession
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
from src.experiments.temporal_validation import observe_daily_nav
from src.optimization.param_opt import (
    Categorical,
    FloatRange,
    IntRange,
    Objective,
    StrategySpec,
)
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.artifact import StrategyArtifact, validate_strategy_parameters
from src.strategy_factory.strict_runtime import StrictRuntimePolicy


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
        self.data_session.assert_strategy_execution_allowed()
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
    temporal_evidence: Mapping[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        metrics = normalize_metric_mapping(self.evaluation.stitched_metrics.to_dict())
        body = {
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
        if self.temporal_evidence is not None:
            evidence = dict(self.temporal_evidence)
            evidence_hash = _canonical_hash(evidence)
            body.update(
                schema_version="quantfactory.nested-grid-result.v2",
                temporal_evidence=evidence,
                temporal_evidence_hash=evidence_hash,
                evaluation_result_hash=self.evaluation.result_hash,
                result_hash=_canonical_hash(
                    {
                        "evaluation_result_hash": self.evaluation.result_hash,
                        "temporal_evidence_hash": evidence_hash,
                    }
                ),
            )
        return body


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


class _PrefixVerifiedRunner(DailyBacktestRunner):
    """Reuse the kernel's exact ledger/intent checks at every scored prefix."""

    def __init__(self, *, prefix_decisions: tuple[FrozenCloseDecision, ...], **kwargs):
        super().__init__(**kwargs)
        self.prefix_decisions = {item.signal_session: item for item in prefix_decisions}
        self.verified_prefixes: set[pd.Timestamp] = set()

    def verify_decision(self, day: pd.Timestamp, target: dict[str, float] | None) -> None:
        if day not in self.prefix_decisions:
            return
        self._verify_forward_replay_prefix(
            self.prefix_decisions[day],
            strategy_action="NO_REBALANCE" if target is None else "REBALANCE",
            target_weights={} if target is None else target,
        )
        self.verified_prefixes.add(day)

    def _queue_rebalance(self, signal_day, execution_day, target_w):
        super()._queue_rebalance(signal_day, execution_day, target_w)
        self.verify_decision(signal_day, target_w)


class _ChronologicalStrategy(Strategy):
    """Route frozen candidates at the close without replacing the account."""

    def __init__(self, decisions, build_strategy):
        self.decisions = tuple(decisions)
        self.build_strategy = build_strategy
        self.active_candidate: str | None = None
        self.active_strategy: Strategy | None = None
        self.runner: _PrefixVerifiedRunner | None = None

    def generate_target(self, trade_date, current_holdings, history, cash):
        eligible = [candidate for start, candidate in self.decisions if start <= trade_date]
        if not eligible:
            raise WalkForwardDesignError("daily NAV 未冻结当前会话的候选")
        candidate = eligible[-1]
        if candidate != self.active_candidate:
            self.active_strategy = self.build_strategy(candidate)
            self.active_candidate = candidate
        assert self.active_strategy is not None and self.runner is not None
        target = self.active_strategy.generate_target(trade_date, current_holdings, history, cash)
        if target is None:
            self.runner.verify_decision(trade_date, None)
        return target


class _ChronologicalDailyNAVExecution:
    """Own all score masks and a single continuous OOS account via verified replay.

    Each replay materializes only quotes at/before its cutoff. Candidate state is
    strictly stateless; portfolio, settlement, receivables and old pending orders
    are reconstructed by the same runner, never reset at an OOS fold boundary.
    """

    def __init__(self, *, artifact, policy, context, exchange, schedule, candidates, objective):
        self.artifact = artifact
        self.policy = policy
        self.context = context
        self.exchange = exchange
        self.schedule = schedule
        self.candidates = candidates
        self.objective = objective
        self.training_decisions: dict[tuple[str, int], FrozenCloseDecision] = {}
        self.oos_decisions: list[FrozenCloseDecision] = []
        self.selected: list[tuple[pd.Timestamp, str]] = []
        self.scored_runs: list[dict[str, object]] = []
        self.stitched: pd.Series | None = None

    def _build_strategy(self, candidate_id):
        return instantiate_strategy_artifact(
            self.artifact,
            parameters=self.candidates[candidate_id],
            strict_runtime_policy=self.policy,
            state_contract="STATELESS_VERIFIED",
        )

    def _replay(self, *, replay_start, score_sessions, decisions, prefix_decisions):
        cutoff = score_sessions[-1]
        calendar = self.schedule.sessions
        replay_sessions = tuple(day for day in calendar if replay_start <= day <= cutoff)
        # The runner receives no original exchange object with future caches.
        # Its input is a detached prefix, retaining the genuine source manifest
        # without forging a new sealed snapshot identity for this view.
        quotes = self.exchange.quote_df
        prefix = quotes.loc[quotes.index.get_level_values("datetime") <= cutoff].copy(deep=True)
        prefix.attrs = {}
        exchange = SimpleNamespace(
            quote_df=prefix,
            start_time=replay_start,
            end_time=cutoff,
            data_manifest=getattr(self.exchange, "data_manifest", None),
        )
        strategy = _ChronologicalStrategy(decisions, self._build_strategy)
        runner = _PrefixVerifiedRunner(
            exchange=exchange,
            strategy=strategy,
            prefix_decisions=prefix_decisions,
            init_cash=self.context.init_cash,
            cost_cfg=self.context.cost_cfg,
            start_date=replay_start,
            end_date=cutoff,
            use_adjusted_signal_prices=True,
            corporate_action_mode=self.context.corporate_actions,
            max_stale_mark_sessions=self.context.max_stale_mark_sessions,
            point_in_time_universe=self.context.point_in_time_universe,
        )
        strategy.runner = runner
        next_position = calendar.index(cutoff) + 1
        if next_position < len(calendar):
            result, frozen = runner.run_to_close(
                execution_session=calendar[next_position],
                strategy_artifact_hash=self.artifact.artifact_hash,
            )
        else:
            result, frozen = runner.run(), None
        if runner.verified_prefixes != {item.signal_session for item in prefix_decisions}:
            raise WalkForwardDesignError("daily NAV 未重现全部已评分账本/待成交订单")
        observation = observe_daily_nav(
            result,
            replay_sessions=replay_sessions,
            score_sessions=score_sessions,
            init_cash=self.context.init_cash,
        )
        evidence = dict(observation.evidence)
        evidence["verified_prefix_decision_hashes"] = [
            item.decision_hash for item in prefix_decisions
        ]
        evidence["terminal_close_decision"] = frozen.to_dict() if frozen is not None else None
        return observation, frozen, evidence

    def score_candidate(self, candidate_id, sessions, stage):
        if stage not in ("train", "validation"):
            raise WalkForwardDesignError("daily NAV 禁止未知评分阶段")
        matches = [fold for fold in self.schedule.folds if getattr(fold, stage) == sessions]
        if len(matches) != 1:
            raise WalkForwardDesignError("daily NAV 评分 mask 不能唯一对应预先冻结的 schedule")
        fold = matches[0]
        key = (candidate_id, fold.index)
        if stage == "validation" and key not in self.training_decisions:
            raise WalkForwardDesignError("daily NAV 必须先封存训练截止日结果")
        expected = (self.training_decisions[key],) if stage == "validation" else ()
        observation, frozen, evidence = self._replay(
            replay_start=fold.train[0],
            score_sessions=sessions,
            decisions=((fold.train[0], candidate_id),),
            prefix_decisions=expected,
        )
        if stage == "train":
            if frozen is None:
                raise WalkForwardDesignError("daily NAV train 缺少下一已封存会话")
            self.training_decisions[key] = frozen
        self.scored_runs.append(
            {"stage": stage, "fold_index": fold.index, "candidate_id": candidate_id, **evidence}
        )
        return float(observation.metrics[self.objective])

    def run_oos(self, candidate_id, sessions):
        fold_number = len(self.selected)
        if (
            fold_number >= len(self.schedule.folds)
            or self.schedule.folds[fold_number].oos != sessions
        ):
            raise WalkForwardDesignError("daily NAV OOS 必须严格按冻结 schedule 顺序执行一次")
        decisions = (*self.selected, (sessions[0], candidate_id))
        all_oos = tuple(day for fold in self.schedule.folds[: fold_number + 1] for day in fold.oos)
        observation, frozen, evidence = self._replay(
            replay_start=all_oos[0],
            score_sessions=all_oos,
            decisions=decisions,
            prefix_decisions=tuple(self.oos_decisions),
        )
        if self.stitched is not None and not observation.returns.loc[self.stitched.index].equals(
            self.stitched
        ):
            raise WalkForwardDesignError("daily NAV 已评分 OOS 收益前缀发生改变")
        if frozen is None and fold_number + 1 < len(self.schedule.folds):
            raise WalkForwardDesignError("daily NAV OOS 缺少后续会话的冻结待成交意图")
        self.selected.append((sessions[0], candidate_id))
        if frozen is not None:
            self.oos_decisions.append(frozen)
        self.stitched = observation.returns.copy()
        self.scored_runs.append(
            {"stage": "oos", "fold_index": fold_number, "candidate_id": candidate_id, **evidence}
        )
        return observation.returns.loc[list(sessions)].copy()

    def evidence(self):
        return {
            "schema_version": "quantfactory.chronological-daily-nav-evidence.v1",
            "contract": self.schedule.contract.to_dict(),
            "schedule_hash": self.schedule.schedule_hash,
            "artifact_hash": self.artifact.artifact_hash,
            "runtime_policy": self.policy.to_dict(),
            "candidate_activation": [
                {"first_decision_close": day.date().isoformat(), "candidate_id": candidate}
                for day, candidate in self.selected
            ],
            "runs": self.scored_runs,
            "research_ready": False,
            "promotion_allowed": False,
        }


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
    campaign_revision_hash: str | None = None,
    strategy_artifact: StrategyArtifact | None = None,
    strict_runtime_policy: StrictRuntimePolicy | None = None,
) -> NestedGridOptimizationResult:
    """Select per fold without OOS access, then stitch only frozen-candidate OOS."""
    if spec.temporal_contract is None:
        raise WalkForwardDesignError("策略未声明 temporal_contract，禁止 nested optimization")
    if objective not in ("sharpe", "calmar", "annual_return"):
        raise ValueError("未知 objective")
    daily_nav_mode = spec.temporal_contract.validation_mode == "CHRONOLOGICAL_DAILY_NAV"
    if daily_nav_mode:
        if not isinstance(strategy_artifact, StrategyArtifact) or not isinstance(
            strict_runtime_policy, StrictRuntimePolicy
        ):
            raise WalkForwardDesignError("daily NAV 需要不可变 StrategyArtifact 与显式严格运行策略")
        if (
            strategy_artifact.contract.max_signal_lookback_sessions
            != spec.temporal_contract.max_signal_lookback_sessions
            or strategy_artifact.contract.max_holding_sessions
            != spec.temporal_contract.max_holding_sessions
            or strategy_artifact.contract.signal_time != "close"
            or strategy_artifact.contract.execution_time != "next_open"
        ):
            raise WalkForwardDesignError("daily NAV artifact 与 temporal contract 时序不一致")
    elif strategy_artifact is not None or strict_runtime_policy is not None:
        raise WalkForwardDesignError("finite horizon 不接受未接线的 artifact/runtime 参数")
    from src.optimization.campaign_binding import verify_campaign_binding

    verify_campaign_binding(
        experiment_registry,
        campaign_revision_hash,
        data_session=context.data_session,
        window=DateWindow(context.start, context.end),
        pool=context.pool,
        point_in_time_universe=context.point_in_time_universe,
    )
    candidates = _grid_candidates(spec, grid)
    if daily_nav_mode:
        assert strategy_artifact is not None
        candidates = {
            candidate: validate_strategy_parameters(
                strategy_artifact, {**params, **spec.fixed_params}
            )
            for candidate, params in candidates.items()
        }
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
            campaign_revision_hash=campaign_revision_hash,
            definition={
                "strategy": (
                    {
                        "artifact": strategy_artifact.to_dict(),
                        "runtime_policy": strict_runtime_policy.to_dict(),
                    }
                    if daily_nav_mode
                    and strategy_artifact is not None
                    and strict_runtime_policy is not None
                    else strategy_identity(spec.strategy_cls, registry_name=spec.name)
                ),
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

    daily_execution = (
        _ChronologicalDailyNAVExecution(
            artifact=strategy_artifact,
            policy=strict_runtime_policy,
            context=context,
            exchange=exchange,
            schedule=schedule,
            candidates=candidates,
            objective=objective,
        )
        if daily_nav_mode
        else None
    )
    evaluation = evaluate_nested_walk_forward(
        schedule,
        candidate_ids=tuple(candidates),
        score_candidate=(daily_execution.score_candidate if daily_execution else score_candidate),
        run_oos=daily_execution.run_oos if daily_execution else run_oos,
        experiment_registry=experiment_registry,
        experiment_context=family_context if experiment_registry is not None else None,
        family_id=family_id,
        campaign_revision_hash=campaign_revision_hash,
        data_session=context.data_session,
        daily_nav_execution=daily_execution,
    )
    return NestedGridOptimizationResult(
        calendar=calendar,
        schedule=schedule,
        candidates=candidates,
        evaluation=evaluation,
        objective=objective,
        family_id=family_id,
        temporal_evidence=daily_execution.evidence() if daily_execution else None,
    )
