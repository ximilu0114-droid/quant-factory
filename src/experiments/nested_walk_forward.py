"""Leakage-resistant nested walk-forward partitions on an explicit market calendar.

This module never manufactures business-day calendars and never represents a
discontinuous mask as a ``min..max`` range.  Strategy timing controls the warm-up,
purge, and embargo lengths; candidate selection sees validation sessions before a
single frozen candidate is evaluated on each window OOS block.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from src.data_access import DateWindow, DevDataSession
from src.evaluation.metrics import MetricsReport, compute_metrics
from src.experiments.registry import ExperimentRegistry, ExperimentStatus


class WalkForwardDesignError(ValueError):
    """The requested schedule cannot provide isolated scoring partitions."""


class NoEligibleCandidateError(RuntimeError):
    """No candidate produced a finite validation score for a fold."""


Evaluator = Callable[[str, tuple[pd.Timestamp, ...], str], float]
OOSRunner = Callable[[str, tuple[pd.Timestamp, ...]], pd.Series]


@dataclass(frozen=True, slots=True)
class TemporalStrategyContract:
    """Timing declared by a strategy, not selected by the platform."""

    max_signal_lookback_sessions: int
    label_span_sessions: int
    max_holding_sessions: int | None
    execution_delay_sessions: int
    validation_mode: str = "PURGED_FINITE_HORIZON"
    state_contract: str | None = None

    def __post_init__(self) -> None:
        for field in (
            "max_signal_lookback_sessions",
            "label_span_sessions",
            "execution_delay_sessions",
        ):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} 必须是 int")
        if self.max_signal_lookback_sessions < 1:
            raise WalkForwardDesignError("max_signal_lookback_sessions 必须 >= 1")
        if self.label_span_sessions < 0:
            raise WalkForwardDesignError("label_span_sessions 不得为负数")
        if self.max_holding_sessions is not None and (
            isinstance(self.max_holding_sessions, bool)
            or not isinstance(self.max_holding_sessions, int)
            or self.max_holding_sessions < 1
        ):
            raise WalkForwardDesignError("max_holding_sessions 必须 >= 1 或显式 None")
        if self.execution_delay_sessions < 1:
            raise WalkForwardDesignError("execution_delay_sessions 必须 >= 1")
        if self.validation_mode == "PURGED_FINITE_HORIZON":
            if self.max_holding_sessions is None or self.state_contract is not None:
                raise WalkForwardDesignError(
                    "finite horizon 需要 max_holding_sessions 且禁止隐式状态契约"
                )
        elif self.validation_mode == "CHRONOLOGICAL_DAILY_NAV":
            if self.label_span_sessions != 0 or self.execution_delay_sessions != 1:
                raise WalkForwardDesignError("daily NAV 当前仅支持无监督标签及 close/next_open")
            if self.state_contract != "STATELESS_VERIFIED":
                raise WalkForwardDesignError(
                    "daily NAV 必须使用 STATELESS_VERIFIED；持久记忆未认证"
                )
        else:
            raise WalkForwardDesignError("未知 validation_mode")

    @property
    def warmup_sessions(self) -> int:
        return self.max_signal_lookback_sessions

    @property
    def information_horizon_sessions(self) -> int:
        if self.validation_mode == "CHRONOLOGICAL_DAILY_NAV":
            # A NAV observation is finalized at its own close; no future exit
            # price or trade outcome belongs to this observation.
            return self.execution_delay_sessions
        assert self.max_holding_sessions is not None
        return (
            max(self.label_span_sessions, self.max_holding_sessions) + self.execution_delay_sessions
        )

    @property
    def purge_sessions(self) -> int:
        return self.information_horizon_sessions

    @property
    def embargo_sessions(self) -> int:
        return self.information_horizon_sessions

    def to_dict(self) -> dict[str, object]:
        body: dict[str, object] = {
            "max_signal_lookback_sessions": self.max_signal_lookback_sessions,
            "label_span_sessions": self.label_span_sessions,
            "max_holding_sessions": self.max_holding_sessions,
            "execution_delay_sessions": self.execution_delay_sessions,
            "warmup_sessions": self.warmup_sessions,
            "purge_sessions": self.purge_sessions,
            "embargo_sessions": self.embargo_sessions,
            "derivation": "max(label_span,max_holding)+execution_delay",
        }
        if self.validation_mode == "CHRONOLOGICAL_DAILY_NAV":
            body.update(
                schema_version="quantfactory.temporal-daily-nav.v1",
                validation_mode=self.validation_mode,
                state_contract=self.state_contract,
                derivation="close-finalized-NAV; execution_delay only; holding is not a label",
                score_basis="DAILY_MARK_TO_MARKET_NAV_WITHOUT_FUTURE_TRADE_OUTCOMES",
                validation_initialization="REPLAY_CANDIDATE_FROM_FOLD_TRAIN_START",
                oos_initialization="ONE_NEW_CASH_ACCOUNT_AT_FIRST_OOS_SESSION",
                oos_continuity="CARRY_HOLDINGS_RECEIVABLES_SETTLEMENT_AND_PENDING_ORDERS",
                candidate_activation="FIRST_OOS_CLOSE; PRIOR_PENDING_ORDERS_EXECUTE_UNCHANGED",
                strategy_memory="FRESH_STATELESS_WORKER; SCHEDULER_RESETS_ON_CANDIDATE_CHANGE",
                terminal_positions="MARK_AT_CLOSE; NEVER_FORCE_LIQUIDATE",
            )
        return body


@dataclass(frozen=True, slots=True)
class NestedWalkForwardFold:
    index: int
    train_warmup: tuple[pd.Timestamp, ...]
    train: tuple[pd.Timestamp, ...]
    purge: tuple[pd.Timestamp, ...]
    validation_warmup: tuple[pd.Timestamp, ...]
    validation: tuple[pd.Timestamp, ...]
    embargo: tuple[pd.Timestamp, ...]
    oos_warmup: tuple[pd.Timestamp, ...]
    oos: tuple[pd.Timestamp, ...]

    def __post_init__(self) -> None:
        scoring = (set(self.train), set(self.validation), set(self.oos))
        if not self.train or not self.validation or not self.oos:
            raise WalkForwardDesignError("train/validation/OOS 评分 mask 不得为空")
        if scoring[0] & scoring[1] or scoring[0] & scoring[2] or scoring[1] & scoring[2]:
            raise WalkForwardDesignError("train/validation/OOS 评分 mask 必须严格互斥")
        if not (self.train[-1] < self.validation[0] < self.oos[0]):
            raise WalkForwardDesignError("折叠日期必须严格按时间排序")

    def to_dict(self) -> dict[str, object]:
        def dates(values: tuple[pd.Timestamp, ...]) -> list[str]:
            return [value.strftime("%Y-%m-%d") for value in values]

        return {
            "index": self.index,
            "train_warmup": dates(self.train_warmup),
            "train": dates(self.train),
            "purge": dates(self.purge),
            "validation_warmup": dates(self.validation_warmup),
            "validation": dates(self.validation),
            "embargo": dates(self.embargo),
            "oos_warmup": dates(self.oos_warmup),
            "oos": dates(self.oos),
        }


@dataclass(frozen=True, slots=True)
class NestedWalkForwardSchedule:
    sessions: tuple[pd.Timestamp, ...]
    contract: TemporalStrategyContract
    scoring_start: pd.Timestamp
    train_sessions: int
    validation_sessions: int
    oos_sessions: int
    step_sessions: int
    expanding_train: bool
    folds: tuple[NestedWalkForwardFold, ...]
    schedule_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "contract": self.contract.to_dict(),
            "scoring_start": self.scoring_start.strftime("%Y-%m-%d"),
            "train_sessions": self.train_sessions,
            "validation_sessions": self.validation_sessions,
            "oos_sessions": self.oos_sessions,
            "step_sessions": self.step_sessions,
            "expanding_train": self.expanding_train,
            "calendar_hash": _hash_json(
                [session.strftime("%Y-%m-%d") for session in self.sessions]
            ),
            "folds": [fold.to_dict() for fold in self.folds],
            "schedule_hash": self.schedule_hash,
        }


@dataclass(frozen=True, slots=True)
class FoldSelectionResult:
    fold_index: int
    train_scores: Mapping[str, float | None]
    validation_scores: Mapping[str, float | None]
    selected_candidate_id: str
    oos_returns: pd.Series


@dataclass(frozen=True, slots=True)
class NestedWalkForwardResult:
    schedule: NestedWalkForwardSchedule
    folds: tuple[FoldSelectionResult, ...]
    stitched_oos_returns: pd.Series
    stitched_metrics: MetricsReport
    result_hash: str


def _market_sessions(values: Sequence[object] | pd.Index) -> tuple[pd.Timestamp, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("sessions 必须是显式交易日序列")
    normalized: list[pd.Timestamp] = []
    for value in values:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            raise WalkForwardDesignError("sessions 禁止 NaT")
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert("Asia/Shanghai").tz_localize(None)
        timestamp = timestamp.normalize()
        normalized.append(timestamp)
    if not normalized:
        raise WalkForwardDesignError("sessions 不得为空")
    if normalized != sorted(normalized) or len(set(normalized)) != len(normalized):
        raise WalkForwardDesignError("sessions 必须严格递增且唯一")
    return tuple(normalized)


def build_nested_walk_forward_schedule(
    sessions: Sequence[object] | pd.Index,
    *,
    contract: TemporalStrategyContract,
    train_sessions: int,
    validation_sessions: int,
    oos_sessions: int,
    step_sessions: int | None = None,
    expanding_train: bool,
    scoring_start: object | None = None,
) -> NestedWalkForwardSchedule:
    """Build folds from actual market sessions; no calendar-day approximation exists."""
    calendar = _market_sessions(sessions)
    for field, value in (
        ("train_sessions", train_sessions),
        ("validation_sessions", validation_sessions),
        ("oos_sessions", oos_sessions),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise WalkForwardDesignError(f"{field} 必须是正整数")
    step = oos_sessions if step_sessions is None else step_sessions
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise WalkForwardDesignError("step_sessions 必须是正整数")
    if step < oos_sessions:
        raise WalkForwardDesignError("step_sessions 小于 oos_sessions 会造成 OOS 重叠")
    if contract.validation_mode == "CHRONOLOGICAL_DAILY_NAV" and step != oos_sessions:
        raise WalkForwardDesignError("daily NAV 的连续 OOS 账户要求 step_sessions == oos_sessions")

    warmup = contract.warmup_sessions
    purge = contract.purge_sessions
    embargo = contract.embargo_sessions
    if scoring_start is None:
        first_origin = warmup
    else:
        normalized_start = _market_sessions([scoring_start])[0]
        try:
            first_origin = calendar.index(normalized_start)
        except ValueError as exc:
            raise WalkForwardDesignError("scoring_start 必须是显式交易日") from exc
        if first_origin < warmup:
            raise WalkForwardDesignError("scoring_start 之前的交易日不足以支持 warm-up")
    origin = first_origin
    folds: list[NestedWalkForwardFold] = []
    while True:
        train_start = first_origin if expanding_train else origin
        train_end = origin + train_sessions
        validation_start = train_end + purge
        validation_end = validation_start + validation_sessions
        oos_start = validation_end + embargo
        oos_end = oos_start + oos_sessions
        if oos_end > len(calendar):
            break
        train_values = calendar[train_start:train_end]
        validation_values = calendar[validation_start:validation_end]
        oos_values = calendar[oos_start:oos_end]
        fold = NestedWalkForwardFold(
            index=len(folds),
            train_warmup=calendar[max(0, train_start - warmup) : train_start],
            train=train_values,
            purge=calendar[train_end:validation_start],
            validation_warmup=calendar[max(0, validation_start - warmup) : validation_start],
            validation=validation_values,
            embargo=calendar[validation_end:oos_start],
            oos_warmup=calendar[max(0, oos_start - warmup) : oos_start],
            oos=oos_values,
        )
        folds.append(fold)
        origin += step
    if not folds:
        required = warmup + train_sessions + purge + validation_sessions + embargo + oos_sessions
        raise WalkForwardDesignError(f"交易日不足：至少需要 {required}，实际 {len(calendar)}")
    all_oos = [session for fold in folds for session in fold.oos]
    if len(set(all_oos)) != len(all_oos):
        raise WalkForwardDesignError("不同折 OOS 评分 mask 不得重叠")
    body = {
        "calendar": [session.strftime("%Y-%m-%d") for session in calendar],
        "contract": contract.to_dict(),
        "scoring_start": calendar[first_origin].strftime("%Y-%m-%d"),
        "train_sessions": train_sessions,
        "validation_sessions": validation_sessions,
        "oos_sessions": oos_sessions,
        "step_sessions": step,
        "expanding_train": expanding_train,
        "folds": [fold.to_dict() for fold in folds],
    }
    return NestedWalkForwardSchedule(
        sessions=calendar,
        contract=contract,
        scoring_start=calendar[first_origin],
        train_sessions=train_sessions,
        validation_sessions=validation_sessions,
        oos_sessions=oos_sessions,
        step_sessions=step,
        expanding_train=expanding_train,
        folds=tuple(folds),
        schedule_hash=_hash_json(body),
    )


def _validated_candidate_ids(candidate_ids: Sequence[str]) -> tuple[str, ...]:
    if isinstance(candidate_ids, (str, bytes)):
        raise TypeError("candidate_ids 必须是序列")
    normalized = tuple(candidate_ids)
    if not normalized or any(not isinstance(item, str) or not item for item in normalized):
        raise WalkForwardDesignError("candidate_ids 必须是非空字符串")
    if len(set(normalized)) != len(normalized):
        raise WalkForwardDesignError("candidate_ids 必须唯一")
    return tuple(sorted(normalized))


def _finite_score(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _validated_oos_returns(
    raw: pd.Series,
    expected: tuple[pd.Timestamp, ...],
    *,
    fold_index: int,
) -> pd.Series:
    if not isinstance(raw, pd.Series):
        raise WalkForwardDesignError("OOS runner 必须返回 pd.Series")
    index = _market_sessions(raw.index)
    if index != expected:
        raise WalkForwardDesignError(f"fold {fold_index} OOS 收益索引与授权 mask 不一致")
    values = pd.to_numeric(raw, errors="coerce").astype(float)
    if not values.map(math.isfinite).all() or (values <= -1.0).any():
        raise WalkForwardDesignError(f"fold {fold_index} OOS 收益包含非有限值或 <= -100%")
    values.index = pd.DatetimeIndex(index)
    values.name = "oos_return"
    return values


def evaluate_nested_walk_forward(
    schedule: NestedWalkForwardSchedule,
    *,
    candidate_ids: Sequence[str],
    score_candidate: Evaluator,
    run_oos: OOSRunner,
    direction: Literal["maximize", "minimize"] = "maximize",
    experiment_registry: ExperimentRegistry | None = None,
    experiment_context: Mapping[str, Any] | object | None = None,
    family_id: str | None = None,
    campaign_revision_hash: str | None = None,
    data_session: DevDataSession | None = None,
    daily_nav_execution: object | None = None,
) -> NestedWalkForwardResult:
    """Select per fold on validation, freeze, then evaluate exactly one OOS candidate."""
    if schedule.contract.validation_mode == "CHRONOLOGICAL_DAILY_NAV":
        from src.optimization.nested_opt import _ChronologicalDailyNAVExecution

        if (
            type(daily_nav_execution) is not _ChronologicalDailyNAVExecution
            or daily_nav_execution.schedule is not schedule
            or score_candidate != daily_nav_execution.score_candidate
            or run_oos != daily_nav_execution.run_oos
        ):
            raise WalkForwardDesignError("daily NAV 需要平台持有的连续回放器，禁止任意评分回调")
    elif daily_nav_execution is not None:
        raise WalkForwardDesignError("finite horizon 不接受 daily NAV 回放器")
    candidates = _validated_candidate_ids(candidate_ids)
    if direction not in ("maximize", "minimize"):
        raise WalkForwardDesignError("direction 必须是 maximize 或 minimize")
    if experiment_registry is not None and (experiment_context is None or family_id is None):
        raise WalkForwardDesignError("registry 记录需要 experiment_context/family_id")
    revision = None
    if experiment_registry is not None and family_id is not None:
        revision = experiment_registry.assert_family_campaign(family_id, campaign_revision_hash)
    elif campaign_revision_hash is not None:
        raise WalkForwardDesignError("campaign requires registry/family_id")
    if revision is not None:
        if not isinstance(data_session, DevDataSession):
            raise WalkForwardDesignError("campaign requires a sealed DEV data session")
        data_session.assert_strategy_execution_allowed()
        sessions = tuple(
            session
            for fold in schedule.folds
            for group in (fold.train, fold.validation, fold.oos)
            for session in group
        )
        if (
            data_session.to_manifest_dict().get("manifest_hash")
            not in revision.campaign.snapshot_lineage
            or data_session.context.protocol_hash != revision.protocol_hash
            or not revision.campaign.development_window.contains(data_session.window)
            or not revision.campaign.development_window.contains(
                data_session.physical_snapshot_window()
            )
            or not data_session.window.contains(
                DateWindow(min(sessions).date(), max(sessions).date())
            )
        ):
            raise WalkForwardDesignError(
                "campaign data lineage/protocol/development window mismatch"
            )
    results: list[FoldSelectionResult] = []
    stitched_parts: list[pd.Series] = []
    candidate_number = {candidate_id: index for index, candidate_id in enumerate(candidates)}

    for fold in schedule.folds:
        train_scores: dict[str, float | None] = {}
        validation_scores: dict[str, float | None] = {}
        for candidate_id in candidates:
            if experiment_registry is not None:
                assert experiment_context is not None and family_id is not None
                experiment_registry.claim_attempt(
                    context=experiment_context,
                    family_id=family_id,
                    attempt_number=candidate_number[candidate_id],
                    stage=f"wf.{fold.index}.evaluation",
                    payload={"fold_index": fold.index, "candidate_id": candidate_id},
                )
            error_type: str | None = None
            try:
                train_score = _finite_score(score_candidate(candidate_id, fold.train, "train"))
                validation_score = _finite_score(
                    score_candidate(candidate_id, fold.validation, "validation")
                )
            except Exception as exc:  # noqa: BLE001 - every failed attempt is counted
                train_score = None
                validation_score = None
                error_type = type(exc).__name__
            train_scores[candidate_id] = train_score
            validation_scores[candidate_id] = validation_score
            if experiment_registry is not None:
                assert experiment_context is not None and family_id is not None
                experiment_registry.record_attempt(
                    context=experiment_context,
                    family_id=family_id,
                    attempt_number=candidate_number[candidate_id],
                    stage=f"wf.{fold.index}.evaluation",
                    status=(
                        ExperimentStatus.BACKTEST_ERROR
                        if error_type is not None
                        else (
                            ExperimentStatus.SUCCESS
                            if train_score is not None and validation_score is not None
                            else ExperimentStatus.PRUNED
                        )
                    ),
                    payload={
                        "fold_index": fold.index,
                        "candidate_id": candidate_id,
                        "train_score": train_score,
                        "validation_score": validation_score,
                        "error_type": error_type,
                    },
                )
        eligible = {
            candidate_id: score
            for candidate_id, score in validation_scores.items()
            if score is not None
        }
        if not eligible:
            raise NoEligibleCandidateError(f"fold {fold.index} 所有候选的 validation 目标均未定义")
        ordered = sorted(eligible.items(), key=lambda item: item[0])
        selected_id = (
            max(ordered, key=lambda item: item[1])[0]
            if direction == "maximize"
            else min(ordered, key=lambda item: item[1])[0]
        )
        if experiment_registry is not None:
            assert experiment_context is not None and family_id is not None
            for candidate_id in candidates:
                selected = candidate_id == selected_id
                experiment_registry.record_attempt(
                    context=experiment_context,
                    family_id=family_id,
                    attempt_number=candidate_number[candidate_id],
                    stage=f"wf.{fold.index}.selection",
                    status=(ExperimentStatus.ACCEPTED if selected else ExperimentStatus.REJECTED),
                    payload={
                        "fold_index": fold.index,
                        "candidate_id": candidate_id,
                        "train_score": train_scores[candidate_id],
                        "validation_score": validation_scores[candidate_id],
                        "selection_direction": direction,
                    },
                )
        if experiment_registry is not None:
            assert experiment_context is not None and family_id is not None
            experiment_registry.claim_attempt(
                context=experiment_context,
                family_id=family_id,
                attempt_number=candidate_number[selected_id],
                stage=f"wf.{fold.index}.oos",
                payload={"fold_index": fold.index, "candidate_id": selected_id},
            )
        try:
            oos_returns = _validated_oos_returns(
                run_oos(selected_id, fold.oos),
                fold.oos,
                fold_index=fold.index,
            )
        except Exception as exc:
            if experiment_registry is not None:
                assert experiment_context is not None and family_id is not None
                experiment_registry.record_attempt(
                    context=experiment_context,
                    family_id=family_id,
                    attempt_number=candidate_number[selected_id],
                    stage=f"wf.{fold.index}.oos",
                    status=ExperimentStatus.BACKTEST_ERROR,
                    payload={
                        "fold_index": fold.index,
                        "candidate_id": selected_id,
                        "error_type": type(exc).__name__,
                    },
                )
            raise
        if experiment_registry is not None:
            assert experiment_context is not None and family_id is not None
            experiment_registry.record_attempt(
                context=experiment_context,
                family_id=family_id,
                attempt_number=candidate_number[selected_id],
                stage=f"wf.{fold.index}.oos",
                status=ExperimentStatus.SUCCESS,
                payload={
                    "fold_index": fold.index,
                    "candidate_id": selected_id,
                    "returns_hash": _hash_returns(oos_returns),
                    "n_sessions": len(oos_returns),
                },
            )
        results.append(
            FoldSelectionResult(
                fold_index=fold.index,
                train_scores=train_scores,
                validation_scores=validation_scores,
                selected_candidate_id=selected_id,
                oos_returns=oos_returns,
            )
        )
        stitched_parts.append(oos_returns)

    stitched = pd.concat(stitched_parts)
    if stitched.index.has_duplicates or not stitched.index.is_monotonic_increasing:
        raise WalkForwardDesignError("拼接 OOS 收益必须唯一且严格按时间排序")
    expected_oos = tuple(session for fold in schedule.folds for session in fold.oos)
    if tuple(stitched.index) != expected_oos:
        raise WalkForwardDesignError("拼接 OOS 收益与 schedule mask 不一致")
    wealth = (1.0 + stitched.to_numpy(dtype=float)).cumprod()
    nav = pd.Series([1.0, *wealth], dtype=float, name="stitched_oos_nav")
    metrics = compute_metrics(nav=nav)
    result_body = {
        "schedule_hash": schedule.schedule_hash,
        "folds": [
            {
                "fold_index": result.fold_index,
                "train_scores": dict(result.train_scores),
                "validation_scores": dict(result.validation_scores),
                "selected_candidate_id": result.selected_candidate_id,
                "oos_returns_hash": _hash_returns(result.oos_returns),
            }
            for result in results
        ],
        "stitched_oos_returns_hash": _hash_returns(stitched),
    }
    return NestedWalkForwardResult(
        schedule=schedule,
        folds=tuple(results),
        stitched_oos_returns=stitched,
        stitched_metrics=metrics,
        result_hash=_hash_json(result_body),
    )


def _hash_returns(values: pd.Series) -> str:
    payload = [
        [timestamp.strftime("%Y-%m-%d"), format(float(value), ".17g")]
        for timestamp, value in values.items()
    ]
    return _hash_json(payload)


def _hash_json(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
