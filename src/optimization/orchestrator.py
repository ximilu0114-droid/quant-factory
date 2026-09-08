"""One bounded, auditable selection path for parameter and code candidates.

The orchestrator deliberately receives only DEV data plus train/validation
partitions.  Window OOS and locked OOS are absent from its evaluator contract.
It recommends an eligible candidate; a separate explicit human action is
required to freeze one candidate in the append-only experiment registry.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from src.data_access import DataPlane, DateWindow, DevDataSession
from src.data_access.types import is_sha256
from src.experiments import (
    ExperimentBudgetExhaustedError,
    ExperimentRegistry,
    ExperimentStatus,
)
from src.utils.redaction import redact_secrets


class OptimizationContractError(ValueError):
    """The optimization definition is incomplete or would weaken isolation."""


_ERROR_REASON_LIMIT = 768
_ERROR_STAGES = frozenset({"evaluation", "train", "validation", "control"})
_ERROR_CODES = frozenset(
    {
        "EVALUATION_CANCELLED",
        "EVALUATION_TIMEOUT",
        "EVALUATION_MEMORY_ERROR",
        "EVALUATION_PERMISSION_ERROR",
        "EVALUATION_FILE_NOT_FOUND",
        "EVALUATION_CONTRACT_ERROR",
        "EVALUATION_TYPE_ERROR",
        "EVALUATION_VALUE_ERROR",
        "EVALUATION_OS_ERROR",
        "EVALUATION_RUNTIME_ERROR",
        "EVALUATION_FAILED",
    }
)
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)([\"']?(?:tushare_token|minimax_api_key|api[_ -]?key|access[_ -]?token|"
    r"token|secret|password|authorization)[\"']?\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;\]}]+)"
)
_BARE_SECRET_LABEL = re.compile(r"(?i)\b(?:secret|token|api[_-]?key)[_-][A-Za-z0-9_-]+")


def _error_code(error: BaseException) -> str:
    if not isinstance(error, Exception):
        return "EVALUATION_CANCELLED"
    for category, code in (
        (TimeoutError, "EVALUATION_TIMEOUT"),
        (MemoryError, "EVALUATION_MEMORY_ERROR"),
        (PermissionError, "EVALUATION_PERMISSION_ERROR"),
        (FileNotFoundError, "EVALUATION_FILE_NOT_FOUND"),
        (OptimizationContractError, "EVALUATION_CONTRACT_ERROR"),
        (TypeError, "EVALUATION_TYPE_ERROR"),
        (ValueError, "EVALUATION_VALUE_ERROR"),
        (OSError, "EVALUATION_OS_ERROR"),
        (RuntimeError, "EVALUATION_RUNTIME_ERROR"),
    ):
        if isinstance(error, category):
            return code
    return "EVALUATION_FAILED"


def _failure_stage(error: BaseException, contract) -> str:
    """Read only allowlisted metadata or exact trusted M6 window arguments."""
    try:
        metadata = BaseException.__getattribute__(error, "__dict__")
        stage = metadata.get("evaluation_stage", metadata.get("stage"))
        if type(stage) is str and stage in _ERROR_STAGES:
            return stage
        trace = BaseException.__getattribute__(error, "__traceback__")
        trusted_file = str(Path(__file__).with_name("m6.py"))
        for _ in range(64):
            if trace is None:
                break
            frame = trace.tb_frame
            if (
                frame.f_code.co_filename == trusted_file
                and frame.f_code.co_name == "_run_strategy_slice"
            ):
                start, end = frame.f_locals.get("start"), frame.f_locals.get("end")
                if type(start) is str and type(end) is str:
                    for name in ("train", "validation"):
                        window = getattr(contract, name + "_window")
                        if (start, end) == (window.start.isoformat(), window.end.isoformat()):
                            return name
            trace = trace.tb_next
    except BaseException:  # noqa: BLE001 - introspection cannot replace the original exception
        return "evaluation"
    return "evaluation"


def _redacted_error_text(value: str, additional_secrets: Sequence[str]) -> str:
    known = tuple(
        secret
        for name, secret in os.environ.items()
        if re.search(r"(?i)(?:token|key|secret|password)", name) and secret
    ) + tuple(additional_secrets)
    # Replace complete known values before truncation, including short test or
    # locally configured credentials that the shared redactor intentionally skips.
    for secret in sorted(set(known), key=len, reverse=True):
        value = value.replace(secret, "<redacted>")
    value = redact_secrets(value)
    value = _CREDENTIAL_ASSIGNMENT.sub(r"\1<redacted>", value)
    value = _BARE_SECRET_LABEL.sub("<redacted>", value)
    value = re.sub(r"(https?://)[^/\s@]+@", r"\1<redacted>@", value)
    # Quotes, line controls and malformed Unicode must remain JSON/terminal safe.
    text = value.encode("utf-8", errors="replace").decode("utf-8")
    return " ".join(
        "".join(character if character.isprintable() else " " for character in text).split()
    )


def _failure_diagnostic(error: BaseException, contract, additional_secrets=()) -> Mapping:
    code = _error_code(error)
    stage = _failure_stage(error, contract)
    error_type = "Exception"
    try:
        name = type.__getattribute__(type(error), "__name__")
        error_type = re.sub(r"[^A-Za-z0-9_]", "_", _redacted_error_text(name, additional_secrets))[
            :96
        ]
        error_type = error_type or "Exception"
    except BaseException:  # noqa: BLE001 - failed redaction never exposes an unsafe class name
        error_type = "Exception"
    unavailable = False
    try:
        reason = _redacted_error_text(str(error), additional_secrets)
    except BaseException:  # noqa: BLE001 - preserve the original failure, including cancellation
        reason = "Exception text could not be rendered safely."
        unavailable = True
    truncated = len(reason) > _ERROR_REASON_LIMIT
    reason = reason[: _ERROR_REASON_LIMIT - 1] + "…" if truncated else reason
    return MappingProxyType(
        {
            "schema_version": "quantfactory.optimization-failure.v1",
            "code": code,
            "error_type": error_type,
            "stage": stage,
            "reason": reason,
            "reason_truncated": truncated,
            "reason_unavailable": unavailable,
        }
    )


def _validated_failure_diagnostic(value: object) -> Mapping:
    keys = {
        "schema_version",
        "code",
        "error_type",
        "stage",
        "reason",
        "reason_truncated",
        "reason_unavailable",
    }
    if not isinstance(value, Mapping) or set(value) != keys:
        raise OptimizationContractError("error diagnostic 字段集非法")
    if (
        value["schema_version"] != "quantfactory.optimization-failure.v1"
        or type(value["code"]) is not str
        or value["code"] not in _ERROR_CODES
        or type(value["stage"]) is not str
        or value["stage"] not in _ERROR_STAGES
        or type(value["error_type"]) is not str
        or re.fullmatch(r"[A-Za-z0-9_]{1,96}", value["error_type"]) is None
        or type(value["reason"]) is not str
        or len(value["reason"]) > _ERROR_REASON_LIMIT
        or type(value["reason_truncated"]) is not bool
        or type(value["reason_unavailable"]) is not bool
    ):
        raise OptimizationContractError("error diagnostic 类型或边界非法")
    if any(not character.isprintable() for character in value["reason"]):
        raise OptimizationContractError("error diagnostic 包含非法控制字符")
    return MappingProxyType(dict(value))


class CandidateKind(str, Enum):
    PARAMETERS = "parameters"
    CODE = "code"
    CODE_PARAMETERS = "code_parameters"


class ControlAction(str, Enum):
    CONTINUE = "continue"
    REJECT = "reject"
    PAUSE = "pause"


class OptimizationRunStatus(str, Enum):
    CANDIDATE_RECOMMENDED = "candidate_recommended"
    NO_CANDIDATE = "no_candidate"
    PAUSED = "paused"


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _normalize_json(value: object, field_name: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise OptimizationContractError(f"{field_name} 禁止 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise OptimizationContractError(f"{field_name} 的 key 必须是非空字符串")
            normalized[key] = _normalize_json(item, field_name)
        return {key: normalized[key] for key in sorted(normalized)}
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item, field_name) for item in value]
    raise OptimizationContractError(f"{field_name} 只允许有限 JSON 值")


def _freeze(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _required_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OptimizationContractError(f"{field_name} 不得为空")
    return value.strip()


def _positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise OptimizationContractError(f"{field_name} 必须是正整数")
    return value


def _finite_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OptimizationContractError(f"{field_name} 必须是有限数值")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise OptimizationContractError(f"{field_name} 必须是有限数值")
    return normalized


@dataclass(frozen=True, slots=True)
class OptimizationCandidate:
    """An immutable parameter, code, or linked code-and-parameter candidate."""

    kind: CandidateKind | str
    payload: Mapping[str, object]
    parent_candidate_id: str | None = None
    candidate_id: str = field(init=False)

    def __post_init__(self) -> None:
        try:
            kind = CandidateKind(self.kind)
        except (TypeError, ValueError) as exc:
            raise OptimizationContractError(f"未知 candidate kind: {self.kind!r}") from exc
        normalized = _normalize_json(dict(self.payload), "candidate.payload")
        if not normalized:
            raise OptimizationContractError("candidate.payload 不得为空")
        parameters = normalized.get("parameters")
        if kind in {CandidateKind.PARAMETERS, CandidateKind.CODE_PARAMETERS} and not isinstance(
            parameters, dict
        ):
            raise OptimizationContractError("参数候选必须提供 parameters 对象")
        if kind in {CandidateKind.CODE, CandidateKind.CODE_PARAMETERS}:
            artifact_hash = normalized.get("artifact_hash")
            if not isinstance(artifact_hash, str) or not is_sha256(artifact_hash):
                raise OptimizationContractError("代码候选必须绑定 StrategyArtifact SHA-256")
        parent = self.parent_candidate_id
        if parent is not None and not is_sha256(parent):
            raise OptimizationContractError("parent_candidate_id 必须是 SHA-256")
        identity = {
            "schema_version": "quantfactory.optimization-candidate.v1",
            "kind": kind.value,
            "payload": normalized,
            "parent_candidate_id": parent,
        }
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "payload", _freeze(normalized))
        object.__setattr__(self, "candidate_id", _hash(identity))

    @property
    def parameters(self) -> Mapping[str, object]:
        value = self.payload.get("parameters", {})
        return value if isinstance(value, Mapping) else {}

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "kind": self.kind.value,
            "payload": _thaw(self.payload),
            "parent_candidate_id": self.parent_candidate_id,
        }


@dataclass(frozen=True, slots=True)
class ParameterRelation:
    """A declared relation such as ``short_window < long_window``."""

    left: str
    operator: Literal["<", "<=", ">", ">=", "!="]
    right: str

    def __post_init__(self) -> None:
        _required_text(self.left, "relation.left")
        _required_text(self.right, "relation.right")
        if self.operator not in {"<", "<=", ">", ">=", "!="}:
            raise OptimizationContractError("relation.operator 非法")
        if self.left == self.right:
            raise OptimizationContractError("relation 两端不得是同一参数")

    def evaluate(self, parameters: Mapping[str, object]) -> bool:
        if self.left not in parameters and self.right not in parameters:
            return True
        if self.left not in parameters or self.right not in parameters:
            raise OptimizationContractError(f"候选缺少关系参数: {self.left}/{self.right}")
        left = parameters[self.left]
        right = parameters[self.right]
        if isinstance(left, bool) or isinstance(right, bool):
            raise OptimizationContractError("关系参数不得是 bool")
        try:
            if self.operator == "<":
                return bool(left < right)  # type: ignore[operator]
            if self.operator == "<=":
                return bool(left <= right)  # type: ignore[operator]
            if self.operator == ">":
                return bool(left > right)  # type: ignore[operator]
            if self.operator == ">=":
                return bool(left >= right)  # type: ignore[operator]
            return bool(left != right)
        except TypeError as exc:
            raise OptimizationContractError("关系参数类型不可比较") from exc

    def to_dict(self) -> dict[str, str]:
        return {"left": self.left, "operator": self.operator, "right": self.right}


@dataclass(frozen=True, slots=True)
class MetricObjective:
    metric: str
    direction: Literal["maximize", "minimize"]

    def __post_init__(self) -> None:
        _required_text(self.metric, "objective.metric")
        if self.direction not in {"maximize", "minimize"}:
            raise OptimizationContractError("objective.direction 非法")

    def to_dict(self) -> dict[str, str]:
        return {"metric": self.metric, "direction": self.direction, "stage": "validation"}


@dataclass(frozen=True, slots=True)
class MetricConstraint:
    metric: str
    operator: Literal[">=", "<="]
    threshold: float

    def __post_init__(self) -> None:
        _required_text(self.metric, "constraint.metric")
        if self.operator not in {">=", "<="}:
            raise OptimizationContractError("constraint.operator 仅允许 >= 或 <=")
        object.__setattr__(
            self,
            "threshold",
            _finite_float(self.threshold, "constraint.threshold"),
        )

    def evaluate(self, metrics: Mapping[str, float | None]) -> bool:
        value = metrics.get(self.metric)
        if value is None or not math.isfinite(float(value)):
            return False
        return value >= self.threshold if self.operator == ">=" else value <= self.threshold

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "operator": self.operator,
            "threshold": self.threshold,
            "stage": "validation",
        }


@dataclass(frozen=True, slots=True)
class OptimizationBudget:
    """Every limit is explicit; the platform does not invent research budgets."""

    max_candidates: int
    max_failures: int
    max_wallclock_seconds: float
    max_family_size: int
    early_stop_patience: int | None

    def __post_init__(self) -> None:
        _positive_int(self.max_candidates, "budget.max_candidates")
        _positive_int(self.max_failures, "budget.max_failures")
        _positive_int(self.max_family_size, "budget.max_family_size")
        object.__setattr__(
            self,
            "max_wallclock_seconds",
            _finite_float(self.max_wallclock_seconds, "budget.max_wallclock_seconds"),
        )
        if self.max_wallclock_seconds <= 0:
            raise OptimizationContractError("budget.max_wallclock_seconds 必须 > 0")
        if self.max_candidates > self.max_family_size:
            raise OptimizationContractError("max_candidates 不得超过 max_family_size")
        if self.early_stop_patience is not None:
            _positive_int(self.early_stop_patience, "budget.early_stop_patience")

    def to_dict(self) -> dict[str, object]:
        return {
            "max_candidates": self.max_candidates,
            "max_failures": self.max_failures,
            "max_wallclock_seconds": self.max_wallclock_seconds,
            "max_family_size": self.max_family_size,
            "early_stop_patience": self.early_stop_patience,
        }


@dataclass(frozen=True, slots=True)
class OptimizationRunContract:
    """Inputs held identical across every candidate evaluation."""

    train_window: DateWindow
    validation_window: DateWindow
    cost_config: Mapping[str, object]
    benchmark: Mapping[str, object]
    strategy_family: Mapping[str, object]
    seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.train_window, DateWindow) or not isinstance(
            self.validation_window, DateWindow
        ):
            raise OptimizationContractError("train/validation window 类型无效")
        if self.train_window.end >= self.validation_window.start:
            raise OptimizationContractError("train 与 validation 必须按时间严格互斥")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise OptimizationContractError("seed 必须是 int")
        for name in ("cost_config", "benchmark", "strategy_family"):
            value = _normalize_json(dict(getattr(self, name)), name)
            if not value:
                raise OptimizationContractError(f"{name} 不得为空")
            object.__setattr__(self, name, _freeze(value))

    def to_dict(self) -> dict[str, object]:
        return {
            "train_window": self.train_window.to_dict(),
            "validation_window": self.validation_window.to_dict(),
            "cost_config": _thaw(self.cost_config),
            "benchmark": _thaw(self.benchmark),
            "strategy_family": _thaw(self.strategy_family),
            "seed": self.seed,
        }


def _normalized_metrics(value: Mapping[str, object], field_name: str) -> Mapping[str, float | None]:
    result: dict[str, float | None] = {}
    for name, raw in value.items():
        key = _required_text(name, f"{field_name}.metric")
        if raw is None:
            result[key] = None
        elif isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise OptimizationContractError(f"{field_name}.{key} 必须是数值或 None")
        else:
            number = float(raw)
            result[key] = number if math.isfinite(number) else None
    return MappingProxyType(dict(sorted(result.items())))


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """Only train/validation metrics exist; no OOS channel is accepted."""

    train_metrics: Mapping[str, object]
    validation_metrics: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "train_metrics",
            _normalized_metrics(self.train_metrics, "train_metrics"),
        )
        object.__setattr__(
            self,
            "validation_metrics",
            _normalized_metrics(self.validation_metrics, "validation_metrics"),
        )


@dataclass(frozen=True, slots=True)
class EvaluationRequest:
    candidate: OptimizationCandidate
    data_session: DevDataSession
    contract: OptimizationRunContract
    remaining_wallclock_seconds: float


@dataclass(frozen=True, slots=True)
class HumanControlDecision:
    action: ControlAction | str
    actor: str | None = None
    note: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        try:
            action = ControlAction(self.action)
        except (TypeError, ValueError) as exc:
            raise OptimizationContractError(f"未知 control action: {self.action!r}") from exc
        if action is not ControlAction.CONTINUE:
            _required_text(self.actor, "control.actor")
        if self.note is not None and not isinstance(self.note, str):
            raise OptimizationContractError("control.note 必须是字符串")
        object.__setattr__(self, "action", action)

    @property
    def note_hash(self) -> str | None:
        return None if self.note is None else hashlib.sha256(self.note.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CandidateOutcome:
    candidate_id: str
    attempt_number: int
    status: str
    train_metrics: Mapping[str, float | None]
    validation_metrics: Mapping[str, float | None]
    objective_value: float | None
    failed_constraints: tuple[str, ...]
    reason_code: str | None
    error: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.error is not None:
            if self.status != ExperimentStatus.ERROR.value or self.reason_code not in (
                "evaluation_error",
                "evaluation_cancelled",
            ):
                raise OptimizationContractError("error diagnostic 只能绑定 evaluation 失败")
            object.__setattr__(self, "error", _validated_failure_diagnostic(self.error))

    def to_dict(self) -> dict[str, object]:
        payload = {
            "candidate_id": self.candidate_id,
            "attempt_number": self.attempt_number,
            "status": self.status,
            "train_metrics": dict(self.train_metrics),
            "validation_metrics": dict(self.validation_metrics),
            "objective_value": self.objective_value,
            "failed_constraints": list(self.failed_constraints),
            "reason_code": self.reason_code,
        }
        if self.error is not None:
            payload["error"] = dict(self.error)
        return payload


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    family_id: str
    status: OptimizationRunStatus
    recommended_candidate_id: str | None
    ranked_candidate_ids: tuple[str, ...]
    outcomes: tuple[CandidateOutcome, ...]
    stopped_reason: str
    result_hash: str
    data_snapshot: Mapping[str, object]
    run_contract: OptimizationRunContract
    campaign_identity: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not is_sha256(self.family_id) or not is_sha256(self.result_hash):
            raise OptimizationContractError("optimization result hash 非法")
        object.__setattr__(self, "data_snapshot", _freeze(dict(self.data_snapshot)))
        if self.campaign_identity is not None:
            identity = dict(self.campaign_identity)
            if (
                set(identity)
                != {
                    "campaign_id",
                    "campaign_hash",
                    "revision_hash",
                    "authority_hash",
                    "analysis_policy_hash",
                }
                or not isinstance(identity["campaign_id"], str)
                or any(not is_sha256(identity[key]) for key in identity if key != "campaign_id")
            ):
                raise OptimizationContractError("campaign_identity 字段或 hash 非法")
            object.__setattr__(self, "campaign_identity", _freeze(identity))

    def to_dict(self) -> dict[str, object]:
        payload = {
            "schema_version": "quantfactory.bounded-optimization-result.v1",
            "family_id": self.family_id,
            "status": self.status.value,
            "recommended_candidate_id": self.recommended_candidate_id,
            "ranked_candidate_ids": list(self.ranked_candidate_ids),
            "outcomes": [outcome.to_dict() for outcome in self.outcomes],
            "stopped_reason": self.stopped_reason,
            "result_hash": self.result_hash,
            "data_snapshot": _thaw(self.data_snapshot),
            "run_contract": self.run_contract.to_dict(),
            "frozen": False,
            "promotion_allowed": False,
        }
        if self.campaign_identity is not None:
            payload["campaign_identity"] = _thaw(self.campaign_identity)
        return payload


@dataclass(frozen=True, slots=True)
class FrozenOptimizationCandidate:
    family_id: str
    candidate_id: str
    optimization_result_hash: str
    approved_by: str
    approval_reference_hash: str
    freeze_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.frozen-optimization-candidate.v1",
            "family_id": self.family_id,
            "candidate_id": self.candidate_id,
            "optimization_result_hash": self.optimization_result_hash,
            "approved_by": self.approved_by,
            "approval_reference_hash": self.approval_reference_hash,
            "freeze_hash": self.freeze_hash,
            "frozen": True,
            "promotion_allowed": False,
        }


def optimization_result_from_dict(payload: Mapping[str, object]) -> OptimizationResult:
    """Rebuild and authenticate one canonical M6 result mapping."""
    required = {
        "schema_version",
        "family_id",
        "status",
        "recommended_candidate_id",
        "ranked_candidate_ids",
        "outcomes",
        "stopped_reason",
        "result_hash",
        "data_snapshot",
        "run_contract",
    }
    optional = {"frozen", "promotion_allowed", "campaign_identity"}
    if (
        not isinstance(payload, Mapping)
        or not required <= set(payload)
        or not set(payload) - required <= optional
    ):
        raise OptimizationContractError("optimization result 字段集非法")
    if payload.get("schema_version") != "quantfactory.bounded-optimization-result.v1":
        raise OptimizationContractError("optimization result schema_version 非法")
    if (
        payload.get("frozen", False) is not False
        or payload.get("promotion_allowed", False) is not False
    ):
        raise OptimizationContractError("M6 result 不得自称 frozen/promotion_allowed")
    try:
        status = OptimizationRunStatus(payload["status"])
    except (TypeError, ValueError) as exc:
        raise OptimizationContractError("optimization result status 非法") from exc
    ranked_raw = payload["ranked_candidate_ids"]
    if not isinstance(ranked_raw, list) or any(not is_sha256(item) for item in ranked_raw):
        raise OptimizationContractError("ranked_candidate_ids 必须是 SHA-256 列表")
    ranked = tuple(ranked_raw)
    if len(ranked) != len(set(ranked)):
        raise OptimizationContractError("ranked_candidate_ids 不得重复")
    recommended = payload["recommended_candidate_id"]
    if recommended is not None and not is_sha256(recommended):
        raise OptimizationContractError("recommended_candidate_id 必须是 SHA-256 或 null")
    if status is OptimizationRunStatus.CANDIDATE_RECOMMENDED:
        if not ranked or recommended != ranked[0]:
            raise OptimizationContractError("推荐候选必须是排名第一的合格候选")
    elif recommended is not None or ranked:
        raise OptimizationContractError("无推荐状态不得携带推荐或排名")

    outcomes_raw = payload["outcomes"]
    if not isinstance(outcomes_raw, list):
        raise OptimizationContractError("outcomes 必须是列表")
    outcomes: list[CandidateOutcome] = []
    for raw in outcomes_raw:
        fields = {
            "candidate_id",
            "attempt_number",
            "status",
            "train_metrics",
            "validation_metrics",
            "objective_value",
            "failed_constraints",
            "reason_code",
        }
        if (
            not isinstance(raw, Mapping)
            or not fields <= set(raw)
            or not set(raw) - fields <= {"error"}
        ):
            raise OptimizationContractError("candidate outcome 字段集非法")
        candidate_id = raw["candidate_id"]
        attempt = raw["attempt_number"]
        outcome_status = raw["status"]
        if not is_sha256(candidate_id):
            raise OptimizationContractError("outcome candidate_id 必须是 SHA-256")
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
            raise OptimizationContractError("outcome attempt_number 必须是非负整数")
        if not isinstance(outcome_status, str) or not outcome_status:
            raise OptimizationContractError("outcome status 不得为空")
        train = raw["train_metrics"]
        validation = raw["validation_metrics"]
        if not isinstance(train, Mapping) or not isinstance(validation, Mapping):
            raise OptimizationContractError("outcome metrics 必须是对象")
        objective = raw["objective_value"]
        if objective is not None:
            objective = _finite_float(objective, "outcome.objective_value")
        failed = raw["failed_constraints"]
        reason = raw["reason_code"]
        if not isinstance(failed, list) or any(not isinstance(item, str) for item in failed):
            raise OptimizationContractError("failed_constraints 必须是字符串列表")
        if reason is not None and (not isinstance(reason, str) or not reason):
            raise OptimizationContractError("reason_code 必须是非空字符串或 null")
        outcomes.append(
            CandidateOutcome(
                candidate_id=candidate_id,
                attempt_number=attempt,
                status=outcome_status,
                train_metrics=_normalized_metrics(train, "train_metrics"),
                validation_metrics=_normalized_metrics(validation, "validation_metrics"),
                objective_value=objective,
                failed_constraints=tuple(failed),
                reason_code=reason,
                error=raw.get("error"),
            )
        )
    if len({item.candidate_id for item in outcomes}) != len(outcomes):
        raise OptimizationContractError("outcomes 不得重复 candidate_id")
    if not set(ranked) <= {item.candidate_id for item in outcomes}:
        raise OptimizationContractError("ranked candidate 不在 outcomes")

    contract_raw = payload["run_contract"]
    if not isinstance(contract_raw, Mapping) or set(contract_raw) != {
        "train_window",
        "validation_window",
        "cost_config",
        "benchmark",
        "strategy_family",
        "seed",
    }:
        raise OptimizationContractError("run_contract 字段集非法")
    train_window = contract_raw["train_window"]
    validation_window = contract_raw["validation_window"]
    if not isinstance(train_window, Mapping) or set(train_window) != {"start", "end"}:
        raise OptimizationContractError("train_window 非法")
    if not isinstance(validation_window, Mapping) or set(validation_window) != {"start", "end"}:
        raise OptimizationContractError("validation_window 非法")
    cost_config = contract_raw["cost_config"]
    benchmark = contract_raw["benchmark"]
    strategy_family = contract_raw["strategy_family"]
    if not all(isinstance(item, Mapping) for item in (cost_config, benchmark, strategy_family)):
        raise OptimizationContractError("run_contract 固定上下文必须是对象")
    contract = OptimizationRunContract(
        train_window=DateWindow(train_window["start"], train_window["end"]),
        validation_window=DateWindow(validation_window["start"], validation_window["end"]),
        cost_config=cost_config,
        benchmark=benchmark,
        strategy_family=strategy_family,
        seed=contract_raw["seed"],  # type: ignore[arg-type]
    )
    snapshot = payload["data_snapshot"]
    if not isinstance(snapshot, Mapping):
        raise OptimizationContractError("data_snapshot 必须是对象")
    if not isinstance(snapshot.get("snapshot_id"), str) or not is_sha256(
        snapshot.get("manifest_hash")
    ):
        raise OptimizationContractError("data_snapshot 缺少不可变 snapshot 身份")
    normalized_snapshot = _normalize_json(dict(snapshot), "data_snapshot")
    if not isinstance(normalized_snapshot, dict):
        raise OptimizationContractError("data_snapshot 必须规范化为对象")
    result = OptimizationResult(
        family_id=payload["family_id"],  # type: ignore[arg-type]
        status=status,
        recommended_candidate_id=recommended,
        ranked_candidate_ids=ranked,
        outcomes=tuple(outcomes),
        stopped_reason=_required_text(payload["stopped_reason"], "stopped_reason"),
        result_hash=payload["result_hash"],  # type: ignore[arg-type]
        data_snapshot=normalized_snapshot,
        run_contract=contract,
        campaign_identity=payload.get("campaign_identity"),
    )
    expected_hash = _hash(
        _result_payload(
            family_id=result.family_id,
            status=result.status,
            recommended=result.recommended_candidate_id,
            ranked=result.ranked_candidate_ids,
            outcomes=result.outcomes,
            stopped_reason=result.stopped_reason,
            data_snapshot=normalized_snapshot,
            contract=result.run_contract,
            campaign_identity=result.campaign_identity,
        )
    )
    if result.result_hash != expected_hash:
        raise OptimizationContractError("optimization result_hash 与内容不一致")
    return result


Evaluator = Callable[[EvaluationRequest], CandidateEvaluation]
ControlCallback = Callable[[OptimizationCandidate], HumanControlDecision]


def _validate_data_contract(
    data_session: DevDataSession,
    contract: OptimizationRunContract,
) -> dict[str, object]:
    if not isinstance(data_session, DevDataSession):
        raise OptimizationContractError("统一优化必须使用显式 DevDataSession")
    data_session.assert_strategy_execution_allowed()
    if data_session.context.plane is not DataPlane.DEV:
        raise OptimizationContractError("统一优化不得接收 LOCKED data plane")
    if not data_session.window.contains(contract.train_window) or not data_session.window.contains(
        contract.validation_window
    ):
        raise OptimizationContractError("train/validation 超出 DEV session 授权窗口")
    identity = data_session.to_manifest_dict()
    manifest_hash = identity.get("manifest_hash")
    if not isinstance(manifest_hash, str) or not is_sha256(manifest_hash):
        raise OptimizationContractError("M6 只接受不可变 sealed DEV snapshot")
    # Revalidate both permits before any family is registered or candidate runs.
    data_session.raw_root()
    data_session.qlib_root()
    return identity


def _candidate_order(candidates: Sequence[OptimizationCandidate], seed: int) -> tuple[int, ...]:
    return tuple(
        sorted(
            range(len(candidates)),
            key=lambda index: _hash({"seed": seed, "candidate_id": candidates[index].candidate_id}),
        )
    )


def _result_payload(
    *,
    family_id: str,
    status: OptimizationRunStatus,
    recommended: str | None,
    ranked: Sequence[str],
    outcomes: Sequence[CandidateOutcome],
    stopped_reason: str,
    data_snapshot: Mapping[str, object],
    contract: OptimizationRunContract,
    campaign_identity: Mapping[str, object] | None = None,
) -> dict[str, object]:
    payload = {
        "schema_version": "quantfactory.bounded-optimization-result.v1",
        "family_id": family_id,
        "status": status.value,
        "recommended_candidate_id": recommended,
        "ranked_candidate_ids": list(ranked),
        "outcomes": [outcome.to_dict() for outcome in outcomes],
        "stopped_reason": stopped_reason,
        "data_snapshot": dict(data_snapshot),
        "run_contract": contract.to_dict(),
    }
    if campaign_identity is not None:
        payload["campaign_identity"] = _thaw(campaign_identity)
    return payload


def run_bounded_optimization(
    *,
    candidates: Sequence[OptimizationCandidate],
    evaluator: Evaluator,
    data_session: DevDataSession,
    run_contract: OptimizationRunContract,
    objective: MetricObjective,
    constraints: Sequence[MetricConstraint],
    parameter_relations: Sequence[ParameterRelation],
    budget: OptimizationBudget,
    experiment_registry: ExperimentRegistry,
    experiment_context: Mapping[str, Any] | object | None = None,
    campaign_revision_hash: str | None = None,
    control: ControlCallback | None = None,
    additional_redaction_secrets: Sequence[str] = (),
) -> OptimizationResult:
    """Evaluate a predeclared family and recommend one validation-qualified candidate."""
    if not isinstance(experiment_registry, ExperimentRegistry):
        raise OptimizationContractError("M6 必须使用 append-only ExperimentRegistry")
    if not callable(evaluator):
        raise OptimizationContractError("evaluator 必须可调用")
    if (
        isinstance(additional_redaction_secrets, (str, bytes))
        or not isinstance(additional_redaction_secrets, (tuple, list))
        or any(type(value) is not str or not value for value in additional_redaction_secrets)
    ):
        raise OptimizationContractError("additional_redaction_secrets 必须为非空字符串序列")
    redaction_secrets = tuple(additional_redaction_secrets)
    family_candidates = tuple(candidates)
    if not family_candidates:
        raise OptimizationContractError("candidates 不得为空")
    if len(family_candidates) > budget.max_family_size:
        raise OptimizationContractError("候选家族超过显式 max_family_size")
    ids = [candidate.candidate_id for candidate in family_candidates]
    if len(ids) != len(set(ids)):
        raise OptimizationContractError("候选 family 不得包含重复 candidate_id")
    constraint_tuple = tuple(constraints)
    if len({(item.metric, item.operator) for item in constraint_tuple}) != len(constraint_tuple):
        raise OptimizationContractError("硬约束不得重复")
    relation_tuple = tuple(parameter_relations)
    from src.experiments.campaign import CampaignBudgetExhaustedError
    from src.optimization.campaign_binding import verify_campaign_binding

    revision = verify_campaign_binding(
        experiment_registry,
        campaign_revision_hash,
        data_session=data_session,
        window=DateWindow(run_contract.train_window.start, run_contract.validation_window.end),
    )
    data_identity = _validate_data_contract(data_session, run_contract)
    if revision is not None and (
        run_contract.benchmark.get("index_code", run_contract.benchmark.get("code"))
        != revision.campaign.benchmark_id
        or run_contract.benchmark.get("return_basis") != revision.campaign.benchmark_return_basis
    ):
        raise OptimizationContractError("campaign benchmark 与 run contract 不一致")
    if revision is not None:
        universe = run_contract.strategy_family.get("universe")
        if (
            not isinstance(universe, Mapping)
            or universe.get("universe_id") != revision.campaign.universe_id
        ):
            raise OptimizationContractError("campaign universe 与 run contract 不一致")
    context = data_session.context if experiment_context is None else experiment_context
    definition = {
        "schema_version": "quantfactory.bounded-optimization-family.v1",
        "candidates": [
            candidate.to_dict()
            for candidate in sorted(family_candidates, key=lambda item: item.candidate_id)
        ],
        "data_snapshot": data_identity,
        "run_contract": run_contract.to_dict(),
        "objective": objective.to_dict(),
        "constraints": [item.to_dict() for item in constraint_tuple],
        "parameter_relations": [item.to_dict() for item in relation_tuple],
        "budget": budget.to_dict(),
        "selection_data": "train_and_validation_only",
        "locked_oos_capability": "not_injected",
    }
    family = experiment_registry.register_family(
        context=context,
        experiment_type="bounded_parameter_code_optimization",
        definition=definition,
        campaign_revision_hash=campaign_revision_hash,
    )
    campaign_identity = (
        {
            "campaign_id": revision.campaign.campaign_id,
            "campaign_hash": revision.campaign.content_hash,
            "revision_hash": revision.content_hash,
            "authority_hash": revision.authority_hash,
            "analysis_policy_hash": revision.campaign.analysis_policy_hash,
        }
        if revision is not None
        else None
    )

    start = time.monotonic()
    outcomes: list[CandidateOutcome] = []
    eligible: list[CandidateOutcome] = []
    failure_count = 0
    no_improvement_count = 0
    best_value: float | None = None
    stopped_reason = "candidate_budget_exhausted"
    paused = False
    order = _candidate_order(family_candidates, run_contract.seed)

    for attempt_number, candidate_index in enumerate(order):
        if attempt_number >= budget.max_candidates:
            break
        elapsed = time.monotonic() - start
        if elapsed >= budget.max_wallclock_seconds:
            stopped_reason = "wallclock_budget_exhausted"
            break
        if failure_count >= budget.max_failures:
            stopped_reason = "failure_budget_exhausted"
            break
        if (
            budget.early_stop_patience is not None
            and no_improvement_count >= budget.early_stop_patience
        ):
            stopped_reason = "early_stop_patience_exhausted"
            break

        candidate = family_candidates[candidate_index]
        try:
            experiment_registry.claim_attempt(
                context=context,
                family_id=family.family_id,
                attempt_number=attempt_number,
                stage="candidate",
                payload={"candidate_id": candidate.candidate_id},
                max_family_size=budget.max_family_size,
            )
        except CampaignBudgetExhaustedError:
            stopped_reason = "campaign_budget_exhausted"
            break
        except ExperimentBudgetExhaustedError:
            stopped_reason = "family_budget_exhausted"
            break
        decision = control(candidate) if control is not None else HumanControlDecision("continue")
        if not isinstance(decision, HumanControlDecision):
            raise OptimizationContractError("control 必须返回 HumanControlDecision")
        if decision.action is ControlAction.PAUSE:
            experiment_registry.record_attempt(
                context=context,
                family_id=family.family_id,
                attempt_number=attempt_number,
                stage="control.pause",
                status=ExperimentStatus.PAUSED,
                payload={
                    "candidate_id": candidate.candidate_id,
                    "actor": decision.actor,
                    "note_hash": decision.note_hash,
                },
            )
            stopped_reason = "human_paused"
            paused = True
            break
        if decision.action is ControlAction.REJECT:
            outcome = CandidateOutcome(
                candidate_id=candidate.candidate_id,
                attempt_number=attempt_number,
                status=ExperimentStatus.REJECTED.value,
                train_metrics={},
                validation_metrics={},
                objective_value=None,
                failed_constraints=(),
                reason_code="human_rejected",
            )
            outcomes.append(outcome)
            experiment_registry.record_attempt(
                context=context,
                family_id=family.family_id,
                attempt_number=attempt_number,
                stage="candidate",
                status=ExperimentStatus.REJECTED,
                payload={
                    **outcome.to_dict(),
                    "actor": decision.actor,
                    "note_hash": decision.note_hash,
                },
            )
            continue
        if decision.note_hash is not None:
            experiment_registry.record_attempt(
                context=context,
                family_id=family.family_id,
                attempt_number=attempt_number,
                stage="control.annotation",
                status=ExperimentStatus.SUCCESS,
                payload={
                    "candidate_id": candidate.candidate_id,
                    "actor": decision.actor,
                    "note_hash": decision.note_hash,
                },
            )

        relation_failed: list[str] = []
        try:
            for relation in relation_tuple:
                if not relation.evaluate(candidate.parameters):
                    relation_failed.append(f"{relation.left}{relation.operator}{relation.right}")
        except OptimizationContractError:
            relation_failed.append("parameter_relation_unverifiable")
        if relation_failed:
            failure_count += 1
            outcome = CandidateOutcome(
                candidate_id=candidate.candidate_id,
                attempt_number=attempt_number,
                status=ExperimentStatus.VALIDATION_ERROR.value,
                train_metrics={},
                validation_metrics={},
                objective_value=None,
                failed_constraints=tuple(relation_failed),
                reason_code="parameter_relation_failed",
            )
            outcomes.append(outcome)
            experiment_registry.record_attempt(
                context=context,
                family_id=family.family_id,
                attempt_number=attempt_number,
                stage="candidate",
                status=ExperimentStatus.VALIDATION_ERROR,
                payload=outcome.to_dict(),
            )
            continue

        remaining = max(0.0, budget.max_wallclock_seconds - (time.monotonic() - start))
        try:
            evaluation = evaluator(
                EvaluationRequest(
                    candidate=candidate,
                    data_session=data_session,
                    contract=run_contract,
                    remaining_wallclock_seconds=remaining,
                )
            )
            if not isinstance(evaluation, CandidateEvaluation):
                raise OptimizationContractError("evaluator 必须返回 CandidateEvaluation")
        except BaseException as exc:  # diagnostics never refund claims or swallow cancellation
            failure_count += 1
            cancelled = not isinstance(exc, Exception)
            diagnostic = _failure_diagnostic(exc, run_contract, redaction_secrets)
            outcome = CandidateOutcome(
                candidate_id=candidate.candidate_id,
                attempt_number=attempt_number,
                status=ExperimentStatus.ERROR.value,
                train_metrics={},
                validation_metrics={},
                objective_value=None,
                failed_constraints=(),
                reason_code="evaluation_cancelled" if cancelled else "evaluation_error",
                error=diagnostic,
            )
            outcomes.append(outcome)
            try:
                experiment_registry.record_attempt(
                    context=context,
                    family_id=family.family_id,
                    attempt_number=attempt_number,
                    stage="candidate",
                    status=ExperimentStatus.ERROR,
                    payload={**outcome.to_dict(), "error_type": diagnostic["error_type"]},
                )
            except BaseException:
                if not cancelled:
                    raise
            if cancelled:
                raise
            continue

        if time.monotonic() - start > budget.max_wallclock_seconds:
            failure_count += 1
            outcome = CandidateOutcome(
                candidate_id=candidate.candidate_id,
                attempt_number=attempt_number,
                status=ExperimentStatus.REJECTED.value,
                train_metrics=evaluation.train_metrics,
                validation_metrics=evaluation.validation_metrics,
                objective_value=None,
                failed_constraints=(),
                reason_code="wallclock_exceeded_during_evaluation",
            )
            outcomes.append(outcome)
            experiment_registry.record_attempt(
                context=context,
                family_id=family.family_id,
                attempt_number=attempt_number,
                stage="candidate",
                status=ExperimentStatus.REJECTED,
                payload=outcome.to_dict(),
            )
            stopped_reason = "wallclock_budget_exhausted"
            break

        objective_value = evaluation.validation_metrics.get(objective.metric)
        if objective_value is None:
            failure_count += 1
            failed = ()
            reason_code = "validation_objective_undefined"
            status = ExperimentStatus.REJECTED
        else:
            failed = tuple(
                f"{item.metric}{item.operator}{item.threshold}"
                for item in constraint_tuple
                if not item.evaluate(evaluation.validation_metrics)
            )
            reason_code = "hard_constraint_failed" if failed else None
            status = ExperimentStatus.REJECTED if failed else ExperimentStatus.SUCCESS
        outcome = CandidateOutcome(
            candidate_id=candidate.candidate_id,
            attempt_number=attempt_number,
            status=status.value,
            train_metrics=evaluation.train_metrics,
            validation_metrics=evaluation.validation_metrics,
            objective_value=objective_value,
            failed_constraints=failed,
            reason_code=reason_code,
        )
        outcomes.append(outcome)
        experiment_registry.record_attempt(
            context=context,
            family_id=family.family_id,
            attempt_number=attempt_number,
            stage="candidate",
            status=status,
            payload=outcome.to_dict(),
        )
        if status is ExperimentStatus.SUCCESS:
            eligible.append(outcome)
            improved = (
                best_value is None
                or (objective.direction == "maximize" and objective_value > best_value)
                or (objective.direction == "minimize" and objective_value < best_value)
            )
            if improved:
                best_value = objective_value
                no_improvement_count = 0
            else:
                no_improvement_count += 1
        else:
            no_improvement_count += 1

    # Verify data identity again after all candidate evaluations.
    if _validate_data_contract(data_session, run_contract) != data_identity:
        raise OptimizationContractError("优化期间 DEV snapshot 身份发生变化")

    if paused:
        ranked = ()
        recommended = None
        status = OptimizationRunStatus.PAUSED
    elif eligible:
        reverse = objective.direction == "maximize"
        ranked_outcomes = sorted(
            eligible,
            key=lambda item: (
                -float(item.objective_value) if reverse else float(item.objective_value),
                item.candidate_id,
            ),
        )
        ranked = tuple(item.candidate_id for item in ranked_outcomes)
        recommended = ranked[0]
        status = OptimizationRunStatus.CANDIDATE_RECOMMENDED
        for item in ranked_outcomes:
            experiment_registry.record_attempt(
                context=context,
                family_id=family.family_id,
                attempt_number=item.attempt_number,
                stage="selection",
                status=(
                    ExperimentStatus.ACCEPTED
                    if item.candidate_id == recommended
                    else ExperimentStatus.REJECTED
                ),
                payload={
                    "candidate_id": item.candidate_id,
                    "objective": objective.to_dict(),
                    "objective_value": item.objective_value,
                    "rank": ranked.index(item.candidate_id) + 1,
                },
            )
    else:
        ranked = ()
        recommended = None
        status = OptimizationRunStatus.NO_CANDIDATE

    payload = _result_payload(
        family_id=family.family_id,
        status=status,
        recommended=recommended,
        ranked=ranked,
        outcomes=outcomes,
        stopped_reason=stopped_reason,
        data_snapshot=data_identity,
        contract=run_contract,
        campaign_identity=campaign_identity,
    )
    return OptimizationResult(
        family_id=family.family_id,
        status=status,
        recommended_candidate_id=recommended,
        ranked_candidate_ids=ranked,
        outcomes=tuple(outcomes),
        stopped_reason=stopped_reason,
        result_hash=_hash(payload),
        data_snapshot=data_identity,
        run_contract=run_contract,
        campaign_identity=campaign_identity,
    )


def freeze_optimization_candidate(
    result: OptimizationResult,
    *,
    candidate_id: str,
    approved_by: str,
    approval_reference: str,
    experiment_registry: ExperimentRegistry,
    experiment_context: Mapping[str, Any] | object,
) -> FrozenOptimizationCandidate:
    """Append an explicit human freeze; recommendation alone is never promotion."""
    if not isinstance(result, OptimizationResult):
        raise OptimizationContractError("只有统一 M6 OptimizationResult 可以冻结")
    if result.status is not OptimizationRunStatus.CANDIDATE_RECOMMENDED:
        raise OptimizationContractError("没有可冻结的合格候选")
    if candidate_id not in result.ranked_candidate_ids:
        raise OptimizationContractError("只能冻结通过全部硬约束的候选")
    actor = _required_text(approved_by, "approved_by")
    reference = _required_text(approval_reference, "approval_reference")
    approval_hash = hashlib.sha256(reference.encode("utf-8")).hexdigest()
    payload = {
        "schema_version": "quantfactory.frozen-optimization-candidate.v1",
        "family_id": result.family_id,
        "candidate_id": candidate_id,
        "optimization_result_hash": result.result_hash,
        "approved_by": actor,
        "approval_reference_hash": approval_hash,
    }
    frozen = FrozenOptimizationCandidate(
        family_id=result.family_id,
        candidate_id=candidate_id,
        optimization_result_hash=result.result_hash,
        approved_by=actor,
        approval_reference_hash=approval_hash,
        freeze_hash=_hash(payload),
    )
    attempt = next(
        outcome.attempt_number
        for outcome in result.outcomes
        if outcome.candidate_id == candidate_id
    )
    experiment_registry.record_attempt(
        context=experiment_context,
        family_id=result.family_id,
        attempt_number=attempt,
        stage="human.freeze",
        status=ExperimentStatus.FROZEN,
        payload=frozen.to_dict(),
    )
    return frozen
