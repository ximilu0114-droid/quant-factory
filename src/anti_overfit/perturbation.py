"""Bounded perturbation evidence replayed through the existing daily runner."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from src.backtest.runner import BacktestResult, DailyBacktestRunner

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


class PerturbationError(ValueError):
    """A perturbation grid or runner result is incomplete or incomparable."""


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _hash(value: object, field: str) -> str:
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise PerturbationError(f"{field} 必须是 64 位小写 SHA-256")
    return value


def _finite(value: object, field: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PerturbationError(f"{field} 必须是有限数")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise PerturbationError(f"{field} 必须是有限非负数")
    return result


@dataclass(frozen=True, slots=True)
class PerturbationSpec:
    """One predeclared scenario; severity is ordered only within a dimension."""

    scenario_id: str
    dimension: str
    severity: float
    configuration_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id:
            raise PerturbationError("scenario_id 必须是非空字符串")
        if not isinstance(self.dimension, str) or not self.dimension:
            raise PerturbationError("dimension 必须是非空字符串")
        object.__setattr__(self, "severity", _finite(self.severity, "severity", nonnegative=True))
        _hash(self.configuration_hash, "configuration_hash")

    def to_dict(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "dimension": self.dimension,
            "severity": self.severity,
            "configuration_hash": self.configuration_hash,
        }


@dataclass(frozen=True, slots=True)
class PerturbationObservation:
    """Outcome of one actual runner replay."""

    spec: PerturbationSpec
    total_return: float
    max_drawdown: float
    total_cost: float
    requested_shares: int
    dealt_shares: int
    ledger_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.spec, PerturbationSpec):
            raise PerturbationError("spec 必须是 PerturbationSpec")
        for field in ("total_return", "max_drawdown", "total_cost"):
            object.__setattr__(self, field, _finite(getattr(self, field), field))
        if self.total_cost < 0:
            raise PerturbationError("total_cost 不得为负")
        for field in ("requested_shares", "dealt_shares"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PerturbationError(f"{field} 必须是非负整数")
        if self.dealt_shares > self.requested_shares:
            raise PerturbationError("dealt_shares 不得超过 requested_shares")
        _hash(self.ledger_hash, "ledger_hash")

    @property
    def quantity_fill_ratio(self) -> float | None:
        if self.requested_shares == 0:
            return None
        return self.dealt_shares / self.requested_shares

    def to_dict(self) -> dict[str, object]:
        return {
            **self.spec.to_dict(),
            "total_return": self.total_return,
            "max_drawdown": self.max_drawdown,
            "total_cost": self.total_cost,
            "requested_shares": self.requested_shares,
            "dealt_shares": self.dealt_shares,
            "quantity_fill_ratio": self.quantity_fill_ratio,
            "ledger_hash": self.ledger_hash,
        }


@dataclass(frozen=True, slots=True)
class PerturbationAssessment:
    observation: PerturbationObservation
    return_degradation: float
    maximum_allowed_degradation: float
    passed: bool
    anomalous_improvement: bool

    def to_dict(self) -> dict[str, object]:
        return {
            **self.observation.to_dict(),
            "return_degradation": self.return_degradation,
            "maximum_allowed_degradation": self.maximum_allowed_degradation,
            "passed": self.passed,
            "anomalous_improvement": self.anomalous_improvement,
        }


@dataclass(frozen=True, slots=True)
class PerturbationReport:
    candidate_id: str
    status: str
    baseline_scenario_id: str
    baseline_return: float
    required_dimensions: tuple[str, ...]
    maximum_allowed_improvement: float
    assessments: tuple[PerturbationAssessment, ...]
    report_hash: str

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def blockers(self) -> tuple[str, ...]:
        result = ["locked_oos_not_evaluated"]
        if self.status != "PASSED":
            result.append("perturbation_gate_failed")
        return tuple(result)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.perturbation-replay.v1",
            "candidate_id": self.candidate_id,
            "status": self.status,
            "baseline_scenario_id": self.baseline_scenario_id,
            "baseline_return": self.baseline_return,
            "required_dimensions": list(self.required_dimensions),
            "maximum_allowed_improvement": self.maximum_allowed_improvement,
            "assessments": [item.to_dict() for item in self.assessments],
            "research_ready": self.research_ready,
            "blockers": list(self.blockers),
            "report_hash": self.report_hash,
        }


def _validated_policy(
    required_dimensions: Sequence[str],
    maximum_return_degradation: Mapping[str, float],
    maximum_allowed_improvement: float,
) -> tuple[tuple[str, ...], dict[str, float], float]:
    required = tuple(required_dimensions)
    if not required or any(not isinstance(item, str) or not item for item in required):
        raise PerturbationError("required_dimensions 必须是非空字符串序列")
    if len(required) != len(set(required)):
        raise PerturbationError("required_dimensions 不得重复")
    if set(maximum_return_degradation) != set(required):
        raise PerturbationError("maximum_return_degradation 必须精确覆盖所有维度")
    degradation = {
        dimension: _finite(value, f"maximum_return_degradation[{dimension}]", nonnegative=True)
        for dimension, value in maximum_return_degradation.items()
    }
    improvement = _finite(
        maximum_allowed_improvement,
        "maximum_allowed_improvement",
        nonnegative=True,
    )
    return required, degradation, improvement


def evaluate_perturbation_matrix(
    observations: Sequence[PerturbationObservation],
    *,
    candidate_id: str,
    baseline_scenario_id: str,
    required_dimensions: Sequence[str],
    maximum_return_degradation: Mapping[str, float],
    maximum_allowed_improvement: float,
) -> PerturbationReport:
    """Evaluate a complete predeclared matrix with no compensating score."""
    if not isinstance(candidate_id, str) or not candidate_id:
        raise PerturbationError("candidate_id 必须是非空字符串")
    if len(observations) < 2 or any(
        not isinstance(item, PerturbationObservation) for item in observations
    ):
        raise PerturbationError("observations 必须至少包含基线和一个扰动")
    required, degradation_policy, improvement_policy = _validated_policy(
        required_dimensions,
        maximum_return_degradation,
        maximum_allowed_improvement,
    )
    by_id = {item.spec.scenario_id: item for item in observations}
    if len(by_id) != len(observations):
        raise PerturbationError("scenario_id 不得重复")
    baseline = by_id.get(baseline_scenario_id)
    if baseline is None or baseline.spec.dimension != "baseline" or baseline.spec.severity != 0:
        raise PerturbationError("基线必须存在且 dimension=baseline、severity=0")
    stressed = [item for item in observations if item is not baseline]
    observed_dimensions = {item.spec.dimension for item in stressed}
    if observed_dimensions != set(required):
        raise PerturbationError("扰动观测必须精确覆盖 required_dimensions")
    if any(item.spec.severity <= 0 for item in stressed):
        raise PerturbationError("非基线扰动 severity 必须为正")
    if len({item.spec.configuration_hash for item in observations}) != len(observations):
        raise PerturbationError("每个扰动必须有独立 configuration_hash")
    if len({item.ledger_hash for item in observations}) != len(observations):
        raise PerturbationError("每个扰动必须有独立 ledger_hash")

    assessments: list[PerturbationAssessment] = []
    for item in sorted(stressed, key=lambda value: (value.spec.dimension, value.spec.severity)):
        degradation = baseline.total_return - item.total_return
        anomalous_improvement = item.total_return - baseline.total_return > improvement_policy
        passed = (
            degradation <= degradation_policy[item.spec.dimension] and not anomalous_improvement
        )
        assessments.append(
            PerturbationAssessment(
                observation=item,
                return_degradation=float(degradation),
                maximum_allowed_degradation=degradation_policy[item.spec.dimension],
                passed=passed,
                anomalous_improvement=anomalous_improvement,
            )
        )

    # Increasing severity within the same stress dimension must not fail then
    # pass.  Such a curve is evidence of an unresolved interaction, not relief.
    non_monotonic = False
    grouped: dict[str, list[PerturbationAssessment]] = defaultdict(list)
    for item in assessments:
        grouped[item.observation.spec.dimension].append(item)
    for dimension_assessments in grouped.values():
        failed = False
        for item in dimension_assessments:
            if not item.passed:
                failed = True
            elif failed:
                non_monotonic = True
    status = (
        "INDETERMINATE_NON_MONOTONIC"
        if non_monotonic
        else "PASSED" if all(item.passed for item in assessments) else "BLOCKED"
    )
    body: dict[str, object] = {
        "schema_version": "quantfactory.perturbation-replay.v1",
        "candidate_id": candidate_id,
        "status": status,
        "baseline_scenario_id": baseline_scenario_id,
        "baseline_return": baseline.total_return,
        "required_dimensions": list(required),
        "maximum_allowed_improvement": improvement_policy,
        "assessments": [item.to_dict() for item in assessments],
    }
    return PerturbationReport(
        candidate_id=candidate_id,
        status=status,
        baseline_scenario_id=baseline_scenario_id,
        baseline_return=baseline.total_return,
        required_dimensions=required,
        maximum_allowed_improvement=improvement_policy,
        assessments=tuple(assessments),
        report_hash=_canonical_hash(body),
    )


def _observation(result: BacktestResult, spec: PerturbationSpec) -> PerturbationObservation:
    requested = 0
    dealt = 0
    for order in result.orders:
        requested += int(order.desired_shares)
        dealt += int(order.dealt_shares)
    return PerturbationObservation(
        spec=spec,
        total_return=float(result.total_return),
        max_drawdown=float(result.max_drawdown),
        total_cost=math.fsum(float(item.total_cost) for item in result.trades),
        requested_shares=requested,
        dealt_shares=dealt,
        ledger_hash=result.ledger_hash,
    )


def replay_runner_perturbations(
    specs: Sequence[PerturbationSpec],
    *,
    candidate_id: str,
    runner_factory: Callable[[PerturbationSpec], DailyBacktestRunner],
    baseline_scenario_id: str,
    required_dimensions: Sequence[str],
    maximum_return_degradation: Mapping[str, float],
    maximum_allowed_improvement: float,
    max_replays: int,
) -> PerturbationReport:
    """Run each scenario serially through a fresh existing runner."""
    if not callable(runner_factory):
        raise PerturbationError("runner_factory 必须可调用")
    if isinstance(max_replays, bool) or not isinstance(max_replays, int) or max_replays < 1:
        raise PerturbationError("max_replays 必须是正整数")
    if not specs or len(specs) > max_replays:
        raise PerturbationError("specs 为空或超过 max_replays")
    observations: list[PerturbationObservation] = []
    for spec in specs:
        if not isinstance(spec, PerturbationSpec):
            raise PerturbationError("specs 必须全部为 PerturbationSpec")
        runner = runner_factory(spec)
        if not isinstance(runner, DailyBacktestRunner):
            raise PerturbationError("runner_factory 必须返回 DailyBacktestRunner")
        observations.append(_observation(runner.run(), spec))
    return evaluate_perturbation_matrix(
        observations,
        candidate_id=candidate_id,
        baseline_scenario_id=baseline_scenario_id,
        required_dimensions=required_dimensions,
        maximum_return_degradation=maximum_return_degradation,
        maximum_allowed_improvement=maximum_allowed_improvement,
    )


__all__ = [
    "PerturbationAssessment",
    "PerturbationError",
    "PerturbationObservation",
    "PerturbationReport",
    "PerturbationSpec",
    "evaluate_perturbation_matrix",
    "replay_runner_perturbations",
]
