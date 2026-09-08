"""Aggregate M7 development evidence without unlocking the locked OOS."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from src.anti_overfit.capacity_surface import CapacitySurfaceReport
from src.anti_overfit.family_statistics import FamilyStatisticsReport
from src.anti_overfit.pbo import PBOReport
from src.anti_overfit.perturbation import PerturbationReport


class M7GateError(ValueError):
    """M7 evidence belongs to different candidates, families, or calendars."""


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


def _probability(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise M7GateError(f"{field} 必须是 [0, 1] 有限数")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise M7GateError(f"{field} 必须是 [0, 1] 有限数")
    return result


def _verify_report_hash(payload: dict[str, object], field: str) -> None:
    """Recompute the sealed body before using any reported gate conclusion."""
    declared = payload.pop("report_hash", None)
    payload.pop("research_ready", None)
    payload.pop("blockers", None)
    try:
        computed = _canonical_hash(payload)
    except (TypeError, ValueError) as exc:
        raise M7GateError(f"{field} report_hash 内容无法规范化") from exc
    if declared != computed:
        raise M7GateError(f"{field} report_hash 与内容不一致")


@dataclass(frozen=True, slots=True)
class M7EngineeringReport:
    """One identity-bound development gate; never a locked-OOS decision."""

    candidate_id: str
    status: str
    maximum_family_reality_check_p_value: float
    maximum_pbo_probability: float
    minimum_deflated_sharpe_probability: float
    observed_family_reality_check_p_value: float | None
    observed_pbo_probability: float | None
    observed_deflated_sharpe_probability: float | None
    evidence_hashes: tuple[tuple[str, str], ...]
    report_hash: str

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def blockers(self) -> tuple[str, ...]:
        result = ["locked_oos_not_evaluated"]
        if self.status == "INDETERMINATE":
            result.append("m7_development_evidence_indeterminate")
        elif self.status == "BLOCKED":
            result.append("m7_development_gate_failed")
        return tuple(result)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.m7-engineering-gate.v1",
            "candidate_id": self.candidate_id,
            "status": self.status,
            "thresholds": {
                "maximum_family_reality_check_p_value": (self.maximum_family_reality_check_p_value),
                "maximum_pbo_probability": self.maximum_pbo_probability,
                "minimum_deflated_sharpe_probability": (self.minimum_deflated_sharpe_probability),
            },
            "observed": {
                "family_reality_check_p_value": (self.observed_family_reality_check_p_value),
                "pbo_probability": self.observed_pbo_probability,
                "deflated_sharpe_probability": (self.observed_deflated_sharpe_probability),
            },
            "evidence_hashes": dict(self.evidence_hashes),
            "research_ready": self.research_ready,
            "blockers": list(self.blockers),
            "report_hash": self.report_hash,
        }


def evaluate_m7_engineering_gate(
    family_statistics: FamilyStatisticsReport,
    pbo: PBOReport,
    perturbation: PerturbationReport,
    capacity_surface: CapacitySurfaceReport,
    *,
    candidate_id: str,
    maximum_family_reality_check_p_value: float,
    maximum_pbo_probability: float,
    minimum_deflated_sharpe_probability: float,
) -> M7EngineeringReport:
    """Bind four M7 evidence classes and apply only caller-declared thresholds."""
    if not isinstance(family_statistics, FamilyStatisticsReport):
        raise TypeError("family_statistics 必须是 FamilyStatisticsReport")
    if not isinstance(pbo, PBOReport):
        raise TypeError("pbo 必须是 PBOReport")
    if not isinstance(perturbation, PerturbationReport):
        raise TypeError("perturbation 必须是 PerturbationReport")
    if not isinstance(capacity_surface, CapacitySurfaceReport):
        raise TypeError("capacity_surface 必须是 CapacitySurfaceReport")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise M7GateError("candidate_id 必须是非空字符串")
    if perturbation.candidate_id != candidate_id or capacity_surface.candidate_id != candidate_id:
        raise M7GateError("扰动与容量证据必须绑定同一冻结候选")
    candidate_ids = {item.candidate_id for item in family_statistics.candidates}
    if candidate_id not in candidate_ids:
        raise M7GateError("冻结候选不在家族统计证据中")
    if (
        family_statistics.dates_hash != pbo.dates_hash
        or family_statistics.candidate_ids_hash != pbo.candidate_ids_hash
        or family_statistics.session_count != pbo.session_count
        or family_statistics.scored_candidate_count != pbo.candidate_count
        or family_statistics.family_candidate_count != pbo.family_candidate_count
    ):
        raise M7GateError("家族统计与 PBO 必须使用同一日历和完整候选家族")

    for field, report in (
        ("family_statistics", family_statistics),
        ("pbo", pbo),
        ("perturbation", perturbation),
        ("capacity_surface", capacity_surface),
    ):
        _verify_report_hash(report.to_dict(), field)
    for index, surface_slice in enumerate(capacity_surface.slices):
        _verify_report_hash(surface_slice.capacity.to_dict(), f"capacity_surface.slices[{index}]")

    reality_threshold = _probability(
        maximum_family_reality_check_p_value,
        "maximum_family_reality_check_p_value",
    )
    pbo_threshold = _probability(maximum_pbo_probability, "maximum_pbo_probability")
    dsr_threshold = _probability(
        minimum_deflated_sharpe_probability,
        "minimum_deflated_sharpe_probability",
    )
    candidate_statistic = next(
        item for item in family_statistics.candidates if item.candidate_id == candidate_id
    )
    observed_reality = family_statistics.family_reality_check_p_value
    observed_pbo = pbo.probability_of_backtest_overfitting
    observed_dsr = candidate_statistic.deflated_sharpe_probability

    capacity_statuses = {item.capacity.capacity_status for item in capacity_surface.slices}
    capacity_indeterminate = (
        not capacity_surface.slices
        or capacity_surface.return_improvement_slice_count > 0
        or capacity_surface.non_monotonic_slice_count > 0
        or bool(capacity_statuses & {"INDETERMINATE_NON_MONOTONIC", "LOWER_BOUND_ONLY"})
    )
    evidence_indeterminate = (
        family_statistics.reality_check_status != "COMPUTED_FULL_FAMILY"
        or family_statistics.dsr_status != "COMPUTED"
        or pbo.status != "COMPUTED_FULL_FAMILY"
        or observed_reality is None
        or observed_pbo is None
        or observed_dsr is None
        or perturbation.status.startswith("INDETERMINATE")
        or capacity_indeterminate
    )
    gate_failed = (
        perturbation.status != "PASSED"
        or "BELOW_TESTED_BASELINE" in capacity_statuses
        or (observed_reality is not None and observed_reality > reality_threshold)
        or (observed_pbo is not None and observed_pbo > pbo_threshold)
        or (observed_dsr is not None and observed_dsr < dsr_threshold)
    )
    status = (
        "BLOCKED"
        if gate_failed
        else "INDETERMINATE" if evidence_indeterminate else "ENGINEERING_VALID"
    )
    evidence_hashes = tuple(
        sorted(
            {
                "capacity_surface": capacity_surface.report_hash,
                "family_statistics": family_statistics.report_hash,
                "pbo": pbo.report_hash,
                "perturbation": perturbation.report_hash,
            }.items()
        )
    )
    body: dict[str, object] = {
        "schema_version": "quantfactory.m7-engineering-gate.v1",
        "candidate_id": candidate_id,
        "status": status,
        "thresholds": {
            "maximum_family_reality_check_p_value": reality_threshold,
            "maximum_pbo_probability": pbo_threshold,
            "minimum_deflated_sharpe_probability": dsr_threshold,
        },
        "observed": {
            "family_reality_check_p_value": observed_reality,
            "pbo_probability": observed_pbo,
            "deflated_sharpe_probability": observed_dsr,
        },
        "evidence_hashes": dict(evidence_hashes),
    }
    return M7EngineeringReport(
        candidate_id=candidate_id,
        status=status,
        maximum_family_reality_check_p_value=reality_threshold,
        maximum_pbo_probability=pbo_threshold,
        minimum_deflated_sharpe_probability=dsr_threshold,
        observed_family_reality_check_p_value=observed_reality,
        observed_pbo_probability=observed_pbo,
        observed_deflated_sharpe_probability=observed_dsr,
        evidence_hashes=evidence_hashes,
        report_hash=_canonical_hash(body),
    )


__all__ = ["M7EngineeringReport", "M7GateError", "evaluate_m7_engineering_gate"]
