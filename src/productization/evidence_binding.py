"""Construct signed lifecycle requests from verified in-memory stage evidence."""

from __future__ import annotations

import hashlib
import json

from src.anti_overfit.m7_gate import M7EngineeringReport
from src.backtest.m2_gate import M2EngineeringReport
from src.evaluation.evidence import SealedEvidenceBundle, verify_evidence_bundle
from src.experiments.m4_gate import M4EngineeringReport
from src.forward_validation.ledger import (
    ForwardCampaign,
    ForwardObservationMode,
    ForwardObservationReport,
)
from src.locked_evaluator import (
    LockedEvaluationContractError,
    LockedEvaluationOutcomeStatus,
    LockedEvaluationReceipt,
    verify_locked_evaluation_receipt,
)
from src.optimization.orchestrator import (
    FrozenOptimizationCandidate,
    OptimizationCandidate,
    OptimizationResult,
    OptimizationRunStatus,
)
from src.strategy_factory.artifact import StrategyArtifact

from .lifecycle import CandidateStage, LifecycleError, LifecycleTransitionRequest


def _hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _m2_hash(report: M2EngineeringReport) -> str:
    body = {
        "schema_version": "quantfactory.m2-engineering-gate.v1",
        "status": "ENGINEERING_VALID",
        "runner_source_hash": report.runner_source_hash,
        "scenario_evidence": [
            {
                "scenario_id": item.scenario_id,
                "status": item.status,
                "evidence_hash": item.evidence_hash,
            }
            for item in report.scenario_evidence
        ],
    }
    return _hash(body)


def _m4_hash(report: M4EngineeringReport) -> str:
    body = {
        "schema_version": "quantfactory.m4-engineering-gate.v1",
        "status": "ENGINEERING_VALID",
        "family_id": report.family_id,
        "protocol_hash": report.protocol_hash,
        "snapshot_id": report.snapshot_id,
        "experiment_event_count": report.experiment_event_count,
        "family_attempt_event_count": report.family_attempt_event_count,
        "family_candidate_count": report.family_candidate_count,
        "schedule_hash": report.schedule_hash,
        "nested_result_hash": report.nested_result_hash,
        "stitched_oos_returns_hash": report.stitched_oos_returns_hash,
        "isolation_proof_hash": report.isolation_proof_hash,
    }
    return _hash(body)


def _m6_hash(result: OptimizationResult) -> str:
    body = {
        "schema_version": "quantfactory.bounded-optimization-result.v1",
        "family_id": result.family_id,
        "status": result.status.value,
        "recommended_candidate_id": result.recommended_candidate_id,
        "ranked_candidate_ids": list(result.ranked_candidate_ids),
        "outcomes": [outcome.to_dict() for outcome in result.outcomes],
        "stopped_reason": result.stopped_reason,
        "data_snapshot": dict(result.data_snapshot),
        "run_contract": result.run_contract.to_dict(),
    }
    return _hash(body)


def _m7_hash(report: M7EngineeringReport) -> str:
    body = {
        "schema_version": "quantfactory.m7-engineering-gate.v1",
        "candidate_id": report.candidate_id,
        "status": report.status,
        "thresholds": {
            "maximum_family_reality_check_p_value": (report.maximum_family_reality_check_p_value),
            "maximum_pbo_probability": report.maximum_pbo_probability,
            "minimum_deflated_sharpe_probability": (report.minimum_deflated_sharpe_probability),
        },
        "observed": {
            "family_reality_check_p_value": report.observed_family_reality_check_p_value,
            "pbo_probability": report.observed_pbo_probability,
            "deflated_sharpe_probability": report.observed_deflated_sharpe_probability,
        },
        "evidence_hashes": dict(report.evidence_hashes),
    }
    return _hash(body)


def _forward_hash(report: ForwardObservationReport) -> str:
    body = {
        "schema_version": "quantfactory.forward-observation-report.v1",
        "campaign_id": report.campaign_id,
        "campaign_mode": report.campaign_mode.value,
        "decision_count": report.decision_count,
        "replay_count": report.replay_count,
        "pending_decision_count": report.pending_decision_count,
        "forward_eligible_replay_count": report.forward_eligible_replay_count,
        "historical_drill_replay_count": report.historical_drill_replay_count,
        "time_travel_violation_count": report.time_travel_violation_count,
        "unexplained_ledger_difference_count": (report.unexplained_ledger_difference_count),
        "current_consecutive_clean_sessions": report.current_consecutive_clean_sessions,
        "maximum_consecutive_clean_sessions": report.maximum_consecutive_clean_sessions,
        "unresolved_anomalies": [list(item) for item in report.unresolved_anomalies],
        "engineering_20_status": report.engineering_20_status,
        "behavior_60_status": report.behavior_60_status,
        "event_count": report.event_count,
        "chain_head_hash": report.chain_head_hash,
    }
    return _hash(body)


def engineering_valid_request(
    *,
    candidate_id: str,
    m2_report: M2EngineeringReport,
    m3_bundle: SealedEvidenceBundle,
    m4_report: M4EngineeringReport,
    strategy_artifact: StrategyArtifact,
    optimization_candidate: OptimizationCandidate,
    m6_result: OptimizationResult,
    m7_report: M7EngineeringReport,
    actor: str,
    reason: str,
    nonce: str,
) -> LifecycleTransitionRequest:
    """Bind the first lifecycle step to six verified engineering objects."""
    if not isinstance(m2_report, M2EngineeringReport) or m2_report.status != "ENGINEERING_VALID":
        raise LifecycleError("M2 必须是 ENGINEERING_VALID report")
    if m2_report.report_hash != _m2_hash(m2_report):
        raise LifecycleError("M2 report_hash 与内容不一致")
    if not isinstance(m3_bundle, SealedEvidenceBundle):
        raise LifecycleError("M3 必须是 SealedEvidenceBundle")
    verified_m3 = verify_evidence_bundle(m3_bundle.root)
    if verified_m3.manifest_hash != m3_bundle.manifest_hash:
        raise LifecycleError("M3 evidence bundle 身份变化")
    if not isinstance(m4_report, M4EngineeringReport) or m4_report.status != "ENGINEERING_VALID":
        raise LifecycleError("M4 必须是 ENGINEERING_VALID report")
    if m4_report.report_hash != _m4_hash(m4_report):
        raise LifecycleError("M4 report_hash 与内容不一致")
    if not isinstance(strategy_artifact, StrategyArtifact):
        raise LifecycleError("M5 必须是 StrategyArtifact")
    if not isinstance(optimization_candidate, OptimizationCandidate):
        raise LifecycleError("M6 必须显式绑定 OptimizationCandidate")
    if optimization_candidate.candidate_id != candidate_id:
        raise LifecycleError("M6 candidate object 与 lifecycle candidate_id 不一致")
    if optimization_candidate.payload.get("artifact_hash") != strategy_artifact.artifact_hash:
        raise LifecycleError("M6 candidate 未绑定当前 StrategyArtifact")
    if not isinstance(m6_result, OptimizationResult):
        raise LifecycleError("M6 必须是 OptimizationResult")
    if m6_result.status is not OptimizationRunStatus.CANDIDATE_RECOMMENDED:
        raise LifecycleError("M6 必须有不可放宽约束下的推荐候选")
    if m6_result.recommended_candidate_id != candidate_id:
        raise LifecycleError("M6 recommended candidate 与 lifecycle candidate_id 不一致")
    if m6_result.result_hash != _m6_hash(m6_result):
        raise LifecycleError("M6 result_hash 与内容不一致")
    if not isinstance(m7_report, M7EngineeringReport) or m7_report.status != "ENGINEERING_VALID":
        raise LifecycleError("M7 必须是 ENGINEERING_VALID report")
    if m7_report.candidate_id != candidate_id:
        raise LifecycleError("M7 candidate_id 与 lifecycle candidate_id 不一致")
    if m7_report.report_hash != _m7_hash(m7_report):
        raise LifecycleError("M7 report_hash 与内容不一致")
    return LifecycleTransitionRequest(
        candidate_id=candidate_id,
        from_stage=CandidateStage.IDEA,
        to_stage=CandidateStage.ENGINEERING_VALID,
        evidence_hashes={
            "m2_engineering_report_hash": m2_report.report_hash,
            "m3_evidence_manifest_hash": verified_m3.manifest_hash,
            "m4_engineering_report_hash": m4_report.report_hash,
            "m5_strategy_artifact_hash": strategy_artifact.artifact_hash,
            "m6_optimization_result_hash": m6_result.result_hash,
            "m7_engineering_report_hash": m7_report.report_hash,
        },
        actor=actor,
        reason=reason,
        nonce=nonce,
    )


def research_candidate_request(
    *,
    candidate_id: str,
    frozen_candidate: FrozenOptimizationCandidate,
    sealed_protocol_hash: str,
    external_evaluator_identity_hash: str,
    locked_vault_reservation_hash: str,
    actor: str,
    reason: str,
    nonce: str,
) -> LifecycleTransitionRequest:
    """Bind explicit freeze and independently supplied protocol/evaluator/vault identities."""
    if not isinstance(frozen_candidate, FrozenOptimizationCandidate):
        raise LifecycleError("candidate freeze 必须是 FrozenOptimizationCandidate")
    if frozen_candidate.candidate_id != candidate_id:
        raise LifecycleError("frozen candidate_id 与 lifecycle candidate_id 不一致")
    freeze_body = {
        "schema_version": "quantfactory.frozen-optimization-candidate.v1",
        "family_id": frozen_candidate.family_id,
        "candidate_id": frozen_candidate.candidate_id,
        "optimization_result_hash": frozen_candidate.optimization_result_hash,
        "approved_by": frozen_candidate.approved_by,
        "approval_reference_hash": frozen_candidate.approval_reference_hash,
    }
    if frozen_candidate.freeze_hash != _hash(freeze_body):
        raise LifecycleError("candidate freeze_hash 与内容不一致")
    return LifecycleTransitionRequest(
        candidate_id=candidate_id,
        from_stage=CandidateStage.ENGINEERING_VALID,
        to_stage=CandidateStage.RESEARCH_CANDIDATE,
        evidence_hashes={
            "sealed_protocol_hash": sealed_protocol_hash,
            "candidate_freeze_hash": frozen_candidate.freeze_hash,
            "external_evaluator_identity_hash": external_evaluator_identity_hash,
            "locked_vault_reservation_hash": locked_vault_reservation_hash,
        },
        actor=actor,
        reason=reason,
        nonce=nonce,
    )


def locked_oos_pass_request(
    *,
    candidate_id: str,
    receipt: LockedEvaluationReceipt,
    evaluator_public_key: bytes,
    expected_evaluator_identity_hash: str,
    actor: str,
    reason: str,
    nonce: str,
) -> LifecycleTransitionRequest:
    """Bind LOCKED_OOS_PASS to one verified, successful independent-evaluator receipt."""
    if not isinstance(receipt, LockedEvaluationReceipt):
        raise LifecycleError("locked OOS 必须提供 LockedEvaluationReceipt")
    try:
        verified = verify_locked_evaluation_receipt(
            receipt,
            evaluator_public_key=evaluator_public_key,
        )
    except LockedEvaluationContractError as exc:
        raise LifecycleError(f"locked OOS evaluator receipt 校验失败: {exc}") from None
    if verified.outcome.status is not LockedEvaluationOutcomeStatus.PASSED:
        raise LifecycleError("locked OOS evaluator outcome 必须是 PASSED")
    if verified.candidate_id != candidate_id:
        raise LifecycleError("locked OOS receipt candidate_id 与 lifecycle 不一致")
    if verified.evaluator_identity_hash != expected_evaluator_identity_hash:
        raise LifecycleError("locked OOS receipt 未绑定研究阶段冻结的 evaluator identity")
    return LifecycleTransitionRequest(
        candidate_id=candidate_id,
        from_stage=CandidateStage.RESEARCH_CANDIDATE,
        to_stage=CandidateStage.LOCKED_OOS_PASS,
        evidence_hashes={
            "locked_oos_result_hash": verified.receipt_hash,
            "one_time_credential_consumption_hash": verified.credential_consumption_hash,
            "locked_vault_audit_head_hash": verified.locked_vault_audit_head_hash,
            "independent_evaluator_environment_hash": verified.evaluator_environment_hash,
        },
        actor=actor,
        reason=reason,
        nonce=nonce,
    )


def forward_observed_request(
    *,
    candidate_id: str,
    campaign: ForwardCampaign,
    report: ForwardObservationReport,
    actor: str,
    reason: str,
    nonce: str,
) -> LifecycleTransitionRequest:
    """Record optional LIVE_FORWARD evidence after both configured windows complete."""
    if not isinstance(report, ForwardObservationReport):
        raise LifecycleError("M8 必须是 ForwardObservationReport")
    if not isinstance(campaign, ForwardCampaign):
        raise LifecycleError("M8 必须同时提供已校验 ForwardCampaign")
    if campaign.campaign_id != report.campaign_id:
        raise LifecycleError("M8 report 与 campaign 身份不一致")
    if campaign.definition.get("candidate_hash") != candidate_id:
        raise LifecycleError("M8 campaign 不属于当前 lifecycle candidate")
    if campaign.mode is not ForwardObservationMode.LIVE_FORWARD:
        raise LifecycleError("M8 历史演练 campaign 不得进入 FORWARD_OBSERVED")
    if report.campaign_mode is not ForwardObservationMode.LIVE_FORWARD:
        raise LifecycleError("M8 历史演练不得进入 FORWARD_OBSERVED")
    if (
        report.engineering_20_status != "PASSED"
        or report.behavior_60_status != "OBSERVED"
        or report.pending_decision_count != 0
        or report.time_travel_violation_count != 0
        or report.unexplained_ledger_difference_count != 0
        or report.unresolved_anomalies
    ):
        raise LifecycleError("M8 20/60 或无异常门禁未通过")
    if report.report_hash != _forward_hash(report):
        raise LifecycleError("M8 report_hash 与内容不一致")
    return LifecycleTransitionRequest(
        candidate_id=candidate_id,
        from_stage=CandidateStage.LOCKED_OOS_PASS,
        to_stage=CandidateStage.FORWARD_OBSERVED,
        evidence_hashes={
            "forward_report_hash": report.report_hash,
            "forward_ledger_head_hash": report.chain_head_hash,
            "forward_campaign_id": report.campaign_id,
        },
        actor=actor,
        reason=reason,
        nonce=nonce,
    )


__all__ = [
    "engineering_valid_request",
    "forward_observed_request",
    "locked_oos_pass_request",
    "research_candidate_request",
]
