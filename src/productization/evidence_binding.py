"""Construct signed lifecycle requests from verified in-memory stage evidence."""

from __future__ import annotations

import hashlib
import json
from datetime import timedelta

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from src.anti_overfit.m7_gate import M7EngineeringReport
from src.backtest.m2_gate import M2EngineeringReport
from src.data_access import DateWindow
from src.evaluation.evidence import SealedEvidenceBundle, verify_evidence_bundle
from src.experiments.campaign import LockedExposureReceipt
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
    LockedEvaluationRequest,
    LockedEvaluationTrustPolicy,
    SignedLockedEvaluationRequest,
    verify_locked_evaluation_receipt,
    verify_signed_locked_evaluation_request,
)
from src.locked_evaluator.strategy_adapter import LockedStrategyPackage
from src.optimization.orchestrator import (
    FrozenOptimizationCandidate,
    OptimizationCandidate,
    OptimizationResult,
    OptimizationRunStatus,
)
from src.strategy_factory.artifact import StrategyArtifact

from .campaign_binding import CampaignPromotionBinding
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
    serialized = result.to_dict()
    body = {
        "schema_version": "quantfactory.bounded-optimization-result.v1",
        "family_id": result.family_id,
        "status": result.status.value,
        "recommended_candidate_id": result.recommended_candidate_id,
        "ranked_candidate_ids": list(result.ranked_candidate_ids),
        "outcomes": [outcome.to_dict() for outcome in result.outcomes],
        "stopped_reason": result.stopped_reason,
        "data_snapshot": serialized["data_snapshot"],
        "run_contract": result.run_contract.to_dict(),
    }
    if result.campaign_identity is not None:
        body["campaign_identity"] = serialized["campaign_identity"]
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
    campaign_binding: CampaignPromotionBinding | None = None,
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
    campaign_claims = {}
    if m6_result.campaign_identity is not None:
        from .certified_batch import CertifiedBatchPromotionReview

        if not isinstance(
            campaign_binding, (CampaignPromotionBinding, CertifiedBatchPromotionReview)
        ):
            raise LifecycleError("campaign M6 requires complete verified campaign M7 binding")
        binding = campaign_binding.verify()
        if (
            binding["candidate_id"] != candidate_id
            or binding["artifact_hash"] != strategy_artifact.artifact_hash
            or binding["m6_result_hash"] != m6_result.result_hash
            or binding["m7_gate_hash"] != m7_report.report_hash
            or binding["trial_id"] != m7_report.candidate_id
        ):
            raise LifecycleError("campaign M7 alias/result/artifact 与工程候选不一致")
        campaign_claims = {"campaign_binding_hash": campaign_binding.binding_hash}
    elif campaign_binding is not None or m7_report.candidate_id != candidate_id:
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
            **campaign_claims,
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
    campaign_binding: CampaignPromotionBinding | None = None,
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
    if campaign_binding is not None:
        from .certified_batch import CertifiedBatchPromotionReview

        details = campaign_binding.verify()
        if not isinstance(campaign_binding, CertifiedBatchPromotionReview):
            raise LifecycleError(
                "campaign research execution capability requires certified batch promotion review"
            )
        if (
            details["candidate_id"] != candidate_id
            or details["m6_result_hash"] != frozen_candidate.optimization_result_hash
            or details["family_id"] != frozen_candidate.family_id
            or details["protocol_hash"] != sealed_protocol_hash
            or details["deployment"]["evaluator_identity_hash"] != external_evaluator_identity_hash
            or details["deployment"]["locked_vault_reservation_hash"]
            != locked_vault_reservation_hash
        ):
            raise LifecycleError(
                "certified frozen candidate, source, or evaluator identity differs"
            )
    return LifecycleTransitionRequest(
        candidate_id=candidate_id,
        from_stage=CandidateStage.ENGINEERING_VALID,
        to_stage=CandidateStage.RESEARCH_CANDIDATE,
        evidence_hashes={
            "sealed_protocol_hash": sealed_protocol_hash,
            "candidate_freeze_hash": frozen_candidate.freeze_hash,
            "external_evaluator_identity_hash": external_evaluator_identity_hash,
            "locked_vault_reservation_hash": locked_vault_reservation_hash,
            **(
                {"campaign_binding_hash": campaign_binding.binding_hash}
                if campaign_binding is not None
                else {}
            ),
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
    expected_request: LockedEvaluationRequest | None = None,
    signed_owner_request: SignedLockedEvaluationRequest | None = None,
    owner_trust_policy: LockedEvaluationTrustPolicy | None = None,
    campaign_binding: CampaignPromotionBinding | None = None,
    exposure_receipt: LockedExposureReceipt | None = None,
    frozen_package: LockedStrategyPackage | None = None,
) -> LifecycleTransitionRequest:
    """Bind a legacy pass or independently reverify the complete campaign exposure chain."""
    if not isinstance(receipt, LockedEvaluationReceipt):
        raise LifecycleError("locked OOS 必须提供 LockedEvaluationReceipt")
    if signed_owner_request is not None:
        try:
            owner_request = verify_signed_locked_evaluation_request(
                signed_owner_request, trust_policy=owner_trust_policy
            )
        except (LockedEvaluationContractError, TypeError) as exc:
            raise LifecycleError(f"campaign owner signature invalid: {exc}") from None
        if expected_request is not None and owner_request != expected_request:
            raise LifecycleError("campaign owner request 与 expected request 不一致")
        expected_request = owner_request
    try:
        verified = verify_locked_evaluation_receipt(
            receipt,
            evaluator_public_key=evaluator_public_key,
            expected_request=expected_request,
        )
    except LockedEvaluationContractError as exc:
        raise LifecycleError(f"locked OOS evaluator receipt 校验失败: {exc}") from None
    campaign_claims = {}
    if (
        (
            expected_request is not None
            and expected_request.campaign_exposure_request_hash is not None
        )
        or any(key.startswith("campaign_") for key in verified.outcome.evidence_hashes)
        or campaign_binding is not None
    ):
        campaign_claims = _verify_locked_campaign(
            verified,
            expected_request,
            signed_owner_request,
            campaign_binding,
            exposure_receipt,
            frozen_package,
            evaluator_public_key,
        )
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
            **campaign_claims,
        },
        actor=actor,
        reason=reason,
        nonce=nonce,
    )


def _verify_locked_campaign(
    receipt, request, signed, binding, exposure_receipt, package, public_key
):
    from .certified_batch import CertifiedBatchPromotionReview

    if (
        not isinstance(binding, (CampaignPromotionBinding, CertifiedBatchPromotionReview))
        or not isinstance(exposure_receipt, LockedExposureReceipt)
        or not isinstance(signed, SignedLockedEvaluationRequest)
        or request is None
        or request.campaign_exposure_request_hash is None
        or not isinstance(package, LockedStrategyPackage)
    ):
        raise LifecycleError(
            "campaign Locked requires owner signature, trusted registry, full binding and exposure/package"
        )
    details = binding.verify(exposure_receipt=exposure_receipt)
    exposure = binding.registry.verify_locked_exposure_receipt(exposure_receipt)
    if isinstance(binding, CertifiedBatchPromotionReview):
        deployment = details["deployment"]
        if (
            request.request_hash != deployment["locked_vault_reservation_hash"]
            or request.evaluator_identity_hash != deployment["evaluator_identity_hash"]
            or request.evaluator_environment_hash != deployment["evaluator_environment_hash"]
            or exposure.window.to_dict() != deployment["locked_window"]
        ):
            raise LifecycleError("Locked request differs from independently frozen reservation")
    expected = {
        "campaign_id": details["campaign_id"],
        "campaign_revision_hash": details["revision_hash"],
        "artifact_hash": details["artifact_hash"],
        "authority_hash": details["authority_hash"],
        "expected_ledger_head_hash": details["ledger_head_hash"],
        "window": DateWindow(
            package.window.start - timedelta(days=package.warmup_days), package.window.end
        ),
    }
    if any(getattr(exposure, key) != value for key, value in expected.items()):
        raise LifecycleError("campaign persistent Locked exposure identity/window mismatch")
    if request.campaign_exposure_request_hash != exposure.content_hash:
        raise LifecycleError("campaign owner request does not bind persistent exposure")
    if exposure_receipt.signed_request.key_id != receipt.evaluator_key_id:
        raise LifecycleError("campaign independent evaluator key identity mismatch")
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            exposure_receipt.signed_request.signature,
            json.dumps(
                exposure.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode(),
        )
    except (InvalidSignature, ValueError) as exc:
        raise LifecycleError(
            "campaign exposure and outcome require the same trusted evaluator key"
        ) from exc
    package_expected = {
        "candidate_id": details["candidate_id"],
        "protocol_hash": details["protocol_hash"],
        "snapshot_id": package.snapshot_id,
        "window": package.window,
        "candidate_package_hash": package.package_hash,
    }
    if (
        any(getattr(request, key) != value for key, value in package_expected.items())
        or package.candidate_id != details["candidate_id"]
        or package.protocol_hash != details["protocol_hash"]
        or package.strategy_artifact.artifact_hash != details["artifact_hash"]
    ):
        raise LifecycleError("campaign Locked package/candidate/artifact/protocol mismatch")
    claims = {
        key: value
        for key, value in receipt.outcome.evidence_hashes.items()
        if key.startswith("campaign_")
    }
    if claims != {
        "campaign_locked_exposure": exposure_receipt.event_hash,
        "campaign_locked_request": exposure.content_hash,
    }:
        raise LifecycleError("campaign signed outcome does not bind exact persistent claim/request")
    return {
        "campaign_binding_hash": binding.binding_hash,
        "campaign_locked_exposure_hash": exposure_receipt.event_hash,
        "campaign_locked_request_hash": exposure.content_hash,
        "campaign_locked_receipt_hash": _hash(exposure_receipt.to_dict()),
    }


def forward_observed_request(
    *,
    candidate_id: str,
    campaign: ForwardCampaign,
    report: ForwardObservationReport,
    actor: str,
    reason: str,
    nonce: str,
    campaign_binding_hash: str | None = None,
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
            **(
                {"campaign_binding_hash": campaign_binding_hash}
                if campaign_binding_hash is not None
                else {}
            ),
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
