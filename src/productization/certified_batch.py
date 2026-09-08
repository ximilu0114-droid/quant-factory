"""Reconstruct a fixed batch's final research review from original execution evidence.

No caller-provided score, boolean pass, signature fixture, or exported JSON is a
promotion capability. Every review reopens the complete original batch directories.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from src.anti_overfit.certified_batch import evaluate_certified_batch_campaign
from src.experiments.campaign_evidence import canonical_hash
from src.experiments.independence import verify_campaign_independence
from src.research_protocol.batch_evidence import verify_certified_batch_evidence
from src.research_protocol.execution_contract import _plain
from src.strategy_factory.artifact import strategy_artifact_from_dict

from .lifecycle import LifecycleError


def _m6_projection(source, policy):
    from src.data_access import DateWindow
    from src.optimization.orchestrator import (
        CandidateOutcome,
        OptimizationResult,
        OptimizationRunContract,
        OptimizationRunStatus,
    )

    from .evidence_binding import _m6_hash

    request = source["signed_catalogue"]["request"]
    first = request["items"][0]["execution"]
    windows = {
        stage: [
            item["execution"]["score_window"] for item in request["items"] if item["stage"] == stage
        ]
        for stage in ("train", "validation")
    }
    contract = OptimizationRunContract(
        DateWindow(**windows["train"][0]),
        DateWindow(**windows["validation"][0]),
        first["cost_config"],
        source["source_identity"],
        {
            "schema_version": "quantfactory.certified-batch-m6-projection.v1",
            "signed_catalogue": source["signed_catalogue"],
            "score_aggregation": "MEAN_VALIDATION_WINDOW_RETURN_WITH_FULL_CLAIM_CATALOGUE",
            "window_representation": "FIRST_DECLARED_PAIR_FULL_WINDOWS_IN_SIGNED_CATALOGUE",
            "execution_claims": source["execution_claims"],
        },
        policy.seed,
    )
    outcomes = []
    for row in source["ranking"]:
        item = next(
            item for item in request["items"] if item["candidate_id"] == row["candidate_id"]
        )
        outcomes.append(
            CandidateOutcome(
                row["candidate_id"],
                item["execution"]["attempt_number"],
                "success" if row["eligible_for_dev_ranking"] else "rejected",
                {},
                {
                    "mean_validation_window_return": row[
                        "mean_validation_total_return_after_costs"
                    ],
                    "daily_win_rate": row["validation_daily_win_rate"],
                    "max_window_drawdown": row["max_validation_window_drawdown"],
                },
                row["mean_validation_total_return_after_costs"],
                tuple(row["blockers"]),
                None,
            )
        )
    selected = next(
        row["candidate_id"] for row in source["ranking"] if row["eligible_for_dev_ranking"]
    )
    result = OptimizationResult(
        first["family_id"],
        OptimizationRunStatus.CANDIDATE_RECOMMENDED,
        selected,
        tuple(row["candidate_id"] for row in source["ranking"] if row["eligible_for_dev_ranking"]),
        tuple(outcomes),
        "COMPLETE_SIGNED_BATCH_RECONCILED",
        "0" * 64,
        source["source_identity"],
        contract,
        first["campaign_identity"],
    )
    return replace(result, result_hash=_m6_hash(result))


def _m7_projection(assessments):
    from src.anti_overfit.m7_gate import M7EngineeringReport

    from .evidence_binding import _m7_hash

    first = assessments[0]["m7_gate"]
    gate = M7EngineeringReport(
        candidate_id=first["candidate_id"],
        status="ENGINEERING_VALID",
        **first["thresholds"],
        observed_family_reality_check_p_value=first["observed"]["family_reality_check_p_value"],
        observed_pbo_probability=first["observed"]["pbo_probability"],
        observed_deflated_sharpe_probability=first["observed"]["deflated_sharpe_probability"],
        evidence_hashes=tuple(
            sorted(
                ("window." + row["source_window_id"], row["m7_gate"]["report_hash"])
                for row in assessments
            )
        ),
        report_hash="0" * 64,
    )
    return replace(gate, report_hash=_m7_hash(gate))


@dataclass(frozen=True, slots=True)
class CertifiedBatchPromotionReview:
    """Original verification inputs; point-of-use verification is always mandatory."""

    inputs: object
    review_json: str

    def to_dict(self):
        import json

        return json.loads(self.review_json)

    @property
    def review_hash(self):
        return self.to_dict()["review_hash"]

    @property
    def binding_hash(self):
        return canonical_hash(self.to_dict())

    @property
    def registry(self):
        return self.inputs["registry"]

    def verify(self, *, exposure_receipt=None):
        current = review_certified_batch_promotion(
            **dict(self.inputs), exposure_receipt=exposure_receipt
        )
        if current.review_hash != self.review_hash:
            raise LifecycleError("certified promotion review changed")
        return current.to_dict()


def review_certified_batch_promotion(
    *,
    registry,
    campaign_id,
    certificate,
    protocol,
    batch_directories,
    approval_trust_policy,
    benchmark_session,
    policy,
    signed_independence,
    independence_trust_policy,
    data_audits,
    deployment,
    source_batch_request_hash,
    exposure_receipt=None,
):
    """Prepare a reviewable frozen proposal only after all genuine research gates pass."""
    import json

    from src.research_certification import assert_verified_research_data_certification

    assert_verified_research_data_certification(certificate)
    if certificate.evidence_class != "PRODUCTION":
        raise LifecycleError("synthetic source cannot prepare production promotion")
    locked = protocol.locked_oos_window
    if deployment["locked_window"] != {
        "start": locked.locked_oos_start,
        "end": locked.locked_oos_end,
    }:
        raise LifecycleError(
            "independently reserved full Locked window differs from sealed protocol"
        )
    if type(batch_directories) is not tuple or not batch_directories:
        raise LifecycleError("complete original batch directories required")
    expected_history = signed_independence["attestation"]["campaign_history_hash"]
    receipts = tuple(
        verify_certified_batch_evidence(
            evidence_directory=directory,
            registry=registry,
            approval_trust_policy=approval_trust_policy,
            certificate=certificate,
            protocol=protocol,
            market_session=benchmark_session,
            exposure_receipt=exposure_receipt,
            expected_campaign_history_hash=expected_history,
        )
        for directory in batch_directories
    )
    independence = verify_campaign_independence(
        signed_attestation=signed_independence,
        trust_policy=independence_trust_policy,
        registry=registry,
        campaign_id=campaign_id,
        certificate=certificate,
        data_audits=data_audits,
        deployment=deployment,
        exposure_receipt=exposure_receipt,
    )
    report = evaluate_certified_batch_campaign(
        registry=registry,
        campaign_id=campaign_id,
        evidences=receipts,
        policy=policy,
        benchmark_session=benchmark_session,
        independence_evidence=independence,
        exposure_receipt=exposure_receipt,
        expected_campaign_history_hash=expected_history,
    )
    remaining = set(report["blockers"]) - {"locked_oos_not_evaluated"}
    if remaining or report["statistics"] is None:
        raise LifecycleError(
            "certified M7/independence not qualified: " + ", ".join(sorted(remaining))
        )
    sources = [
        receipt.to_dict()
        for receipt in receipts
        if not receipt.to_dict()["signed_catalogue"]["request"].get("stress_plan")
    ]
    policies = [source["signed_catalogue"]["request"]["evaluation_policy"] for source in sources]
    if not policies or any(value != policies[0] for value in policies):
        raise LifecycleError("source batches use incomparable selection policies")
    # Freeze the global declared ranking winner, never a convenient passing runner-up.
    ranked = sorted(
        (
            (row, source)
            for source in sources
            for row in source["ranking"]
            if row["eligible_for_dev_ranking"]
        ),
        key=lambda pair: (
            -pair[0]["mean_validation_total_return_after_costs"],
            -pair[0]["validation_daily_win_rate"],
            pair[0]["max_validation_window_drawdown"],
            pair[0]["candidate_id"],
            pair[1]["batch_request_hash"],
        ),
    )
    if not ranked or ranked[0][1]["batch_request_hash"] != source_batch_request_hash:
        raise LifecycleError("requested source is not the fixed global development winner")
    ranking, source = ranked[0]
    candidate_id = ranking["candidate_id"]
    catalogue = source["signed_catalogue"]["request"]
    items = [item for item in catalogue["items"] if item["candidate_id"] == candidate_id]
    expected_windows = {item["window_id"] for item in items if item["stage"] == "validation"}
    assessments = [
        row
        for row in report["stress_assessments"]
        if row["source_batch_request_hash"] == source_batch_request_hash
        and row["candidate_id"] == candidate_id
    ]
    if {row["source_window_id"] for row in assessments} != expected_windows or len(
        assessments
    ) != len(expected_windows):
        raise LifecycleError("complete frozen winner stress evidence required")
    if any(
        row["m7_gate"] is None or row["m7_gate"]["status"] != "ENGINEERING_VALID"
        for row in assessments
    ):
        raise LifecycleError("every winner validation window must pass the aggregate M7 gate")
    artifact = strategy_artifact_from_dict(items[0]["artifact"])
    request = items[0]["execution"]
    if any(item["execution"]["parameters"] != request["parameters"] for item in items):
        raise LifecycleError("frozen winner parameters differ")
    from src.optimization.m6 import build_artifact_candidates

    candidate = build_artifact_candidates(
        (artifact,),
        parameter_sets=(
            {artifact.artifact_hash: (request["parameters"],)} if request["parameters"] else {}
        ),
    )[0].candidate
    if candidate.candidate_id != candidate_id:
        raise LifecycleError("winner must use canonical artifact/parameter candidate identity")
    m6, m7 = _m6_projection(source, policy), _m7_projection(assessments)
    body = {
        "schema_version": "quantfactory.certified-batch-promotion-review.v1",
        "status": "READY_FOR_OWNER_FREEZE_AND_INDEPENDENT_LOCKED_REQUEST",
        "campaign_id": campaign_id,
        "campaign_history_hash": report["campaign_history_hash"],
        "ledger_head_hash": independence.to_dict()["attestation"]["ledger_head_hash"],
        "campaign_identity": request["campaign_identity"],
        "family_id": request["family_id"],
        **request["campaign_identity"],
        "history_hash": report["campaign_history_hash"],
        "candidate_id": candidate_id,
        "artifact": artifact.to_dict(),
        "optimization_candidate": candidate.to_dict(),
        "parameters": request["parameters"],
        "artifact_hash": artifact.artifact_hash,
        "trial_id": m7.candidate_id,
        "m6_result": m6.to_dict(),
        "m6_result_hash": m6.result_hash,
        "m7_gate": m7.to_dict(),
        "m7_gate_hash": m7.report_hash,
        "m7_report_hash": report["evidence_hash"],
        "m7_statistics": report,
        "source_batch_request_hash": source_batch_request_hash,
        "certificate_hash": certificate.certificate_hash,
        "protocol_hash": certificate.protocol_hash,
        "manifest_hash": certificate.manifest_hash,
        "data_trust_policy_hash": certificate.trust_policy_hash,
        "analysis_policy_hash": report["analysis_policy_hash"],
        "statistics_evidence_hash": report["evidence_hash"],
        "independence_evidence_hash": independence.evidence_hash,
        "deployment": _plain(deployment),
        "execution_engine_identity_hash": catalogue["execution_engine_identity_hash"],
        "batch_manifest_hashes": sorted(
            receipt.to_dict()["batch_manifest_hash"] for receipt in receipts
        ),
        "batch_archives": {
            receipt.to_dict()["batch_manifest_hash"]: receipt.to_dict()["original_file_hashes"]
            for receipt in receipts
        },
        "signed_independence": _plain(signed_independence),
        "independence_trust_policy_hash": independence_trust_policy.policy_hash,
        "window_gate_hashes": {
            row["source_window_id"]: row["m7_gate"]["report_hash"] for row in assessments
        },
        "execution_trial_count": report["execution_trial_count"],
        "statistical_hypothesis_count": report["statistical_hypothesis_count"],
        "owner_freeze_required": True,
        "locked_access_granted": False,
        "export_allowed": False,
        "attestation_expires_at": signed_independence["attestation"]["expires_at"],
    }
    body["review_hash"] = canonical_hash(body)
    inputs = {
        "registry": registry,
        "campaign_id": campaign_id,
        "certificate": certificate,
        "protocol": protocol,
        "batch_directories": tuple(Path(path) for path in batch_directories),
        "approval_trust_policy": approval_trust_policy,
        "benchmark_session": benchmark_session,
        "policy": policy,
        "signed_independence": _plain(signed_independence),
        "independence_trust_policy": independence_trust_policy,
        "data_audits": dict(data_audits),
        "deployment": _plain(deployment),
        "source_batch_request_hash": source_batch_request_hash,
    }
    return CertifiedBatchPromotionReview(
        MappingProxyType(inputs), json.dumps(body, sort_keys=True, allow_nan=False)
    )


def prepare_certified_batch_freeze(review, *, approved_by, approval_reference):
    """Build an unsigned owner proposal without altering the frozen research trial history.

    Authorization is the separate, signed lifecycle transition. This proposal alone
    grants nothing; appending an M6 experiment annotation here would invalidate the
    independence attestation's exact research-history commitment.
    """
    import hashlib

    from src.optimization.orchestrator import FrozenOptimizationCandidate

    if type(review) is not CertifiedBatchPromotionReview:
        raise LifecycleError("live original promotion review required")
    details = review.verify()
    if any(not isinstance(v, str) or not v.strip() for v in (approved_by, approval_reference)):
        raise LifecycleError("explicit owner and freeze reference required")
    body = {
        "schema_version": "quantfactory.frozen-optimization-candidate.v1",
        "family_id": details["family_id"],
        "candidate_id": details["candidate_id"],
        "optimization_result_hash": details["m6_result_hash"],
        "approved_by": approved_by.strip(),
        "approval_reference_hash": hashlib.sha256(approval_reference.strip().encode()).hexdigest(),
    }
    return FrozenOptimizationCandidate(
        **{k: v for k, v in body.items() if k != "schema_version"},
        freeze_hash=canonical_hash(body),
    )


def seal_certified_batch_archives(review, output_root):
    """Copy every verified original ledger into new sealed, portable evidence bundles."""
    import hashlib

    from src.data_access.fs_safety import assert_trusted_creation_boundary
    from src.evaluation.evidence import seal_evidence_bundle
    from src.research_protocol.batch_evidence import _EvidenceReader
    from src.research_protocol.execution_contract import _canonical
    from src.research_protocol.operator_io import write_operator_json

    if type(review) is not CertifiedBatchPromotionReview:
        raise LifecycleError("live original promotion review required")
    body = review.verify()
    root = assert_trusted_creation_boundary(Path(output_root), label="promotion archive")
    root.mkdir(parents=True, exist_ok=False)
    bundles = {}
    for path in review.inputs["batch_directories"]:
        reader = _EvidenceReader(path)
        try:
            manifest, _ = reader.read("manifest.json")
            identity = manifest["manifest_hash"]
            expected = body["batch_archives"][identity]
            copied = root / identity
            copied.mkdir()
            for name, digest in expected.items():
                raw, _ = reader.read(name)
                # Original executor writes canonical JSON; never silently reserialize a
                # differently encoded source into another allegedly identical archive.
                payload = _canonical(raw)
                if hashlib.sha256(payload).hexdigest() != digest:
                    raise LifecycleError("original canonical batch bytes differ")
                with (copied / name).open("xb") as output:
                    output.write(payload)
            reader.recheck()
        finally:
            reader.close()
        bundle = seal_evidence_bundle(
            copied,
            run_id=identity,
            credibility="CERTIFIED_BATCH_ORIGINAL_LEDGER_ARCHIVE",
            run_config={"batch_manifest_hash": identity},
            data_snapshot={"certificate_hash": body["certificate_hash"]},
            strategy={"candidate_id": body["candidate_id"]},
            environment={"execution_engine_identity_hash": body["execution_engine_identity_hash"]},
            metrics={},
            blockers=("locked_oos_not_evaluated",),
        )
        bundles[identity] = {"path": str(copied), "manifest_hash": bundle.manifest_hash}
    review.verify()
    write_operator_json(
        root / "archive-index.json",
        {
            "review_hash": body["review_hash"],
            "bundles": bundles,
            "locked_access_granted": False,
            "export_allowed": False,
        },
    )
    return bundles


def verify_archived_certified_batch_review(binding, report, bundles):
    """Check a lifecycle-bound review against every original file in sealed bundles."""
    import hashlib

    from src.evaluation.evidence import read_verified_evidence_artifact

    if canonical_hash({k: v for k, v in binding.items() if k != "review_hash"}) != binding.get(
        "review_hash"
    ):
        raise LifecycleError("archived certified review hash mismatch")
    if (
        report != binding.get("m7_statistics")
        or canonical_hash({k: v for k, v in report.items() if k != "evidence_hash"})
        != binding.get("m7_report_hash")
        or report.get("evidence_hash") != binding.get("m7_report_hash")
    ):
        raise LifecycleError("archived certified M7 statistics mismatch")
    archives = binding.get("batch_archives")
    if not archives or sorted(archives) != binding.get("batch_manifest_hashes"):
        raise LifecycleError("complete original certified batch archives required")
    for identity, expected in archives.items():
        matches = []
        for bundle in bundles.values():
            inventory = {item.relative_path: item.content_hash for item in bundle.artifacts}
            if inventory == expected:
                matches.append(bundle)
        if not matches:
            raise LifecycleError("original certified batch files missing or altered: " + identity)
        bundle = matches[0]
        for name, digest in expected.items():
            if hashlib.sha256(read_verified_evidence_artifact(bundle, name)).hexdigest() != digest:
                raise LifecycleError("archived original batch content differs")
