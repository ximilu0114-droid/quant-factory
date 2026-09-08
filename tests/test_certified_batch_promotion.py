"""Projection/lifecycle wiring only; explicit source/statistical oracles are not certification.

The inherited real SQLite and original-file fixtures exercise reconciliation elsewhere.
Here positive statistical values are deliberately fabricated in pytest to reach the
new adapter branches. They never create a production capability or source evidence.
"""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.experiments.campaign_evidence import canonical_hash
from src.optimization.m6 import build_artifact_candidates
from src.optimization.orchestrator import optimization_result_from_dict
from src.productization import certified_batch as module
from src.productization.evidence_binding import _m7_hash, research_candidate_request
from src.productization.lifecycle import LifecycleError
from src.research_protocol.batch_evidence import verify_certified_batch_evidence
from tests.test_campaign_independence import case  # noqa: F401
from tests.test_campaign_m7_evidence import _policy


@pytest.fixture
def review_case(case, monkeypatch):  # noqa: F811
    done, _, independent, _ = case
    # Restore the inherited TEST ORACLE label used to issue the original test batch.
    # This is a SimpleNamespace, not a real VerifiedResearchDataCertification.
    independent["certificate"].evidence_class = "PRODUCTION"
    source = verify_certified_batch_evidence(**done.verification).to_dict()
    item = source["signed_catalogue"]["request"]["items"][0]
    artifact = module.strategy_artifact_from_dict(item["artifact"])
    candidate = build_artifact_candidates((artifact,), parameter_sets={})[0].candidate
    for entry in source["signed_catalogue"]["request"]["items"]:
        entry["candidate_id"] = candidate.candidate_id
    row = source["ranking"][0]
    row.update(candidate_id=candidate.candidate_id, eligible_for_dev_ranking=True, blockers=[])
    certificate = independent["certificate"]
    independent["deployment"]["locked_window"] = {
        "start": done.kwargs["protocol"].locked_oos_window.locked_oos_start,
        "end": done.kwargs["protocol"].locked_oos_window.locked_oos_end,
    }
    # TEST ORACLE ONLY. The real HMAC verifier still rejects this SimpleNamespace.
    certificate.evidence_class = "PRODUCTION"
    certificate.trust_policy_hash = "9" * 64
    monkeypatch.setattr(
        "src.research_certification.assert_verified_research_data_certification",
        lambda value: None if value is certificate else pytest.fail("wrong source oracle"),
    )
    calls = []

    def original_verifier(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(to_dict=lambda: deepcopy(source))

    monkeypatch.setattr(module, "verify_certified_batch_evidence", original_verifier)
    policy = _policy()
    gate = {
        "candidate_id": "a" * 64,
        "status": "ENGINEERING_VALID",
        "thresholds": {
            name: getattr(policy, name)
            for name in (
                "maximum_family_reality_check_p_value",
                "maximum_pbo_probability",
                "minimum_deflated_sharpe_probability",
            )
        },
        "observed": {
            "family_reality_check_p_value": 0.0,
            "pbo_probability": 0.0,
            "deflated_sharpe_probability": 1.0,
        },
        "report_hash": "8" * 64,
    }
    windows = {
        entry["window_id"]
        for entry in source["signed_catalogue"]["request"]["items"]
        if entry["stage"] == "validation"
    }
    report = {
        "campaign_history_hash": source["current_campaign_history_hash"],
        "analysis_policy_hash": "7" * 64,
        "execution_trial_count": 2,
        "statistical_hypothesis_count": 1,
        "statistics": {"test_only": True},
        "blockers": ["locked_oos_not_evaluated"],
        "stress_assessments": [
            {
                "source_batch_request_hash": source["batch_request_hash"],
                "candidate_id": candidate.candidate_id,
                "source_window_id": window,
                "m7_gate": deepcopy(gate),
            }
            for window in windows
        ],
    }
    report["evidence_hash"] = canonical_hash(report)
    monkeypatch.setattr(module, "evaluate_certified_batch_campaign", lambda **_: deepcopy(report))
    monkeypatch.setattr(
        module,
        "verify_campaign_independence",
        lambda **_: SimpleNamespace(
            evidence_hash="6" * 64,
            to_dict=lambda: {
                "attestation": {"ledger_head_hash": source["current_ledger_head_hash"]}
            },
        ),
    )
    kwargs = {
        "registry": done.base.registry,
        "campaign_id": independent["campaign_id"],
        "certificate": certificate,
        "protocol": done.kwargs["protocol"],
        "batch_directories": (done.kwargs["evidence_directory"],),
        "approval_trust_policy": done.kwargs["approval_trust_policy"],
        "benchmark_session": object(),
        "policy": policy,
        "signed_independence": independent["signed_attestation"],
        "independence_trust_policy": independent["trust_policy"],
        "data_audits": independent["data_audits"],
        "deployment": independent["deployment"],
        "source_batch_request_hash": source["batch_request_hash"],
    }
    return SimpleNamespace(
        kwargs=kwargs, source=source, report=report, calls=calls, candidate=candidate, gate=gate
    )


def test_projection_roundtrips_and_reverifies_original_inputs(review_case):
    case = review_case  # noqa: F811
    review = module.review_certified_batch_promotion(**case.kwargs)
    public = review.verify()
    result = optimization_result_from_dict(public["m6_result"])
    assert result.recommended_candidate_id == case.candidate.candidate_id
    assert len(case.calls) == 2
    assert all(call["market_session"] is case.kwargs["benchmark_session"] for call in case.calls)
    assert public["export_allowed"] is public["locked_access_granted"] is False
    projected = module._m7_projection(case.report["stress_assessments"])
    assert projected.report_hash == _m7_hash(projected)
    frozen = module.prepare_certified_batch_freeze(
        review, approved_by="test-owner", approval_reference="synthetic explicit freeze"
    )
    request = research_candidate_request(
        candidate_id=case.candidate.candidate_id,
        frozen_candidate=frozen,
        sealed_protocol_hash=public["protocol_hash"],
        external_evaluator_identity_hash=public["deployment"]["evaluator_identity_hash"],
        locked_vault_reservation_hash=public["deployment"]["locked_vault_reservation_hash"],
        actor="test-owner",
        reason="synthetic adapter exercise",
        nonce="test-freeze",
        campaign_binding=review,
    )
    assert request.evidence_hashes["campaign_binding_hash"] == review.binding_hash
    assert len(case.calls) == 4
    with pytest.raises(LifecycleError, match="identity differs"):
        research_candidate_request(
            candidate_id=case.candidate.candidate_id,
            frozen_candidate=frozen,
            sealed_protocol_hash=public["protocol_hash"],
            external_evaluator_identity_hash="0" * 64,
            locked_vault_reservation_hash=public["deployment"]["locked_vault_reservation_hash"],
            actor="test-owner",
            reason="synthetic wrong evaluator",
            nonce="bad",
            campaign_binding=review,
        )


@pytest.mark.parametrize(
    "mutation", ["source", "statistics", "window", "winner", "identity", "gate"]
)
def test_qualification_is_not_a_caller_provided_pass(review_case, mutation):
    case = review_case  # noqa: F811
    if mutation == "source":
        case.kwargs["certificate"].evidence_class = "SYNTHETIC_TEST_ONLY"
    elif mutation == "statistics":
        case.report["blockers"].append("campaign_independence_not_certified")
    elif mutation == "window":
        case.report["stress_assessments"] = []
    elif mutation == "winner":
        case.kwargs["source_batch_request_hash"] = "0" * 64
    elif mutation == "identity":
        case.source["ranking"][0]["candidate_id"] = "0" * 64
        for item in case.source["signed_catalogue"]["request"]["items"]:
            item["candidate_id"] = "0" * 64
        for item in case.report["stress_assessments"]:
            item["candidate_id"] = "0" * 64
    else:
        case.report["stress_assessments"][0]["m7_gate"]["status"] = "INDETERMINATE"
    with pytest.raises((LifecycleError, ValueError)):
        module.review_certified_batch_promotion(**case.kwargs)


def test_changed_review_cannot_be_reused_and_json_cannot_authorize(review_case):
    review = module.review_certified_batch_promotion(**review_case.kwargs)
    review_case.report["blockers"].append("later_trial")
    with pytest.raises(LifecycleError):
        review.verify()
    with pytest.raises(LifecycleError, match="live original"):
        module.seal_certified_batch_archives(review.to_dict(), "/unused")


def test_complete_original_archives_are_required_and_bytes_rechecked(review_case, tmp_path):
    from src.evaluation.evidence import EvidenceIntegrityError, verify_evidence_bundle

    review = module.review_certified_batch_promotion(**review_case.kwargs)
    index = module.seal_certified_batch_archives(review, tmp_path / "archives")
    bundles = {identity: verify_evidence_bundle(row["path"]) for identity, row in index.items()}
    body = review.to_dict()
    module.verify_archived_certified_batch_review(body, body["m7_statistics"], bundles)
    with pytest.raises(LifecycleError, match="missing or altered"):
        module.verify_archived_certified_batch_review(body, body["m7_statistics"], {})
    changed = deepcopy(body["m7_statistics"])
    changed["execution_trial_count"] = 0
    with pytest.raises(LifecycleError, match="statistics mismatch"):
        module.verify_archived_certified_batch_review(body, changed, bundles)
    bundle = next(iter(bundles.values()))
    (bundle.root / "manifest.json").write_text("{}")
    with pytest.raises((LifecycleError, EvidenceIntegrityError)):
        module.verify_archived_certified_batch_review(body, body["m7_statistics"], bundles)


def test_multiple_rolling_pairs_preserve_full_windows_without_false_union_overlap(review_case):
    source = deepcopy(review_case.source)
    items = source["signed_catalogue"]["request"]["items"]
    for item in deepcopy(items):
        item["window_id"] = "later-pair"
        item["execution"]["score_window"] = (
            {"start": "2026-08-02", "end": "2026-08-03"}
            if item["stage"] == "train"
            else {"start": "2026-08-04", "end": "2026-08-05"}
        )
        items.append(item)
    result = module._m6_projection(source, review_case.kwargs["policy"])
    assert (
        len(
            result.to_dict()["run_contract"]["strategy_family"]["signed_catalogue"]["request"][
                "items"
            ]
        )
        == 4
    )
    assert optimization_result_from_dict(result.to_dict()).result_hash == result.result_hash
