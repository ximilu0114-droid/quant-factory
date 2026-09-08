"""Synthetic-only regressions for globally claimed Locked data reads."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.data_access import AccessPurpose, AuditLedger, DateWindow, LockedVaultAdmin
from src.experiments.campaign import (
    CampaignLedgerAuthority,
    CampaignRevision,
    LockedExposureRequest,
    ResearchCampaign,
    sign_campaign_document,
)
from src.experiments.registry import ExperimentRegistry
from src.locked_evaluator import (
    LockedEvaluationOutcome,
    LockedEvaluationOutcomeStatus,
    LockedEvaluationState,
    LockedEvaluationTrustPolicy,
    LockedEvaluatorService,
    generate_one_time_credential,
    sign_locked_evaluation_request,
)
from src.locked_evaluator.contracts import (
    LockedEvaluationRequest,
    locked_evaluation_request_from_dict,
    signed_locked_evaluation_request_from_dict,
)
from src.locked_evaluator.strategy_adapter import LockedStrategyBacktestEvaluator
from src.productization.lifecycle import ApprovalRole, LifecycleTrustPolicy
from tests.test_locked_evaluator import ENVIRONMENT_HASH, PROTOCOL_HASH, _context, _raw_public
from tests.test_locked_strategy_adapter import _package, _policy, _snapshot_tree


def _fixture(
    tmp_path,
    *,
    dev_window=None,
    warmup_days=0,
    exposure_window=None,
    signed_change=None,
    broader_metadata=None,
):
    owner = Ed25519PrivateKey.generate()
    evaluator = Ed25519PrivateKey.generate()
    trust = LifecycleTrustPolicy(
        {
            "owner": (ApprovalRole.RESEARCH_OWNER, _raw_public(owner)),
            "evaluator": (ApprovalRole.INDEPENDENT_EVALUATOR, _raw_public(evaluator)),
        }
    )
    registry_path = tmp_path / "global.sqlite3"
    authority = CampaignLedgerAuthority(
        "global", str(registry_path), trust.policy_hash, "authority"
    )
    registry = ExperimentRegistry(
        registry_path,
        campaign_authority=sign_campaign_document(authority, key_id="owner", private_key=owner),
        campaign_trust_policy=trust,
    )
    campaign = ResearchCampaign(
        "campaign",
        "synthetic-only-boundary",
        "lineage-a",
        ("1" * 64,),
        dev_window or DateWindow("2022-01-01", "2022-12-31"),
        "universe",
        "benchmark",
        "PRICE_INDEX",
        3,
        PROTOCOL_HASH,
        "2" * 64,
    )
    revision = CampaignRevision(campaign, PROTOCOL_HASH, None, authority.content_hash, "revision")
    registry.register_campaign(sign_campaign_document(revision, key_id="owner", private_key=owner))
    package, policy = _package(warmup_days=warmup_days), _policy()
    root, embedded, manifest = _snapshot_tree(tmp_path)
    if broader_metadata is not None:
        broader = DateWindow("2023-12-01", embedded.coverage.end)
        entries = tuple(
            (
                replace(e, event_time=broader)
                if broader_metadata == "coverage" or e.root_id == "raw"
                else e
            )
            for e in embedded.entries
        )
        embedded = replace(
            embedded,
            entries=entries,
            coverage=broader if broader_metadata == "coverage" else embedded.coverage,
        )
        path = root / "manifest.json"
        path.chmod(0o600)
        payload = json.dumps(embedded.to_dict()).encode()
        path.write_bytes(payload)
        path.chmod(0o400)
        manifest = replace(
            manifest,
            entries=tuple(
                (
                    replace(
                        e, content_hash=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload)
                    )
                    if e.relative_path == "manifest.json"
                    else e
                )
                for e in manifest.entries
            ),
        )
    audit = AuditLedger(tmp_path / "evaluator.sqlite3")
    admin = LockedVaultAdmin(audit)
    admin.reserve(
        context=_context(AccessPurpose.LOCKED_ADMIN),
        reservation_id="reservation-1",
        window=manifest.window,
    )
    admin.seal(
        context=_context(AccessPurpose.LOCKED_ADMIN),
        reservation_id="reservation-1",
        manifest=manifest,
    )
    service = LockedEvaluatorService(
        audit=audit,
        trust_policy=LockedEvaluationTrustPolicy({"owner": _raw_public(owner)}),
        evaluator_key_id="evaluator",
        evaluator_private_key=evaluator,
        evaluator_environment_hash=ENVIRONMENT_HASH,
        campaign_registry=registry,
    )
    now = datetime.now(UTC)
    exposure = LockedExposureRequest(
        campaign.campaign_id,
        revision.content_hash,
        exposure_window or manifest.window,
        package.strategy_artifact.artifact_hash,
        authority.content_hash,
        registry.campaign_snapshot(campaign.campaign_id).ledger_head_hash,
        "exposure",
        (now + timedelta(hours=1)).isoformat(),
    )
    if signed_change:
        exposure = replace(exposure, **signed_change)
    signed_exposure = sign_campaign_document(exposure, key_id="evaluator", private_key=evaluator)
    credential, credential_hash = generate_one_time_credential()
    request = LockedEvaluationRequest(
        "reservation-1",
        package.candidate_id,
        PROTOCOL_HASH,
        manifest.snapshot_id,
        manifest.window,
        manifest.manifest_hash,
        package.package_hash,
        policy.policy_hash,
        service.evaluator_identity_hash,
        ENVIRONMENT_HASH,
        credential_hash,
        (now - timedelta(minutes=1)).isoformat(),
        (now + timedelta(hours=1)).isoformat(),
        "owner-request",
        campaign_exposure_request_hash=exposure.content_hash,
    )
    signed_request = sign_locked_evaluation_request(
        request, owner_key_id="owner", private_key=owner
    )
    return locals()


def _register(bundle, **overrides):
    kwargs = {
        "context": _context(AccessPurpose.LOCKED_ADMIN),
        "signed_request": bundle["signed_request"],
        "manifest": bundle["manifest"],
        "vault_root": bundle["root"],
        "campaign_exposure": bundle["signed_exposure"],
    }
    kwargs.update(overrides)
    return bundle["service"].register(**kwargs)


def _evaluate(bundle):
    return bundle["service"].evaluate_frozen_strategy(
        context=_context(AccessPurpose.LOCKED_EVAL),
        request_hash=bundle["request"].request_hash,
        credential=bundle["credential"],
        package=bundle["package"],
        decision_policy=bundle["policy"],
    )


def test_campaign_registration_never_reads_locked_objects(tmp_path, monkeypatch):
    bundle = _fixture(tmp_path)
    monkeypatch.setattr(
        "src.locked_evaluator.service._read_manifest_entry",
        lambda *args: pytest.fail("Locked bytes read before global claim"),
    )
    assert _register(bundle).state is LockedEvaluationState.READY
    assert not any(e.kind == "locked_exposure" for e in bundle["registry"].campaign_ledger_events())


def test_campaign_claim_precedes_every_dataset_read_and_binds_signed_receipt(tmp_path, monkeypatch):
    bundle = _fixture(tmp_path)
    _register(bundle)
    from src.locked_evaluator import service as module

    original = module._read_manifest_entry
    reads = []

    def checked_read(*args):
        claims = [
            e for e in bundle["registry"].campaign_ledger_events() if e.kind == "locked_exposure"
        ]
        assert len(claims) == 1
        reads.append(claims[0].event_hash)
        return original(*args)

    monkeypatch.setattr(module, "_read_manifest_entry", checked_read)
    monkeypatch.setattr(
        LockedStrategyBacktestEvaluator,
        "__call__",
        lambda self, dataset, request: LockedEvaluationOutcome(
            status="BLOCKED",
            metrics={},
            evidence_hashes={"synthetic": "1" * 64},
            blockers=("synthetic_test_only",),
        ),
    )
    receipt = _evaluate(bundle)
    assert reads
    assert receipt.outcome.evidence_hashes["campaign_locked_exposure"] == reads[0]
    assert (
        receipt.outcome.evidence_hashes["campaign_locked_request"]
        == bundle["exposure"].content_hash
    )
    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.BLOCKED


@pytest.mark.parametrize("change", ["signature", "expiry", "head", "artifact", "dev_overlap"])
def test_campaign_failure_blocks_before_dataset_bytes(tmp_path, monkeypatch, change):
    options = {}
    if change == "expiry":
        options["signed_change"] = {"expires_at": "2000-01-01T00:00:00+00:00"}
    elif change == "head":
        options["signed_change"] = {"expected_ledger_head_hash": "9" * 64}
    elif change == "artifact":
        options["signed_change"] = {"artifact_hash": "9" * 64}
    elif change == "dev_overlap":
        options["dev_window"] = DateWindow("2024-01-01", "2024-01-31")
    bundle = _fixture(tmp_path, **options)
    if change == "signature":
        bundle["signed_exposure"] = replace(bundle["signed_exposure"], signature=b"\0" * 64)
    _register(bundle)
    monkeypatch.setattr(
        "src.locked_evaluator.service._read_manifest_entry",
        lambda *args: pytest.fail("Blocked campaign read Locked bytes"),
    )
    receipt = _evaluate(bundle)
    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert not any(e.kind == "locked_exposure" for e in bundle["registry"].campaign_ledger_events())


def test_campaign_marker_is_owner_signed_and_cannot_be_stripped(tmp_path):
    bundle = _fixture(tmp_path)
    request = bundle["request"]
    assert request.to_dict()["schema_version"] == "quantfactory.locked-evaluation-request.v2"
    assert locked_evaluation_request_from_dict(request.to_dict()) == request
    changed = json.loads(json.dumps(bundle["signed_request"].to_dict()))
    changed["request"].pop("campaign_exposure_request_hash")
    changed["request"]["schema_version"] = "quantfactory.locked-evaluation-request.v1"
    with pytest.raises(ValueError):
        signed_locked_evaluation_request_from_dict(changed)
    with pytest.raises(RuntimeError, match="campaign"):
        _register(bundle, campaign_exposure=None)


def test_campaign_claim_stays_consumed_when_reader_is_interrupted(tmp_path, monkeypatch):
    bundle = _fixture(tmp_path)
    _register(bundle)

    def interrupted(*args):
        raise KeyboardInterrupt("synthetic interruption")

    monkeypatch.setattr("src.locked_evaluator.service._read_manifest_entry", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _evaluate(bundle)
    events = bundle["registry"].campaign_ledger_events()
    assert sum(event.kind == "locked_exposure" for event in events) == 1
    with pytest.raises(RuntimeError, match="已消费"):
        _evaluate(bundle)
    assert bundle["registry"].campaign_ledger_events() == events


def test_claim_must_cover_warmup_before_any_dataset_read(tmp_path, monkeypatch):
    bundle = _fixture(tmp_path, warmup_days=10)
    _register(bundle)
    monkeypatch.setattr(
        "src.locked_evaluator.service._read_manifest_entry",
        lambda *args: pytest.fail("Undeclared warmup opened"),
    )
    receipt = _evaluate(bundle)
    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.FAILED


@pytest.mark.parametrize("broader_metadata", ["coverage", "entry"])
def test_campaign_rejects_broader_physical_tree_before_object_reads(
    tmp_path, monkeypatch, broader_metadata
):
    bundle = _fixture(tmp_path, broader_metadata=broader_metadata)
    _register(bundle)
    from src.locked_evaluator import service as module

    original = module._read_manifest_entry
    reads = []

    def only_manifest(root, entry):
        reads.append(entry.relative_path)
        return original(root, entry)

    monkeypatch.setattr(module, "_read_manifest_entry", only_manifest)
    receipt = _evaluate(bundle)
    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert reads == ["manifest.json"]
    assert "campaign_locked_exposure" in receipt.outcome.evidence_hashes


def test_campaign_cannot_choose_an_arbitrary_evaluator_callback(tmp_path, monkeypatch):
    bundle = _fixture(tmp_path)
    _register(bundle)
    monkeypatch.setattr(
        "src.locked_evaluator.service._read_manifest_entry",
        lambda *args: pytest.fail("Callback bypass opened Locked data"),
    )
    receipt = bundle["service"].evaluate(
        context=_context(AccessPurpose.LOCKED_EVAL),
        request_hash=bundle["request"].request_hash,
        credential=bundle["credential"],
        evaluator=lambda *args: pytest.fail("Callback invoked"),
    )
    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert not any(e.kind == "locked_exposure" for e in bundle["registry"].campaign_ledger_events())


def test_campaign_binding_survives_service_restart_without_registry(tmp_path, monkeypatch):
    bundle = _fixture(tmp_path)
    _register(bundle)
    bundle["service"] = LockedEvaluatorService(
        audit=bundle["audit"],
        trust_policy=LockedEvaluationTrustPolicy({"owner": _raw_public(bundle["owner"])}),
        evaluator_key_id="evaluator",
        evaluator_private_key=bundle["evaluator"],
        evaluator_environment_hash=ENVIRONMENT_HASH,
    )
    monkeypatch.setattr(
        "src.locked_evaluator.service._read_manifest_entry",
        lambda *args: pytest.fail("Restart bypass opened Locked data"),
    )
    assert _evaluate(bundle).outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert not any(e.kind == "locked_exposure" for e in bundle["registry"].campaign_ledger_events())


def test_campaign_package_binding_is_checked_before_any_dataset_read(tmp_path, monkeypatch):
    bundle = _fixture(tmp_path)
    _register(bundle)
    bundle["package"] = _package(warmup_days=10)
    monkeypatch.setattr(
        "src.locked_evaluator.service._read_manifest_entry",
        lambda *args: pytest.fail("Wrong package opened Locked data"),
    )
    assert _evaluate(bundle).outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert not any(e.kind == "locked_exposure" for e in bundle["registry"].campaign_ledger_events())


def test_campaign_cannot_be_added_after_owner_signature(tmp_path, monkeypatch):
    bundle = _fixture(tmp_path)
    request = replace(bundle["request"], campaign_exposure_request_hash=None)
    bundle["signed_request"] = sign_locked_evaluation_request(
        request, owner_key_id="owner", private_key=bundle["owner"]
    )
    monkeypatch.setattr(
        "src.locked_evaluator.service._read_manifest_entry",
        lambda *args: pytest.fail("Late campaign binding opened Locked data"),
    )
    with pytest.raises(RuntimeError, match="campaign"):
        _register(bundle)


def test_legacy_outcome_cannot_claim_campaign_evidence(tmp_path):
    from tests.test_locked_evaluator import _registered

    service, _, request, credential, _, _ = _registered(tmp_path)
    receipt = service.evaluate(
        context=_context(AccessPurpose.LOCKED_EVAL),
        request_hash=request.request_hash,
        credential=credential,
        evaluator=lambda *args: LockedEvaluationOutcome(
            status="PASSED", metrics={}, evidence_hashes={"campaign_locked_exposure": "1" * 64}
        ),
    )
    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert "campaign_locked_exposure" not in receipt.outcome.evidence_hashes


def test_execution_failure_retains_global_claim_in_signed_receipt(tmp_path, monkeypatch):
    bundle = _fixture(tmp_path)
    _register(bundle)

    def fail_execution(*args):
        raise ValueError("synthetic execution failure")

    monkeypatch.setattr(LockedStrategyBacktestEvaluator, "__call__", fail_execution)
    receipt = _evaluate(bundle)
    claims = [e for e in bundle["registry"].campaign_ledger_events() if e.kind == "locked_exposure"]
    assert len(claims) == 1
    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert receipt.outcome.evidence_hashes["campaign_locked_exposure"] == claims[0].event_hash
    reread = bundle["service"].receipt(
        context=_context(AccessPurpose.LOCKED_ADMIN), request_hash=bundle["request"].request_hash
    )
    assert reread == receipt


def test_warmup_overlap_with_dev_is_rejected_even_when_scoring_dates_are_unseen(
    tmp_path, monkeypatch
):
    bundle = _fixture(
        tmp_path,
        warmup_days=10,
        exposure_window=DateWindow("2023-12-23", "2024-01-05"),
        dev_window=DateWindow("2023-01-01", "2023-12-31"),
    )
    _register(bundle)
    monkeypatch.setattr(
        "src.locked_evaluator.service._read_manifest_entry",
        lambda *args: pytest.fail("DEV-overlapping warmup opened Locked data"),
    )
    assert _evaluate(bundle).outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert not any(e.kind == "locked_exposure" for e in bundle["registry"].campaign_ledger_events())
