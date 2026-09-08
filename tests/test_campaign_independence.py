"""Synthetic identity/ledger fixtures test mechanics, never physical source certification."""

import base64
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from src.data_access import AccessPurpose, AuditDecision, AuditLedger, DataPlane, RunDataContext
from src.experiments import independence
from src.productization.lifecycle import ApprovalRole, LifecycleTrustPolicy
from src.research_protocol import RunBlockedError
from src.research_protocol.execution_contract import _canonical
from tests.test_certified_batch_evidence import completed
from tests.test_certified_batch_execution import batch_controller
from tests.test_certified_execution_controller import controller


@pytest.fixture
def case(tmp_path, monkeypatch):
    base = controller.__wrapped__(tmp_path, monkeypatch)
    batch = batch_controller.__wrapped__(base, monkeypatch, tmp_path)
    done = completed.__wrapped__(batch, monkeypatch)
    certificate = batch.kwargs["certificate"]
    # This fixture deliberately substitutes source verification only; no real certificate is issued.
    monkeypatch.setattr(
        independence,
        "assert_verified_research_data_certification",
        lambda v: None if v is certificate else pytest.fail("wrong certificate"),
    )
    certificate.evidence_class = "SYNTHETIC_TEST_ONLY"
    audit = AuditLedger(tmp_path / "independent-audit.sqlite3")
    context = RunDataContext(
        run_id=base.context["run_id"],
        actor="synthetic",
        protocol_hash=certificate.protocol_hash,
        snapshot_id=certificate.snapshot_id,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.RESEARCH,
    )
    audit.append(
        context=context,
        action="read",
        decision=AuditDecision.ALLOW,
        reason="synthetic observed access",
    )
    deployment = {
        "development_environment_hash": "1" * 64,
        "evaluator_environment_hash": "2" * 64,
        "evaluator_identity_hash": "3" * 64,
        "locked_vault_reservation_hash": "4" * 64,
        "locked_window": {"start": "2026-09-01", "end": "2026-09-30"},
    }
    kwargs = {
        "registry": base.registry,
        "campaign_id": base.revision.campaign.campaign_id,
        "certificate": certificate,
        "data_audits": {"development": audit},
        "deployment": deployment,
    }
    challenge = independence.build_campaign_independence_challenge(
        **kwargs,
        nonce="synthetic-nonce",
        expires_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    key = Ed25519PrivateKey.generate()
    trust = LifecycleTrustPolicy(
        {
            "evaluator": (
                ApprovalRole.INDEPENDENT_EVALUATOR,
                key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw),
            )
        }
    )
    signed = {
        "attestation": challenge,
        "key_id": "evaluator",
        "signature": base64.b64encode(key.sign(_canonical(challenge))).decode(),
    }
    return done, context, dict(**kwargs, signed_attestation=signed, trust_policy=trust), key


def test_full_current_history_and_separate_signature_issue_non_authorizing_receipt(case):
    _, _, kw, _ = case
    receipt = independence.verify_campaign_independence(**kw).to_dict()
    assert receipt["production_eligible"] is False
    assert receipt["locked_access_granted"] is False
    assert receipt["attestation"]["trial_count"] == 2
    with pytest.raises(RunBlockedError, match="authenticated"):
        independence.assert_verified_campaign_independence(receipt)


@pytest.mark.parametrize(
    "kind", ["signature", "source", "head", "deployment", "controls", "expired"]
)
def test_modified_or_old_independence_material_is_refused(case, kind):
    _, _, kw, _ = case
    signed = deepcopy(kw["signed_attestation"])
    raw = signed["attestation"]
    if kind == "signature":
        signed["signature"] = base64.b64encode(b"x" * 64).decode()
    elif kind == "source":
        raw["certificate_hash"] = "a" * 64
    elif kind == "head":
        raw["ledger_head_hash"] = "b" * 64
    elif kind == "deployment":
        raw["deployment"]["evaluator_environment_hash"] = "a" * 64
    elif kind == "controls":
        raw["required_controls"]["one_shot_fixed_entry_evaluator"] = False
    else:
        raw["expires_at"] = "2000-01-01T00:00:00+00:00"
    with pytest.raises(RunBlockedError):
        independence.verify_campaign_independence(**{**kw, "signed_attestation": signed})


@pytest.mark.parametrize("locked", [False, True])
def test_later_research_or_denied_locked_access_invalidates_prior_attestation(case, locked):
    _, context, kw, _ = case
    if locked:
        context = RunDataContext(
            run_id="another-run",
            actor="synthetic",
            protocol_hash=context.protocol_hash,
            snapshot_id=context.snapshot_id,
            plane=DataPlane.LOCKED,
            purpose=AccessPurpose.LOCKED_EVAL,
        )
    kw["data_audits"]["development"].append(
        context=context,
        action="read",
        decision=AuditDecision.DENY,
        reason="synthetic denied access",
    )
    with pytest.raises(RunBlockedError):
        independence.verify_campaign_independence(**kw)


def test_unrelated_certification_reads_do_not_destroy_attested_research_prefix(case):
    _, context, kw, _ = case
    unrelated = RunDataContext(
        run_id="later-source-verification",
        actor="synthetic",
        protocol_hash=context.protocol_hash,
        snapshot_id=context.snapshot_id,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.RESEARCH,
    )
    kw["data_audits"]["development"].append(
        context=unrelated,
        action="metadata.verify",
        decision=AuditDecision.ALLOW,
        reason="synthetic administrative verification",
    )
    assert (
        independence.verify_campaign_independence(**kw).to_dict()["attestation"]
        == kw["signed_attestation"]["attestation"]
    )


def test_original_batch_and_independence_revalidate_only_exact_real_locked_tail(
    tmp_path, monkeypatch
):
    """Real signatures/SQLite; inherited source and flat-cash kernel are test oracles."""
    from dataclasses import replace

    import tests.test_certified_execution_controller as controller_module
    from src.data_access import DateWindow
    from src.experiments import LockedExposureRequest, sign_campaign_document
    from src.research_protocol import sign_research_run_request
    from src.research_protocol.batch_evidence import verify_certified_batch_evidence

    evaluator = Ed25519PrivateKey.generate()
    original = controller_module._inputs

    def inputs(*args):
        values, store, key = original(*args)
        trust = LifecycleTrustPolicy(
            {
                "owner": (
                    ApprovalRole.RESEARCH_OWNER,
                    key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw),
                ),
                "evaluator": (
                    ApprovalRole.INDEPENDENT_EVALUATOR,
                    evaluator.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw),
                ),
            }
        )
        request = replace(
            values["signed_request"].request, approval_trust_policy_hash=trust.policy_hash
        )
        values.update(
            approval_trust_policy=trust,
            signed_request=sign_research_run_request(request, key_id="owner", private_key=key),
        )
        return values, store, key

    monkeypatch.setattr(controller_module, "_inputs", inputs)
    base = controller.__wrapped__(tmp_path, monkeypatch)
    done = completed.__wrapped__(
        batch_controller.__wrapped__(base, monkeypatch, tmp_path), monkeypatch
    )
    original_receipt = verify_certified_batch_evidence(**done.verification).to_dict()
    certificate = done.kwargs["certificate"]
    monkeypatch.setattr(
        independence,
        "assert_verified_research_data_certification",
        lambda value: None if value is certificate else pytest.fail("wrong source oracle"),
    )
    audit = AuditLedger(tmp_path / "review-access.sqlite3")
    audit.append(
        context=RunDataContext(
            run_id=base.context["run_id"],
            actor="test-only",
            protocol_hash=certificate.protocol_hash,
            snapshot_id=certificate.snapshot_id,
            plane=DataPlane.DEV,
            purpose=AccessPurpose.RESEARCH,
        ),
        action="read",
        decision=AuditDecision.ALLOW,
        reason="synthetic observed input",
    )
    kw = {
        "registry": base.registry,
        "campaign_id": base.revision.campaign.campaign_id,
        "certificate": certificate,
        "data_audits": {"development": audit},
        "deployment": {
            "development_environment_hash": "1" * 64,
            "evaluator_environment_hash": "2" * 64,
            "evaluator_identity_hash": "3" * 64,
            "locked_vault_reservation_hash": "4" * 64,
            "locked_window": {"start": "2026-09-01", "end": "2026-09-30"},
        },
    }
    expires = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    raw = independence.build_campaign_independence_challenge(
        **kw, nonce="before-locked", expires_at=expires
    )
    signed = {
        "attestation": raw,
        "key_id": "evaluator",
        "signature": base64.b64encode(evaluator.sign(_canonical(raw))).decode(),
    }
    verification = dict(
        **kw, signed_attestation=signed, trust_policy=done.kwargs["approval_trust_policy"]
    )
    before = independence.verify_campaign_independence(**verification).to_dict()
    exposure = LockedExposureRequest(
        kw["campaign_id"],
        base.revision.content_hash,
        DateWindow(**kw["deployment"]["locked_window"]),
        base.kwargs["artifact"].artifact_hash,
        base.revision.authority_hash,
        raw["ledger_head_hash"],
        "only-exposure",
        expires,
    )
    receipt = base.registry.claim_locked_exposure(
        sign_campaign_document(exposure, key_id="evaluator", private_key=evaluator)
    )
    assert (
        verify_certified_batch_evidence(
            **done.verification,
            exposure_receipt=receipt,
            expected_campaign_history_hash=raw["campaign_history_hash"],
        ).to_dict()
        == original_receipt
    )
    assert (
        independence.verify_campaign_independence(
            **verification, exposure_receipt=receipt
        ).to_dict()
        == before
    )
    base.registry.record_attempt(
        context=base.context,
        family_id=base.family.family_id,
        attempt_number=0,
        stage="control.annotation",
        status="success",
        payload={"later": True},
    )
    with pytest.raises((ValueError, RuntimeError)):
        independence.verify_campaign_independence(**verification, exposure_receipt=receipt)
