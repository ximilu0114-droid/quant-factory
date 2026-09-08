"""A signed campaign outcome is not sufficient without global-ledger consumption."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.locked_evaluator import LockedEvaluationOutcome, sign_locked_evaluation_request
from src.locked_evaluator.contracts import sign_locked_evaluation_receipt
from src.productization import CandidateStage, LifecycleError, locked_oos_pass_request
from src.web.services import governance
from tests.test_locked_evaluator import _raw_public
from tests.test_locked_strategy_adapter import _package, _policy, _request


def _signed_case(*, campaign=True, evidence=None):
    owner = Ed25519PrivateKey.generate()
    evaluator = Ed25519PrivateKey.generate()
    request = _request(_package(), _policy())
    if campaign:
        request = replace(request, campaign_exposure_request_hash="a" * 64)
    signed = sign_locked_evaluation_request(request, owner_key_id="owner", private_key=owner)
    receipt = sign_locked_evaluation_receipt(
        request=request,
        outcome=LockedEvaluationOutcome(
            status="PASSED", metrics={}, evidence_hashes={"synthetic": "d" * 64, **(evidence or {})}
        ),
        credential_consumption_hash="b" * 64,
        locked_vault_audit_head_hash="c" * 64,
        evaluated_at="2026-09-05T00:00:00+00:00",
        evaluator_key_id="evaluator",
        private_key=evaluator,
    )
    return request, signed, receipt, owner, evaluator


def _convert(case, **kwargs):
    request, _, receipt, _, evaluator = case
    return locked_oos_pass_request(
        candidate_id=request.candidate_id,
        receipt=receipt,
        evaluator_public_key=_raw_public(evaluator),
        expected_evaluator_identity_hash=request.evaluator_identity_hash,
        actor="synthetic-evaluator",
        reason="synthetic consumption boundary",
        nonce="consume",
        **kwargs,
    )


@pytest.mark.parametrize("campaign", [False, True])
@pytest.mark.parametrize(
    "key", ["campaign_locked_exposure", "campaign_locked_request", "campaign_id"]
)
def test_campaign_evidence_cannot_be_consumed_without_a_trusted_global_ledger(campaign, key):
    case = _signed_case(campaign=campaign, evidence={key: "e" * 64})
    with pytest.raises(LifecycleError, match="campaign.*registry"):
        _convert(case)


def test_owner_bound_v2_is_blocked_even_when_evaluator_omits_campaign_evidence():
    case = _signed_case()
    with pytest.raises(LifecycleError, match="campaign.*registry"):
        _convert(case, expected_request=case[0])


def test_legacy_pass_remains_compatible_and_can_verify_its_exact_request():
    case = _signed_case(campaign=False)
    old = _convert(case)
    bound = _convert(case, expected_request=case[0])
    assert old == bound
    assert bound.to_stage is CandidateStage.LOCKED_OOS_PASS
    assert not any(key.startswith("campaign_") for key in bound.evidence_hashes)
    with pytest.raises(LifecycleError, match="receipt 校验失败"):
        _convert(case, expected_request=replace(case[0], nonce="wrong-request"))


@pytest.mark.parametrize("evidence", [{}, {"campaign_locked_exposure": "e" * 64}])
def test_web_import_cannot_turn_owner_signed_v2_into_legacy_pass(tmp_path, monkeypatch, evidence):
    _, signed, receipt, owner, evaluator = _signed_case(evidence=evidence)
    monkeypatch.setattr(governance, "LOCKED_RECEIPTS_DIR", tmp_path / "receipts")
    monkeypatch.setattr(
        governance, "_state", lambda _candidate: {"stage": CandidateStage.RESEARCH_CANDIDATE.value}
    )
    with pytest.raises(governance.GovernanceError, match="campaign.*registry"):
        asyncio.run(
            governance.import_locked_chain(
                signed_request=signed.to_dict(),
                owner_public_keys={"owner": base64.b64encode(_raw_public(owner)).decode()},
                receipt=receipt.to_dict(),
                evaluator_public_key=base64.b64encode(_raw_public(evaluator)).decode(),
                actor="synthetic-evaluator",
                reason="synthetic consumption boundary",
                nonce="web",
            )
        )
