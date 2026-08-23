"""Fail-closed tests for the physically isolated, one-time LOCKED evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from cli.locked_eval import cmd_verify_chain
from src import data_access
from src.data_access import (
    AccessPurpose,
    AuditDecision,
    AuditLedger,
    DataPlane,
    DateWindow,
    LockedManifest,
    LockedManifestEntry,
    LockedVaultAdmin,
    RunDataContext,
)
from src.locked_evaluator import (
    LockedEvaluationContractError,
    LockedEvaluationOutcome,
    LockedEvaluationOutcomeStatus,
    LockedEvaluationState,
    LockedEvaluationStatus,
    LockedEvaluationTrustPolicy,
    LockedEvaluatorError,
    LockedEvaluatorService,
    generate_one_time_credential,
    locked_evaluation_receipt_from_dict,
    sign_locked_evaluation_request,
    verify_locked_evaluation_receipt,
)
from src.locked_evaluator.contracts import LockedEvaluationRequest
from src.productization import LifecycleError, locked_oos_pass_request

PROTOCOL_HASH = "a" * 64
CANDIDATE_ID = "c" * 64
ENVIRONMENT_HASH = "e" * 64


def _raw_public(private_key: Ed25519PrivateKey) -> bytes:
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def _context(purpose: AccessPurpose, *, candidate_id: str = CANDIDATE_ID) -> RunDataContext:
    return RunDataContext(
        run_id=f"locked-{purpose.value}",
        actor="pytest-evaluator",
        protocol_hash=PROTOCOL_HASH,
        snapshot_id="locked-snapshot",
        plane=DataPlane.LOCKED,
        purpose=purpose,
        candidate_id=candidate_id,
    )


def _sealed_vault(tmp_path: Path) -> tuple[Path, LockedManifest, bytes]:
    os.chmod(tmp_path, 0o700)
    root = tmp_path / "vault"
    raw = root / "raw"
    raw.mkdir(parents=True)
    payload = b"only-the-independent-evaluator-may-read-this"
    object_path = raw / "prices.bin"
    object_path.write_bytes(payload)
    manifest = LockedManifest(
        snapshot_id="locked-snapshot",
        protocol_hash=PROTOCOL_HASH,
        window=DateWindow("2026-09-01", "2026-09-30"),
        entries=(
            LockedManifestEntry(
                relative_path="raw/prices.bin",
                content_hash=hashlib.sha256(payload).hexdigest(),
                size_bytes=len(payload),
            ),
        ),
    )
    os.chmod(object_path, 0o400)
    os.chmod(raw, 0o500)
    os.chmod(root, 0o500)
    return root, manifest, payload


def _registered(
    tmp_path: Path,
) -> tuple[
    LockedEvaluatorService,
    AuditLedger,
    LockedEvaluationRequest,
    str,
    Path,
    LockedManifest,
]:
    root, manifest, _ = _sealed_vault(tmp_path)
    owner_key = Ed25519PrivateKey.generate()
    evaluator_key = Ed25519PrivateKey.generate()
    audit = AuditLedger(tmp_path / "evaluator-audit.sqlite3")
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
        trust_policy=LockedEvaluationTrustPolicy({"research-owner": _raw_public(owner_key)}),
        evaluator_key_id="isolated-evaluator",
        evaluator_private_key=evaluator_key,
        evaluator_environment_hash=ENVIRONMENT_HASH,
    )
    credential, credential_hash = generate_one_time_credential()
    now = datetime.now(UTC)
    request = LockedEvaluationRequest(
        reservation_id="reservation-1",
        candidate_id=CANDIDATE_ID,
        protocol_hash=PROTOCOL_HASH,
        snapshot_id=manifest.snapshot_id,
        window=manifest.window,
        locked_manifest_hash=manifest.manifest_hash,
        candidate_package_hash="b" * 64,
        decision_policy_hash="d" * 64,
        evaluator_identity_hash=service.evaluator_identity_hash,
        evaluator_environment_hash=ENVIRONMENT_HASH,
        credential_hash=credential_hash,
        issued_at=(now - timedelta(minutes=1)).isoformat(),
        expires_at=(now + timedelta(hours=1)).isoformat(),
        nonce="request-nonce-1",
    )
    signed = sign_locked_evaluation_request(
        request,
        owner_key_id="research-owner",
        private_key=owner_key,
    )
    status = service.register(
        context=_context(AccessPurpose.LOCKED_ADMIN),
        signed_request=signed,
        manifest=manifest,
        vault_root=root,
    )
    assert status.state is LockedEvaluationState.READY
    return service, audit, request, credential, root, manifest


def _passed_outcome(dataset, request) -> LockedEvaluationOutcome:
    payload = dataset.read_bytes("raw/prices.bin")
    return LockedEvaluationOutcome(
        status=LockedEvaluationOutcomeStatus.PASSED,
        metrics={"locked_bytes": float(len(payload))},
        evidence_hashes={"adapter_result": hashlib.sha256(payload).hexdigest()},
    )


def test_one_time_evaluation_returns_signed_path_free_receipt(tmp_path: Path) -> None:
    service, audit, request, credential, root, _ = _registered(tmp_path)

    receipt = service.evaluate(
        context=_context(AccessPurpose.LOCKED_EVAL),
        request_hash=request.request_hash,
        credential=credential,
        evaluator=_passed_outcome,
    )

    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.PASSED
    assert receipt.evaluator_identity_hash == service.evaluator_identity_hash
    assert receipt.candidate_package_hash == request.candidate_package_hash
    assert receipt.decision_policy_hash == request.decision_policy_hash
    assert audit.has_event(receipt.locked_vault_audit_head_hash)
    assert (
        locked_evaluation_receipt_from_dict(receipt.to_dict()).receipt_hash == receipt.receipt_hash
    )
    verify_locked_evaluation_receipt(
        receipt,
        evaluator_public_key=service.evaluator_public_key,
        expected_request=request,
    )
    with pytest.raises(LockedEvaluationContractError, match="receipt signature"):
        verify_locked_evaluation_receipt(
            replace(receipt, candidate_package_hash="9" * 64),
            evaluator_public_key=service.evaluator_public_key,
            expected_request=request,
        )
    status = service.status(
        context=_context(AccessPurpose.LOCKED_ADMIN),
        request_hash=request.request_hash,
    )
    assert status.state is LockedEvaluationState.PASSED
    assert status.eval_access_count == 1
    forbidden_names = {"path", "root", "entry", "credential", "token"}
    assert not any(
        forbidden in item.name
        for item in fields(LockedEvaluationStatus)
        for forbidden in forbidden_names
    )
    assert str(root) not in repr(status)
    assert "prices.bin" not in repr(status)


def test_wrong_credential_is_audited_without_consuming_the_request(tmp_path: Path) -> None:
    service, audit, request, credential, _, _ = _registered(tmp_path)
    before = len(audit.events())

    with pytest.raises(LockedEvaluatorError, match="credential 无效"):
        service.evaluate(
            context=_context(AccessPurpose.LOCKED_EVAL),
            request_hash=request.request_hash,
            credential="wrong-credential",
            evaluator=_passed_outcome,
        )

    events = audit.events()
    assert len(events) == before + 1
    assert events[-1].decision is AuditDecision.DENY
    assert events[-1].action == "locked.eval.consume"
    assert (
        service.status(
            context=_context(AccessPurpose.LOCKED_ADMIN),
            request_hash=request.request_hash,
        ).state
        is LockedEvaluationState.READY
    )
    assert credential


def test_success_or_adapter_failure_permanently_consumes_the_only_attempt(
    tmp_path: Path,
) -> None:
    service, _, request, credential, _, _ = _registered(tmp_path)

    def broken_adapter(dataset, locked_request):
        dataset.read_bytes("raw/prices.bin")
        raise RuntimeError("private adapter details must not escape")

    receipt = service.evaluate(
        context=_context(AccessPurpose.LOCKED_EVAL),
        request_hash=request.request_hash,
        credential=credential,
        evaluator=broken_adapter,
    )

    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert receipt.outcome.blockers == ("evaluation_execution_failed",)
    assert "private adapter details" not in repr(receipt.to_dict())
    with pytest.raises(LockedEvaluatorError, match="禁止重试"):
        service.evaluate(
            context=_context(AccessPurpose.LOCKED_EVAL),
            request_hash=request.request_hash,
            credential=credential,
            evaluator=_passed_outcome,
        )
    assert (
        service.status(
            context=_context(AccessPurpose.LOCKED_ADMIN),
            request_hash=request.request_hash,
        ).eval_access_count
        == 1
    )


def test_concurrent_consumers_can_run_the_adapter_exactly_once(tmp_path: Path) -> None:
    service, _, request, credential, _, _ = _registered(tmp_path)
    adapter_calls: list[str] = []

    def adapter(dataset, locked_request):
        adapter_calls.append(locked_request.request_hash)
        return _passed_outcome(dataset, locked_request)

    def consume():
        try:
            return service.evaluate(
                context=_context(AccessPurpose.LOCKED_EVAL),
                request_hash=request.request_hash,
                credential=credential,
                evaluator=adapter,
            )
        except LockedEvaluatorError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(executor.map(lambda _: consume(), range(2)))

    assert len(adapter_calls) == 1
    assert sum(not isinstance(result, LockedEvaluatorError) for result in results) == 1
    assert sum(isinstance(result, LockedEvaluatorError) for result in results) == 1


def test_vault_tamper_after_registration_fails_closed_and_consumes_attempt(
    tmp_path: Path,
) -> None:
    service, _, request, credential, root, _ = _registered(tmp_path)
    object_path = root / "raw" / "prices.bin"
    original = object_path.read_bytes()
    os.chmod(object_path, 0o600)
    object_path.write_bytes(b"x" * len(original))
    os.chmod(object_path, 0o400)

    receipt = service.evaluate(
        context=_context(AccessPurpose.LOCKED_EVAL),
        request_hash=request.request_hash,
        credential=credential,
        evaluator=_passed_outcome,
    )

    assert receipt.outcome.status is LockedEvaluationOutcomeStatus.FAILED
    assert (
        service.status(
            context=_context(AccessPurpose.LOCKED_ADMIN),
            request_hash=request.request_hash,
        ).state
        is LockedEvaluationState.FAILED
    )
    with pytest.raises(LockedEvaluatorError, match="禁止重试"):
        service.evaluate(
            context=_context(AccessPurpose.LOCKED_EVAL),
            request_hash=request.request_hash,
            credential=credential,
            evaluator=_passed_outcome,
        )


def test_owner_signature_context_and_evaluator_identity_are_bound_before_registration(
    tmp_path: Path,
) -> None:
    root, manifest, _ = _sealed_vault(tmp_path)
    owner_key = Ed25519PrivateKey.generate()
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    admin = LockedVaultAdmin(audit)
    admin.reserve(
        context=_context(AccessPurpose.LOCKED_ADMIN),
        reservation_id="reservation-identity",
        window=manifest.window,
    )
    admin.seal(
        context=_context(AccessPurpose.LOCKED_ADMIN),
        reservation_id="reservation-identity",
        manifest=manifest,
    )
    service = LockedEvaluatorService(
        audit=audit,
        trust_policy=LockedEvaluationTrustPolicy({"owner": _raw_public(owner_key)}),
        evaluator_key_id="evaluator",
        evaluator_private_key=Ed25519PrivateKey.generate(),
        evaluator_environment_hash=ENVIRONMENT_HASH,
    )
    _, credential_hash = generate_one_time_credential()
    now = datetime.now(UTC)
    request = LockedEvaluationRequest(
        reservation_id="reservation-identity",
        candidate_id=CANDIDATE_ID,
        protocol_hash=PROTOCOL_HASH,
        snapshot_id=manifest.snapshot_id,
        window=manifest.window,
        locked_manifest_hash=manifest.manifest_hash,
        candidate_package_hash="b" * 64,
        decision_policy_hash="d" * 64,
        evaluator_identity_hash="f" * 64,
        evaluator_environment_hash=ENVIRONMENT_HASH,
        credential_hash=credential_hash,
        issued_at=(now - timedelta(minutes=1)).isoformat(),
        expires_at=(now + timedelta(hours=1)).isoformat(),
        nonce="identity-nonce",
    )
    signed = sign_locked_evaluation_request(
        request,
        owner_key_id="owner",
        private_key=owner_key,
    )
    with pytest.raises(LockedEvaluatorError, match="evaluator identity"):
        service.register(
            context=_context(AccessPurpose.LOCKED_ADMIN),
            signed_request=signed,
            manifest=manifest,
            vault_root=root,
        )
    with pytest.raises(LockedEvaluatorError, match="signature"):
        service.register(
            context=_context(AccessPurpose.LOCKED_ADMIN),
            signed_request=replace(signed, signature=b"0" * 64),
            manifest=manifest,
            vault_root=root,
        )


def test_append_only_evaluator_tables_reject_update_and_delete(tmp_path: Path) -> None:
    _, audit, request, _, _, _ = _registered(tmp_path)

    connection = sqlite3.connect(audit.path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE locked_evaluation_requests SET reservation_id = ? WHERE request_hash = ?",
                ("changed", request.request_hash),
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "DELETE FROM locked_evaluation_requests WHERE request_hash = ?",
                (request.request_hash,),
            )
    finally:
        connection.close()


def test_registration_requires_matching_sealed_m0_reservation_before_vault_read(
    tmp_path: Path,
) -> None:
    root, manifest, _ = _sealed_vault(tmp_path)
    # A writable vault would fail the byte-level check, but missing M0 metadata must
    # fail first and therefore prove no vault object was opened.
    os.chmod(root, 0o700)
    owner_key = Ed25519PrivateKey.generate()
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    service = LockedEvaluatorService(
        audit=audit,
        trust_policy=LockedEvaluationTrustPolicy({"owner": _raw_public(owner_key)}),
        evaluator_key_id="evaluator",
        evaluator_private_key=Ed25519PrivateKey.generate(),
        evaluator_environment_hash=ENVIRONMENT_HASH,
    )
    _, credential_hash = generate_one_time_credential()
    now = datetime.now(UTC)
    request = LockedEvaluationRequest(
        reservation_id="missing-reservation",
        candidate_id=CANDIDATE_ID,
        protocol_hash=PROTOCOL_HASH,
        snapshot_id=manifest.snapshot_id,
        window=manifest.window,
        locked_manifest_hash=manifest.manifest_hash,
        candidate_package_hash="b" * 64,
        decision_policy_hash="d" * 64,
        evaluator_identity_hash=service.evaluator_identity_hash,
        evaluator_environment_hash=ENVIRONMENT_HASH,
        credential_hash=credential_hash,
        issued_at=(now - timedelta(minutes=1)).isoformat(),
        expires_at=(now + timedelta(hours=1)).isoformat(),
        nonce="missing-reservation-nonce",
    )
    signed = sign_locked_evaluation_request(
        request,
        owner_key_id="owner",
        private_key=owner_key,
    )

    with pytest.raises(LockedEvaluatorError, match="vault reservation"):
        service.register(
            context=_context(AccessPurpose.LOCKED_ADMIN),
            signed_request=signed,
            manifest=manifest,
            vault_root=root,
        )
    assert audit.events()[-1].decision is AuditDecision.DENY


def test_lifecycle_pass_request_requires_a_verified_passed_receipt(tmp_path: Path) -> None:
    service, _, request, credential, _, _ = _registered(tmp_path)
    receipt = service.evaluate(
        context=_context(AccessPurpose.LOCKED_EVAL),
        request_hash=request.request_hash,
        credential=credential,
        evaluator=_passed_outcome,
    )

    transition = locked_oos_pass_request(
        candidate_id=CANDIDATE_ID,
        receipt=receipt,
        evaluator_public_key=service.evaluator_public_key,
        expected_evaluator_identity_hash=service.evaluator_identity_hash,
        actor="independent-evaluator",
        reason="all frozen locked-OOS gates passed",
        nonce="locked-pass-transition",
    )

    assert transition.evidence_hashes == {
        "locked_oos_result_hash": receipt.receipt_hash,
        "one_time_credential_consumption_hash": receipt.credential_consumption_hash,
        "locked_vault_audit_head_hash": receipt.locked_vault_audit_head_hash,
        "independent_evaluator_environment_hash": receipt.evaluator_environment_hash,
    }
    with pytest.raises(LifecycleError, match="receipt 校验失败"):
        locked_oos_pass_request(
            candidate_id=CANDIDATE_ID,
            receipt=receipt,
            evaluator_public_key=_raw_public(Ed25519PrivateKey.generate()),
            expected_evaluator_identity_hash=service.evaluator_identity_hash,
            actor="independent-evaluator",
            reason="wrong key must fail",
            nonce="wrong-key",
        )
    with pytest.raises(LifecycleError, match="evaluator identity"):
        locked_oos_pass_request(
            candidate_id=CANDIDATE_ID,
            receipt=receipt,
            evaluator_public_key=service.evaluator_public_key,
            expected_evaluator_identity_hash="9" * 64,
            actor="independent-evaluator",
            reason="wrong identity must fail",
            nonce="wrong-identity",
        )
    blocked_case = tmp_path / "blocked-case"
    blocked_case.mkdir()
    blocked_service, _, blocked_request, blocked_credential, _, _ = _registered(blocked_case)
    blocked_receipt = blocked_service.evaluate(
        context=_context(AccessPurpose.LOCKED_EVAL),
        request_hash=blocked_request.request_hash,
        credential=blocked_credential,
        evaluator=lambda dataset, locked_request: LockedEvaluationOutcome(
            status=LockedEvaluationOutcomeStatus.BLOCKED,
            metrics={},
            evidence_hashes={"gate_report": "8" * 64},
            blockers=("minimum_sample_not_met",),
        ),
    )
    with pytest.raises(LifecycleError, match="outcome 必须是 PASSED"):
        locked_oos_pass_request(
            candidate_id=CANDIDATE_ID,
            receipt=blocked_receipt,
            evaluator_public_key=blocked_service.evaluator_public_key,
            expected_evaluator_identity_hash=blocked_service.evaluator_identity_hash,
            actor="independent-evaluator",
            reason="blocked result must fail",
            nonce="blocked-outcome",
        )


def test_read_only_cli_verifies_the_complete_owner_to_evaluator_chain(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    service, _, request, credential, _, _ = _registered(tmp_path)
    receipt = service.evaluate(
        context=_context(AccessPurpose.LOCKED_EVAL),
        request_hash=request.request_hash,
        credential=credential,
        evaluator=_passed_outcome,
    )
    owner_key = Ed25519PrivateKey.generate()
    signed = sign_locked_evaluation_request(
        request,
        owner_key_id="cli-owner",
        private_key=owner_key,
    )
    signed_path = tmp_path / "signed-request.json"
    receipt_path = tmp_path / "receipt.json"
    owner_path = tmp_path / "owner.pub"
    evaluator_path = tmp_path / "evaluator.pub"
    signed_path.write_text(json.dumps(signed.to_dict()), encoding="utf-8")
    receipt_path.write_text(json.dumps(receipt.to_dict()), encoding="utf-8")
    owner_path.write_bytes(_raw_public(owner_key))
    evaluator_path.write_bytes(service.evaluator_public_key)

    cmd_verify_chain(
        argparse.Namespace(
            signed_request=signed_path,
            owner_key_id="cli-owner",
            owner_public_key=owner_path,
            receipt=receipt_path,
            evaluator_public_key=evaluator_path,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "VERIFIED"
    assert payload["request_hash"] == request.request_hash
    assert payload["receipt_hash"] == receipt.receipt_hash
    assert payload["outcome_status"] == "PASSED"
    assert all(
        forbidden not in payload for forbidden in ("vault_root", "path", "credential", "token")
    )


def test_metadata_admin_and_dev_access_packages_still_expose_no_locked_reader() -> None:
    assert not hasattr(LockedVaultAdmin, "read")
    assert not hasattr(LockedVaultAdmin, "evaluate")
    assert not hasattr(data_access, "LockedEvaluatorService")
