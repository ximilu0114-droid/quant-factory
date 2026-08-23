"""Execute the one-time LOCKED evaluator protocol without real market data."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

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
    LockedEvaluationOutcome,
    LockedEvaluationOutcomeStatus,
    LockedEvaluationRequest,
    LockedEvaluationTrustPolicy,
    LockedEvaluatorError,
    LockedEvaluatorService,
    generate_one_time_credential,
    sign_locked_evaluation_request,
    verify_locked_evaluation_receipt,
)

_PROTOCOL_HASH = "a" * 64
_CANDIDATE_ID = "c" * 64
_ENVIRONMENT_HASH = hashlib.sha256(b"locked-evaluator-engineering-smoke-v1").hexdigest()


def _public_key(private_key: Ed25519PrivateKey) -> bytes:
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def _context(purpose: AccessPurpose) -> RunDataContext:
    return RunDataContext(
        run_id=f"locked-evaluator-smoke-{purpose.value}",
        actor="locked-evaluator-smoke",
        protocol_hash=_PROTOCOL_HASH,
        snapshot_id="locked-evaluator-smoke-snapshot",
        plane=DataPlane.LOCKED,
        purpose=purpose,
        candidate_id=_CANDIDATE_ID,
    )


def _restore_writable(root: Path) -> None:
    if not root.exists():
        return
    for current, directories, files in os.walk(root):
        os.chmod(current, 0o700)
        for directory in directories:
            os.chmod(Path(current) / directory, 0o700)
        for filename in files:
            os.chmod(Path(current) / filename, 0o600)


def run_smoke() -> dict[str, object]:
    """Return path-free proof that registration, consume, receipt, and retry gates work."""
    with tempfile.TemporaryDirectory(prefix="quantfactory-locked-evaluator-") as raw:
        workspace = Path(raw)
        os.chmod(workspace, 0o700)
        vault = workspace / "vault"
        payload_root = vault / "synthetic"
        payload_root.mkdir(parents=True)
        payload = b"synthetic-locked-object-never-used-as-research-evidence"
        payload_path = payload_root / "payload.bin"
        payload_path.write_bytes(payload)
        manifest = LockedManifest(
            snapshot_id="locked-evaluator-smoke-snapshot",
            protocol_hash=_PROTOCOL_HASH,
            window=DateWindow("2026-09-01", "2026-09-30"),
            entries=(
                LockedManifestEntry(
                    relative_path="synthetic/payload.bin",
                    content_hash=hashlib.sha256(payload).hexdigest(),
                    size_bytes=len(payload),
                ),
            ),
        )
        os.chmod(payload_path, 0o400)
        os.chmod(payload_root, 0o500)
        os.chmod(vault, 0o500)
        try:
            audit = AuditLedger(workspace / "locked-evaluator.sqlite3")
            admin = LockedVaultAdmin(audit)
            admin.reserve(
                context=_context(AccessPurpose.LOCKED_ADMIN),
                reservation_id="locked-evaluator-smoke-reservation",
                window=manifest.window,
            )
            admin.seal(
                context=_context(AccessPurpose.LOCKED_ADMIN),
                reservation_id="locked-evaluator-smoke-reservation",
                manifest=manifest,
            )
            owner_key = Ed25519PrivateKey.generate()
            evaluator_key = Ed25519PrivateKey.generate()
            service = LockedEvaluatorService(
                audit=audit,
                trust_policy=LockedEvaluationTrustPolicy({"smoke-owner": _public_key(owner_key)}),
                evaluator_key_id="smoke-evaluator",
                evaluator_private_key=evaluator_key,
                evaluator_environment_hash=_ENVIRONMENT_HASH,
            )
            credential, credential_hash = generate_one_time_credential()
            now = datetime.now(UTC)
            request = LockedEvaluationRequest(
                reservation_id="locked-evaluator-smoke-reservation",
                candidate_id=_CANDIDATE_ID,
                protocol_hash=_PROTOCOL_HASH,
                snapshot_id=manifest.snapshot_id,
                window=manifest.window,
                locked_manifest_hash=manifest.manifest_hash,
                candidate_package_hash="b" * 64,
                decision_policy_hash="d" * 64,
                evaluator_identity_hash=service.evaluator_identity_hash,
                evaluator_environment_hash=_ENVIRONMENT_HASH,
                credential_hash=credential_hash,
                issued_at=(now - timedelta(minutes=1)).isoformat(),
                expires_at=(now + timedelta(hours=1)).isoformat(),
                nonce="locked-evaluator-smoke-request",
            )
            signed = sign_locked_evaluation_request(
                request,
                owner_key_id="smoke-owner",
                private_key=owner_key,
            )
            service.register(
                context=_context(AccessPurpose.LOCKED_ADMIN),
                signed_request=signed,
                manifest=manifest,
                vault_root=vault,
            )
            wrong_credential_blocked = False
            try:
                service.evaluate(
                    context=_context(AccessPurpose.LOCKED_EVAL),
                    request_hash=request.request_hash,
                    credential="invalid",
                    evaluator=lambda _dataset, _request: None,
                )
            except LockedEvaluatorError:
                wrong_credential_blocked = True
            receipt = service.evaluate(
                context=_context(AccessPurpose.LOCKED_EVAL),
                request_hash=request.request_hash,
                credential=credential,
                evaluator=lambda dataset, _request: LockedEvaluationOutcome(
                    status=LockedEvaluationOutcomeStatus.PASSED,
                    metrics={
                        "verified_bytes": float(len(dataset.read_bytes("synthetic/payload.bin")))
                    },
                    evidence_hashes={"payload": hashlib.sha256(payload).hexdigest()},
                ),
            )
            verify_locked_evaluation_receipt(
                receipt,
                evaluator_public_key=service.evaluator_public_key,
                expected_request=request,
            )
            retry_blocked = False
            try:
                service.evaluate(
                    context=_context(AccessPurpose.LOCKED_EVAL),
                    request_hash=request.request_hash,
                    credential=credential,
                    evaluator=lambda _dataset, _request: None,
                )
            except LockedEvaluatorError:
                retry_blocked = True
            status = service.status(
                context=_context(AccessPurpose.LOCKED_ADMIN),
                request_hash=request.request_hash,
            )
            events = audit.events()
            return {
                "schema_version": "quantfactory.locked-evaluator-engineering-smoke.v1",
                "status": "ENGINEERING_VALID",
                "research_ready": False,
                "research_blockers": [
                    "external_evaluator_physical_isolation_not_proven",
                    "campaign_locked_evaluator_not_provisioned",
                ],
                "request_hash": request.request_hash,
                "manifest_hash": manifest.manifest_hash,
                "evaluator_identity_hash": service.evaluator_identity_hash,
                "evaluator_environment_hash": _ENVIRONMENT_HASH,
                "receipt_hash": receipt.receipt_hash,
                "outcome_status": receipt.outcome.status.value,
                "eval_access_count": status.eval_access_count,
                "wrong_credential_blocked": wrong_credential_blocked,
                "retry_blocked": retry_blocked,
                "audit_event_count": len(events),
                "audit_deny_count": sum(event.decision is AuditDecision.DENY for event in events),
            }
        finally:
            _restore_writable(vault)


def main() -> None:
    print(json.dumps(run_smoke(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
