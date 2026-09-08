"""Evaluator-owned, at-most-once access to one physically isolated LOCKED tree."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sqlite3
import stat
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType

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
    RunDataContext,
)
from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_directory_ancestors,
)
from src.experiments.campaign import (
    LockedExposureReceipt,
    LockedExposureRequest,
    SignedCampaignDocument,
    signed_campaign_document_from_dict,
)
from src.experiments.registry import ExperimentRegistry

from .contracts import (
    LockedEvaluationContractError,
    LockedEvaluationOutcome,
    LockedEvaluationOutcomeStatus,
    LockedEvaluationReceipt,
    LockedEvaluationRequest,
    LockedEvaluationTrustPolicy,
    SignedLockedEvaluationRequest,
    locked_evaluation_receipt_from_dict,
    sign_locked_evaluation_receipt,
    signed_locked_evaluation_request_from_dict,
    verify_locked_evaluation_receipt,
    verify_signed_locked_evaluation_request,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_READ_CHUNK = 1024 * 1024


class LockedEvaluatorError(RuntimeError):
    """An isolated evaluation request was refused without exposing vault data."""

    label = "BLOCKED"

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"[{self.label}] {reason}")


class LockedEvaluationState(str, Enum):
    READY = "READY"
    CLAIMED = "CLAIMED"
    PASSED = "PASSED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class LockedEvaluationStatus:
    """Redacted persistent state; never contains a root, path, entry, or credential."""

    request_hash: str
    reservation_id: str
    state: LockedEvaluationState
    candidate_id: str
    protocol_hash: str
    snapshot_id: str
    locked_manifest_hash: str
    evaluator_environment_hash: str
    eval_access_count: int
    registered_at: str
    consumed_at: str | None
    completed_at: str | None
    outcome_hash: str | None
    receipt_hash: str | None


class LockedEvaluationDataset:
    """Manifest-scoped byte reader available only inside one evaluator callback."""

    def __init__(
        self, *, root: Path, manifest: LockedManifest, claimed_window: DateWindow | None = None
    ) -> None:
        self._root = _resolve_sealed_vault_root(root)
        self._root_identity = _directory_identity(self._root)
        self._manifest = manifest
        self._entries = MappingProxyType({entry.relative_path: entry for entry in manifest.entries})
        if claimed_window is not None:
            self._verify_claimed_metadata(claimed_window)
        self.verify_all()

    def _verify_claimed_metadata(self, window: DateWindow) -> None:
        from src.data_access.snapshot import (
            MAX_SNAPSHOT_MANIFEST_BYTES,
            SNAPSHOT_MANIFEST_NAME,
            _manifest_from_dict,
            _reject_duplicate_json_object,
        )

        entry = self._entries.get(SNAPSHOT_MANIFEST_NAME)
        if entry is None or entry.size_bytes > MAX_SNAPSHOT_MANIFEST_BYTES:
            raise LockedEvaluatorError("campaign Locked 缺少有界 snapshot manifest")
        payload = json.loads(
            self.read_bytes(SNAPSHOT_MANIFEST_NAME),
            object_pairs_hook=_reject_duplicate_json_object,
        )
        embedded = _manifest_from_dict(payload)
        if payload != embedded.to_dict():
            raise LockedEvaluatorError("campaign embedded manifest 非规范或 hash 不符")
        if embedded.snapshot_id != self._manifest.snapshot_id or embedded.coverage != window:
            raise LockedEvaluatorError("campaign snapshot 必须精确覆盖已 claim 的物理窗口")
        expected = {SNAPSHOT_MANIFEST_NAME}
        for item in embedded.entries:
            if not window.contains(item.event_time):
                raise LockedEvaluatorError("campaign snapshot object 超出已 claim 窗口")
            relative = f"objects/{item.root_id}/{item.relative_path}"
            expected.add(relative)
            locked = self._entries.get(relative)
            if locked is None or (
                locked.content_hash != item.content_hash or locked.size_bytes != item.size_bytes
            ):
                raise LockedEvaluatorError("campaign embedded object 与封存 manifest 不一致")
        if set(self._entries) != expected:
            raise LockedEvaluatorError("campaign vault 不得包含未声明的额外对象")

    @property
    def manifest_hash(self) -> str:
        return self._manifest.manifest_hash

    @property
    def entry_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    @property
    def total_bytes(self) -> int:
        return self._manifest.total_bytes

    def read_bytes(self, relative_path: str) -> bytes:
        """Read one registered object from the same descriptor whose hash is checked."""
        entry = self._entries.get(relative_path)
        if entry is None:
            raise LockedEvaluatorError("请求对象不在 locked manifest")
        self._assert_root_identity()
        payload = _read_manifest_entry(self._root, entry)
        self._assert_root_identity()
        return payload

    def verify_all(self) -> None:
        """Require an exact read-only object inventory and verify every byte."""
        self._assert_root_identity()
        actual = _sealed_tree_inventory(self._root)
        expected = set(self._entries)
        if actual != expected:
            raise LockedEvaluatorError("locked vault 对象集与 manifest 不一致")
        for relative_path in sorted(expected):
            _read_manifest_entry(self._root, self._entries[relative_path])
        self._assert_root_identity()

    def _assert_root_identity(self) -> None:
        try:
            current = _resolve_sealed_vault_root(self._root)
        except (LockedEvaluatorError, OSError, ValueError):
            raise LockedEvaluatorError("locked vault root 在注册后失效") from None
        if current != self._root or _directory_identity(current) != self._root_identity:
            raise LockedEvaluatorError("locked vault root 在注册后发生替换")


EvaluationAdapter = Callable[
    [LockedEvaluationDataset, LockedEvaluationRequest],
    LockedEvaluationOutcome,
]


class LockedEvaluatorService:
    """Consume campaign exposure before reads and retain legacy one-use evaluations.

    Campaign requests bind a global signed claim and use only the frozen adapter.
    Legacy requests retain their original registration checks and cannot establish
    cross-campaign independence or emit campaign exposure evidence.
    """

    def __init__(
        self,
        *,
        audit: AuditLedger,
        trust_policy: LockedEvaluationTrustPolicy,
        evaluator_key_id: str,
        evaluator_private_key: Ed25519PrivateKey,
        evaluator_environment_hash: str,
        campaign_registry: ExperimentRegistry | None = None,
    ) -> None:
        if not isinstance(audit, AuditLedger):
            raise TypeError("audit 必须是 AuditLedger")
        if not isinstance(trust_policy, LockedEvaluationTrustPolicy):
            raise TypeError("trust_policy 必须是 LockedEvaluationTrustPolicy")
        if not isinstance(evaluator_private_key, Ed25519PrivateKey):
            raise TypeError("evaluator_private_key 必须是 Ed25519PrivateKey")
        if campaign_registry is not None and not isinstance(campaign_registry, ExperimentRegistry):
            raise TypeError("campaign_registry 必须是 ExperimentRegistry")
        self._campaign_registry = campaign_registry
        self._audit = audit
        self._trust_policy = trust_policy
        self._evaluator_key_id = _identifier(evaluator_key_id, "evaluator_key_id")
        self._private_key = evaluator_private_key
        self._environment_hash = _sha256(
            evaluator_environment_hash,
            "evaluator_environment_hash",
        )
        with self._audit._transaction() as connection:
            self._create_schema(connection)

    @property
    def evaluator_public_key(self) -> bytes:
        return self._private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    @property
    def evaluator_identity_hash(self) -> str:
        return _hash(
            {
                "schema_version": "quantfactory.locked-evaluator-identity.v1",
                "evaluator_key_id": self._evaluator_key_id,
                "public_key_sha256": hashlib.sha256(self.evaluator_public_key).hexdigest(),
                "environment_hash": self._environment_hash,
                "owner_trust_policy_hash": self._trust_policy.policy_hash,
            }
        )

    def register(
        self,
        *,
        context: RunDataContext,
        signed_request: SignedLockedEvaluationRequest,
        manifest: LockedManifest,
        vault_root: str | Path,
        campaign_exposure: SignedCampaignDocument | None = None,
    ) -> LockedEvaluationStatus:
        """Verify and persist an owner-authorized request without exposing a data path."""
        try:
            request = self._verified_request(signed_request)
        except LockedEvaluatorError as exc:
            self._audit.append(
                context=context,
                action="locked.eval.register",
                decision=AuditDecision.DENY,
                reason=exc.reason,
                details={
                    "request_hash": (
                        signed_request.request.request_hash
                        if isinstance(signed_request, SignedLockedEvaluationRequest)
                        else "<invalid>"
                    )
                },
            )
            raise
        try:
            self._validate_context(context, request, purpose=AccessPurpose.LOCKED_ADMIN)
        except LockedEvaluatorError as exc:
            self._deny(context, "locked.eval.register", exc.reason, request)
        if request.evaluator_environment_hash != self._environment_hash:
            self._deny(
                context, "locked.eval.register", "request evaluator environment 不匹配", request
            )
        if request.evaluator_identity_hash != self.evaluator_identity_hash:
            self._deny(
                context, "locked.eval.register", "request evaluator identity 不匹配", request
            )
        now = _utc_now()
        if now < _parse_timestamp(request.issued_at) or now >= _parse_timestamp(request.expires_at):
            self._deny(context, "locked.eval.register", "evaluation request 不在有效期", request)
        if not isinstance(manifest, LockedManifest):
            self._deny(context, "locked.eval.register", "manifest 类型无效", request)
        if (
            manifest.snapshot_id != request.snapshot_id
            or manifest.protocol_hash != request.protocol_hash
            or manifest.window != request.window
            or manifest.manifest_hash != request.locked_manifest_hash
        ):
            self._deny(
                context, "locked.eval.register", "request 与 locked manifest 身份不一致", request
            )
        self._require_sealed_reservation(
            context=context,
            request=request,
            manifest=manifest,
        )
        try:
            self._validate_campaign_binding(request, campaign_exposure)
        except LockedEvaluatorError as exc:
            self._deny(context, "locked.eval.register", exc.reason, request)
        try:
            if request.campaign_exposure_request_hash is not None:
                # Register only directory identity and caller-provided signed metadata.
                # Even the embedded manifest is not opened before the global claim.
                root = _resolve_sealed_vault_root(Path(vault_root))
                root_device, root_inode, root_mode = _directory_identity(root)
            else:
                dataset = LockedEvaluationDataset(root=Path(vault_root), manifest=manifest)
                root = dataset._root
                root_device, root_inode, root_mode = dataset._root_identity
        except (LockedEvaluatorError, OSError, UnsafeFilesystemBoundary, ValueError) as exc:
            self._deny(
                context, "locked.eval.register", f"locked vault 封存校验失败: {exc}", request
            )
        registered_at = now.isoformat(timespec="microseconds")
        signed_json = _canonical_json(signed_request.to_dict())
        manifest_json = _canonical_json(manifest.to_dict())
        denied: LockedEvaluatorError | None = None
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            existing = connection.execute(
                """
                SELECT 1 FROM locked_evaluation_requests
                WHERE request_hash = ? OR reservation_id = ?
                """,
                (request.request_hash, request.reservation_id),
            ).fetchone()
            if existing is not None:
                denied = LockedEvaluatorError("request_hash 或 reservation_id 已注册")
                self._audit._append_in_transaction(
                    connection,
                    context=context,
                    action="locked.eval.register",
                    decision=AuditDecision.DENY,
                    reason=denied.reason,
                    details=_audit_identity(request),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO locked_evaluation_requests (
                        request_hash, reservation_id, signed_request_json, manifest_json,
                        owner_key_id, owner_trust_policy_hash, vault_root,
                        root_device, root_inode, root_mode, registered_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request.request_hash,
                        request.reservation_id,
                        signed_json,
                        manifest_json,
                        signed_request.owner_key_id,
                        self._trust_policy.policy_hash,
                        str(root),
                        root_device,
                        root_inode,
                        root_mode,
                        registered_at,
                    ),
                )
                if campaign_exposure is not None:
                    connection.execute(
                        """INSERT INTO locked_evaluation_campaign_requests
                        (request_hash, signed_exposure_json) VALUES (?, ?)""",
                        (request.request_hash, _canonical_json(campaign_exposure.to_dict())),
                    )
                self._audit._append_in_transaction(
                    connection,
                    context=context,
                    action="locked.eval.register",
                    decision=AuditDecision.ALLOW,
                    reason="one-time locked evaluation request registered",
                    details={
                        **_audit_identity(request),
                        "manifest_hash": manifest.manifest_hash,
                        "file_count": len(manifest.entries),
                        "total_bytes": manifest.total_bytes,
                        "owner_key_id": signed_request.owner_key_id,
                        "owner_trust_policy_hash": self._trust_policy.policy_hash,
                    },
                )
        if denied is not None:
            raise denied
        return self.status(context=context, request_hash=request.request_hash)

    def _require_sealed_reservation(
        self,
        *,
        context: RunDataContext,
        request: LockedEvaluationRequest,
        manifest: LockedManifest,
    ) -> None:
        """Bind the request to M0 metadata before any vault object is opened."""
        denied: LockedEvaluatorError | None = None
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            table = connection.execute("""
                SELECT 1 FROM sqlite_master
                WHERE type = 'table' AND name = 'locked_vault_reservations'
                """).fetchone()
            row = (
                connection.execute(
                    """
                    SELECT * FROM locked_vault_reservations
                    WHERE reservation_id = ?
                    """,
                    (request.reservation_id,),
                ).fetchone()
                if table is not None
                else None
            )
            expected = {
                "state": "sealed",
                "window_start": manifest.window.start.isoformat(),
                "window_end": manifest.window.end.isoformat(),
                "snapshot_id": manifest.snapshot_id,
                "protocol_hash": manifest.protocol_hash,
                "manifest_hash": manifest.manifest_hash,
                "file_count": len(manifest.entries),
                "total_bytes": manifest.total_bytes,
                "eval_access_count": 0,
            }
            if row is None or any(row[field] != value for field, value in expected.items()):
                denied = self._record_denial_in_transaction(
                    connection,
                    context,
                    "locked.eval.register",
                    "locked evaluator 要求已封存且身份精确匹配的 vault reservation",
                    request=request,
                )
        if denied is not None:
            raise denied

    def evaluate(
        self,
        *,
        context: RunDataContext,
        request_hash: str,
        credential: str,
        evaluator: EvaluationAdapter,
    ) -> LockedEvaluationReceipt:
        """Atomically consume one credential, then run exactly one evaluator callback."""
        request_hash = _sha256(request_hash, "request_hash")
        if not callable(evaluator):
            raise TypeError("evaluator 必须可调用")
        row, request, manifest, consumption_hash = self._claim(
            context=context,
            request_hash=request_hash,
            credential=credential,
        )
        campaign_claim: LockedExposureReceipt | None = None
        try:
            if request.campaign_exposure_request_hash is not None:
                campaign_claim = self._claim_campaign_exposure(context, request, evaluator)
            root = _resolve_sealed_vault_root(Path(row["vault_root"]))
            if _directory_identity(root) != (
                int(row["root_device"]),
                int(row["root_inode"]),
                int(row["root_mode"]),
            ):
                raise LockedEvaluatorError("locked vault root 与注册身份不一致")
            dataset = LockedEvaluationDataset(
                root=root,
                manifest=manifest,
                claimed_window=(
                    campaign_claim.signed_request.document.window if campaign_claim else None
                ),
            )
            if dataset._root_identity != (
                int(row["root_device"]),
                int(row["root_inode"]),
                int(row["root_mode"]),
            ):
                raise LockedEvaluatorError("locked vault root 与注册身份不一致")
            outcome = evaluator(dataset, request)
            if not isinstance(outcome, LockedEvaluationOutcome):
                raise LockedEvaluationContractError("evaluator 必须返回 LockedEvaluationOutcome")
            if any(key.startswith("campaign_") for key in outcome.evidence_hashes):
                raise LockedEvaluatorError("campaign evidence 只能来自全局曝光 claim")
            dataset.verify_all()
            if campaign_claim is not None:
                outcome = self._bind_campaign_outcome(outcome, campaign_claim)
        # The adapter is the untrusted execution boundary: every ordinary failure must
        # consume the claim and become signed fail-closed evidence.
        except Exception as exc:  # noqa: BLE001
            outcome = LockedEvaluationOutcome(
                status=LockedEvaluationOutcomeStatus.FAILED,
                metrics={},
                evidence_hashes={
                    "failure_fingerprint": _hash(
                        {
                            "schema_version": "quantfactory.locked-evaluation-failure.v1",
                            "exception_type": type(exc).__name__,
                        }
                    )
                },
                blockers=("evaluation_execution_failed",),
            )
            if campaign_claim is not None:
                outcome = self._bind_campaign_outcome(outcome, campaign_claim)
        return self._finalize(
            context=context,
            request=request,
            outcome=outcome,
            consumption_hash=consumption_hash,
        )

    def _validate_campaign_binding(
        self, request: LockedEvaluationRequest, signed: SignedCampaignDocument | None
    ) -> None:
        expected = request.campaign_exposure_request_hash
        if expected is None:
            if signed is not None:
                raise LockedEvaluatorError("campaign exposure 必须预先绑定 owner-signed request")
            return
        if self._campaign_registry is None:
            raise LockedEvaluatorError("campaign request 缺少可信全局 registry")
        if not isinstance(signed, SignedCampaignDocument) or not isinstance(
            signed.document, LockedExposureRequest
        ):
            raise LockedEvaluatorError("campaign request 缺少 signed Locked exposure")
        if signed.document.content_hash != expected:
            raise LockedEvaluatorError("campaign exposure 与 owner-signed request 不一致")
        if not signed.document.window.contains(request.window):
            raise LockedEvaluatorError("campaign exposure 不含完整评分窗口")

    def _claim_campaign_exposure(
        self,
        context: RunDataContext,
        request: LockedEvaluationRequest,
        evaluator: EvaluationAdapter,
    ) -> LockedExposureReceipt:
        from .strategy_adapter import LockedStrategyBacktestEvaluator

        if type(evaluator) is not LockedStrategyBacktestEvaluator:
            raise LockedEvaluatorError("campaign Locked 仅允许冻结策略执行器")
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            row = connection.execute(
                "SELECT signed_exposure_json FROM locked_evaluation_campaign_requests "
                "WHERE request_hash = ?",
                (request.request_hash,),
            ).fetchone()
        if row is None:
            raise LockedEvaluatorError("campaign signed exposure 持久绑定缺失")
        signed = signed_campaign_document_from_dict(json.loads(row["signed_exposure_json"]))
        self._validate_campaign_binding(request, signed)
        evaluator.validate_campaign_request(request, signed.document)
        assert self._campaign_registry is not None
        revision = self._campaign_registry.campaign_revision(signed.document.campaign_revision_hash)
        if revision.protocol_hash != request.protocol_hash:
            raise LockedEvaluatorError("campaign revision 与 evaluation protocol 不一致")
        # This commits in the global registry before any dataset construction. A
        # subsequent local-audit failure or interruption never releases seen dates.
        receipt = self._campaign_registry.claim_locked_exposure(signed)
        self._campaign_registry.verify_locked_exposure_receipt(receipt)
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            connection.execute(
                """INSERT INTO locked_evaluation_campaign_claims
                (request_hash, receipt_json) VALUES (?, ?)""",
                (request.request_hash, _canonical_json(receipt.to_dict())),
            )
            self._audit._append_in_transaction(
                connection,
                context=context,
                action="locked.eval.campaign_exposure",
                decision=AuditDecision.ALLOW,
                reason="global Locked exposure permanently claimed before dataset access",
                details={
                    **_audit_identity(request),
                    "campaign_locked_exposure": receipt.event_hash,
                    "campaign_locked_request": signed.document.content_hash,
                    "ledger_id": receipt.ledger_id,
                    "sequence": receipt.sequence,
                },
            )
        return receipt

    @staticmethod
    def _bind_campaign_outcome(
        outcome: LockedEvaluationOutcome, receipt: LockedExposureReceipt
    ) -> LockedEvaluationOutcome:
        return LockedEvaluationOutcome(
            status=outcome.status,
            metrics=outcome.metrics,
            evidence_hashes={
                **outcome.evidence_hashes,
                "campaign_locked_exposure": receipt.event_hash,
                "campaign_locked_request": receipt.signed_request.document.content_hash,
            },
            blockers=outcome.blockers,
        )

    def evaluate_frozen_strategy(
        self,
        *,
        context: RunDataContext,
        request_hash: str,
        credential: str,
        package: object,
        decision_policy: object,
    ) -> LockedEvaluationReceipt:
        """Run the fixed StrategyArtifact/Runner adapter under this evaluator identity.

        A deployed service should expose this method, not a caller-selectable
        callback.  The local import avoids making the low-level service depend on
        the backtest stack during contract-only verification.
        """
        from .strategy_adapter import (
            LockedDecisionPolicy,
            LockedStrategyBacktestEvaluator,
            LockedStrategyPackage,
        )

        if not isinstance(package, LockedStrategyPackage):
            raise TypeError("package 必须是 LockedStrategyPackage")
        if not isinstance(decision_policy, LockedDecisionPolicy):
            raise TypeError("decision_policy 必须是 LockedDecisionPolicy")
        return self.evaluate(
            context=context,
            request_hash=request_hash,
            credential=credential,
            evaluator=LockedStrategyBacktestEvaluator(
                package=package,
                decision_policy=decision_policy,
                audit=self._audit,
            ),
        )

    def status(
        self,
        *,
        context: RunDataContext,
        request_hash: str,
    ) -> LockedEvaluationStatus:
        """Return redacted state without granting a data capability."""
        request_hash = _sha256(request_hash, "request_hash")
        denied: LockedEvaluatorError | None = None
        status: LockedEvaluationStatus | None = None
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            row = self._request_row(connection, request_hash)
            if row is None:
                denied = self._record_denial_in_transaction(
                    connection,
                    context,
                    "locked.eval.status",
                    "request_hash 不存在",
                    request_hash=request_hash,
                )
            else:
                request = self._request_from_row(row)
                try:
                    self._validate_context(
                        context,
                        request,
                        purpose=AccessPurpose.LOCKED_ADMIN,
                    )
                except LockedEvaluatorError as exc:
                    denied = self._record_denial_in_transaction(
                        connection,
                        context,
                        "locked.eval.status",
                        exc.reason,
                        request=request,
                    )
                if denied is None:
                    claim = connection.execute(
                        "SELECT * FROM locked_evaluation_claims WHERE request_hash = ?",
                        (request_hash,),
                    ).fetchone()
                    result = connection.execute(
                        "SELECT * FROM locked_evaluation_results WHERE request_hash = ?",
                        (request_hash,),
                    ).fetchone()
                    self._audit._append_in_transaction(
                        connection,
                        context=context,
                        action="locked.eval.status",
                        decision=AuditDecision.ALLOW,
                        reason="redacted locked evaluation status returned",
                        details={
                            **_audit_identity(request),
                            "state": _state(claim, result).value,
                            "eval_access_count": 1 if claim is not None else 0,
                        },
                    )
                    status = _status_from_rows(request, row, claim, result)
        if denied is not None:
            raise denied
        assert status is not None
        return status

    def receipt(
        self,
        *,
        context: RunDataContext,
        request_hash: str,
    ) -> LockedEvaluationReceipt:
        """Return already-signed evidence; never retry or reopen the vault."""
        request_hash = _sha256(request_hash, "request_hash")
        denied: LockedEvaluatorError | None = None
        receipt: LockedEvaluationReceipt | None = None
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            row = self._request_row(connection, request_hash)
            if row is None:
                denied = self._record_denial_in_transaction(
                    connection,
                    context,
                    "locked.eval.receipt",
                    "request_hash 不存在",
                    request_hash=request_hash,
                )
            else:
                request = self._request_from_row(row)
                try:
                    self._validate_context(
                        context,
                        request,
                        purpose=AccessPurpose.LOCKED_ADMIN,
                    )
                except LockedEvaluatorError as exc:
                    denied = self._record_denial_in_transaction(
                        connection,
                        context,
                        "locked.eval.receipt",
                        exc.reason,
                        request=request,
                    )
                if denied is None:
                    result = connection.execute(
                        "SELECT * FROM locked_evaluation_results WHERE request_hash = ?",
                        (request_hash,),
                    ).fetchone()
                    if result is None:
                        denied = self._record_denial_in_transaction(
                            connection,
                            context,
                            "locked.eval.receipt",
                            "evaluation 尚无最终回执",
                            request=request,
                        )
                    else:
                        receipt = locked_evaluation_receipt_from_dict(
                            json.loads(result["receipt_json"])
                        )
                        verify_locked_evaluation_receipt(
                            receipt,
                            evaluator_public_key=self.evaluator_public_key,
                            expected_request=request,
                        )
                        self._audit._append_in_transaction(
                            connection,
                            context=context,
                            action="locked.eval.receipt",
                            decision=AuditDecision.ALLOW,
                            reason="signed locked evaluation receipt returned",
                            details={
                                **_audit_identity(request),
                                "receipt_hash": receipt.receipt_hash,
                                "outcome_status": receipt.outcome.status.value,
                            },
                        )
        if denied is not None:
            raise denied
        assert receipt is not None
        return receipt

    def _claim(
        self,
        *,
        context: RunDataContext,
        request_hash: str,
        credential: str,
    ) -> tuple[sqlite3.Row, LockedEvaluationRequest, LockedManifest, str]:
        denied: LockedEvaluatorError | None = None
        claimed: tuple[sqlite3.Row, LockedEvaluationRequest, LockedManifest, str] | None = None
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            row = self._request_row(connection, request_hash)
            if row is None:
                denied = self._record_denial_in_transaction(
                    connection,
                    context,
                    "locked.eval.consume",
                    "request_hash 不存在",
                    request_hash=request_hash,
                )
            else:
                request = self._request_from_row(row)
                try:
                    self._validate_context(
                        context,
                        request,
                        purpose=AccessPurpose.LOCKED_EVAL,
                    )
                except LockedEvaluatorError as exc:
                    denied = self._record_denial_in_transaction(
                        connection,
                        context,
                        "locked.eval.consume",
                        exc.reason,
                        request=request,
                    )
                if denied is None and _utc_now() >= _parse_timestamp(request.expires_at):
                    denied = self._record_denial_in_transaction(
                        connection,
                        context,
                        "locked.eval.consume",
                        "evaluation request 已过期",
                        request=request,
                    )
                existing = connection.execute(
                    "SELECT 1 FROM locked_evaluation_claims WHERE request_hash = ?",
                    (request_hash,),
                ).fetchone()
                if denied is None and existing is not None:
                    denied = self._record_denial_in_transaction(
                        connection,
                        context,
                        "locked.eval.consume",
                        "one-time credential 已消费；禁止重试",
                        request=request,
                    )
                credential_valid = isinstance(credential, str) and bool(credential)
                if credential_valid:
                    observed_hash = hashlib.sha256(credential.encode("utf-8")).hexdigest()
                    credential_valid = hmac.compare_digest(
                        observed_hash,
                        request.credential_hash,
                    )
                if denied is None and not credential_valid:
                    denied = self._record_denial_in_transaction(
                        connection,
                        context,
                        "locked.eval.consume",
                        "one-time credential 无效",
                        request=request,
                    )
                if denied is None:
                    consumed_at = _utc_now().isoformat(timespec="microseconds")
                    consumption_hash = _hash(
                        {
                            "schema_version": ("quantfactory.one-time-credential-consumption.v1"),
                            "request_hash": request_hash,
                            "credential_hash": request.credential_hash,
                            "consumed_at": consumed_at,
                        }
                    )
                    connection.execute(
                        """
                        INSERT INTO locked_evaluation_claims (
                            request_hash, consumed_at, consumption_hash
                        ) VALUES (?, ?, ?)
                        """,
                        (request_hash, consumed_at, consumption_hash),
                    )
                    event = self._audit._append_in_transaction(
                        connection,
                        context=context,
                        action="locked.eval.consume",
                        decision=AuditDecision.ALLOW,
                        reason="one-time credential consumed before locked data access",
                        details={
                            **_audit_identity(request),
                            "credential_consumption_hash": consumption_hash,
                        },
                    )
                    connection.execute(
                        """
                        INSERT INTO locked_evaluation_claim_events (
                            request_hash, audit_event_hash
                        ) VALUES (?, ?)
                        """,
                        (request_hash, event.event_hash),
                    )
                    manifest = _manifest_from_json(row["manifest_json"])
                    claimed = row, request, manifest, consumption_hash
        if denied is not None:
            raise denied
        assert claimed is not None
        return claimed

    def _finalize(
        self,
        *,
        context: RunDataContext,
        request: LockedEvaluationRequest,
        outcome: LockedEvaluationOutcome,
        consumption_hash: str,
    ) -> LockedEvaluationReceipt:
        evaluated_at = _utc_now().isoformat(timespec="microseconds")
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            claim = connection.execute(
                "SELECT * FROM locked_evaluation_claims WHERE request_hash = ?",
                (request.request_hash,),
            ).fetchone()
            result = connection.execute(
                "SELECT 1 FROM locked_evaluation_results WHERE request_hash = ?",
                (request.request_hash,),
            ).fetchone()
            if claim is None or claim["consumption_hash"] != consumption_hash or result is not None:
                raise LockedEvaluatorError("evaluation claim/result 状态不一致")
            decision = (
                AuditDecision.ALLOW
                if outcome.status is LockedEvaluationOutcomeStatus.PASSED
                else AuditDecision.DENY
            )
            event = self._audit._append_in_transaction(
                connection,
                context=context,
                action="locked.eval.complete",
                decision=decision,
                reason=f"locked evaluation completed: {outcome.status.value}",
                details={
                    **_audit_identity(request),
                    "credential_consumption_hash": consumption_hash,
                    "outcome_hash": outcome.outcome_hash,
                    "outcome_status": outcome.status.value,
                    "blockers": list(outcome.blockers),
                },
            )
            receipt = sign_locked_evaluation_receipt(
                request=request,
                outcome=outcome,
                credential_consumption_hash=consumption_hash,
                locked_vault_audit_head_hash=event.event_hash,
                evaluated_at=evaluated_at,
                evaluator_key_id=self._evaluator_key_id,
                private_key=self._private_key,
            )
            connection.execute(
                """
                INSERT INTO locked_evaluation_results (
                    request_hash, outcome_status, outcome_hash, receipt_json,
                    receipt_hash, completed_at, completion_audit_event_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request.request_hash,
                    outcome.status.value,
                    outcome.outcome_hash,
                    _canonical_json(receipt.to_dict()),
                    receipt.receipt_hash,
                    evaluated_at,
                    event.event_hash,
                ),
            )
            return receipt

    def _verified_request(
        self,
        signed: SignedLockedEvaluationRequest,
    ) -> LockedEvaluationRequest:
        try:
            return verify_signed_locked_evaluation_request(
                signed,
                trust_policy=self._trust_policy,
            )
        except LockedEvaluationContractError as exc:
            raise LockedEvaluatorError(str(exc)) from None

    def _request_from_row(self, row: sqlite3.Row) -> LockedEvaluationRequest:
        try:
            signed = signed_locked_evaluation_request_from_dict(
                json.loads(row["signed_request_json"])
            )
            request = verify_signed_locked_evaluation_request(
                signed,
                trust_policy=self._trust_policy,
            )
        except (json.JSONDecodeError, LockedEvaluationContractError):
            raise LockedEvaluatorError("persisted signed request 校验失败") from None
        if (
            row["request_hash"] != request.request_hash
            or row["reservation_id"] != request.reservation_id
            or row["owner_key_id"] != signed.owner_key_id
            or row["owner_trust_policy_hash"] != self._trust_policy.policy_hash
        ):
            raise LockedEvaluatorError("persisted request 身份不一致")
        return request

    @staticmethod
    def _request_row(connection: sqlite3.Connection, request_hash: str) -> sqlite3.Row | None:
        return connection.execute(
            "SELECT * FROM locked_evaluation_requests WHERE request_hash = ?",
            (request_hash,),
        ).fetchone()

    def _validate_context(
        self,
        context: RunDataContext,
        request: LockedEvaluationRequest,
        *,
        purpose: AccessPurpose,
    ) -> None:
        if not isinstance(context, RunDataContext):
            raise TypeError("context 必须是 RunDataContext")
        if context.plane is not DataPlane.LOCKED or context.purpose is not purpose:
            raise LockedEvaluatorError("locked evaluator context plane/purpose 无效")
        if (
            context.protocol_hash != request.protocol_hash
            or context.snapshot_id != request.snapshot_id
            or context.candidate_id != request.candidate_id
        ):
            raise LockedEvaluatorError("locked evaluator context 与 request 身份不一致")

    def _deny(
        self,
        context: RunDataContext,
        action: str,
        reason: str,
        request: LockedEvaluationRequest,
    ) -> None:
        self._audit.append(
            context=context,
            action=action,
            decision=AuditDecision.DENY,
            reason=reason,
            details=_audit_identity(request),
        )
        raise LockedEvaluatorError(reason)

    def _record_denial_in_transaction(
        self,
        connection: sqlite3.Connection,
        context: RunDataContext,
        action: str,
        reason: str,
        *,
        request: LockedEvaluationRequest | None = None,
        request_hash: str | None = None,
    ) -> LockedEvaluatorError:
        details = (
            _audit_identity(request)
            if request is not None
            else {"request_hash": request_hash or "<unknown>"}
        )
        denied = LockedEvaluatorError(reason)
        self._audit._append_in_transaction(
            connection,
            context=context,
            action=action,
            decision=AuditDecision.DENY,
            reason=denied.reason,
            details=details,
        )
        return denied

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS locked_evaluation_requests (
                request_hash TEXT PRIMARY KEY,
                reservation_id TEXT NOT NULL UNIQUE,
                signed_request_json TEXT NOT NULL,
                manifest_json TEXT NOT NULL,
                owner_key_id TEXT NOT NULL,
                owner_trust_policy_hash TEXT NOT NULL,
                vault_root TEXT NOT NULL,
                root_device INTEGER NOT NULL,
                root_inode INTEGER NOT NULL,
                root_mode INTEGER NOT NULL,
                registered_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS locked_evaluation_claims (
                request_hash TEXT PRIMARY KEY REFERENCES locked_evaluation_requests(request_hash),
                consumed_at TEXT NOT NULL,
                consumption_hash TEXT NOT NULL UNIQUE
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS locked_evaluation_claim_events (
                request_hash TEXT PRIMARY KEY REFERENCES locked_evaluation_claims(request_hash),
                audit_event_hash TEXT NOT NULL UNIQUE
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS locked_evaluation_results (
                request_hash TEXT PRIMARY KEY REFERENCES locked_evaluation_claims(request_hash),
                outcome_status TEXT NOT NULL CHECK (outcome_status IN ('PASSED','BLOCKED','FAILED')),
                outcome_hash TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                receipt_hash TEXT NOT NULL UNIQUE,
                completed_at TEXT NOT NULL,
                completion_audit_event_hash TEXT NOT NULL UNIQUE
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS locked_evaluation_campaign_requests (
                request_hash TEXT PRIMARY KEY REFERENCES locked_evaluation_requests(request_hash),
                signed_exposure_json TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS locked_evaluation_campaign_claims (
                request_hash TEXT PRIMARY KEY REFERENCES locked_evaluation_claims(request_hash),
                receipt_json TEXT NOT NULL
            )
            """,
        )
        for statement in statements:
            connection.execute(statement)
        for table in (
            "locked_evaluation_requests",
            "locked_evaluation_claims",
            "locked_evaluation_claim_events",
            "locked_evaluation_results",
            "locked_evaluation_campaign_requests",
            "locked_evaluation_campaign_claims",
        ):
            connection.execute(f"""
                CREATE TRIGGER IF NOT EXISTS {table}_no_update
                BEFORE UPDATE ON {table}
                BEGIN SELECT RAISE(ABORT, 'locked evaluator records are append-only'); END
                """)
            connection.execute(f"""
                CREATE TRIGGER IF NOT EXISTS {table}_no_delete
                BEFORE DELETE ON {table}
                BEGIN SELECT RAISE(ABORT, 'locked evaluator records are append-only'); END
                """)


def _status_from_rows(
    request: LockedEvaluationRequest,
    row: sqlite3.Row,
    claim: sqlite3.Row | None,
    result: sqlite3.Row | None,
) -> LockedEvaluationStatus:
    return LockedEvaluationStatus(
        request_hash=request.request_hash,
        reservation_id=request.reservation_id,
        state=_state(claim, result),
        candidate_id=request.candidate_id,
        protocol_hash=request.protocol_hash,
        snapshot_id=request.snapshot_id,
        locked_manifest_hash=request.locked_manifest_hash,
        evaluator_environment_hash=request.evaluator_environment_hash,
        eval_access_count=1 if claim is not None else 0,
        registered_at=row["registered_at"],
        consumed_at=claim["consumed_at"] if claim is not None else None,
        completed_at=result["completed_at"] if result is not None else None,
        outcome_hash=result["outcome_hash"] if result is not None else None,
        receipt_hash=result["receipt_hash"] if result is not None else None,
    )


def _state(
    claim: sqlite3.Row | None,
    result: sqlite3.Row | None,
) -> LockedEvaluationState:
    if claim is None:
        if result is not None:
            raise LockedEvaluatorError("evaluation result 缺少 claim")
        return LockedEvaluationState.READY
    if result is None:
        return LockedEvaluationState.CLAIMED
    return LockedEvaluationState(result["outcome_status"])


def _resolve_sealed_vault_root(path: Path) -> Path:
    candidate = Path(path).expanduser().absolute()
    try:
        item = candidate.lstat()
    except OSError as exc:
        raise LockedEvaluatorError("locked vault root 不存在") from exc
    if not stat.S_ISDIR(item.st_mode) or stat.S_ISLNK(item.st_mode):
        raise LockedEvaluatorError("locked vault root 必须是非 symlink 目录")
    if item.st_uid != os.geteuid() or item.st_mode & 0o077 or item.st_mode & 0o222:
        raise LockedEvaluatorError("locked vault root 必须由 evaluator 用户持有且只读私有")
    try:
        resolved = candidate.resolve(strict=True)
        assert_trusted_directory_ancestors(resolved, label="locked vault")
    except (OSError, UnsafeFilesystemBoundary) as exc:
        raise LockedEvaluatorError(f"locked vault filesystem boundary 不可信: {exc}") from None
    return resolved


def _sealed_tree_inventory(root: Path) -> set[str]:
    inventory: set[str] = set()
    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        _require_sealed_directory(current_path)
        for name in list(directories):
            _require_sealed_directory(current_path / name)
        for name in files:
            path = current_path / name
            item = path.lstat()
            if (
                not stat.S_ISREG(item.st_mode)
                or stat.S_ISLNK(item.st_mode)
                or item.st_uid != os.geteuid()
                or item.st_nlink != 1
                or item.st_mode & 0o077
                or item.st_mode & 0o222
            ):
                raise LockedEvaluatorError("locked vault 含非普通/非私有/可写对象")
            inventory.add(path.relative_to(root).as_posix())
    return inventory


def _require_sealed_directory(path: Path) -> None:
    item = path.lstat()
    if (
        not stat.S_ISDIR(item.st_mode)
        or stat.S_ISLNK(item.st_mode)
        or item.st_uid != os.geteuid()
        or item.st_mode & 0o077
        or item.st_mode & 0o222
    ):
        raise LockedEvaluatorError("locked vault 含非私有或可写目录")


def _read_manifest_entry(root: Path, entry: LockedManifestEntry) -> bytes:
    path = root
    for component in Path(entry.relative_path).parts:
        path /= component
        try:
            item = path.lstat()
        except OSError as exc:
            raise LockedEvaluatorError("locked manifest 对象不存在") from exc
        if stat.S_ISLNK(item.st_mode):
            raise LockedEvaluatorError("locked manifest 路径禁止 symlink")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise LockedEvaluatorError("locked manifest 对象无法打开") from exc
    payload = bytearray()
    digest = hashlib.sha256()
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.geteuid()
            or before.st_nlink != 1
            or before.st_size != entry.size_bytes
            or before.st_mode & 0o077
            or before.st_mode & 0o222
        ):
            raise LockedEvaluatorError("locked object 身份/权限/大小与 manifest 不一致")
        while True:
            chunk = os.read(descriptor, _READ_CHUNK)
            if not chunk:
                break
            payload.extend(chunk)
            digest.update(chunk)
        after = os.fstat(descriptor)
        if _file_identity(after) != _file_identity(before):
            raise LockedEvaluatorError("locked object 在读取期间发生变化")
    finally:
        os.close(descriptor)
    if len(payload) != entry.size_bytes or digest.hexdigest() != entry.content_hash:
        raise LockedEvaluatorError("locked object content_hash 校验失败")
    return bytes(payload)


def _manifest_from_json(value: str) -> LockedManifest:
    try:
        payload = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        raise LockedEvaluatorError("persisted locked manifest 无法解析") from None
    if not isinstance(payload, dict) or set(payload) != {
        "snapshot_id",
        "protocol_hash",
        "window",
        "entries",
    }:
        raise LockedEvaluatorError("persisted locked manifest 字段集非法")
    window = payload["window"]
    entries = payload["entries"]
    if (
        not isinstance(window, dict)
        or set(window) != {"start", "end"}
        or not isinstance(entries, list)
    ):
        raise LockedEvaluatorError("persisted locked manifest 容器非法")
    try:
        manifest = LockedManifest(
            snapshot_id=payload["snapshot_id"],
            protocol_hash=payload["protocol_hash"],
            window=DateWindow(window["start"], window["end"]),
            entries=tuple(
                LockedManifestEntry(
                    relative_path=entry["relative_path"],
                    content_hash=entry["content_hash"],
                    size_bytes=entry["size_bytes"],
                )
                for entry in entries
                if isinstance(entry, dict)
                and set(entry) == {"relative_path", "content_hash", "size_bytes"}
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise LockedEvaluatorError(f"persisted locked manifest 非法: {exc}") from None
    if len(manifest.entries) != len(entries) or manifest.to_dict() != payload:
        raise LockedEvaluatorError("persisted locked manifest 非规范")
    return manifest


def _audit_identity(request: LockedEvaluationRequest) -> dict[str, object]:
    return {
        "request_hash": request.request_hash,
        "reservation_id": request.reservation_id,
        "candidate_id": request.candidate_id,
        "protocol_hash": request.protocol_hash,
        "snapshot_id": request.snapshot_id,
        "locked_manifest_hash": request.locked_manifest_hash,
        "window": request.window.to_dict(),
    }


def _directory_identity(path: Path) -> tuple[int, int, int]:
    item = path.stat(follow_symlinks=False)
    return item.st_dev, item.st_ino, stat.S_IMODE(item.st_mode)


def _file_identity(item: os.stat_result) -> tuple[int, int, int, int, int]:
    return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, stat.S_IMODE(item.st_mode)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise LockedEvaluatorError(f"{field} 必须是小写 SHA-256")
    return value


def _identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise LockedEvaluatorError(f"{field} 格式非法")
    return value


__all__ = [
    "EvaluationAdapter",
    "LockedEvaluationDataset",
    "LockedEvaluationState",
    "LockedEvaluationStatus",
    "LockedEvaluatorError",
    "LockedEvaluatorService",
]
