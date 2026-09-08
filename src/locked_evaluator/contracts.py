"""Signed, path-free contracts for one-time locked-OOS evaluation."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from types import MappingProxyType

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from src.data_access import DateWindow

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_METRIC_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_BLOCKER_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_SIGNATURE_ALGORITHM = "Ed25519"


class LockedEvaluationContractError(ValueError):
    """A signed evaluation request or receipt is malformed or untrusted."""


class LockedEvaluationOutcomeStatus(str, Enum):
    """Non-ambiguous evaluator conclusion."""

    PASSED = "PASSED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class LockedEvaluationTrustPolicy:
    """Research-owner public keys accepted by an isolated evaluator."""

    owner_keys: Mapping[str, bytes]

    def __post_init__(self) -> None:
        normalized: dict[str, bytes] = {}
        owners: set[bytes] = set()
        if not isinstance(self.owner_keys, Mapping) or not self.owner_keys:
            raise LockedEvaluationContractError("owner trust policy 不得为空")
        for raw_key_id, raw_public_key in self.owner_keys.items():
            key_id = _identifier(raw_key_id, "owner key_id")
            if not isinstance(raw_public_key, bytes) or len(raw_public_key) != 32:
                raise LockedEvaluationContractError("owner Ed25519 public key 必须是 32 bytes")
            try:
                Ed25519PublicKey.from_public_bytes(raw_public_key)
            except ValueError as exc:
                raise LockedEvaluationContractError("owner Ed25519 public key 无效") from exc
            if raw_public_key in owners:
                raise LockedEvaluationContractError("同一 owner public key 不得复用多个 key_id")
            normalized[key_id] = raw_public_key
            owners.add(raw_public_key)
        object.__setattr__(self, "owner_keys", MappingProxyType(normalized))

    @property
    def policy_hash(self) -> str:
        return _hash(
            {
                "schema_version": "quantfactory.locked-evaluation-owner-trust.v1",
                "owner_keys": {
                    key_id: hashlib.sha256(public_key).hexdigest()
                    for key_id, public_key in sorted(self.owner_keys.items())
                },
            }
        )

    def public_key(self, key_id: str) -> bytes:
        selected = self.owner_keys.get(_identifier(key_id, "owner key_id"))
        if selected is None:
            raise LockedEvaluationContractError("owner key_id 不在 evaluator trust policy")
        return selected


@dataclass(frozen=True, slots=True)
class LockedEvaluationRequest:
    """All identities frozen before a candidate can touch LOCKED data."""

    reservation_id: str
    candidate_id: str
    protocol_hash: str
    snapshot_id: str
    window: DateWindow
    locked_manifest_hash: str
    candidate_package_hash: str
    decision_policy_hash: str
    evaluator_identity_hash: str
    evaluator_environment_hash: str
    credential_hash: str
    issued_at: str
    expires_at: str
    nonce: str
    campaign_exposure_request_hash: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reservation_id", _identifier(self.reservation_id, "reservation_id")
        )
        object.__setattr__(self, "candidate_id", _sha256(self.candidate_id, "candidate_id"))
        object.__setattr__(self, "protocol_hash", _sha256(self.protocol_hash, "protocol_hash"))
        object.__setattr__(self, "snapshot_id", _identifier(self.snapshot_id, "snapshot_id"))
        if not isinstance(self.window, DateWindow):
            raise LockedEvaluationContractError("window 必须是 DateWindow")
        for field in (
            "locked_manifest_hash",
            "candidate_package_hash",
            "decision_policy_hash",
            "evaluator_identity_hash",
            "evaluator_environment_hash",
            "credential_hash",
        ):
            object.__setattr__(self, field, _sha256(getattr(self, field), field))
        issued = _timestamp(self.issued_at, "issued_at")
        expires = _timestamp(self.expires_at, "expires_at")
        if issued >= expires:
            raise LockedEvaluationContractError("issued_at 必须早于 expires_at")
        object.__setattr__(self, "issued_at", issued.isoformat(timespec="microseconds"))
        object.__setattr__(self, "expires_at", expires.isoformat(timespec="microseconds"))
        object.__setattr__(self, "nonce", _identifier(self.nonce, "nonce"))
        if self.campaign_exposure_request_hash is not None:
            object.__setattr__(
                self,
                "campaign_exposure_request_hash",
                _sha256(self.campaign_exposure_request_hash, "campaign_exposure_request_hash"),
            )

    @property
    def request_hash(self) -> str:
        return _hash(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        payload = {
            "schema_version": "quantfactory.locked-evaluation-request.v1",
            "reservation_id": self.reservation_id,
            "candidate_id": self.candidate_id,
            "protocol_hash": self.protocol_hash,
            "snapshot_id": self.snapshot_id,
            "window": self.window.to_dict(),
            "locked_manifest_hash": self.locked_manifest_hash,
            "candidate_package_hash": self.candidate_package_hash,
            "decision_policy_hash": self.decision_policy_hash,
            "evaluator_identity_hash": self.evaluator_identity_hash,
            "evaluator_environment_hash": self.evaluator_environment_hash,
            "credential_hash": self.credential_hash,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "nonce": self.nonce,
        }
        if self.campaign_exposure_request_hash is not None:
            payload["schema_version"] = "quantfactory.locked-evaluation-request.v2"
            payload["campaign_exposure_request_hash"] = self.campaign_exposure_request_hash
        return payload


@dataclass(frozen=True, slots=True)
class SignedLockedEvaluationRequest:
    """Research-owner authorization accepted by the isolated evaluator."""

    request: LockedEvaluationRequest
    owner_key_id: str
    signature: bytes
    algorithm: str = _SIGNATURE_ALGORITHM

    def __post_init__(self) -> None:
        if not isinstance(self.request, LockedEvaluationRequest):
            raise LockedEvaluationContractError("signed request 类型无效")
        object.__setattr__(self, "owner_key_id", _identifier(self.owner_key_id, "owner_key_id"))
        if self.algorithm != _SIGNATURE_ALGORITHM:
            raise LockedEvaluationContractError("request signature 只支持 Ed25519")
        if not isinstance(self.signature, bytes) or len(self.signature) != 64:
            raise LockedEvaluationContractError("request Ed25519 signature 必须是 64 bytes")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.signed-locked-evaluation-request.v1",
            "request": self.request.to_dict(),
            "request_hash": self.request.request_hash,
            "owner_key_id": self.owner_key_id,
            "algorithm": self.algorithm,
            "signature": base64.b64encode(self.signature).decode("ascii"),
        }


@dataclass(frozen=True, slots=True)
class LockedEvaluationOutcome:
    """Strictly bounded result returned by one trusted evaluator adapter."""

    status: LockedEvaluationOutcomeStatus | str
    metrics: Mapping[str, float]
    evidence_hashes: Mapping[str, str]
    blockers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        try:
            status = LockedEvaluationOutcomeStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise LockedEvaluationContractError("evaluation outcome status 无效") from exc
        object.__setattr__(self, "status", status)
        if not isinstance(self.metrics, Mapping) or len(self.metrics) > 64:
            raise LockedEvaluationContractError("metrics 必须是最多 64 项的 mapping")
        metrics: dict[str, float] = {}
        for raw_name, raw_value in sorted(self.metrics.items()):
            name = _metric_name(raw_name)
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                raise LockedEvaluationContractError(f"metric {name} 必须是有限数")
            value = float(raw_value)
            if not math.isfinite(value):
                raise LockedEvaluationContractError(f"metric {name} 必须是有限数")
            metrics[name] = value
        if (
            not isinstance(self.evidence_hashes, Mapping)
            or not 1 <= len(self.evidence_hashes) <= 32
        ):
            raise LockedEvaluationContractError("evidence_hashes 必须包含 1..32 项")
        evidence = {
            _metric_name(name): _sha256(value, f"evidence_hashes.{name}")
            for name, value in sorted(self.evidence_hashes.items())
        }
        blockers = tuple(self.blockers)
        if (
            len(blockers) > 32
            or len(blockers) != len(set(blockers))
            or blockers != tuple(sorted(blockers))
        ):
            raise LockedEvaluationContractError("blockers 必须唯一排序且最多 32 项")
        if any(
            not isinstance(item, str) or _BLOCKER_RE.fullmatch(item) is None for item in blockers
        ):
            raise LockedEvaluationContractError("blocker 必须是规范机器码")
        if status is LockedEvaluationOutcomeStatus.PASSED and blockers:
            raise LockedEvaluationContractError("PASSED outcome 不得含 blocker")
        if status is not LockedEvaluationOutcomeStatus.PASSED and not blockers:
            raise LockedEvaluationContractError("非 PASSED outcome 必须含 blocker")
        object.__setattr__(self, "metrics", MappingProxyType(metrics))
        object.__setattr__(self, "evidence_hashes", MappingProxyType(evidence))
        object.__setattr__(self, "blockers", blockers)

    @property
    def outcome_hash(self) -> str:
        return _hash(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.locked-evaluation-outcome.v1",
            "status": self.status.value,
            "metrics": dict(self.metrics),
            "evidence_hashes": dict(self.evidence_hashes),
            "blockers": list(self.blockers),
        }


@dataclass(frozen=True, slots=True)
class LockedEvaluationReceipt:
    """Evaluator-signed, path-free evidence for one consumed request."""

    request_hash: str
    reservation_id: str
    candidate_id: str
    protocol_hash: str
    snapshot_id: str
    locked_manifest_hash: str
    candidate_package_hash: str
    decision_policy_hash: str
    outcome: LockedEvaluationOutcome
    credential_consumption_hash: str
    locked_vault_audit_head_hash: str
    evaluator_identity_hash: str
    evaluator_environment_hash: str
    evaluated_at: str
    evaluator_key_id: str
    signature: bytes
    algorithm: str = _SIGNATURE_ALGORITHM

    def __post_init__(self) -> None:
        for field in (
            "request_hash",
            "candidate_id",
            "protocol_hash",
            "locked_manifest_hash",
            "candidate_package_hash",
            "decision_policy_hash",
            "credential_consumption_hash",
            "locked_vault_audit_head_hash",
            "evaluator_identity_hash",
            "evaluator_environment_hash",
        ):
            object.__setattr__(self, field, _sha256(getattr(self, field), field))
        object.__setattr__(
            self, "reservation_id", _identifier(self.reservation_id, "reservation_id")
        )
        object.__setattr__(self, "snapshot_id", _identifier(self.snapshot_id, "snapshot_id"))
        if not isinstance(self.outcome, LockedEvaluationOutcome):
            raise LockedEvaluationContractError("receipt outcome 类型无效")
        evaluated = _timestamp(self.evaluated_at, "evaluated_at")
        object.__setattr__(self, "evaluated_at", evaluated.isoformat(timespec="microseconds"))
        object.__setattr__(
            self, "evaluator_key_id", _identifier(self.evaluator_key_id, "evaluator_key_id")
        )
        if self.algorithm != _SIGNATURE_ALGORITHM:
            raise LockedEvaluationContractError("receipt signature 只支持 Ed25519")
        if not isinstance(self.signature, bytes) or len(self.signature) != 64:
            raise LockedEvaluationContractError("receipt Ed25519 signature 必须是 64 bytes")

    @property
    def receipt_hash(self) -> str:
        return _hash(self._signed_dict())

    def body_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.locked-evaluation-receipt.v1",
            "request_hash": self.request_hash,
            "reservation_id": self.reservation_id,
            "candidate_id": self.candidate_id,
            "protocol_hash": self.protocol_hash,
            "snapshot_id": self.snapshot_id,
            "locked_manifest_hash": self.locked_manifest_hash,
            "candidate_package_hash": self.candidate_package_hash,
            "decision_policy_hash": self.decision_policy_hash,
            "outcome": self.outcome.to_dict(),
            "outcome_hash": self.outcome.outcome_hash,
            "credential_consumption_hash": self.credential_consumption_hash,
            "locked_vault_audit_head_hash": self.locked_vault_audit_head_hash,
            "evaluator_identity_hash": self.evaluator_identity_hash,
            "evaluator_environment_hash": self.evaluator_environment_hash,
            "evaluated_at": self.evaluated_at,
            "evaluator_key_id": self.evaluator_key_id,
            "algorithm": self.algorithm,
        }

    def _signed_dict(self) -> dict[str, object]:
        return {
            **self.body_dict(),
            "signature": base64.b64encode(self.signature).decode("ascii"),
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._signed_dict(), "receipt_hash": self.receipt_hash}


def generate_one_time_credential() -> tuple[str, str]:
    """Return one high-entropy plaintext credential and its storable SHA-256."""
    credential = secrets.token_urlsafe(32)
    return credential, hashlib.sha256(credential.encode("utf-8")).hexdigest()


def sign_locked_evaluation_request(
    request: LockedEvaluationRequest,
    *,
    owner_key_id: str,
    private_key: Ed25519PrivateKey,
) -> SignedLockedEvaluationRequest:
    if not isinstance(request, LockedEvaluationRequest):
        raise LockedEvaluationContractError("request 类型无效")
    if not isinstance(private_key, Ed25519PrivateKey):
        raise LockedEvaluationContractError("owner private_key 必须是 Ed25519PrivateKey")
    signature = private_key.sign(bytes.fromhex(request.request_hash))
    return SignedLockedEvaluationRequest(
        request=request,
        owner_key_id=owner_key_id,
        signature=signature,
    )


def verify_signed_locked_evaluation_request(
    signed: SignedLockedEvaluationRequest,
    *,
    trust_policy: LockedEvaluationTrustPolicy,
) -> LockedEvaluationRequest:
    if not isinstance(signed, SignedLockedEvaluationRequest):
        raise LockedEvaluationContractError("signed request 类型无效")
    if not isinstance(trust_policy, LockedEvaluationTrustPolicy):
        raise LockedEvaluationContractError("trust_policy 类型无效")
    public_key = trust_policy.public_key(signed.owner_key_id)
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            signed.signature,
            bytes.fromhex(signed.request.request_hash),
        )
    except InvalidSignature as exc:
        raise LockedEvaluationContractError("locked evaluation owner signature 无效") from exc
    return signed.request


def sign_locked_evaluation_receipt(
    *,
    request: LockedEvaluationRequest,
    outcome: LockedEvaluationOutcome,
    credential_consumption_hash: str,
    locked_vault_audit_head_hash: str,
    evaluated_at: str,
    evaluator_key_id: str,
    private_key: Ed25519PrivateKey,
) -> LockedEvaluationReceipt:
    if not isinstance(private_key, Ed25519PrivateKey):
        raise LockedEvaluationContractError("evaluator private_key 必须是 Ed25519PrivateKey")
    placeholder = LockedEvaluationReceipt(
        request_hash=request.request_hash,
        reservation_id=request.reservation_id,
        candidate_id=request.candidate_id,
        protocol_hash=request.protocol_hash,
        snapshot_id=request.snapshot_id,
        locked_manifest_hash=request.locked_manifest_hash,
        candidate_package_hash=request.candidate_package_hash,
        decision_policy_hash=request.decision_policy_hash,
        outcome=outcome,
        credential_consumption_hash=credential_consumption_hash,
        locked_vault_audit_head_hash=locked_vault_audit_head_hash,
        evaluator_identity_hash=request.evaluator_identity_hash,
        evaluator_environment_hash=request.evaluator_environment_hash,
        evaluated_at=evaluated_at,
        evaluator_key_id=evaluator_key_id,
        signature=b"0" * 64,
    )
    signature = private_key.sign(_canonical_json(placeholder.body_dict()).encode("utf-8"))
    return LockedEvaluationReceipt(
        request_hash=placeholder.request_hash,
        reservation_id=placeholder.reservation_id,
        candidate_id=placeholder.candidate_id,
        protocol_hash=placeholder.protocol_hash,
        snapshot_id=placeholder.snapshot_id,
        locked_manifest_hash=placeholder.locked_manifest_hash,
        candidate_package_hash=placeholder.candidate_package_hash,
        decision_policy_hash=placeholder.decision_policy_hash,
        outcome=outcome,
        credential_consumption_hash=placeholder.credential_consumption_hash,
        locked_vault_audit_head_hash=placeholder.locked_vault_audit_head_hash,
        evaluator_identity_hash=placeholder.evaluator_identity_hash,
        evaluator_environment_hash=placeholder.evaluator_environment_hash,
        evaluated_at=placeholder.evaluated_at,
        evaluator_key_id=placeholder.evaluator_key_id,
        signature=signature,
    )


def verify_locked_evaluation_receipt(
    receipt: LockedEvaluationReceipt,
    *,
    evaluator_public_key: bytes,
    expected_request: LockedEvaluationRequest | None = None,
) -> LockedEvaluationReceipt:
    if not isinstance(receipt, LockedEvaluationReceipt):
        raise LockedEvaluationContractError("receipt 类型无效")
    if not isinstance(evaluator_public_key, bytes) or len(evaluator_public_key) != 32:
        raise LockedEvaluationContractError("evaluator public key 必须是 32 bytes")
    try:
        Ed25519PublicKey.from_public_bytes(evaluator_public_key).verify(
            receipt.signature,
            _canonical_json(receipt.body_dict()).encode("utf-8"),
        )
    except (InvalidSignature, ValueError) as exc:
        raise LockedEvaluationContractError("locked evaluation receipt signature 无效") from exc
    if expected_request is not None:
        if not isinstance(expected_request, LockedEvaluationRequest):
            raise LockedEvaluationContractError("expected_request 类型无效")
        expected = {
            "request_hash": expected_request.request_hash,
            "reservation_id": expected_request.reservation_id,
            "candidate_id": expected_request.candidate_id,
            "protocol_hash": expected_request.protocol_hash,
            "snapshot_id": expected_request.snapshot_id,
            "locked_manifest_hash": expected_request.locked_manifest_hash,
            "candidate_package_hash": expected_request.candidate_package_hash,
            "decision_policy_hash": expected_request.decision_policy_hash,
            "evaluator_identity_hash": expected_request.evaluator_identity_hash,
            "evaluator_environment_hash": expected_request.evaluator_environment_hash,
        }
        for field, value in expected.items():
            if getattr(receipt, field) != value:
                raise LockedEvaluationContractError(f"receipt.{field} 与 request 不一致")
    return receipt


def locked_evaluation_request_from_dict(payload: Mapping[str, object]) -> LockedEvaluationRequest:
    """Parse one exact canonical request payload."""
    required = {
        "schema_version",
        "reservation_id",
        "candidate_id",
        "protocol_hash",
        "snapshot_id",
        "window",
        "locked_manifest_hash",
        "candidate_package_hash",
        "decision_policy_hash",
        "evaluator_identity_hash",
        "evaluator_environment_hash",
        "credential_hash",
        "issued_at",
        "expires_at",
        "nonce",
    }
    if isinstance(payload, Mapping) and payload.get("schema_version") == (
        "quantfactory.locked-evaluation-request.v2"
    ):
        required.add("campaign_exposure_request_hash")
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise LockedEvaluationContractError("locked evaluation request 字段集非法")
    if payload.get("schema_version") not in {
        "quantfactory.locked-evaluation-request.v1",
        "quantfactory.locked-evaluation-request.v2",
    }:
        raise LockedEvaluationContractError("locked evaluation request schema_version 非法")
    window = _window_from_dict(payload["window"])
    request = LockedEvaluationRequest(
        reservation_id=payload["reservation_id"],  # type: ignore[arg-type]
        candidate_id=payload["candidate_id"],  # type: ignore[arg-type]
        protocol_hash=payload["protocol_hash"],  # type: ignore[arg-type]
        snapshot_id=payload["snapshot_id"],  # type: ignore[arg-type]
        window=window,
        locked_manifest_hash=payload["locked_manifest_hash"],  # type: ignore[arg-type]
        candidate_package_hash=payload["candidate_package_hash"],  # type: ignore[arg-type]
        decision_policy_hash=payload["decision_policy_hash"],  # type: ignore[arg-type]
        evaluator_identity_hash=payload["evaluator_identity_hash"],  # type: ignore[arg-type]
        evaluator_environment_hash=payload["evaluator_environment_hash"],  # type: ignore[arg-type]
        credential_hash=payload["credential_hash"],  # type: ignore[arg-type]
        issued_at=payload["issued_at"],  # type: ignore[arg-type]
        expires_at=payload["expires_at"],  # type: ignore[arg-type]
        nonce=payload["nonce"],  # type: ignore[arg-type]
        campaign_exposure_request_hash=payload.get("campaign_exposure_request_hash"),  # type: ignore[arg-type]
    )
    if dict(payload) != request.to_dict():
        raise LockedEvaluationContractError("locked evaluation request 非规范")
    return request


def signed_locked_evaluation_request_from_dict(
    payload: Mapping[str, object],
) -> SignedLockedEvaluationRequest:
    """Parse one owner-signed request without trusting its signature."""
    required = {
        "schema_version",
        "request",
        "request_hash",
        "owner_key_id",
        "algorithm",
        "signature",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise LockedEvaluationContractError("signed locked evaluation request 字段集非法")
    if payload.get("schema_version") != "quantfactory.signed-locked-evaluation-request.v1":
        raise LockedEvaluationContractError("signed request schema_version 非法")
    request_payload = payload["request"]
    if not isinstance(request_payload, Mapping):
        raise LockedEvaluationContractError("signed request.request 必须是 object")
    request = locked_evaluation_request_from_dict(request_payload)
    if payload["request_hash"] != request.request_hash:
        raise LockedEvaluationContractError("signed request_hash 与内容不一致")
    signed = SignedLockedEvaluationRequest(
        request=request,
        owner_key_id=payload["owner_key_id"],  # type: ignore[arg-type]
        algorithm=payload["algorithm"],  # type: ignore[arg-type]
        signature=_signature_bytes(payload["signature"], "request signature"),
    )
    if dict(payload) != signed.to_dict():
        raise LockedEvaluationContractError("signed locked evaluation request 非规范")
    return signed


def locked_evaluation_outcome_from_dict(payload: Mapping[str, object]) -> LockedEvaluationOutcome:
    """Parse one strict evaluator outcome."""
    required = {"schema_version", "status", "metrics", "evidence_hashes", "blockers"}
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise LockedEvaluationContractError("locked evaluation outcome 字段集非法")
    if payload.get("schema_version") != "quantfactory.locked-evaluation-outcome.v1":
        raise LockedEvaluationContractError("locked evaluation outcome schema_version 非法")
    metrics = payload["metrics"]
    evidence = payload["evidence_hashes"]
    blockers = payload["blockers"]
    if (
        not isinstance(metrics, Mapping)
        or not isinstance(evidence, Mapping)
        or not isinstance(blockers, list)
    ):
        raise LockedEvaluationContractError("locked evaluation outcome 容器类型非法")
    outcome = LockedEvaluationOutcome(
        status=payload["status"],  # type: ignore[arg-type]
        metrics=metrics,  # type: ignore[arg-type]
        evidence_hashes=evidence,  # type: ignore[arg-type]
        blockers=tuple(blockers),
    )
    if dict(payload) != outcome.to_dict():
        raise LockedEvaluationContractError("locked evaluation outcome 非规范")
    return outcome


def locked_evaluation_receipt_from_dict(payload: Mapping[str, object]) -> LockedEvaluationReceipt:
    """Parse and self-hash-check one evaluator receipt before key verification."""
    required = {
        "schema_version",
        "request_hash",
        "reservation_id",
        "candidate_id",
        "protocol_hash",
        "snapshot_id",
        "locked_manifest_hash",
        "candidate_package_hash",
        "decision_policy_hash",
        "outcome",
        "outcome_hash",
        "credential_consumption_hash",
        "locked_vault_audit_head_hash",
        "evaluator_identity_hash",
        "evaluator_environment_hash",
        "evaluated_at",
        "evaluator_key_id",
        "algorithm",
        "signature",
        "receipt_hash",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise LockedEvaluationContractError("locked evaluation receipt 字段集非法")
    if payload.get("schema_version") != "quantfactory.locked-evaluation-receipt.v1":
        raise LockedEvaluationContractError("locked evaluation receipt schema_version 非法")
    outcome_payload = payload["outcome"]
    if not isinstance(outcome_payload, Mapping):
        raise LockedEvaluationContractError("receipt.outcome 必须是 object")
    outcome = locked_evaluation_outcome_from_dict(outcome_payload)
    if payload["outcome_hash"] != outcome.outcome_hash:
        raise LockedEvaluationContractError("receipt outcome_hash 与内容不一致")
    receipt = LockedEvaluationReceipt(
        request_hash=payload["request_hash"],  # type: ignore[arg-type]
        reservation_id=payload["reservation_id"],  # type: ignore[arg-type]
        candidate_id=payload["candidate_id"],  # type: ignore[arg-type]
        protocol_hash=payload["protocol_hash"],  # type: ignore[arg-type]
        snapshot_id=payload["snapshot_id"],  # type: ignore[arg-type]
        locked_manifest_hash=payload["locked_manifest_hash"],  # type: ignore[arg-type]
        candidate_package_hash=payload["candidate_package_hash"],  # type: ignore[arg-type]
        decision_policy_hash=payload["decision_policy_hash"],  # type: ignore[arg-type]
        outcome=outcome,
        credential_consumption_hash=payload["credential_consumption_hash"],  # type: ignore[arg-type]
        locked_vault_audit_head_hash=payload["locked_vault_audit_head_hash"],  # type: ignore[arg-type]
        evaluator_identity_hash=payload["evaluator_identity_hash"],  # type: ignore[arg-type]
        evaluator_environment_hash=payload["evaluator_environment_hash"],  # type: ignore[arg-type]
        evaluated_at=payload["evaluated_at"],  # type: ignore[arg-type]
        evaluator_key_id=payload["evaluator_key_id"],  # type: ignore[arg-type]
        algorithm=payload["algorithm"],  # type: ignore[arg-type]
        signature=_signature_bytes(payload["signature"], "receipt signature"),
    )
    if payload["receipt_hash"] != receipt.receipt_hash or dict(payload) != receipt.to_dict():
        raise LockedEvaluationContractError("locked evaluation receipt hash/规范不一致")
    return receipt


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
        raise LockedEvaluationContractError(f"{field} 必须是小写 SHA-256")
    return value


def _identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise LockedEvaluationContractError(f"{field} 格式非法")
    return value


def _metric_name(value: object) -> str:
    if not isinstance(value, str) or _METRIC_RE.fullmatch(value) is None:
        raise LockedEvaluationContractError("metric/evidence 名称格式非法")
    return value


def _timestamp(value: object, field: str) -> datetime:
    if not isinstance(value, str):
        raise LockedEvaluationContractError(f"{field} 必须是带时区 ISO-8601")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise LockedEvaluationContractError(f"{field} 必须是带时区 ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LockedEvaluationContractError(f"{field} 必须带时区")
    return parsed.astimezone(UTC)


def _window_from_dict(value: object) -> DateWindow:
    if not isinstance(value, Mapping) or set(value) != {"start", "end"}:
        raise LockedEvaluationContractError("window 必须精确包含 start/end")
    try:
        return DateWindow(value["start"], value["end"])
    except (TypeError, ValueError) as exc:
        raise LockedEvaluationContractError(f"window 非法: {exc}") from None


def _signature_bytes(value: object, field: str) -> bytes:
    if not isinstance(value, str):
        raise LockedEvaluationContractError(f"{field} 必须是 base64")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, TypeError) as exc:
        raise LockedEvaluationContractError(f"{field} 必须是 base64") from exc
    if len(decoded) != 64:
        raise LockedEvaluationContractError(f"{field} 必须解码为 64 bytes")
    return decoded


__all__ = [
    "LockedEvaluationContractError",
    "LockedEvaluationOutcome",
    "LockedEvaluationOutcomeStatus",
    "LockedEvaluationReceipt",
    "LockedEvaluationRequest",
    "LockedEvaluationTrustPolicy",
    "SignedLockedEvaluationRequest",
    "generate_one_time_credential",
    "locked_evaluation_outcome_from_dict",
    "locked_evaluation_receipt_from_dict",
    "locked_evaluation_request_from_dict",
    "sign_locked_evaluation_receipt",
    "sign_locked_evaluation_request",
    "signed_locked_evaluation_request_from_dict",
    "verify_locked_evaluation_receipt",
    "verify_signed_locked_evaluation_request",
]
