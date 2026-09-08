"""Cryptographically approved strategy-candidate lifecycle.

This registry never evaluates market data and never grants access to a locked vault.
It only records identity-bound evidence already produced by earlier stages.  A stage
transition requires an Ed25519 signature from a key explicitly trusted for that role;
repository author strings and plaintext approval references are not signatures.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)

_GENESIS_HASH = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_KEY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SIGNATURE_ALGORITHM = "Ed25519"


class CandidateStage(str, Enum):
    IDEA = "IDEA"
    ENGINEERING_VALID = "ENGINEERING_VALID"
    RESEARCH_CANDIDATE = "RESEARCH_CANDIDATE"
    LOCKED_OOS_PASS = "LOCKED_OOS_PASS"
    FORWARD_OBSERVED = "FORWARD_OBSERVED"
    EXPORT_APPROVED = "EXPORT_APPROVED"


_ALLOWED_NEXT_STAGES: Mapping[CandidateStage, frozenset[CandidateStage]] = {
    CandidateStage.IDEA: frozenset({CandidateStage.ENGINEERING_VALID}),
    CandidateStage.ENGINEERING_VALID: frozenset({CandidateStage.RESEARCH_CANDIDATE}),
    CandidateStage.RESEARCH_CANDIDATE: frozenset({CandidateStage.LOCKED_OOS_PASS}),
    # Forward observation is an optional diagnostic. Live/external fidelity
    # validation is outside this project, so neither can block export.
    CandidateStage.LOCKED_OOS_PASS: frozenset(
        {CandidateStage.FORWARD_OBSERVED, CandidateStage.EXPORT_APPROVED}
    ),
    CandidateStage.FORWARD_OBSERVED: frozenset({CandidateStage.EXPORT_APPROVED}),
}


class ApprovalRole(str, Enum):
    ENGINEERING_REVIEWER = "ENGINEERING_REVIEWER"
    RESEARCH_OWNER = "RESEARCH_OWNER"
    INDEPENDENT_EVALUATOR = "INDEPENDENT_EVALUATOR"
    FORWARD_REVIEWER = "FORWARD_REVIEWER"
    EXPORT_OWNER = "EXPORT_OWNER"


_REQUIRED_ROLE: Mapping[CandidateStage, ApprovalRole] = {
    CandidateStage.ENGINEERING_VALID: ApprovalRole.ENGINEERING_REVIEWER,
    CandidateStage.RESEARCH_CANDIDATE: ApprovalRole.RESEARCH_OWNER,
    CandidateStage.LOCKED_OOS_PASS: ApprovalRole.INDEPENDENT_EVALUATOR,
    CandidateStage.FORWARD_OBSERVED: ApprovalRole.FORWARD_REVIEWER,
    CandidateStage.EXPORT_APPROVED: ApprovalRole.EXPORT_OWNER,
}

_EVIDENCE_KEYS: Mapping[CandidateStage, frozenset[str]] = {
    CandidateStage.ENGINEERING_VALID: frozenset(
        {
            "m2_engineering_report_hash",
            "m3_evidence_manifest_hash",
            "m4_engineering_report_hash",
            "m5_strategy_artifact_hash",
            "m6_optimization_result_hash",
            "m7_engineering_report_hash",
        }
    ),
    CandidateStage.RESEARCH_CANDIDATE: frozenset(
        {
            "sealed_protocol_hash",
            "candidate_freeze_hash",
            "external_evaluator_identity_hash",
            "locked_vault_reservation_hash",
        }
    ),
    CandidateStage.LOCKED_OOS_PASS: frozenset(
        {
            "locked_oos_result_hash",
            "one_time_credential_consumption_hash",
            "locked_vault_audit_head_hash",
            "independent_evaluator_environment_hash",
        }
    ),
    CandidateStage.FORWARD_OBSERVED: frozenset(
        {
            "forward_report_hash",
            "forward_ledger_head_hash",
            "forward_campaign_id",
        }
    ),
    CandidateStage.EXPORT_APPROVED: frozenset(
        {
            "export_candidate_manifest_hash",
            "clean_replay_report_hash",
            "external_execution_contract_hash",
            "known_limitations_hash",
        }
    ),
}


def required_evidence_keys(stage: CandidateStage | str) -> frozenset[str]:
    """Return the exact evidence contract for one non-IDEA transition stage."""
    normalized = _stage(stage, "stage")
    required = _EVIDENCE_KEYS.get(normalized)
    if required is None:
        raise LifecycleError("IDEA stage 没有 transition evidence contract")
    return required


def campaign_evidence_keys(stage: CandidateStage | str) -> frozenset[str]:
    """Closed additional claims carried by campaign-aware signed transitions."""
    keys = {"campaign_binding_hash"}
    if _stage(stage, "stage") is CandidateStage.LOCKED_OOS_PASS:
        keys.update(
            {
                "campaign_locked_exposure_hash",
                "campaign_locked_request_hash",
                "campaign_locked_receipt_hash",
            }
        )
    return frozenset(keys)


def validate_evidence_keys(stage: CandidateStage | str, evidence: Mapping[str, str]) -> None:
    required = required_evidence_keys(stage)
    if not isinstance(evidence, Mapping) or set(evidence) not in (
        required,
        required | campaign_evidence_keys(stage),
    ):
        raise LifecycleError(f"{stage} evidence 必须精确包含完整 legacy 或 campaign 合同字段")


def _check_campaign_continuity(evidence: Mapping[str, Mapping[str, str]]) -> None:
    if not evidence:
        return
    first = evidence.get(CandidateStage.ENGINEERING_VALID.value, {})
    binding = first.get("campaign_binding_hash")
    for stage, claims in evidence.items():
        validate_evidence_keys(stage, claims)
        if claims.get("campaign_binding_hash") != binding:
            raise LifecycleError("campaign binding 不得在生命周期中剥离、添加或替换")


def allowed_next_stages(stage: CandidateStage | str) -> frozenset[CandidateStage]:
    """Return the exact non-skippable successors of one lifecycle stage."""
    return _ALLOWED_NEXT_STAGES.get(_stage(stage, "stage"), frozenset())


def required_approval_role(stage: CandidateStage | str) -> ApprovalRole:
    """Return the signing role required to enter ``stage``."""
    normalized = _stage(stage, "stage")
    role = _REQUIRED_ROLE.get(normalized)
    if role is None:
        raise LifecycleError("IDEA stage 不需要 approval role")
    return role


class LifecycleError(RuntimeError):
    """A lifecycle identity, signature, transition, or event chain is invalid."""


@dataclass(frozen=True, slots=True)
class LifecycleTrustPolicy:
    """Explicit public keys trusted for each non-interchangeable approval role."""

    keys: Mapping[str, tuple[ApprovalRole, bytes]]

    def __post_init__(self) -> None:
        normalized: dict[str, tuple[ApprovalRole, bytes]] = {}
        public_key_owners: dict[bytes, str] = {}
        for raw_key_id, raw_value in self.keys.items():
            key_id = _key_id(raw_key_id)
            if not isinstance(raw_value, tuple) or len(raw_value) != 2:
                raise LifecycleError("trust policy value 必须是 (role, raw_public_key)")
            try:
                role = ApprovalRole(raw_value[0])
            except (TypeError, ValueError) as exc:
                raise LifecycleError("trust policy role 无效") from exc
            public_key = raw_value[1]
            if not isinstance(public_key, bytes) or len(public_key) != 32:
                raise LifecycleError("Ed25519 public key 必须是 32 bytes")
            if key_id in normalized:
                raise LifecycleError("trust policy key_id 重复")
            # Parse at policy construction, not only when a transition arrives.
            try:
                Ed25519PublicKey.from_public_bytes(public_key)
            except ValueError as exc:
                raise LifecycleError("Ed25519 public key 无效") from exc
            existing_key_id = public_key_owners.get(public_key)
            if existing_key_id is not None:
                raise LifecycleError(
                    "trust policy 禁止同一 Ed25519 public key 复用于多个 key_id/role"
                )
            normalized[key_id] = (role, public_key)
            public_key_owners[public_key] = key_id
        if not normalized:
            raise LifecycleError("trust policy 不得为空")
        object.__setattr__(self, "keys", MappingProxyType(normalized))

    @property
    def policy_hash(self) -> str:
        return _hash(
            {
                "schema_version": "quantfactory.lifecycle-trust-policy.v1",
                "keys": {
                    key_id: {
                        "role": role.value,
                        "public_key_sha256": hashlib.sha256(public_key).hexdigest(),
                    }
                    for key_id, (role, public_key) in sorted(self.keys.items())
                },
            }
        )

    def public_key(self, key_id: str, *, role: ApprovalRole) -> bytes:
        selected = self.keys.get(_key_id(key_id))
        if selected is None:
            raise LifecycleError("approval key_id 不在 trust policy")
        trusted_role, public_key = selected
        if trusted_role is not role:
            raise LifecycleError("approval key 不允许当前角色")
        return public_key


@dataclass(frozen=True, slots=True)
class LifecycleTransitionRequest:
    candidate_id: str
    from_stage: CandidateStage
    to_stage: CandidateStage
    evidence_hashes: Mapping[str, str]
    actor: str
    reason: str
    nonce: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate_id", _sha(self.candidate_id, "candidate_id"))
        object.__setattr__(self, "from_stage", _stage(self.from_stage, "from_stage"))
        object.__setattr__(self, "to_stage", _stage(self.to_stage, "to_stage"))
        allowed = _ALLOWED_NEXT_STAGES.get(self.from_stage, frozenset())
        if self.to_stage not in allowed:
            raise LifecycleError("candidate lifecycle 禁止跳级/倒退")
        validate_evidence_keys(self.to_stage, self.evidence_hashes)
        normalized = {
            key: _sha(value, f"evidence_hashes.{key}")
            for key, value in sorted(self.evidence_hashes.items())
        }
        object.__setattr__(self, "evidence_hashes", MappingProxyType(normalized))
        object.__setattr__(self, "actor", _text(self.actor, "actor"))
        object.__setattr__(self, "reason", _text(self.reason, "reason"))
        object.__setattr__(self, "nonce", _text(self.nonce, "nonce"))

    @property
    def required_role(self) -> ApprovalRole:
        return _REQUIRED_ROLE[self.to_stage]

    @property
    def request_hash(self) -> str:
        return _hash(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.lifecycle-transition-request.v1",
            "candidate_id": self.candidate_id,
            "from_stage": self.from_stage.value,
            "to_stage": self.to_stage.value,
            "evidence_hashes": dict(self.evidence_hashes),
            "actor": self.actor,
            "reason": self.reason,
            "nonce": self.nonce,
            "required_role": self.required_role.value,
        }


@dataclass(frozen=True, slots=True)
class SignedLifecycleTransition:
    request: LifecycleTransitionRequest
    key_id: str
    signature: bytes
    algorithm: str = _SIGNATURE_ALGORITHM

    def __post_init__(self) -> None:
        if not isinstance(self.request, LifecycleTransitionRequest):
            raise LifecycleError("signed transition request 类型无效")
        object.__setattr__(self, "key_id", _key_id(self.key_id))
        if self.algorithm != _SIGNATURE_ALGORITHM:
            raise LifecycleError("lifecycle signature 只支持 Ed25519")
        if not isinstance(self.signature, bytes) or len(self.signature) != 64:
            raise LifecycleError("Ed25519 signature 必须是 64 bytes")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.signed-lifecycle-transition.v1",
            "request": self.request.to_dict(),
            "request_hash": self.request.request_hash,
            "key_id": self.key_id,
            "algorithm": self.algorithm,
            "signature": base64.b64encode(self.signature).decode("ascii"),
        }


@dataclass(frozen=True, slots=True)
class ExportRevocationRequest:
    """Signed request that permanently withdraws one concrete export approval."""

    candidate_id: str
    export_candidate_manifest_hash: str
    approval_event_hash: str
    actor: str
    reason: str
    nonce: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate_id", _sha(self.candidate_id, "candidate_id"))
        object.__setattr__(
            self,
            "export_candidate_manifest_hash",
            _sha(self.export_candidate_manifest_hash, "export_candidate_manifest_hash"),
        )
        object.__setattr__(
            self,
            "approval_event_hash",
            _sha(self.approval_event_hash, "approval_event_hash"),
        )
        object.__setattr__(self, "actor", _text(self.actor, "actor"))
        object.__setattr__(self, "reason", _text(self.reason, "reason"))
        object.__setattr__(self, "nonce", _text(self.nonce, "nonce"))

    @property
    def required_role(self) -> ApprovalRole:
        return ApprovalRole.EXPORT_OWNER

    @property
    def request_hash(self) -> str:
        return _hash(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.export-revocation-request.v1",
            "candidate_id": self.candidate_id,
            "export_candidate_manifest_hash": self.export_candidate_manifest_hash,
            "approval_event_hash": self.approval_event_hash,
            "actor": self.actor,
            "reason": self.reason,
            "nonce": self.nonce,
            "required_role": self.required_role.value,
        }


@dataclass(frozen=True, slots=True)
class SignedExportRevocation:
    request: ExportRevocationRequest
    key_id: str
    signature: bytes
    algorithm: str = _SIGNATURE_ALGORITHM

    def __post_init__(self) -> None:
        if not isinstance(self.request, ExportRevocationRequest):
            raise LifecycleError("signed revocation request 类型无效")
        object.__setattr__(self, "key_id", _key_id(self.key_id))
        if self.algorithm != _SIGNATURE_ALGORITHM:
            raise LifecycleError("revocation signature 只支持 Ed25519")
        if not isinstance(self.signature, bytes) or len(self.signature) != 64:
            raise LifecycleError("Ed25519 signature 必须是 64 bytes")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.signed-export-revocation.v1",
            "request": self.request.to_dict(),
            "request_hash": self.request.request_hash,
            "key_id": self.key_id,
            "algorithm": self.algorithm,
            "signature": base64.b64encode(self.signature).decode("ascii"),
        }


@dataclass(frozen=True, slots=True)
class ExportRevocation:
    sequence: int
    candidate_id: str
    export_candidate_manifest_hash: str
    approval_event_hash: str
    actor: str
    reason: str
    nonce: str
    key_id: str
    role: ApprovalRole
    trust_policy_hash: str
    request_hash: str
    signature: bytes
    recorded_at: datetime
    previous_hash: str
    event_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "candidate_id": self.candidate_id,
            "export_candidate_manifest_hash": self.export_candidate_manifest_hash,
            "approval_event_hash": self.approval_event_hash,
            "actor": self.actor,
            "reason": self.reason,
            "nonce": self.nonce,
            "key_id": self.key_id,
            "role": self.role.value,
            "trust_policy_hash": self.trust_policy_hash,
            "request_hash": self.request_hash,
            "signature": base64.b64encode(self.signature).decode("ascii"),
            "recorded_at": self.recorded_at.isoformat(),
            "previous_hash": self.previous_hash,
            "event_hash": self.event_hash,
        }


@dataclass(frozen=True, slots=True)
class LifecycleTransition:
    sequence: int
    candidate_id: str
    from_stage: CandidateStage
    to_stage: CandidateStage
    evidence_hashes: Mapping[str, str]
    actor: str
    reason: str
    nonce: str
    key_id: str
    role: ApprovalRole
    trust_policy_hash: str
    request_hash: str
    signature: bytes
    recorded_at: datetime
    previous_hash: str
    event_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "evidence_hashes",
            MappingProxyType(dict(self.evidence_hashes)),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "candidate_id": self.candidate_id,
            "from_stage": self.from_stage.value,
            "to_stage": self.to_stage.value,
            "evidence_hashes": dict(self.evidence_hashes),
            "actor": self.actor,
            "reason": self.reason,
            "nonce": self.nonce,
            "key_id": self.key_id,
            "role": self.role.value,
            "trust_policy_hash": self.trust_policy_hash,
            "request_hash": self.request_hash,
            "signature": base64.b64encode(self.signature).decode("ascii"),
            "recorded_at": self.recorded_at.isoformat(),
            "previous_hash": self.previous_hash,
            "event_hash": self.event_hash,
        }


@dataclass(frozen=True, slots=True)
class CandidateLifecycleState:
    candidate_id: str
    stage: CandidateStage
    transition_count: int
    evidence_hashes: Mapping[str, Mapping[str, str]]
    latest_event_hash: str | None
    export_revoked: bool = False
    revocation_event_hash: str | None = None

    def __post_init__(self) -> None:
        _check_campaign_continuity(self.evidence_hashes)
        frozen = {
            stage: MappingProxyType(dict(values)) for stage, values in self.evidence_hashes.items()
        }
        object.__setattr__(self, "evidence_hashes", MappingProxyType(frozen))

    @property
    def export_approved(self) -> bool:
        return self.stage is CandidateStage.EXPORT_APPROVED and not self.export_revoked

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.candidate-lifecycle-state.v1",
            "candidate_id": self.candidate_id,
            "stage": self.stage.value,
            "transition_count": self.transition_count,
            "evidence_hashes": {
                stage: dict(values) for stage, values in self.evidence_hashes.items()
            },
            "latest_event_hash": self.latest_event_hash,
            "export_approved": self.export_approved,
            "export_revoked": self.export_revoked,
            "revocation_event_hash": self.revocation_event_hash,
        }


def sign_transition_request(
    request: LifecycleTransitionRequest,
    *,
    key_id: str,
    private_key: Ed25519PrivateKey,
) -> SignedLifecycleTransition:
    if not isinstance(request, LifecycleTransitionRequest):
        raise LifecycleError("request 类型无效")
    if not isinstance(private_key, Ed25519PrivateKey):
        raise LifecycleError("private_key 必须是 Ed25519PrivateKey")
    signature = private_key.sign(_canonical_json(request.to_dict()).encode("utf-8"))
    return SignedLifecycleTransition(
        request=request,
        key_id=key_id,
        signature=signature,
    )


def lifecycle_transition_request_from_dict(
    payload: Mapping[str, object],
) -> LifecycleTransitionRequest:
    """Parse one canonical unsigned lifecycle request."""
    required = {
        "schema_version",
        "candidate_id",
        "from_stage",
        "to_stage",
        "evidence_hashes",
        "actor",
        "reason",
        "nonce",
        "required_role",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise LifecycleError("lifecycle transition request 字段集非法")
    if payload.get("schema_version") != "quantfactory.lifecycle-transition-request.v1":
        raise LifecycleError("lifecycle transition request schema_version 非法")
    evidence = payload.get("evidence_hashes")
    if not isinstance(evidence, Mapping):
        raise LifecycleError("lifecycle evidence_hashes 必须是 object")
    request = LifecycleTransitionRequest(
        candidate_id=payload["candidate_id"],  # type: ignore[arg-type]
        from_stage=payload["from_stage"],  # type: ignore[arg-type]
        to_stage=payload["to_stage"],  # type: ignore[arg-type]
        evidence_hashes=evidence,  # type: ignore[arg-type]
        actor=payload["actor"],  # type: ignore[arg-type]
        reason=payload["reason"],  # type: ignore[arg-type]
        nonce=payload["nonce"],  # type: ignore[arg-type]
    )
    if payload.get("required_role") != request.required_role.value:
        raise LifecycleError("lifecycle required_role 与目标阶段不一致")
    if dict(payload) != request.to_dict():
        raise LifecycleError("lifecycle transition request 非规范")
    return request


def signed_lifecycle_transition_from_dict(
    payload: Mapping[str, object],
) -> SignedLifecycleTransition:
    """Parse one canonical signed transition before trust-policy verification."""
    required = {
        "schema_version",
        "request",
        "request_hash",
        "key_id",
        "algorithm",
        "signature",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise LifecycleError("signed lifecycle transition 字段集非法")
    if payload.get("schema_version") != "quantfactory.signed-lifecycle-transition.v1":
        raise LifecycleError("signed lifecycle transition schema_version 非法")
    raw_request = payload.get("request")
    if not isinstance(raw_request, Mapping):
        raise LifecycleError("signed lifecycle request 必须是 object")
    request = lifecycle_transition_request_from_dict(raw_request)
    if payload.get("request_hash") != request.request_hash:
        raise LifecycleError("signed lifecycle request_hash 与内容不一致")
    signature_text = payload.get("signature")
    if not isinstance(signature_text, str):
        raise LifecycleError("lifecycle signature 必须是 base64")
    try:
        signature = base64.b64decode(signature_text, validate=True)
    except (TypeError, ValueError) as exc:
        raise LifecycleError("lifecycle signature 必须是 base64") from exc
    signed = SignedLifecycleTransition(
        request=request,
        key_id=payload["key_id"],  # type: ignore[arg-type]
        algorithm=payload["algorithm"],  # type: ignore[arg-type]
        signature=signature,
    )
    if dict(payload) != signed.to_dict():
        raise LifecycleError("signed lifecycle transition 非规范")
    return signed


def sign_export_revocation_request(
    request: ExportRevocationRequest,
    *,
    key_id: str,
    private_key: Ed25519PrivateKey,
) -> SignedExportRevocation:
    if not isinstance(request, ExportRevocationRequest):
        raise LifecycleError("request 类型无效")
    if not isinstance(private_key, Ed25519PrivateKey):
        raise LifecycleError("private_key 必须是 Ed25519PrivateKey")
    signature = private_key.sign(_canonical_json(request.to_dict()).encode("utf-8"))
    return SignedExportRevocation(
        request=request,
        key_id=key_id,
        signature=signature,
    )


class CandidateLifecycleRegistry:
    """Append-only stage transitions verified against an explicit trust policy."""

    def __init__(self, path: str | Path, *, trust_policy: LifecycleTrustPolicy) -> None:
        if not isinstance(trust_policy, LifecycleTrustPolicy):
            raise LifecycleError("trust_policy 类型无效")
        self.path = Path(path).expanduser()
        self.trust_policy = trust_policy
        self._prepare_path()
        with self._transaction() as connection:
            self._create_schema(connection)
            self._verify_connection(connection)
        os.chmod(self.path, 0o600)

    def transition(self, signed: SignedLifecycleTransition) -> CandidateLifecycleState:
        if not isinstance(signed, SignedLifecycleTransition):
            raise LifecycleError("signed transition 类型无效")
        request = signed.request
        public_key_bytes = self.trust_policy.public_key(
            signed.key_id,
            role=request.required_role,
        )
        try:
            Ed25519PublicKey.from_public_bytes(public_key_bytes).verify(
                signed.signature,
                _canonical_json(request.to_dict()).encode("utf-8"),
            )
        except InvalidSignature as exc:
            raise LifecycleError("lifecycle approval signature 校验失败") from exc
        with self._transaction() as connection:
            self._verify_connection(connection)
            current = self._state(connection, request.candidate_id)
            if current.stage is not request.from_stage:
                raise LifecycleError("lifecycle current stage 与已签名请求不一致")
            if connection.execute(
                "SELECT 1 FROM candidate_lifecycle_events WHERE request_hash = ?",
                (request.request_hash,),
            ).fetchone():
                raise LifecycleError("lifecycle transition request/nonce 已使用")
            self._append_event(
                connection,
                signed=signed,
                role=request.required_role,
            )
            return self._state(connection, request.candidate_id)

    def revoke_export(self, signed: SignedExportRevocation) -> CandidateLifecycleState:
        """Permanently withdraw one signed export approval without rewriting history."""
        if not isinstance(signed, SignedExportRevocation):
            raise LifecycleError("signed revocation 类型无效")
        request = signed.request
        public_key_bytes = self.trust_policy.public_key(
            signed.key_id,
            role=request.required_role,
        )
        try:
            Ed25519PublicKey.from_public_bytes(public_key_bytes).verify(
                signed.signature,
                _canonical_json(request.to_dict()).encode("utf-8"),
            )
        except InvalidSignature as exc:
            raise LifecycleError("export revocation signature 校验失败") from exc
        with self._transaction() as connection:
            self._verify_connection(connection)
            current = self._state(connection, request.candidate_id)
            if current.stage is not CandidateStage.EXPORT_APPROVED:
                raise LifecycleError("只有 EXPORT_APPROVED candidate 可以撤销")
            if current.export_revoked:
                raise LifecycleError("export approval 已撤销，不得重复撤销")
            if current.latest_event_hash != request.approval_event_hash:
                raise LifecycleError("revocation 未绑定当前 EXPORT_APPROVED event")
            approval = current.evidence_hashes[CandidateStage.EXPORT_APPROVED.value]
            if approval["export_candidate_manifest_hash"] != request.export_candidate_manifest_hash:
                raise LifecycleError("revocation export manifest 与批准证据不一致")
            if connection.execute(
                """
                SELECT 1 FROM candidate_lifecycle_events WHERE nonce = ?
                UNION ALL
                SELECT 1 FROM candidate_export_revocations WHERE nonce = ?
                """,
                (request.nonce, request.nonce),
            ).fetchone():
                raise LifecycleError("revocation nonce 已使用")
            self._append_revocation(connection, signed=signed)
            return self._state(connection, request.candidate_id)

    def state(self, candidate_id: str) -> CandidateLifecycleState:
        normalized = _sha(candidate_id, "candidate_id")
        with self._transaction() as connection:
            self._verify_connection(connection)
            return self._state(connection, normalized)

    def events(self, candidate_id: str | None = None) -> tuple[LifecycleTransition, ...]:
        normalized = _sha(candidate_id, "candidate_id") if candidate_id is not None else None
        with self._transaction() as connection:
            self._verify_connection(connection)
            if normalized is None:
                rows = connection.execute(
                    "SELECT * FROM candidate_lifecycle_events ORDER BY sequence"
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM candidate_lifecycle_events
                    WHERE candidate_id = ? ORDER BY sequence
                    """,
                    (normalized,),
                ).fetchall()
            return tuple(_event_from_row(row) for row in rows)

    def revocations(self, candidate_id: str | None = None) -> tuple[ExportRevocation, ...]:
        normalized = _sha(candidate_id, "candidate_id") if candidate_id is not None else None
        with self._transaction() as connection:
            self._verify_connection(connection)
            if normalized is None:
                rows = connection.execute(
                    "SELECT * FROM candidate_export_revocations ORDER BY sequence"
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM candidate_export_revocations
                    WHERE candidate_id = ? ORDER BY sequence
                    """,
                    (normalized,),
                ).fetchall()
            return tuple(_revocation_from_row(row) for row in rows)

    def verify(self) -> int:
        with self._transaction() as connection:
            return self._verify_connection(connection)

    def _state(
        self,
        connection: sqlite3.Connection,
        candidate_id: str,
    ) -> CandidateLifecycleState:
        rows = connection.execute(
            """
            SELECT * FROM candidate_lifecycle_events
            WHERE candidate_id = ? ORDER BY sequence
            """,
            (candidate_id,),
        ).fetchall()
        events = tuple(_event_from_row(row) for row in rows)
        stage = CandidateStage.IDEA
        evidence: dict[str, Mapping[str, str]] = {}
        latest: str | None = None
        for event in events:
            if event.from_stage is not stage or event.to_stage not in _ALLOWED_NEXT_STAGES.get(
                stage, frozenset()
            ):
                raise LifecycleError("candidate lifecycle event 顺序无效")
            stage = event.to_stage
            evidence[stage.value] = event.evidence_hashes
            latest = event.event_hash
        revocation_row = connection.execute(
            """
            SELECT * FROM candidate_export_revocations
            WHERE candidate_id = ? ORDER BY sequence DESC LIMIT 1
            """,
            (candidate_id,),
        ).fetchone()
        revocation = _revocation_from_row(revocation_row) if revocation_row is not None else None
        return CandidateLifecycleState(
            candidate_id=candidate_id,
            stage=stage,
            transition_count=len(events),
            evidence_hashes=evidence,
            latest_event_hash=latest,
            export_revoked=revocation is not None,
            revocation_event_hash=revocation.event_hash if revocation is not None else None,
        )

    def _append_event(
        self,
        connection: sqlite3.Connection,
        *,
        signed: SignedLifecycleTransition,
        role: ApprovalRole,
    ) -> None:
        request = signed.request
        state = connection.execute(
            "SELECT event_count, head_hash FROM candidate_lifecycle_state WHERE singleton = 1"
        ).fetchone()
        if state is None:
            raise LifecycleError("lifecycle state 缺失")
        sequence = int(state["event_count"]) + 1
        previous_hash = str(state["head_hash"])
        recorded_at = datetime.now(UTC)
        payload = _event_payload(
            sequence=sequence,
            event_id=uuid4().hex,
            request=request,
            key_id=signed.key_id,
            role=role,
            trust_policy_hash=self.trust_policy.policy_hash,
            signature=signed.signature,
            recorded_at=recorded_at,
            previous_hash=previous_hash,
        )
        event_hash = _hash(payload)
        try:
            connection.execute(
                """
                INSERT INTO candidate_lifecycle_events (
                    sequence, event_id, candidate_id, from_stage, to_stage,
                    evidence_json, actor, reason, nonce, key_id, role,
                    trust_policy_hash, request_hash, signature, recorded_at,
                    previous_hash, event_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sequence,
                    payload["event_id"],
                    request.candidate_id,
                    request.from_stage.value,
                    request.to_stage.value,
                    _canonical_json(request.evidence_hashes),
                    request.actor,
                    request.reason,
                    request.nonce,
                    signed.key_id,
                    role.value,
                    self.trust_policy.policy_hash,
                    request.request_hash,
                    signed.signature,
                    recorded_at.isoformat(),
                    previous_hash,
                    event_hash,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise LifecycleError("candidate lifecycle event 冲突") from exc
        connection.execute(
            """
            UPDATE candidate_lifecycle_state
            SET event_count = ?, head_hash = ? WHERE singleton = 1
            """,
            (sequence, event_hash),
        )

    def _append_revocation(
        self,
        connection: sqlite3.Connection,
        *,
        signed: SignedExportRevocation,
    ) -> None:
        request = signed.request
        state = connection.execute("""
            SELECT event_count, head_hash
            FROM candidate_export_revocation_state WHERE singleton = 1
            """).fetchone()
        if state is None:
            raise LifecycleError("export revocation state 缺失")
        sequence = int(state["event_count"]) + 1
        previous_hash = str(state["head_hash"])
        recorded_at = datetime.now(UTC)
        event_id = uuid4().hex
        payload = _revocation_payload(
            sequence=sequence,
            event_id=event_id,
            request=request,
            key_id=signed.key_id,
            trust_policy_hash=self.trust_policy.policy_hash,
            signature=signed.signature,
            recorded_at=recorded_at,
            previous_hash=previous_hash,
        )
        event_hash = _hash(payload)
        try:
            connection.execute(
                """
                INSERT INTO candidate_export_revocations (
                    sequence, event_id, candidate_id, export_candidate_manifest_hash,
                    approval_event_hash, actor, reason, nonce, key_id, role,
                    trust_policy_hash, request_hash, signature, recorded_at,
                    previous_hash, event_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sequence,
                    event_id,
                    request.candidate_id,
                    request.export_candidate_manifest_hash,
                    request.approval_event_hash,
                    request.actor,
                    request.reason,
                    request.nonce,
                    signed.key_id,
                    request.required_role.value,
                    self.trust_policy.policy_hash,
                    request.request_hash,
                    signed.signature,
                    recorded_at.isoformat(),
                    previous_hash,
                    event_hash,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise LifecycleError("export revocation event 冲突") from exc
        connection.execute(
            """
            UPDATE candidate_export_revocation_state
            SET event_count = ?, head_hash = ? WHERE singleton = 1
            """,
            (sequence, event_hash),
        )

    def _verify_connection(self, connection: sqlite3.Connection) -> int:
        rows = connection.execute(
            "SELECT * FROM candidate_lifecycle_events ORDER BY sequence"
        ).fetchall()
        previous_hash = _GENESIS_HASH
        events_by_candidate: dict[str, list[LifecycleTransition]] = {}
        for expected_sequence, row in enumerate(rows, start=1):
            event = _event_from_row(row)
            if event.sequence != expected_sequence or event.previous_hash != previous_hash:
                raise LifecycleError("candidate lifecycle hash chain/sequence 断裂")
            if event.trust_policy_hash != self.trust_policy.policy_hash:
                raise LifecycleError("candidate lifecycle trust policy 身份变化")
            required_role = _REQUIRED_ROLE[event.to_stage]
            if event.role is not required_role:
                raise LifecycleError("candidate lifecycle approval role 错误")
            public_key_bytes = self.trust_policy.public_key(event.key_id, role=required_role)
            request = LifecycleTransitionRequest(
                candidate_id=event.candidate_id,
                from_stage=event.from_stage,
                to_stage=event.to_stage,
                evidence_hashes=event.evidence_hashes,
                actor=event.actor,
                reason=event.reason,
                nonce=str(row["nonce"]),
            )
            if event.request_hash != request.request_hash:
                raise LifecycleError("candidate lifecycle request_hash 校验失败")
            try:
                Ed25519PublicKey.from_public_bytes(public_key_bytes).verify(
                    event.signature,
                    _canonical_json(request.to_dict()).encode("utf-8"),
                )
            except InvalidSignature as exc:
                raise LifecycleError("candidate lifecycle persisted signature 校验失败") from exc
            expected_hash = _hash(
                _event_payload(
                    sequence=event.sequence,
                    event_id=str(row["event_id"]),
                    request=request,
                    key_id=event.key_id,
                    role=event.role,
                    trust_policy_hash=event.trust_policy_hash,
                    signature=event.signature,
                    recorded_at=event.recorded_at,
                    previous_hash=event.previous_hash,
                )
            )
            if event.event_hash != expected_hash:
                raise LifecycleError("candidate lifecycle event_hash 校验失败")
            events_by_candidate.setdefault(event.candidate_id, []).append(event)
            previous_hash = event.event_hash
        for candidate_id in events_by_candidate:
            self._state(connection, candidate_id)
        state = connection.execute(
            "SELECT event_count, head_hash FROM candidate_lifecycle_state WHERE singleton = 1"
        ).fetchone()
        if (
            state is None
            or int(state["event_count"]) != len(rows)
            or str(state["head_hash"]) != previous_hash
        ):
            raise LifecycleError("candidate lifecycle state 与事件链不一致")
        self._verify_revocation_chain(connection, events_by_candidate)
        return len(rows)

    def _verify_revocation_chain(
        self,
        connection: sqlite3.Connection,
        events_by_candidate: Mapping[str, list[LifecycleTransition]],
    ) -> None:
        rows = connection.execute(
            "SELECT * FROM candidate_export_revocations ORDER BY sequence"
        ).fetchall()
        previous_hash = _GENESIS_HASH
        for expected_sequence, row in enumerate(rows, start=1):
            event = _revocation_from_row(row)
            if event.sequence != expected_sequence or event.previous_hash != previous_hash:
                raise LifecycleError("export revocation hash chain/sequence 断裂")
            if event.role is not ApprovalRole.EXPORT_OWNER:
                raise LifecycleError("export revocation approval role 错误")
            if event.trust_policy_hash != self.trust_policy.policy_hash:
                raise LifecycleError("export revocation trust policy 身份变化")
            request = ExportRevocationRequest(
                candidate_id=event.candidate_id,
                export_candidate_manifest_hash=event.export_candidate_manifest_hash,
                approval_event_hash=event.approval_event_hash,
                actor=event.actor,
                reason=event.reason,
                nonce=event.nonce,
            )
            if request.request_hash != event.request_hash:
                raise LifecycleError("export revocation request_hash 校验失败")
            public_key_bytes = self.trust_policy.public_key(
                event.key_id,
                role=ApprovalRole.EXPORT_OWNER,
            )
            try:
                Ed25519PublicKey.from_public_bytes(public_key_bytes).verify(
                    event.signature,
                    _canonical_json(request.to_dict()).encode("utf-8"),
                )
            except InvalidSignature as exc:
                raise LifecycleError("export revocation persisted signature 校验失败") from exc
            candidate_events = events_by_candidate.get(event.candidate_id, [])
            if (
                not candidate_events
                or candidate_events[-1].to_stage is not CandidateStage.EXPORT_APPROVED
                or candidate_events[-1].event_hash != event.approval_event_hash
                or candidate_events[-1].evidence_hashes.get("export_candidate_manifest_hash")
                != event.export_candidate_manifest_hash
            ):
                raise LifecycleError("export revocation 未绑定有效的最终批准事件")
            expected_hash = _hash(
                _revocation_payload(
                    sequence=event.sequence,
                    event_id=str(row["event_id"]),
                    request=request,
                    key_id=event.key_id,
                    trust_policy_hash=event.trust_policy_hash,
                    signature=event.signature,
                    recorded_at=event.recorded_at,
                    previous_hash=event.previous_hash,
                )
            )
            if event.event_hash != expected_hash:
                raise LifecycleError("export revocation event_hash 校验失败")
            previous_hash = event.event_hash
        state = connection.execute("""
            SELECT event_count, head_hash
            FROM candidate_export_revocation_state WHERE singleton = 1
            """).fetchone()
        if (
            state is None
            or int(state["event_count"]) != len(rows)
            or str(state["head_hash"]) != previous_hash
        ):
            raise LifecycleError("export revocation state 与事件链不一致")

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS candidate_lifecycle_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                event_count INTEGER NOT NULL CHECK (event_count >= 0),
                head_hash TEXT NOT NULL
            )
            """,
            f"""
            INSERT OR IGNORE INTO candidate_lifecycle_state (singleton, event_count, head_hash)
            VALUES (1, 0, '{_GENESIS_HASH}')
            """,
            """
            CREATE TABLE IF NOT EXISTS candidate_lifecycle_events (
                sequence INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                candidate_id TEXT NOT NULL,
                from_stage TEXT NOT NULL,
                to_stage TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                actor TEXT NOT NULL,
                reason TEXT NOT NULL,
                nonce TEXT NOT NULL UNIQUE,
                key_id TEXT NOT NULL,
                role TEXT NOT NULL,
                trust_policy_hash TEXT NOT NULL,
                request_hash TEXT NOT NULL UNIQUE,
                signature BLOB NOT NULL,
                recorded_at TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL UNIQUE,
                UNIQUE(candidate_id, to_stage)
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS candidate_lifecycle_events_no_update
            BEFORE UPDATE ON candidate_lifecycle_events
            BEGIN SELECT RAISE(ABORT, 'candidate lifecycle events are append-only'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS candidate_lifecycle_events_no_delete
            BEFORE DELETE ON candidate_lifecycle_events
            BEGIN SELECT RAISE(ABORT, 'candidate lifecycle events are append-only'); END
            """,
            """
            CREATE TABLE IF NOT EXISTS candidate_export_revocation_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                event_count INTEGER NOT NULL CHECK (event_count >= 0),
                head_hash TEXT NOT NULL
            )
            """,
            f"""
            INSERT OR IGNORE INTO candidate_export_revocation_state (
                singleton, event_count, head_hash
            ) VALUES (1, 0, '{_GENESIS_HASH}')
            """,
            """
            CREATE TABLE IF NOT EXISTS candidate_export_revocations (
                sequence INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                candidate_id TEXT NOT NULL UNIQUE,
                export_candidate_manifest_hash TEXT NOT NULL,
                approval_event_hash TEXT NOT NULL UNIQUE,
                actor TEXT NOT NULL,
                reason TEXT NOT NULL,
                nonce TEXT NOT NULL UNIQUE,
                key_id TEXT NOT NULL,
                role TEXT NOT NULL,
                trust_policy_hash TEXT NOT NULL,
                request_hash TEXT NOT NULL UNIQUE,
                signature BLOB NOT NULL,
                recorded_at TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL UNIQUE
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS candidate_export_revocations_no_update
            BEFORE UPDATE ON candidate_export_revocations
            BEGIN SELECT RAISE(ABORT, 'export revocations are append-only'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS candidate_export_revocations_no_delete
            BEFORE DELETE ON candidate_export_revocations
            BEGIN SELECT RAISE(ABORT, 'export revocations are append-only'); END
            """,
        )
        for statement in statements:
            connection.execute(statement)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._verify_database_path(allow_missing=False)
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA synchronous = FULL")
        connection.execute("PRAGMA trusted_schema = OFF")
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()
        self._verify_database_path(allow_missing=False)

    def _prepare_path(self) -> None:
        requested = self.path.expanduser().absolute()
        try:
            assert_trusted_creation_boundary(
                requested.parent,
                label="candidate lifecycle registry creation boundary",
            )
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        if requested.is_symlink():
            raise ValueError("candidate lifecycle registry 不得是 symlink")
        requested.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = requested.parent.resolve(strict=True) / requested.name
        try:
            assert_trusted_directory_ancestors(
                self.path.parent,
                label="candidate lifecycle registry",
            )
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        self._create_private_database_file()
        self._verify_database_path(allow_missing=False)

    def _create_private_database_file(self) -> None:
        if os.path.lexists(self.path):
            return
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(self.path, flags, 0o600)
        except FileExistsError:
            return
        except OSError as exc:
            raise ValueError("candidate lifecycle registry 私有数据库创建失败") from exc
        else:
            os.close(descriptor)

    def _verify_database_path(self, *, allow_missing: bool) -> None:
        if not os.path.lexists(self.path):
            if allow_missing:
                return
            raise LifecycleError("candidate lifecycle registry 数据库缺失")
        item_stat = self.path.lstat()
        if (
            not stat.S_ISREG(item_stat.st_mode)
            or item_stat.st_uid != os.geteuid()
            or item_stat.st_nlink != 1
            or item_stat.st_mode & 0o077
        ):
            raise LifecycleError("candidate lifecycle registry 必须是当前用户的唯一私有文件")


def _event_payload(
    *,
    sequence: int,
    event_id: str,
    request: LifecycleTransitionRequest,
    key_id: str,
    role: ApprovalRole,
    trust_policy_hash: str,
    signature: bytes,
    recorded_at: datetime,
    previous_hash: str,
) -> dict[str, object]:
    return {
        "sequence": sequence,
        "event_id": event_id,
        "request": request.to_dict(),
        "request_hash": request.request_hash,
        "key_id": key_id,
        "role": role.value,
        "trust_policy_hash": trust_policy_hash,
        "signature": base64.b64encode(signature).decode("ascii"),
        "recorded_at": recorded_at.isoformat(),
        "previous_hash": previous_hash,
    }


def _revocation_payload(
    *,
    sequence: int,
    event_id: str,
    request: ExportRevocationRequest,
    key_id: str,
    trust_policy_hash: str,
    signature: bytes,
    recorded_at: datetime,
    previous_hash: str,
) -> dict[str, object]:
    return {
        "sequence": sequence,
        "event_id": event_id,
        "request": request.to_dict(),
        "request_hash": request.request_hash,
        "key_id": key_id,
        "role": ApprovalRole.EXPORT_OWNER.value,
        "trust_policy_hash": trust_policy_hash,
        "signature": base64.b64encode(signature).decode("ascii"),
        "recorded_at": recorded_at.isoformat(),
        "previous_hash": previous_hash,
    }


def _event_from_row(row: sqlite3.Row) -> LifecycleTransition:
    try:
        evidence = _strict_json(str(row["evidence_json"]))
        if not isinstance(evidence, Mapping):
            raise LifecycleError("lifecycle evidence_json 必须是 object")
        return LifecycleTransition(
            sequence=int(row["sequence"]),
            candidate_id=_sha(row["candidate_id"], "candidate_id"),
            from_stage=_stage(row["from_stage"], "from_stage"),
            to_stage=_stage(row["to_stage"], "to_stage"),
            evidence_hashes={
                str(key): _sha(value, f"evidence.{key}") for key, value in evidence.items()
            },
            actor=_text(row["actor"], "actor"),
            reason=_text(row["reason"], "reason"),
            nonce=_text(row["nonce"], "nonce"),
            key_id=_key_id(row["key_id"]),
            role=ApprovalRole(row["role"]),
            trust_policy_hash=_sha(row["trust_policy_hash"], "trust_policy_hash"),
            request_hash=_sha(row["request_hash"], "request_hash"),
            signature=bytes(row["signature"]),
            recorded_at=_timestamp(row["recorded_at"], "recorded_at"),
            previous_hash=_sha(row["previous_hash"], "previous_hash"),
            event_hash=_sha(row["event_hash"], "event_hash"),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise LifecycleError("candidate lifecycle event 无法解析") from exc


def _revocation_from_row(row: sqlite3.Row) -> ExportRevocation:
    try:
        return ExportRevocation(
            sequence=int(row["sequence"]),
            candidate_id=_sha(row["candidate_id"], "candidate_id"),
            export_candidate_manifest_hash=_sha(
                row["export_candidate_manifest_hash"],
                "export_candidate_manifest_hash",
            ),
            approval_event_hash=_sha(row["approval_event_hash"], "approval_event_hash"),
            actor=_text(row["actor"], "actor"),
            reason=_text(row["reason"], "reason"),
            nonce=_text(row["nonce"], "nonce"),
            key_id=_key_id(row["key_id"]),
            role=ApprovalRole(row["role"]),
            trust_policy_hash=_sha(row["trust_policy_hash"], "trust_policy_hash"),
            request_hash=_sha(row["request_hash"], "request_hash"),
            signature=bytes(row["signature"]),
            recorded_at=_timestamp(row["recorded_at"], "recorded_at"),
            previous_hash=_sha(row["previous_hash"], "previous_hash"),
            event_hash=_sha(row["event_hash"], "event_hash"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise LifecycleError("export revocation event 无法解析") from exc


def _stage(value: object, field: str) -> CandidateStage:
    try:
        return CandidateStage(value)
    except (TypeError, ValueError) as exc:
        raise LifecycleError(f"{field} 无效") from exc


def _sha(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise LifecycleError(f"{field} 必须是小写 SHA-256")
    return value


def _key_id(value: object) -> str:
    if not isinstance(value, str) or _KEY_ID_RE.fullmatch(value) is None:
        raise LifecycleError("key_id 非规范")
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LifecycleError(f"{field} 不得为空")
    normalized = value.strip()
    if any(ord(character) < 32 for character in normalized):
        raise LifecycleError(f"{field} 不得含控制字符")
    return normalized


def _timestamp(value: object, field: str) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise LifecycleError(f"{field} timestamp 无效") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LifecycleError(f"{field} timestamp 必须带时区")
    return parsed.astimezone(UTC)


def _normalize_json(value: object, field: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LifecycleError(f"{field} 禁止 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise LifecycleError(f"{field} key 必须是非空字符串")
            normalized[key] = _normalize_json(item, f"{field}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item, f"{field}[]") for item in value]
    raise LifecycleError(f"{field} 含不可 JSON 序列化类型")


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            _normalize_json(value, "lifecycle"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise LifecycleError("lifecycle payload 无法稳定 JSON 序列化") from exc


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _strict_json(payload: str) -> object:
    def pairs(values: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in values:
            if key in result:
                raise LifecycleError(f"lifecycle JSON 含重复 key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise LifecycleError(f"lifecycle JSON 禁止非有限数: {value}")

    return json.loads(payload, object_pairs_hook=pairs, parse_constant=reject_constant)
