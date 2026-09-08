"""Owner-signed, certificate-bound authorization for DEV research data only."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .io import PathLike, from_yaml
from .runtime import (
    RunAuthorization,
    RunBlockedError,
    RunMode,
    RunPurpose,
    _issue_research_authorization,
)
from .validation import assert_research_ready

if TYPE_CHECKING:
    from src.data_access.audit import AuditLedger
    from src.productization.lifecycle import LifecycleTrustPolicy
    from src.research_certification import VerifiedResearchDataCertification

_HASH = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_DEV_PURPOSES = frozenset(
    {RunPurpose.BACKTEST, RunPurpose.GENERATE, RunPurpose.OPTIMIZE, RunPurpose.ANTI_OVERFIT}
)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ResearchRunRequest:
    """Exact owner-approved data, trust roots, purpose, and bounded execution identity."""

    run_id: str
    nonce: str
    purpose: str
    start: str
    end: str
    protocol_hash: str
    snapshot_id: str
    manifest_hash: str
    certificate_hash: str
    data_trust_policy_hash: str
    approval_trust_policy_hash: str
    actor: str
    expires_at: str

    def __post_init__(self) -> None:
        for name in ("run_id", "nonce", "snapshot_id", "actor"):
            value = getattr(self, name)
            if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
                raise RunBlockedError(f"research request {name} 必须是规范标识符")
        for name in (
            "protocol_hash",
            "manifest_hash",
            "certificate_hash",
            "data_trust_policy_hash",
            "approval_trust_policy_hash",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or _HASH.fullmatch(value) is None:
                raise RunBlockedError(f"research request {name} 必须是 SHA-256")
        try:
            purpose = RunPurpose(self.purpose)
            if purpose not in _DEV_PURPOSES:
                raise ValueError("purpose")
            first = date.fromisoformat(self.start)
            last = date.fromisoformat(self.end)
            if first.isoformat() != self.start or last.isoformat() != self.end or first > last:
                raise ValueError("window")
            expiry = datetime.fromisoformat(self.expires_at)
            if expiry.tzinfo is None or expiry.utcoffset() is None:
                raise ValueError("expiry timezone")
        except (TypeError, ValueError) as exc:
            raise RunBlockedError("research request purpose/日期范围/带时区 expiry 非法") from exc

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.research-run-request.v1",
            **{name: getattr(self, name) for name in self.__dataclass_fields__},
        }

    @property
    def request_hash(self) -> str:
        return hashlib.sha256(_canonical(self.to_dict())).hexdigest()


@dataclass(frozen=True, slots=True)
class SignedResearchRunRequest:
    request: ResearchRunRequest
    key_id: str
    signature: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.request, ResearchRunRequest):
            raise RunBlockedError("signed research request 类型非法")
        if not isinstance(self.key_id, str) or _IDENTIFIER.fullmatch(self.key_id) is None:
            raise RunBlockedError("research approval key_id 非法")
        if not isinstance(self.signature, bytes) or len(self.signature) != 64:
            raise RunBlockedError("research approval 必须是 Ed25519 signature")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.signed-research-run-request.v1",
            "request": self.request.to_dict(),
            "request_hash": self.request.request_hash,
            "key_id": self.key_id,
            "algorithm": "Ed25519",
            "signature": base64.b64encode(self.signature).decode("ascii"),
        }


def research_run_request_from_dict(payload: Mapping[str, object]) -> ResearchRunRequest:
    """Parse an exact unsigned request; unknown fields never change authority."""
    required = {"schema_version", *ResearchRunRequest.__dataclass_fields__}
    if (
        not isinstance(payload, Mapping)
        or set(payload) != required
        or payload.get("schema_version") != "quantfactory.research-run-request.v1"
    ):
        raise RunBlockedError("research run request 字段集或 schema_version 非法")
    return ResearchRunRequest(
        **{name: payload[name] for name in ResearchRunRequest.__dataclass_fields__}  # type: ignore[arg-type]
    )


def signed_research_run_request_from_dict(
    payload: Mapping[str, object],
) -> SignedResearchRunRequest:
    """Parse imported approval bytes without reading or accepting any private key."""
    required = {"schema_version", "request", "request_hash", "key_id", "algorithm", "signature"}
    if (
        not isinstance(payload, Mapping)
        or set(payload) != required
        or payload.get("schema_version") != "quantfactory.signed-research-run-request.v1"
        or payload.get("algorithm") != "Ed25519"
        or not isinstance(payload.get("request"), Mapping)
        or not isinstance(payload.get("signature"), str)
    ):
        raise RunBlockedError("signed research request 字段集或 algorithm 非法")
    request = research_run_request_from_dict(payload["request"])  # type: ignore[arg-type]
    if request.request_hash != payload["request_hash"]:
        raise RunBlockedError("research request_hash 与内容不一致")
    try:
        signature = base64.b64decode(payload["signature"], validate=True)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise RunBlockedError("research approval signature 不是规范 base64") from exc
    return SignedResearchRunRequest(request, payload["key_id"], signature)  # type: ignore[arg-type]


def sign_research_run_request(
    request: ResearchRunRequest, *, key_id: str, private_key: Ed25519PrivateKey
) -> SignedResearchRunRequest:
    """Sign explicitly approved data authority using an existing owner role key."""
    if not isinstance(request, ResearchRunRequest) or not isinstance(
        private_key, Ed25519PrivateKey
    ):
        raise RunBlockedError("research request/private_key 类型非法")
    return SignedResearchRunRequest(
        request, key_id, private_key.sign(_canonical(request.to_dict()))
    )


def verify_signed_research_run_request(
    signed: SignedResearchRunRequest, *, approval_trust_policy: LifecycleTrustPolicy
) -> ResearchRunRequest:
    """Verify the independent owner trust root before any evidence acquisition."""
    from src.productization.lifecycle import ApprovalRole, LifecycleError, LifecycleTrustPolicy

    if not isinstance(signed, SignedResearchRunRequest) or not isinstance(
        approval_trust_policy, LifecycleTrustPolicy
    ):
        raise RunBlockedError("research request 必须使用已配置角色信任策略")
    request = signed.request
    if request.approval_trust_policy_hash != approval_trust_policy.policy_hash:
        raise RunBlockedError("research request approval trust policy hash 不一致")
    try:
        public_key = approval_trust_policy.public_key(
            signed.key_id, role=ApprovalRole.RESEARCH_OWNER
        )
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            signed.signature, _canonical(request.to_dict())
        )
    except (InvalidSignature, LifecycleError, ValueError) as exc:
        raise RunBlockedError("research owner 角色签名校验失败") from exc
    if datetime.fromisoformat(request.expires_at) <= datetime.now(UTC):
        raise RunBlockedError("research owner 授权已过期")
    return request


def authorize_research_run(
    *,
    signed_request: SignedResearchRunRequest,
    protocol_path: PathLike,
    certificate: VerifiedResearchDataCertification,
    approval_trust_policy: LifecycleTrustPolicy,
    audit: AuditLedger,
) -> RunAuthorization:
    """Authorize certificate-covered DEV data; never promote a candidate or unlock OOS."""
    from src.data_access.audit import AuditDecision, AuditLedger
    from src.data_access.types import AccessPurpose, DataPlane, DateWindow, RunDataContext
    from src.research_certification import assert_verified_research_data_certification

    if not isinstance(audit, AuditLedger):
        raise RunBlockedError("research 授权必须记录到 AuditLedger")
    if not isinstance(signed_request, SignedResearchRunRequest):
        raise RunBlockedError("research 授权必须包含已签名的规范请求")
    request = signed_request.request
    context = RunDataContext(
        run_id=request.run_id,
        actor=request.actor,
        protocol_hash=request.protocol_hash,
        snapshot_id=request.snapshot_id,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.RESEARCH,
    )
    try:
        verify_signed_research_run_request(
            signed_request, approval_trust_policy=approval_trust_policy
        )
        protocol = from_yaml(protocol_path)
        assert_research_ready(protocol)
        assert_verified_research_data_certification(certificate)
        if certificate.evidence_class != "PRODUCTION":
            raise RunBlockedError("SYNTHETIC_TEST_ONLY 证据不能授予生产 RESEARCH 数据权限")
        bindings = (
            (protocol.content_hash, request.protocol_hash),
            (certificate.protocol_hash, request.protocol_hash),
            (certificate.certificate_hash, request.certificate_hash),
            (certificate.snapshot_id, request.snapshot_id),
            (certificate.manifest_hash, request.manifest_hash),
            (certificate.trust_policy_hash, request.data_trust_policy_hash),
            (certificate.universe_id, protocol.default_universe),
            (certificate.benchmark_id, protocol.benchmark.code),
        )
        if any(left != right for left, right in bindings):
            raise RunBlockedError("research 证书/协议/签名审批的身份与股票池或基准不一致")
        allowed_bases = (
            {"GROSS_TOTAL_RETURN_INDEX", "NET_TOTAL_RETURN_INDEX"}
            if protocol.benchmark.total_return
            else {"PRICE_INDEX"}
        )
        if certificate.benchmark_return_basis not in allowed_bases:
            raise RunBlockedError("research 证书与协议基准收益口径不一致")
        window = DateWindow(request.start, request.end)
        dev_window = DateWindow(
            protocol.locked_oos_window.train_start, protocol.locked_oos_window.valid_end
        )
        if not dev_window.contains(window) or not certificate.window.contains(window):
            raise RunBlockedError("research DEV 日期必须位于证书覆盖的 train/valid，禁止裁切或扩展")
        if not dev_window.contains(certificate.window):
            raise RunBlockedError("research 证书的完整快照范围超出协议 train/valid，禁止暴露根目录")
        if window != certificate.window:
            raise RunBlockedError("research 根目录授权窗口必须等于证书完整物理覆盖，不能逻辑裁切")
        identity: dict[str, object] = {
            "certificate_hash": certificate.certificate_hash,
            "scope_hash": certificate.scope_hash,
            "snapshot_inventory_hash": certificate.snapshot_inventory_hash,
            "snapshot_id": certificate.snapshot_id,
            "manifest_hash": certificate.manifest_hash,
            "certificate_window": certificate.window.to_dict(),
            "protocol_dev_window": dev_window.to_dict(),
            "authorized_window": window.to_dict(),
            "securities": list(certificate.securities),
            "fields": list(certificate.fields),
            "universe_id": certificate.universe_id,
            "benchmark_id": certificate.benchmark_id,
            "benchmark_return_basis": certificate.benchmark_return_basis,
            "data_trust_policy_hash": certificate.trust_policy_hash,
            "approval_trust_policy_hash": approval_trust_policy.policy_hash,
            "approval_request_hash": request.request_hash,
            "approval_key_id": signed_request.key_id,
            "nonce": request.nonce,
            "actor": request.actor,
            "expires_at": request.expires_at,
            "evidence_class": certificate.evidence_class,
            "verifier_version": certificate.verifier_version,
            "campaign_name": protocol.name,
            "campaign_protocol_hash": protocol.content_hash,
        }
    except Exception as exc:
        audit.append(
            context=context,
            action="research.run.authorize",
            decision=AuditDecision.DENY,
            reason="research certificate/protocol validation failed",
            details={"request_hash": request.request_hash, "error_type": type(exc).__name__},
        )
        if isinstance(exc, RunBlockedError):
            raise
        raise RunBlockedError(f"research 证书或封存协议校验失败: {type(exc).__name__}") from exc
    event = audit.append(
        context=context,
        action="research.run.authorize",
        decision=AuditDecision.ALLOW,
        reason="owner-signed certificate-bound DEV data authorization; no promotion",
        details=identity,
    )
    identity["authorization_audit_event_hash"] = event.event_hash
    return _issue_research_authorization(
        RunAuthorization(
            run_id=request.run_id,
            label="RESEARCH",
            protocol_name=protocol.name,
            protocol_version=protocol.version,
            protocol_hash=protocol.content_hash,
            purpose=request.purpose,
            mode=RunMode.RESEARCH.value,
            locked_oos_start=protocol.locked_oos_window.locked_oos_start,
            protocol_provenance_hash=protocol.content_hash,
        ),
        identity,
    )
