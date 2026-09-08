"""Current campaign audits plus a separately trusted evaluator's isolation attestation.

Local zero-access history does not establish physical isolation. Only an independent
evaluator key in externally pinned trust configuration may attest deployment facts.
This verifier neither creates that identity nor grants Locked access.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from src.data_access import AccessPurpose, AuditLedger, DataPlane, DateWindow
from src.experiments.campaign_evidence import canonical_hash
from src.experiments.registry import ExperimentRegistry
from src.productization.lifecycle import ApprovalRole, LifecycleTrustPolicy
from src.research_certification import assert_verified_research_data_certification
from src.research_protocol.execution_contract import _canonical, _exact, _freeze, _plain, _sha
from src.research_protocol.runtime import RunBlockedError

_SECRET = secrets.token_bytes(32)
_CONTROLS = {
    "locked_bytes_unavailable_to_development": True,
    "evaluator_private_key_unavailable_to_development": True,
    "one_shot_fixed_entry_evaluator": True,
    "all_research_history_and_audits_supplied": True,
}


def _fail(reason):
    raise RunBlockedError("campaign independence: " + reason)


def _expiry(value):
    try:
        date = datetime.fromisoformat(value)
        if date.tzinfo is None or date <= datetime.now(UTC):
            _fail("attestation expired or missing timezone")
        return date
    except (TypeError, ValueError) as exc:
        raise RunBlockedError("campaign independence: invalid expiry") from exc


def _deployment(value, campaign, certificate):
    _exact(
        value,
        {
            "development_environment_hash",
            "evaluator_environment_hash",
            "evaluator_identity_hash",
            "locked_vault_reservation_hash",
            "locked_window",
        },
        "independent deployment",
    )
    for name in set(value) - {"locked_window"}:
        _sha(value[name], name)
    if value["development_environment_hash"] == value["evaluator_environment_hash"]:
        _fail("development and evaluator environments must differ")
    _exact(value["locked_window"], {"start", "end"}, "locked window")
    window = DateWindow(**value["locked_window"])
    if window.start <= campaign.development_window.end or window.start <= certificate.window.end:
        _fail("Locked reservation overlaps development information scope")


def build_campaign_independence_challenge(
    *,
    registry,
    campaign_id,
    certificate,
    data_audits,
    deployment,
    nonce,
    expires_at,
    audit_anchors=None,
    exposure_receipt=None,
    expected_campaign_history_hash=None,
):
    """Read full local histories and prepare exact unsigned facts for external review."""
    if (
        type(registry) is not ExperimentRegistry
        or not isinstance(data_audits, Mapping)
        or not data_audits
    ):
        _fail("trusted registry and complete named data audits required")
    assert_verified_research_data_certification(certificate)
    snapshot = review_campaign_snapshot(
        registry, campaign_id, exposure_receipt, expected_campaign_history_hash
    )
    if any(
        blocker != "campaign_independence_not_certified" for blocker in snapshot.promotion_blockers
    ):
        _fail("campaign history has unresolved scope or terminal outcomes")
    if not snapshot.claims or any(event.kind == "locked_exposure" for event in snapshot.events):
        _fail("nonempty pre-Locked execution history required")
    if any(len(claim.terminal_events) != 1 for claim in snapshot.claims):
        _fail("every actual execution needs one terminal outcome")
    if certificate.manifest_hash not in snapshot.campaign.snapshot_lineage:
        _fail("source does not belong to campaign lineage")
    _deployment(deployment, snapshot.campaign, certificate)
    _expiry(expires_at)
    if not isinstance(nonce, str) or not nonce or len(nonce) > 128:
        _fail("explicit bounded nonce required")
    runs = {claim.run_id for claim in snapshot.claims}
    runs.update(event.context["run_id"] for event in snapshot.experiment_events)
    if audit_anchors is not None and set(audit_anchors) != set(data_audits):
        _fail("audit catalogue changed")
    observed, audit_facts, seen_paths = set(), {}, set()
    for name, audit in sorted(data_audits.items()):
        if not isinstance(name, str) or not name or type(audit) is not AuditLedger:
            _fail("named real audit ledger required")
        path = audit.path.resolve()
        if path in seen_paths:
            _fail("duplicate audit ledger")
        seen_paths.add(path)
        events = audit.events()
        if any(
            event.context.plane is DataPlane.LOCKED
            or event.context.purpose in {AccessPurpose.LOCKED_ADMIN, AccessPurpose.LOCKED_EVAL}
            for event in events
        ):
            _fail("pre-freeze Locked attempt, including denied access")
        if audit_anchors is not None:
            anchor = audit_anchors[name]
            count = anchor["event_count"]
            if type(count) is not int or not 0 <= count <= len(events):
                _fail("invalid audit checkpoint")
            if any(event.context.run_id in runs for event in events[count:]):
                _fail("campaign audit changed after independent attestation")
            events = events[:count]
            if (events[-1].event_hash if events else "0" * 64) != anchor["head_hash"]:
                _fail("attested audit prefix changed")
        relevant = [event for event in events if event.context.run_id in runs]
        for event in relevant:
            if event.context.plane is DataPlane.LOCKED or event.context.purpose in {
                AccessPurpose.LOCKED_ADMIN,
                AccessPurpose.LOCKED_EVAL,
            }:
                _fail("pre-freeze Locked attempt, including denied access")
            if (
                event.context.snapshot_id != certificate.snapshot_id
                or event.context.protocol_hash != certificate.protocol_hash
            ):
                _fail("audit run aliases another source or protocol")
            observed.add(event.context.run_id)
        audit_facts[name] = {
            "event_count": len(events),
            "head_hash": events[-1].event_hash if events else "0" * 64,
            "relevant_event_hashes": [event.event_hash for event in relevant],
        }
    if observed != runs:
        _fail("missing audit history for actual campaign run")
    current = review_campaign_snapshot(
        registry, campaign_id, exposure_receipt, expected_campaign_history_hash
    )
    if (current.history_hash, current.ledger_head_hash) != (
        snapshot.history_hash,
        snapshot.ledger_head_hash,
    ):
        _fail("campaign changed during audit reconciliation")
    return {
        "schema_version": "quantfactory.campaign-independence-attestation.v1",
        "campaign_id": campaign_id,
        "campaign_history_hash": snapshot.history_hash,
        "ledger_head_hash": snapshot.ledger_head_hash,
        "analysis_policy_hash": snapshot.campaign.analysis_policy_hash,
        "certificate_hash": certificate.certificate_hash,
        "evidence_class": certificate.evidence_class,
        "run_ids": sorted(runs),
        "trial_count": snapshot.trial_count,
        "data_audits": audit_facts,
        "deployment": _plain(deployment),
        "required_controls": dict(_CONTROLS),
        "nonce": nonce,
        "expires_at": expires_at,
    }


@dataclass(frozen=True, slots=True, init=False)
class VerifiedCampaignIndependence:
    _body: Mapping
    evidence_hash: str
    _signature: str

    def __init__(self, *a, **kw):
        raise TypeError("independence receipt requires full verification")

    def to_dict(self):
        assert_verified_campaign_independence(self)
        return {**_plain(self._body), "evidence_hash": self.evidence_hash}


def assert_verified_campaign_independence(value):
    if type(value) is not VerifiedCampaignIndependence:
        _fail("authenticated independence receipt required")
    try:
        digest = canonical_hash(_plain(value._body))
        signature = hmac.new(_SECRET, digest.encode(), hashlib.sha256).hexdigest()
        if digest != value.evidence_hash or not hmac.compare_digest(value._signature, signature):
            _fail("independence receipt altered")
        _expiry(value._body["attestation"]["expires_at"])
    except (AttributeError, TypeError, KeyError) as exc:
        raise RunBlockedError("invalid independence receipt") from exc


def verify_campaign_independence(
    *,
    signed_attestation,
    trust_policy,
    registry,
    campaign_id,
    certificate,
    data_audits,
    deployment,
    exposure_receipt=None,
):
    """Rebuild all facts; a plain unsigned claim or same-process key proves nothing."""
    _exact(
        signed_attestation,
        {"attestation", "key_id", "signature"},
        "signed independence attestation",
    )
    if type(trust_policy) is not LifecycleTrustPolicy:
        _fail("independently pinned evaluator trust policy required")
    raw = signed_attestation["attestation"]
    rebuilt = build_campaign_independence_challenge(
        registry=registry,
        campaign_id=campaign_id,
        certificate=certificate,
        data_audits=data_audits,
        deployment=deployment,
        nonce=raw["nonce"],
        expires_at=raw["expires_at"],
        audit_anchors=raw["data_audits"],
        exposure_receipt=exposure_receipt,
        expected_campaign_history_hash=raw["campaign_history_hash"],
    )
    if raw != rebuilt:
        _fail("attestation differs from current complete histories, source or deployment")
    try:
        key = trust_policy.public_key(
            signed_attestation["key_id"], role=ApprovalRole.INDEPENDENT_EVALUATOR
        )
        signature = base64.b64decode(signed_attestation["signature"], validate=True)
        Ed25519PublicKey.from_public_bytes(key).verify(signature, _canonical(raw))
    except (ValueError, TypeError, InvalidSignature) as exc:
        raise RunBlockedError("independent evaluator attestation signature invalid") from exc
    body = {
        "schema_version": "quantfactory.verified-campaign-independence.v1",
        "attestation": rebuilt,
        "signed_attestation": _plain(signed_attestation),
        "trust_policy_hash": trust_policy.policy_hash,
        "production_eligible": certificate.evidence_class == "PRODUCTION",
        "locked_access_granted": False,
    }
    result = object.__new__(VerifiedCampaignIndependence)
    digest = canonical_hash(body)
    for name, value in {
        "_body": _freeze(body),
        "evidence_hash": digest,
        "_signature": hmac.new(_SECRET, digest.encode(), hashlib.sha256).hexdigest(),
    }.items():
        object.__setattr__(result, name, value)
    return result


def review_campaign_snapshot(
    registry, campaign_id, exposure_receipt=None, expected_campaign_history_hash=None
):
    """Only the authentic unique Locked tail may follow frozen review evidence."""
    if exposure_receipt is None:
        return registry.campaign_snapshot(campaign_id)
    snapshot = registry.campaign_snapshot_before_locked_exposure(
        exposure_receipt, expected_history_hash=expected_campaign_history_hash
    )
    if snapshot.campaign.campaign_id != campaign_id:
        _fail("Locked exposure belongs to another campaign")
    return snapshot
