"""Owner-signed campaign contracts and one authority-bound SQLite trial ledger."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from src.data_access.types import DateWindow

if TYPE_CHECKING:
    from src.productization.lifecycle import LifecycleTrustPolicy

    from .registry import ExperimentEvent, ExperimentFamily, ExperimentRegistry

GENESIS_HASH = "0" * 64
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_BASES = {"PRICE_INDEX", "GROSS_TOTAL_RETURN_INDEX", "NET_TOTAL_RETURN_INDEX"}


class CampaignError(RuntimeError):
    """A campaign contract, history, or authority does not authorize this operation."""

    label = "BLOCKED"


class CampaignBudgetExhaustedError(CampaignError):
    """All explicitly approved campaign trial qualifications have been consumed."""


def _canonical(value) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _hash(value) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _sha(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise CampaignError(f"{name}: SHA256 required")
    return value


def _id(value, name):
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise CampaignError(f"{name}: canonical identifier required")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise CampaignError(f"{name}: explicit text required")
    return value


def _exact(value, fields, name):
    if not isinstance(value, Mapping) or set(value) != set(fields):
        raise CampaignError(f"{name}: unsupported or missing fields")


def _strict_json(value):
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise CampaignError("duplicate campaign JSON key")
            result[key] = item
        return result

    def invalid(_value):
        raise CampaignError("non-finite campaign JSON")

    try:
        return json.loads(value, object_pairs_hook=unique, parse_constant=invalid)
    except (ValueError, TypeError) as exc:
        raise CampaignError("invalid campaign JSON") from exc


@dataclass(frozen=True, slots=True)
class CampaignLedgerAuthority:
    """The owner pins one global ledger identity and its canonical filesystem location."""

    ledger_id: str
    ledger_path: str
    trust_policy_hash: str
    nonce: str

    def __post_init__(self):
        _id(self.ledger_id, "ledger_id")
        _id(self.nonce, "nonce")
        _sha(self.trust_policy_hash, "trust_policy_hash")
        if (
            not isinstance(self.ledger_path, str)
            or str(Path(self.ledger_path).absolute()) != self.ledger_path
        ):
            raise CampaignError("authority requires a canonical absolute ledger_path")

    def to_dict(self):
        return {
            "schema_version": "quantfactory.campaign-authority.v1",
            "ledger_id": self.ledger_id,
            "ledger_path": self.ledger_path,
            "trust_policy_hash": self.trust_policy_hash,
            "nonce": self.nonce,
        }

    @property
    def content_hash(self):
        return _hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class ResearchCampaign:
    """Fixed research scope and total trial budget; no result-affecting defaults."""

    campaign_id: str
    research_question: str
    data_lineage_id: str
    snapshot_lineage: tuple[str, ...]
    development_window: DateWindow
    universe_id: str
    benchmark_id: str
    benchmark_return_basis: str
    total_trial_budget: int
    source_protocol_hash: str
    analysis_policy_hash: str

    def __post_init__(self):
        _id(self.campaign_id, "campaign_id")
        _id(self.data_lineage_id, "data_lineage_id")
        for name in ("research_question", "universe_id", "benchmark_id"):
            _text(getattr(self, name), name)
        if not isinstance(self.development_window, DateWindow):
            raise CampaignError("development_window must be DateWindow")
        if not isinstance(self.snapshot_lineage, tuple) or not self.snapshot_lineage:
            raise CampaignError("snapshot_lineage must explicitly contain manifest hashes")
        for item in self.snapshot_lineage:
            _sha(item, "snapshot_lineage")
        if self.snapshot_lineage != tuple(sorted(set(self.snapshot_lineage))):
            raise CampaignError("snapshot_lineage must be unique and sorted")
        if self.benchmark_return_basis not in _BASES:
            raise CampaignError("unsupported benchmark_return_basis")
        if type(self.total_trial_budget) is not int or self.total_trial_budget < 1:
            raise CampaignError("total_trial_budget must be an explicit positive integer")
        _sha(self.source_protocol_hash, "source_protocol_hash")
        _sha(self.analysis_policy_hash, "analysis_policy_hash")

    def to_dict(self):
        return {
            "schema_version": "quantfactory.research-campaign.v1",
            "campaign_id": self.campaign_id,
            "research_question": self.research_question,
            "data_lineage_id": self.data_lineage_id,
            "snapshot_lineage": list(self.snapshot_lineage),
            "development_window": self.development_window.to_dict(),
            "universe_id": self.universe_id,
            "benchmark_id": self.benchmark_id,
            "benchmark_return_basis": self.benchmark_return_basis,
            "total_trial_budget": self.total_trial_budget,
            "source_protocol_hash": self.source_protocol_hash,
            "analysis_policy_hash": self.analysis_policy_hash,
        }

    @property
    def content_hash(self):
        return _hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class CampaignRevision:
    """A protocol revision appends to a fixed campaign without resetting its budget."""

    campaign: ResearchCampaign
    protocol_hash: str
    parent_revision_hash: str | None
    authority_hash: str
    nonce: str

    def __post_init__(self):
        if not isinstance(self.campaign, ResearchCampaign):
            raise CampaignError("revision requires ResearchCampaign")
        _sha(self.protocol_hash, "protocol_hash")
        _sha(self.authority_hash, "authority_hash")
        _id(self.nonce, "nonce")
        if self.parent_revision_hash is not None:
            _sha(self.parent_revision_hash, "parent_revision_hash")
        elif self.protocol_hash != self.campaign.source_protocol_hash:
            raise CampaignError("root revision must bind source_protocol_hash")

    def to_dict(self):
        return {
            "schema_version": "quantfactory.campaign-revision.v1",
            "campaign": self.campaign.to_dict(),
            "protocol_hash": self.protocol_hash,
            "parent_revision_hash": self.parent_revision_hash,
            "authority_hash": self.authority_hash,
            "nonce": self.nonce,
        }

    @property
    def content_hash(self):
        return _hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class LockedExposureRequest:
    """An evaluator signs a one-use reservation before any Locked data is read."""

    campaign_id: str
    campaign_revision_hash: str
    window: DateWindow
    artifact_hash: str
    authority_hash: str
    expected_ledger_head_hash: str
    nonce: str
    expires_at: str

    def __post_init__(self):
        _id(self.campaign_id, "campaign_id")
        _id(self.nonce, "nonce")
        for name in (
            "campaign_revision_hash",
            "artifact_hash",
            "authority_hash",
            "expected_ledger_head_hash",
        ):
            _sha(getattr(self, name), name)
        if not isinstance(self.window, DateWindow):
            raise CampaignError("Locked window must be DateWindow")
        try:
            expiry = datetime.fromisoformat(self.expires_at)
            if expiry.tzinfo is None:
                raise ValueError("timezone")
        except (ValueError, TypeError) as exc:
            raise CampaignError("Locked exposure requires aware expiry") from exc

    def to_dict(self):
        return {
            "schema_version": "quantfactory.locked-exposure-request.v1",
            "campaign_id": self.campaign_id,
            "campaign_revision_hash": self.campaign_revision_hash,
            "window": self.window.to_dict(),
            "artifact_hash": self.artifact_hash,
            "authority_hash": self.authority_hash,
            "expected_ledger_head_hash": self.expected_ledger_head_hash,
            "nonce": self.nonce,
            "expires_at": self.expires_at,
        }

    @property
    def content_hash(self):
        return _hash(self.to_dict())


CampaignDocument = CampaignLedgerAuthority | CampaignRevision | LockedExposureRequest


@dataclass(frozen=True, slots=True)
class SignedCampaignDocument:
    """Public Ed25519 envelope; signatures never import a private key into the runtime."""

    document: CampaignDocument
    key_id: str
    signature: bytes

    def __post_init__(self):
        if type(self.document) not in (
            CampaignLedgerAuthority,
            CampaignRevision,
            LockedExposureRequest,
        ):
            raise CampaignError("unsupported signed campaign document")
        _id(self.key_id, "key_id")
        if not isinstance(self.signature, bytes) or len(self.signature) != 64:
            raise CampaignError("Ed25519 signature must have 64 bytes")

    def to_dict(self):
        return {
            "schema_version": "quantfactory.signed-campaign-document.v1",
            "document": self.document.to_dict(),
            "document_hash": self.document.content_hash,
            "key_id": self.key_id,
            "algorithm": "Ed25519",
            "signature": base64.b64encode(self.signature).decode(),
        }


def research_campaign_from_dict(payload) -> ResearchCampaign:
    keys = {
        "schema_version",
        "campaign_id",
        "research_question",
        "data_lineage_id",
        "snapshot_lineage",
        "development_window",
        "universe_id",
        "benchmark_id",
        "benchmark_return_basis",
        "total_trial_budget",
        "source_protocol_hash",
        "analysis_policy_hash",
    }
    _exact(payload, keys, "campaign")
    if payload["schema_version"] != "quantfactory.research-campaign.v1":
        raise CampaignError("unsupported campaign schema")
    _exact(payload["development_window"], {"start", "end"}, "development_window")
    if not isinstance(payload["snapshot_lineage"], (list, tuple)):
        raise CampaignError("snapshot_lineage must be a list")
    values = {key: payload[key] for key in keys - {"schema_version"}}
    values["development_window"] = DateWindow(**values["development_window"])
    values["snapshot_lineage"] = tuple(values["snapshot_lineage"])
    return ResearchCampaign(**values)


def campaign_document_from_dict(payload) -> CampaignDocument:
    if not isinstance(payload, Mapping):
        raise CampaignError("campaign document must be an object")
    version = payload.get("schema_version")
    if version == "quantfactory.campaign-authority.v1":
        keys = {"ledger_id", "ledger_path", "trust_policy_hash", "nonce"}
        _exact(payload, keys | {"schema_version"}, "authority")
        return CampaignLedgerAuthority(**{key: payload[key] for key in keys})
    if version == "quantfactory.campaign-revision.v1":
        keys = {"campaign", "protocol_hash", "parent_revision_hash", "authority_hash", "nonce"}
        _exact(payload, keys | {"schema_version"}, "revision")
        values = {key: payload[key] for key in keys}
        values["campaign"] = research_campaign_from_dict(values["campaign"])
        return CampaignRevision(**values)
    if version == "quantfactory.locked-exposure-request.v1":
        keys = {
            "campaign_id",
            "campaign_revision_hash",
            "window",
            "artifact_hash",
            "authority_hash",
            "expected_ledger_head_hash",
            "nonce",
            "expires_at",
        }
        _exact(payload, keys | {"schema_version"}, "Locked exposure")
        values = {key: payload[key] for key in keys}
        _exact(values["window"], {"start", "end"}, "Locked window")
        values["window"] = DateWindow(**values["window"])
        return LockedExposureRequest(**values)
    raise CampaignError("unsupported campaign document schema")


def signed_campaign_document_from_dict(payload) -> SignedCampaignDocument:
    _exact(
        payload,
        {"schema_version", "document", "document_hash", "key_id", "algorithm", "signature"},
        "signed document",
    )
    if (
        payload["schema_version"] != "quantfactory.signed-campaign-document.v1"
        or payload["algorithm"] != "Ed25519"
    ):
        raise CampaignError("unsupported campaign signature format")
    document = campaign_document_from_dict(payload["document"])
    if document.content_hash != payload["document_hash"]:
        raise CampaignError("signed campaign document hash mismatch")
    try:
        signature = base64.b64decode(payload["signature"], validate=True)
    except (ValueError, TypeError) as exc:
        raise CampaignError("invalid campaign signature encoding") from exc
    return SignedCampaignDocument(document, payload["key_id"], signature)


def sign_campaign_document(
    document: CampaignDocument, *, key_id: str, private_key
) -> SignedCampaignDocument:
    """Sign explicit owner/evaluator inputs; production operators load public documents only."""
    return SignedCampaignDocument(
        document, key_id, private_key.sign(_canonical(document.to_dict()).encode())
    )


def verify_signed_campaign_document(
    signed: SignedCampaignDocument, *, trust_policy: LifecycleTrustPolicy
) -> CampaignDocument:
    """Verify the existing role policy and exact public document before ledger mutation."""
    from src.productization.lifecycle import ApprovalRole, LifecycleTrustPolicy

    if not isinstance(signed, SignedCampaignDocument) or not isinstance(
        trust_policy, LifecycleTrustPolicy
    ):
        raise CampaignError("independent campaign signature trust policy required")
    signed = signed_campaign_document_from_dict(signed.to_dict())
    expected_role = (
        ApprovalRole.INDEPENDENT_EVALUATOR
        if isinstance(signed.document, LockedExposureRequest)
        else ApprovalRole.RESEARCH_OWNER
    )
    selected = trust_policy.keys.get(signed.key_id)
    if selected is None or selected[0] is not expected_role:
        raise CampaignError("campaign signature has no trusted role")
    try:
        Ed25519PublicKey.from_public_bytes(selected[1]).verify(
            signed.signature, _canonical(signed.document.to_dict()).encode()
        )
    except InvalidSignature as exc:
        raise CampaignError("invalid campaign Ed25519 signature") from exc
    return signed.document


@dataclass(frozen=True, slots=True)
class CampaignLedgerEvent:
    sequence: int
    kind: str
    campaign_id: str
    payload: dict
    previous_hash: str
    event_hash: str

    def to_dict(self):
        return {
            "sequence": self.sequence,
            "kind": self.kind,
            "campaign_id": self.campaign_id,
            "payload": self.payload,
            "previous_hash": self.previous_hash,
            "event_hash": self.event_hash,
        }


@dataclass(frozen=True, slots=True)
class CampaignTrialClaim:
    """Each callback qualification, including starts with no terminal outcome."""

    claim_event_hash: str
    family_id: str
    campaign_revision_hash: str
    run_id: str
    attempt_number: int
    stage: str
    started_event_hash: str
    terminal_events: tuple[ExperimentEvent, ...]

    def to_dict(self):
        return {
            "claim_event_hash": self.claim_event_hash,
            "family_id": self.family_id,
            "campaign_revision_hash": self.campaign_revision_hash,
            "run_id": self.run_id,
            "attempt_number": self.attempt_number,
            "stage": self.stage,
            "started_event_hash": self.started_event_hash,
            "terminal_event_hashes": [event.event_hash for event in self.terminal_events],
        }


@dataclass(frozen=True, slots=True)
class CampaignSnapshot:
    campaign: ResearchCampaign
    revisions: tuple[CampaignRevision, ...]
    families: tuple[ExperimentFamily, ...]
    claims: tuple[CampaignTrialClaim, ...]
    events: tuple[CampaignLedgerEvent, ...]
    experiment_events: tuple[ExperimentEvent, ...]
    history_hash: str
    ledger_head_hash: str
    trial_count: int
    promotion_blockers: tuple[str, ...]

    def to_dict(self):
        return {
            "schema_version": "quantfactory.campaign-snapshot.v1",
            "campaign": self.campaign.to_dict(),
            "revisions": [item.to_dict() for item in self.revisions],
            "families": [
                {
                    "family_id": item.family_id,
                    "experiment_type": item.experiment_type,
                    "definition": item.definition,
                    "created_event_hash": item.created_event_hash,
                }
                for item in self.families
            ],
            "claims": [item.to_dict() for item in self.claims],
            "events": [item.to_dict() for item in self.events],
            "experiment_event_hashes": [item.event_hash for item in self.experiment_events],
            "history_hash": self.history_hash,
            "ledger_head_hash": self.ledger_head_hash,
            "trial_count": self.trial_count,
            "promotion_blockers": list(self.promotion_blockers),
        }


@dataclass(frozen=True, slots=True)
class LockedExposureReceipt:
    signed_request: SignedCampaignDocument
    ledger_id: str
    event_hash: str
    sequence: int

    def __post_init__(self):
        if not isinstance(self.signed_request, SignedCampaignDocument) or not isinstance(
            self.signed_request.document, LockedExposureRequest
        ):
            raise CampaignError("Locked receipt requires its signed exposure request")
        _id(self.ledger_id, "ledger_id")
        _sha(self.event_hash, "event_hash")
        if type(self.sequence) is not int or self.sequence < 1:
            raise CampaignError("Locked receipt sequence must be positive")

    def to_dict(self):
        return {
            "schema_version": "quantfactory.locked-exposure-receipt.v1",
            "signed_request": self.signed_request.to_dict(),
            "ledger_id": self.ledger_id,
            "event_hash": self.event_hash,
            "sequence": self.sequence,
        }


def locked_exposure_receipt_from_dict(payload) -> LockedExposureReceipt:
    """Parse a public receipt; the registry must still verify its persisted authority."""
    _exact(
        payload,
        {"schema_version", "signed_request", "ledger_id", "event_hash", "sequence"},
        "Locked receipt",
    )
    if payload["schema_version"] != "quantfactory.locked-exposure-receipt.v1":
        raise CampaignError("unsupported Locked receipt schema")
    return LockedExposureReceipt(
        signed_campaign_document_from_dict(payload["signed_request"]),
        payload["ledger_id"],
        payload["event_hash"],
        payload["sequence"],
    )


def _overlaps(left: DateWindow, right: DateWindow) -> bool:
    return max(left.start, right.start) <= min(left.end, right.end)


def _observable_windows(value) -> tuple[DateWindow, ...]:
    """Only extract explicitly represented windows; never infer unseen history."""
    result = []
    if isinstance(value, Mapping):
        if isinstance(value.get("start"), str) and isinstance(value.get("end"), str):
            try:
                result.append(DateWindow(value["start"], value["end"]))
            except (ValueError, TypeError):
                pass
        for item in value.values():
            result.extend(_observable_windows(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            result.extend(_observable_windows(item))
    return tuple(result)


class CampaignLedgerEngine:
    """Internal adapter: all calls use the registry's existing SQLite transaction."""

    def __init__(self, registry: ExperimentRegistry, signed, policy):
        self.registry, self.signed, self.policy = registry, signed, policy
        if (signed is None) != (policy is None):
            raise CampaignError(
                "campaign authority and independent trust policy must be supplied together"
            )
        self.authority = None
        if signed is not None:
            document = verify_signed_campaign_document(signed, trust_policy=policy)
            if (
                not isinstance(document, CampaignLedgerAuthority)
                or document.trust_policy_hash != policy.policy_hash
            ):
                raise CampaignError("campaign authority trust policy mismatch")
            if Path(document.ledger_path) != registry.path:
                raise CampaignError("campaign authority is bound to another global ledger path")
            self.authority = document

    def initialize(self, connection):
        if self.authority is None:
            return
        connection.execute(
            "CREATE TABLE IF NOT EXISTS campaign_authority (singleton INTEGER PRIMARY KEY CHECK(singleton=1), signed_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS campaign_events (sequence INTEGER PRIMARY KEY, kind TEXT NOT NULL, campaign_id TEXT NOT NULL, payload_json TEXT NOT NULL, previous_hash TEXT NOT NULL, event_hash TEXT NOT NULL UNIQUE)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS campaign_state (singleton INTEGER PRIMARY KEY CHECK(singleton=1), event_count INTEGER NOT NULL, head_hash TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT OR IGNORE INTO campaign_state(singleton,event_count,head_hash) VALUES(1,0,?)",
            (GENESIS_HASH,),
        )
        for table in ("campaign_authority", "campaign_events"):
            for operation in ("UPDATE", "DELETE"):
                connection.execute(
                    f"CREATE TRIGGER IF NOT EXISTS {table}_no_{operation.lower()} BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT, 'campaign records are append-only'); END"
                )
        connection.execute(
            "INSERT OR IGNORE INTO campaign_authority(singleton,signed_json) VALUES(1,?)",
            (_canonical(self.signed.to_dict()),),
        )

    def _events(self, connection):
        return tuple(
            CampaignLedgerEvent(
                row["sequence"],
                row["kind"],
                row["campaign_id"],
                _strict_json(row["payload_json"]),
                row["previous_hash"],
                row["event_hash"],
            )
            for row in connection.execute("SELECT * FROM campaign_events ORDER BY sequence")
        )

    def require(self):
        if self.authority is None:
            raise CampaignError(
                "campaign operation requires the independently signed global ledger authority"
            )

    def _append(self, connection, kind, campaign_id, payload):
        rows = self._events(connection)
        previous = rows[-1].event_hash if rows else GENESIS_HASH
        body = {
            "sequence": len(rows) + 1,
            "kind": kind,
            "campaign_id": campaign_id,
            "payload": payload,
            "previous_hash": previous,
        }
        event_hash = _hash(body)
        connection.execute(
            "INSERT INTO campaign_events(sequence,kind,campaign_id,payload_json,previous_hash,event_hash) VALUES(?,?,?,?,?,?)",
            (body["sequence"], kind, campaign_id, _canonical(payload), previous, event_hash),
        )
        connection.execute(
            "UPDATE campaign_state SET event_count=?,head_hash=? WHERE singleton=1",
            (body["sequence"], event_hash),
        )
        return CampaignLedgerEvent(
            body["sequence"], kind, campaign_id, payload, previous, event_hash
        )

    def verify(self, connection, experiment_events, families):
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='campaign_authority'"
        ).fetchone()
        if table is None:
            if self.authority is not None:
                raise CampaignError("global campaign authority record missing")
            return
        self.require()
        row = connection.execute(
            "SELECT signed_json FROM campaign_authority WHERE singleton=1"
        ).fetchone()
        if row is None or _strict_json(row["signed_json"]) != self.signed.to_dict():
            raise CampaignError("global campaign authority was replaced")
        revisions, latest, bindings, claims, exposures = {}, {}, {}, set(), []
        previous = GENESIS_HASH
        family_map = {family.family_id: family for family in families}
        events_by_hash = {event.event_hash: event for event in experiment_events}
        ledger_events = self._events(connection)
        for sequence, event in enumerate(ledger_events, 1):
            body = event.to_dict()
            body.pop("event_hash")
            if (
                event.sequence != sequence
                or event.previous_hash != previous
                or _hash(body) != event.event_hash
            ):
                raise CampaignError("campaign event chain changed")
            previous = event.event_hash
            payload = event.payload
            if event.kind == "revision":
                signed = signed_campaign_document_from_dict(payload)
                revision = verify_signed_campaign_document(signed, trust_policy=self.policy)
                if (
                    not isinstance(revision, CampaignRevision)
                    or revision.authority_hash != self.authority.content_hash
                    or revision.campaign.campaign_id != event.campaign_id
                ):
                    raise CampaignError("campaign revision authority mismatch")
                prior = latest.get(event.campaign_id)
                if prior is None:
                    if revision.parent_revision_hash is not None:
                        raise CampaignError("campaign root revision missing")
                    for other in latest.values():
                        if _overlaps(
                            revision.campaign.development_window, other.campaign.development_window
                        ):
                            raise CampaignError(
                                "new campaign overlaps globally registered DEV history"
                            )
                    observed = list(exposures)
                    for family in families:
                        if "campaign_binding" not in family.definition:
                            observed.extend(_observable_windows(family.definition))
                    if any(
                        _overlaps(revision.campaign.development_window, item) for item in observed
                    ):
                        raise CampaignError(
                            "new campaign overlaps prior Locked or legacy DEV history"
                        )
                elif (
                    revision.parent_revision_hash != prior.content_hash
                    or revision.campaign != prior.campaign
                ):
                    raise CampaignError(
                        "campaign revision changed immutable scope/budget or forks history"
                    )
                revisions[revision.content_hash] = revision
                latest[event.campaign_id] = revision
            elif event.kind == "family_binding":
                _exact(
                    payload, {"family_id", "revision_hash", "created_event_hash"}, "family binding"
                )
                revision = revisions.get(payload["revision_hash"])
                family = family_map.get(payload["family_id"])
                if (
                    revision is None
                    or revision.campaign.campaign_id != event.campaign_id
                    or family is None
                    or family.created_event_hash != payload["created_event_hash"]
                    or family.family_id in bindings
                ):
                    raise CampaignError("campaign family binding invalid")
                expected = self.binding(revision)
                if family.definition.get("campaign_binding") != expected:
                    raise CampaignError("immutable family campaign binding stripped or replaced")
                bindings[family.family_id] = revision
            elif event.kind == "trial_claim":
                _exact(
                    payload,
                    {
                        "family_id",
                        "revision_hash",
                        "run_id",
                        "attempt_number",
                        "stage",
                        "experiment_event_hash",
                    },
                    "trial claim",
                )
                revision = bindings.get(payload["family_id"])
                started = events_by_hash.get(payload["experiment_event_hash"])
                key = (
                    payload["family_id"],
                    payload["run_id"],
                    payload["attempt_number"],
                    payload["stage"],
                )
                if (
                    revision is None
                    or revision.content_hash != payload["revision_hash"]
                    or revision.campaign.campaign_id != event.campaign_id
                    or key in claims
                    or started is None
                ):
                    raise CampaignError("campaign claim missing or duplicated")
                if (
                    (
                        started.family_id,
                        started.context.get("run_id"),
                        started.attempt_number,
                        started.stage,
                    )
                    != (key[0], key[1], key[2], key[3] + ".started")
                    or started.status.value != "started"
                    or started.context.get("protocol_hash") != revision.protocol_hash
                ):
                    raise CampaignError("campaign claim is not bound to exact STARTED event")
                claims.add(key)
                if (
                    sum(
                        bindings[item[0]].campaign.campaign_id == event.campaign_id
                        for item in claims
                    )
                    > revision.campaign.total_trial_budget
                ):
                    raise CampaignError("campaign ledger exceeds signed total trial budget")
            elif event.kind == "locked_exposure":
                signed = signed_campaign_document_from_dict(payload)
                request = verify_signed_campaign_document(signed, trust_policy=self.policy)
                if (
                    not isinstance(request, LockedExposureRequest)
                    or request.authority_hash != self.authority.content_hash
                    or request.campaign_id != event.campaign_id
                    or request.expected_ledger_head_hash != event.previous_hash
                ):
                    raise CampaignError("Locked exposure signature does not bind global history")
                revision = revisions.get(request.campaign_revision_hash)
                if revision is None or revision.campaign.campaign_id != request.campaign_id:
                    raise CampaignError("Locked exposure campaign revision missing")
                if any(_overlaps(request.window, prior) for prior in exposures) or any(
                    _overlaps(request.window, item.campaign.development_window)
                    for item in latest.values()
                ):
                    raise CampaignError("Locked exposure reuses already seen global dates")
                exposures.append(request.window)
            else:
                raise CampaignError("unknown campaign ledger event kind")
        state = connection.execute(
            "SELECT event_count,head_hash FROM campaign_state WHERE singleton=1"
        ).fetchone()
        if (
            state is None
            or state["event_count"] != len(ledger_events)
            or state["head_hash"] != previous
        ):
            raise CampaignError("campaign head state differs from complete ledger history")
        for family in families:
            if "campaign_binding" in family.definition and family.family_id not in bindings:
                raise CampaignError("bound family is missing campaign ledger registration")
        for event in experiment_events:
            if (
                event.family_id in bindings
                and event.event_type == "attempt"
                and event.status.value == "started"
            ):
                key = (
                    event.family_id,
                    event.context.get("run_id"),
                    event.attempt_number,
                    event.stage.removesuffix(".started"),
                )
                if not event.stage.endswith(".started") or key not in claims:
                    raise CampaignError("bound family STARTED is missing its atomic campaign claim")

    def revisions(self, connection):
        return tuple(
            signed_campaign_document_from_dict(event.payload).document
            for event in self._events(connection)
            if event.kind == "revision"
        )

    def revision(self, connection, revision_hash):
        self.require()
        _sha(revision_hash, "campaign_revision_hash")
        for revision in self.revisions(connection):
            if revision.content_hash == revision_hash:
                return revision
        raise CampaignError("campaign revision not registered in this global ledger")

    def binding(self, revision):
        return {
            "campaign_id": revision.campaign.campaign_id,
            "campaign_revision_hash": revision.content_hash,
            "campaign_hash": revision.campaign.content_hash,
            "authority_hash": self.authority.content_hash,
            "ledger_id": self.authority.ledger_id,
        }

    def validate_context(self, context, revision):
        if context.get("protocol_hash") != revision.protocol_hash:
            raise CampaignError("family/run protocol differs from its signed campaign revision")

    def register(self, connection, signed, families):
        self.require()
        revision = verify_signed_campaign_document(signed, trust_policy=self.policy)
        if (
            not isinstance(revision, CampaignRevision)
            or revision.authority_hash != self.authority.content_hash
        ):
            raise CampaignError("campaign revision is not signed for this authority")
        revisions = self.revisions(connection)
        if revision in revisions:
            return revision
        same = [
            item for item in revisions if item.campaign.campaign_id == revision.campaign.campaign_id
        ]
        if same:
            if (
                revision.parent_revision_hash != same[-1].content_hash
                or revision.campaign != same[0].campaign
            ):
                raise CampaignError(
                    "campaign revision cannot change budget/scope/policy or reset/fork history"
                )
        else:
            if revision.parent_revision_hash is not None:
                raise CampaignError("new campaign must have a root revision")
            seen_windows = [item.campaign.development_window for item in revisions]
            for event in self._events(connection):
                if event.kind == "locked_exposure":
                    seen_windows.append(
                        signed_campaign_document_from_dict(event.payload).document.window
                    )
            for family in families:
                if "campaign_binding" not in family.definition:
                    seen_windows.extend(_observable_windows(family.definition))
            if any(
                _overlaps(revision.campaign.development_window, window) for window in seen_windows
            ):
                raise CampaignError(
                    "new campaign overlaps previously observable DEV/Locked dates globally"
                )
        if any(item.nonce == revision.nonce for item in revisions):
            raise CampaignError("campaign revision nonce already used")
        self._append(connection, "revision", revision.campaign.campaign_id, signed.to_dict())
        return revision

    def family_bound(self, connection, family, revision):
        return self._append(
            connection,
            "family_binding",
            revision.campaign.campaign_id,
            {
                "family_id": family.family_id,
                "revision_hash": revision.content_hash,
                "created_event_hash": family.created_event_hash,
            },
        )

    def claim(self, connection, family, context, attempt, stage, started):
        binding = family.definition.get("campaign_binding")
        if binding is None:
            if self.authority is not None:
                raise CampaignError(
                    "unbound historical family cannot be retroactively used as campaign evidence"
                )
            return
        self.require()
        revision = self.revision(connection, binding["campaign_revision_hash"])
        self.validate_context(context, revision)
        claims = [
            event
            for event in self._events(connection)
            if event.kind == "trial_claim" and event.campaign_id == revision.campaign.campaign_id
        ]
        if len(claims) >= revision.campaign.total_trial_budget:
            raise CampaignBudgetExhaustedError("campaign signed total_trial_budget exhausted")
        self._append(
            connection,
            "trial_claim",
            revision.campaign.campaign_id,
            {
                "family_id": family.family_id,
                "revision_hash": revision.content_hash,
                "run_id": context["run_id"],
                "attempt_number": attempt,
                "stage": stage,
                "experiment_event_hash": started.event_hash,
            },
        )

    def snapshot(self, connection, campaign_id, families, experiment_events):
        self.require()
        return self._build_snapshot(
            campaign_id, families, experiment_events, self._events(connection)
        )

    def snapshot_before_locked(self, connection, receipt, expected_history_hash, families, events):
        self.require()
        if not isinstance(receipt, LockedExposureReceipt):
            raise CampaignError("authenticated Locked exposure receipt required")
        _sha(expected_history_hash, "expected_history_hash")
        if receipt.ledger_id != self.authority.ledger_id:
            raise CampaignError("Locked receipt belongs to another global ledger")
        ledger_events = self._events(connection)
        request = receipt.signed_request.document
        tail = ledger_events[-1] if ledger_events else None
        if (
            tail is None
            or tail.kind != "locked_exposure"
            or tail.sequence != receipt.sequence
            or tail.event_hash != receipt.event_hash
            or tail.campaign_id != request.campaign_id
            or tail.payload != receipt.signed_request.to_dict()
            or tail.previous_hash != request.expected_ledger_head_hash
        ):
            raise CampaignError("Locked exposure is not the exact authenticated global tail")
        # Only this verified exposure event may be removed. Keep every current
        # family/outcome so a later terminal or annotation cannot be backdated.
        snapshot = self._build_snapshot(request.campaign_id, families, events, ledger_events[:-1])
        if (
            snapshot.history_hash != expected_history_hash
            or snapshot.ledger_head_hash != request.expected_ledger_head_hash
        ):
            raise CampaignError("pre-Locked campaign history differs from the sealed M7 history")
        return snapshot

    def _build_snapshot(self, campaign_id, families, experiment_events, all_events):
        revisions = tuple(
            signed_campaign_document_from_dict(event.payload).document
            for event in all_events
            if event.kind == "revision" and event.campaign_id == campaign_id
        )
        if not revisions:
            raise CampaignError("campaign not registered")
        events = tuple(item for item in all_events if item.campaign_id == campaign_id)
        selected = tuple(
            family
            for family in families
            if family.definition.get("campaign_binding", {}).get("campaign_id") == campaign_id
        )
        family_ids = {family.family_id for family in selected}
        outcomes = tuple(event for event in experiment_events if event.family_id in family_ids)
        claims = []
        for event in events:
            if event.kind != "trial_claim":
                continue
            value = event.payload
            terminals = tuple(
                item
                for item in outcomes
                if item.family_id == value["family_id"]
                and item.context.get("run_id") == value["run_id"]
                and item.attempt_number == value["attempt_number"]
                and item.stage == value["stage"]
            )
            claims.append(
                CampaignTrialClaim(
                    event.event_hash,
                    value["family_id"],
                    value["revision_hash"],
                    value["run_id"],
                    value["attempt_number"],
                    value["stage"],
                    value["experiment_event_hash"],
                    terminals,
                )
            )
        blockers = ["campaign_independence_not_certified"]
        if any(
            "campaign_binding" not in family.definition
            and not _observable_windows(family.definition)
            for family in families
        ):
            blockers.append("legacy_unbound_history_scope_unresolved")
        if any(not claim.terminal_events for claim in claims):
            blockers.append("campaign_trials_missing_terminal_outcomes")
        history_hash = _hash(
            {
                "revisions": [item.to_dict() for item in revisions],
                "events": [item.to_dict() for item in events],
                "experiment_event_hashes": [item.event_hash for item in outcomes],
                "promotion_blockers": blockers,
            }
        )
        return CampaignSnapshot(
            revisions[0].campaign,
            revisions,
            selected,
            tuple(claims),
            events,
            outcomes,
            history_hash,
            all_events[-1].event_hash if all_events else GENESIS_HASH,
            len(claims),
            tuple(blockers),
        )

    def claim_locked(self, connection, signed, families):
        self.require()
        request = verify_signed_campaign_document(signed, trust_policy=self.policy)
        if (
            not isinstance(request, LockedExposureRequest)
            or request.authority_hash != self.authority.content_hash
        ):
            raise CampaignError(
                "Locked exposure requires an evaluator-signed global authority request"
            )
        if datetime.fromisoformat(request.expires_at) <= datetime.now(UTC):
            raise CampaignError("Locked exposure request expired")
        revision = self.revision(connection, request.campaign_revision_hash)
        if revision.campaign.campaign_id != request.campaign_id:
            raise CampaignError("Locked exposure campaign mismatch")
        events = self._events(connection)
        head = events[-1].event_hash if events else GENESIS_HASH
        if request.expected_ledger_head_hash != head:
            raise CampaignError("Locked exposure global ledger head changed")
        windows = [item.campaign.development_window for item in self.revisions(connection)]
        for event in events:
            if event.kind == "locked_exposure":
                prior = signed_campaign_document_from_dict(event.payload).document
                if prior.nonce == request.nonce:
                    raise CampaignError("Locked exposure request already consumed")
                windows.append(prior.window)
        for family in families:
            if "campaign_binding" not in family.definition:
                observed = _observable_windows(family.definition)
                if not observed:
                    raise CampaignError(
                        "legacy unbound history scope unresolved; cannot prove unseen Locked dates"
                    )
                windows.extend(observed)
        if any(_overlaps(request.window, window) for window in windows):
            raise CampaignError("Locked interval was already seen globally as DEV or Locked")
        event = self._append(connection, "locked_exposure", request.campaign_id, signed.to_dict())
        return LockedExposureReceipt(
            signed, self.authority.ledger_id, event.event_hash, event.sequence
        )
