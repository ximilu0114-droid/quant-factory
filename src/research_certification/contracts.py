"""Hash-bound, source-signed market-fact contracts with fail-closed verification."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import math
import os
import re
import secrets
import stat
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from src.data_access.fs_safety import assert_trusted_creation_boundary
from src.data_access.snapshot import (
    DevSnapshotManifest,
    SnapshotIntegrityError,
    _verify_provider_response_metadata,
)
from src.data_access.types import DateWindow

VERIFIER_VERSION = "quantfactory.research-data-certifier.v1"
CORPORATE_ACTION_VERIFIER_VERSION = "quantfactory.research-data-certifier.v2"
REQUIRED_EVIDENCE_KINDS = frozenset(
    {
        "availability_revision_journal.v1",
        "security_lifecycle.v1",
        "daily_universe.v1",
        "daily_market_state.v1",
        "daily_corporate_actions.v1",
        "daily_benchmark.v1",
        "daily_completeness.v1",
    }
)
CORPORATE_ACTION_EVIDENCE_KINDS = (REQUIRED_EVIDENCE_KINDS - {"daily_corporate_actions.v1"}) | {
    "daily_corporate_actions.v2"
}
SUPPORTED_EVIDENCE_KINDS = REQUIRED_EVIDENCE_KINDS | CORPORATE_ACTION_EVIDENCE_KINDS
_CLASSES = frozenset({"PRODUCTION", "SYNTHETIC_TEST_ONLY"})
_RETURN_BASES = frozenset({"PRICE_INDEX", "GROSS_TOTAL_RETURN_INDEX", "NET_TOTAL_RETURN_INDEX"})
_SECURITY = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
_FIELD = re.compile(r"^\$[a-z][a-z0-9_]*$")
_FEATURE = re.compile(
    r"^features/([0-9]{6})\.(sh|sz|bj)/([a-z][a-z0-9_]*)\.day\.bin$", re.IGNORECASE
)
_TOKEN_SECRET = secrets.token_bytes(32)
_MAX_EVIDENCE_BYTES = 64 * 1024 * 1024


class ResearchDataCertificationError(ValueError):
    """Raw evidence cannot authorize research; no missing check is a pass."""

    label = "BLOCKED"

    def __init__(self, *blockers: str) -> None:
        self.blockers = tuple(blockers)
        super().__init__("[BLOCKED] " + "; ".join(blockers))


def _fail(message: str) -> None:
    raise ResearchDataCertificationError(message)


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def _canonical(value) -> bytes:
    try:
        return json.dumps(
            _plain(value),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ResearchDataCertificationError("evidence_requires_finite_canonical_json") from exc


def _hash(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _exact(value, keys: set[str], label: str) -> Mapping:
    if not isinstance(value, Mapping) or set(value) != keys:
        _fail(f"{label}: unsupported_or_missing_fields")
    return value


def _digest(value, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        _fail(f"{label}: expected_sha256")
    return value


def _text(value, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        _fail(f"{label}: expected_nonempty_canonical_string")
    return value


def _day(value, label: str) -> date:
    if not isinstance(value, str):
        _fail(f"{label}: expected_iso_date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ResearchDataCertificationError(f"{label}: invalid_date") from exc
    if parsed.isoformat() != value:
        _fail(f"{label}: expected_iso_date")
    return parsed


def _time(value, label: str) -> datetime:
    if not isinstance(value, str):
        _fail(f"{label}: expected_aware_timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ResearchDataCertificationError(f"{label}: invalid_timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        _fail(f"{label}: timezone_required")
    return parsed


def _number(value, label: str, *, nullable: bool = False):
    if nullable and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail(f"{label}: finite_numeric_value_required")
    return value


def _ordered_strings(value, pattern, label: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        _fail(f"{label}: nonempty_list_required")
    if any(not isinstance(item, str) or pattern.fullmatch(item) is None for item in value):
        _fail(f"{label}: invalid_identifier")
    if list(value) != sorted(set(value)):
        _fail(f"{label}: unique_sorted_identifiers_required")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class CertificationRequest:
    """Untrusted request; parsing it does not establish any research authority."""

    scope: Mapping
    evidence: tuple[Mapping, ...]
    verifier_version: str = VERIFIER_VERSION

    @property
    def scope_hash(self) -> str:
        return _hash(self.scope)

    @property
    def request_hash(self) -> str:
        return _hash(self.to_dict())

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "verifier_version": self.verifier_version,
            "scope": _plain(self.scope),
            "evidence": _plain(self.evidence),
        }


def certification_request_from_dict(payload: Mapping) -> CertificationRequest:
    """Parse strict versioned inputs; unknown evidence cannot silently disappear."""
    _exact(payload, {"schema_version", "verifier_version", "scope", "evidence"}, "request")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        _fail("request: unsupported_schema_version")
    version = payload["verifier_version"]
    if not isinstance(version, str) or version not in {
        VERIFIER_VERSION,
        CORPORATE_ACTION_VERIFIER_VERSION,
    }:
        _fail("request: unsupported_verifier_version")
    action_fields = (
        {"corporate_action_account_policy"}
        if version == CORPORATE_ACTION_VERIFIER_VERSION
        else set()
    )
    scope = _exact(
        payload["scope"],
        {
            "protocol_hash",
            "snapshot_id",
            "manifest_hash",
            "window",
            "securities",
            "fields",
            "universe_id",
            "benchmark_id",
            "benchmark_return_basis",
            "session_cutoffs",
        }
        | action_fields,
        "scope",
    )
    if action_fields:
        from .corporate_action_evidence import verify_account_policy

        verify_account_policy(scope["corporate_action_account_policy"])
    _digest(scope["protocol_hash"], "protocol_hash")
    _digest(scope["manifest_hash"], "manifest_hash")
    for name in ("snapshot_id", "universe_id", "benchmark_id"):
        _text(scope[name], name)
    window = _exact(scope["window"], {"start", "end"}, "window")
    start, end = _day(window["start"], "start"), _day(window["end"], "end")
    if start > end:
        _fail("window: reversed_dates")
    _ordered_strings(scope["securities"], _SECURITY, "securities")
    _ordered_strings(scope["fields"], _FIELD, "fields")
    if scope["benchmark_return_basis"] not in _RETURN_BASES:
        _fail("benchmark_return_basis: unsupported_basis")
    cutoffs = scope["session_cutoffs"]
    if not isinstance(cutoffs, Mapping) or not cutoffs:
        _fail("session_cutoffs: explicit_decision_cutoffs_required")
    for day, value in cutoffs.items():
        parsed_day = _day(day, "session_cutoff.date")
        cutoff = _time(value, "session_cutoff.time")
        if (
            not start <= parsed_day <= end
            or cutoff.astimezone(ZoneInfo("Asia/Shanghai")).date() != parsed_day
        ):
            _fail("session_cutoffs: cutoff_outside_its_explicit_session")
    evidence = payload["evidence"]
    if not isinstance(evidence, (list, tuple)):
        _fail("evidence: expected_list")
    kinds = set()
    for item in evidence:
        _exact(item, {"kind", "relative_path", "sha256"}, "evidence_entry")
        supported = (
            CORPORATE_ACTION_EVIDENCE_KINDS
            if version == CORPORATE_ACTION_VERIFIER_VERSION
            else REQUIRED_EVIDENCE_KINDS
        )
        if item["kind"] not in supported:
            _fail(f"unsupported_evidence_kind: {item['kind']}")
        if item["kind"] in kinds:
            _fail(f"duplicate_evidence_kind: {item['kind']}")
        kinds.add(item["kind"])
        path = _text(item["relative_path"], "evidence_path")
        if Path(path).is_absolute() or any(part in {"..", "."} for part in path.split("/")):
            _fail("evidence_path: traversal_or_absolute_path")
        _digest(item["sha256"], "evidence_sha256")
    return CertificationRequest(_freeze(scope), tuple(_freeze(item) for item in evidence), version)


@dataclass(frozen=True, slots=True)
class ResearchDataTrustPolicy:
    """Source keys from independent trusted configuration, never the evidence envelope."""

    protocol_hash: str
    scope_hash: str
    sources: tuple[Mapping, ...]

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "protocol_hash": self.protocol_hash,
            "scope_hash": self.scope_hash,
            "sources": _plain(self.sources),
        }

    @property
    def policy_hash(self) -> str:
        return _hash(self.to_dict())


def trust_policy_from_dict(payload: Mapping) -> ResearchDataTrustPolicy:
    """Parse a policy whose hash the owner approval must pin independently."""
    _exact(payload, {"schema_version", "protocol_hash", "scope_hash", "sources"}, "trust_policy")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        _fail("trust_policy: unsupported_schema_version")
    _digest(payload["protocol_hash"], "trust_policy.protocol_hash")
    _digest(payload["scope_hash"], "trust_policy.scope_hash")
    sources = payload["sources"]
    if not isinstance(sources, (list, tuple)) or not sources:
        _fail("trust_policy: independently_approved_sources_required")
    seen = set()
    for source in sources:
        _exact(source, {"source_id", "public_key", "evidence_class", "kinds"}, "trusted_source")
        source_id = _text(source["source_id"], "source_id")
        if source_id in seen:
            _fail("trust_policy: duplicate_source_id")
        seen.add(source_id)
        try:
            key = base64.b64decode(source["public_key"], validate=True)
            Ed25519PublicKey.from_public_bytes(key)
        except (ValueError, TypeError) as exc:
            raise ResearchDataCertificationError("trusted_source: invalid_ed25519_key") from exc
        if source["evidence_class"] not in _CLASSES:
            _fail("trusted_source: unsupported_evidence_class")
        kinds = source["kinds"]
        if (
            not isinstance(kinds, (list, tuple))
            or not kinds
            or any(kind not in SUPPORTED_EVIDENCE_KINDS for kind in kinds)
            or len(kinds) != len(set(kinds))
        ):
            _fail("trusted_source: unsupported_or_duplicate_evidence_kind")
    return ResearchDataTrustPolicy(
        payload["protocol_hash"], payload["scope_hash"], tuple(_freeze(item) for item in sources)
    )


@dataclass(frozen=True, slots=True, init=False)
class VerifiedResearchDataCertification:
    """Verifier-issued capability; serialized JSON never recreates this authority."""

    certificate_hash: str
    protocol_hash: str
    snapshot_id: str
    manifest_hash: str
    window: DateWindow
    securities: tuple[str, ...]
    fields: tuple[str, ...]
    universe_id: str
    benchmark_id: str
    benchmark_return_basis: str
    scope_hash: str
    trust_policy_hash: str
    snapshot_inventory_hash: str
    evidence_class: str
    verifier_version: str
    _body: Mapping
    _signature: str

    def __init__(self, *args, **kwargs) -> None:
        raise TypeError("VerifiedResearchDataCertification can only be issued by the verifier")

    def to_dict(self) -> dict:
        assert_verified_research_data_certification(self)
        return {**_plain(self._body), "certificate_hash": self.certificate_hash}

    @property
    def corporate_action_contract(self) -> Mapping:
        """Return only authenticated accounting facts, including the legacy empty schedule."""
        assert_verified_research_data_certification(self)
        if "corporate_action_contract" in self._body:
            return self._body["corporate_action_contract"]
        from src.backtest.corporate_action_events import hash_explicit_corporate_action_schedule

        return _freeze(
            {
                "schema_version": "quantfactory.certified-corporate-actions.v1",
                "support": "EXPLICIT_ACTION_FREE_SCOPE_ONLY",
                "account_policy": None,
                "source_facts_hash": _hash(
                    [
                        _plain(item)
                        for item in self._body["evidence"]
                        if item["kind"] == "daily_corporate_actions.v1"
                    ]
                ),
                "source_events": [],
                "instructions": [],
                "schedule_hash": hash_explicit_corporate_action_schedule(()),
            }
        )

    @property
    def corporate_action_contract_hash(self) -> str:
        return _hash(self.corporate_action_contract)

    @property
    def corporate_action_schedule_hash(self) -> str:
        return self.corporate_action_contract["schedule_hash"]

    @property
    def corporate_action_instructions(self) -> tuple:
        from .corporate_action_evidence import instructions_from_contract

        return instructions_from_contract(self.corporate_action_contract)


def assert_verified_research_data_certification(certificate) -> None:
    """Authenticate the in-memory capability and every externally consumed field."""
    if type(certificate) is not VerifiedResearchDataCertification:
        _fail("verified_research_data_certification_required")
    try:
        body = _plain(certificate._body)
        digest = _hash(body)
        signature = hmac.new(_TOKEN_SECRET, digest.encode(), hashlib.sha256).hexdigest()
        scope = body["scope"]
        expected = {
            "protocol_hash": scope["protocol_hash"],
            "snapshot_id": scope["snapshot_id"],
            "manifest_hash": scope["manifest_hash"],
            "window": DateWindow(**scope["window"]),
            "securities": tuple(scope["securities"]),
            "fields": tuple(scope["fields"]),
            "universe_id": scope["universe_id"],
            "benchmark_id": scope["benchmark_id"],
            "benchmark_return_basis": scope["benchmark_return_basis"],
            "scope_hash": _hash(scope),
            "trust_policy_hash": body["trust_policy_hash"],
            "snapshot_inventory_hash": body["snapshot_inventory_hash"],
            "evidence_class": body["evidence_class"],
            "verifier_version": body["verifier_version"],
        }
        valid = (
            certificate.certificate_hash == digest
            and hmac.compare_digest(certificate._signature, signature)
            and all(getattr(certificate, name) == value for name, value in expected.items())
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        _fail("research_data_certification_tampered_or_not_issued")


def _read_evidence(root: Path, entry: Mapping) -> Mapping:
    path = root / entry["relative_path"]
    try:
        assert_trusted_creation_boundary(path.parent, label="research evidence")
        if path.resolve().is_relative_to(root.resolve()) is False:
            _fail("evidence_path: escaped_root")
        descriptor = os.open(
            path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                _fail("evidence_file: regular_single_link_file_required")
            if before.st_size > _MAX_EVIDENCE_BYTES:
                _fail("evidence_file: exceeds_64_MiB_parser_limit")
            chunks = []
            consumed = 0
            while True:
                chunk = os.read(descriptor, 1024 * 1024)
                if not chunk:
                    break
                consumed += len(chunk)
                if consumed > before.st_size:
                    _fail("evidence_file: grew_while_reading")
                chunks.append(chunk)
            after = os.fstat(descriptor)
            if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ):
                _fail("evidence_file: changed_while_reading")
        finally:
            os.close(descriptor)
    except (OSError, ValueError) as exc:
        if isinstance(exc, ResearchDataCertificationError):
            raise
        raise ResearchDataCertificationError("evidence_file: unsafe_or_unreadable_path") from exc
    content = b"".join(chunks)
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        _fail("evidence_file: content_hash_mismatch")
    try:
        parsed = json.loads(content)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ResearchDataCertificationError("evidence_file: invalid_json") from exc
    if content != _canonical(parsed):
        _fail("evidence_file: canonical_json_required")
    return parsed


def _authenticated_facts(entry, envelope, request, policy):
    _exact(envelope, {"body", "signature"}, "signed_evidence")
    body = _exact(
        envelope["body"],
        {"schema_version", "kind", "source_id", "scope_hash", "evidence_class", "facts"},
        "signed_evidence.body",
    )
    if type(body["schema_version"]) is not int or body["schema_version"] != 1:
        _fail("signed_evidence: unsupported_schema_version")
    if body["kind"] != entry["kind"] or body["scope_hash"] != request.scope_hash:
        _fail("signed_evidence: kind_or_scope_mismatch")
    source = next((item for item in policy.sources if item["source_id"] == body["source_id"]), None)
    if source is None or body["kind"] not in source["kinds"]:
        _fail("signed_evidence: source_not_independently_trusted_for_kind")
    if body["evidence_class"] != source["evidence_class"]:
        _fail("signed_evidence: source_class_mismatch")
    try:
        public = Ed25519PublicKey.from_public_bytes(
            base64.b64decode(source["public_key"], validate=True)
        )
        public.verify(base64.b64decode(envelope["signature"], validate=True), _canonical(body))
    except (InvalidSignature, ValueError, TypeError) as exc:
        raise ResearchDataCertificationError("signed_evidence: invalid_source_signature") from exc
    return body["facts"], body["evidence_class"]


def _rows(facts, keys, label):
    if not isinstance(facts, list):
        _fail(f"{label}: raw_fact_rows_required")
    return [_exact(row, keys, label) for row in facts]


def _keyed(rows, key_names, expected, label):
    result = {}
    for row in rows:
        key = tuple(row[name] for name in key_names)
        if key in result:
            _fail(f"{label}: duplicate_fact_key")
        result[key] = row
    if set(result) != set(expected):
        _fail(f"{label}: incomplete_or_extra_scope_coverage")
    return result


def _visible(value, cutoff, label):
    if _time(value, label) > cutoff:
        _fail(f"{label}: future_available_at")


def _verify_facts(scope, facts):
    cutoffs = {day: _time(value, "cutoff") for day, value in scope["session_cutoffs"].items()}
    sessions = sorted(cutoffs)
    securities, fields = scope["securities"], scope["fields"]
    pairs = {(day, code) for day in sessions for code in securities}
    cells = {(day, code, field) for day, code in pairs for field in fields}
    completeness = _exact(
        facts["daily_completeness.v1"], {"calendar", "observations"}, "completeness"
    )
    calendar = _rows(completeness["calendar"], {"date", "is_open"}, "calendar")
    start = _day(scope["window"]["start"], "start")
    end = _day(scope["window"]["end"], "end")
    if len(calendar) != (end - start).days + 1:
        _fail("calendar: incomplete_or_extra_scope_coverage")
    dates = {
        (start + timedelta(days=offset)).isoformat() for offset in range((end - start).days + 1)
    }
    _keyed(calendar, ("date",), {(day,) for day in dates}, "calendar")
    if any(type(row["is_open"]) is not bool for row in calendar):
        _fail("calendar: explicit_open_or_closed_required")
    if {row["date"] for row in calendar if row["is_open"]} != set(sessions):
        _fail("calendar: decision_cutoffs_do_not_cover_exact_open_sessions")
    observations = _keyed(
        _rows(completeness["observations"], {"date", "security", "field", "value"}, "observations"),
        ("date", "security", "field"),
        cells,
        "observations",
    )
    journal = _keyed(
        _rows(
            facts["availability_revision_journal.v1"],
            {"date", "security", "field", "revisions"},
            "journal",
        ),
        ("date", "security", "field"),
        cells,
        "journal",
    )
    for key, row in journal.items():
        revisions = _rows(row["revisions"], {"revision", "published_at", "value"}, "revision")
        if not revisions or any(type(item["revision"]) is not int for item in revisions):
            _fail("journal: complete_revision_sequence_required")
        if [item["revision"] for item in revisions] != list(range(len(revisions))):
            _fail("journal: missing_or_reordered_revision")
        published = [_time(item["published_at"], "revision.published_at") for item in revisions]
        if published != sorted(set(published)):
            _fail("journal: revisions_not_strictly_chronological")
        for item in revisions:
            _visible(item["published_at"], cutoffs[key[0]], "revision.published_at")
            _number(item["value"], "revision.value", nullable=True)
        _number(observations[key]["value"], "observation.value", nullable=True)
        if revisions[-1]["value"] != observations[key]["value"]:
            _fail("journal: snapshot_value_does_not_match_visible_revision")
    lifecycle = _keyed(
        _rows(
            facts["security_lifecycle.v1"],
            {"security", "list_date", "list_available_at", "delist_date", "delist_available_at"},
            "lifecycle",
        ),
        ("security",),
        {(code,) for code in securities},
        "lifecycle",
    )
    states = _keyed(
        _rows(
            facts["daily_market_state.v1"],
            {"date", "security", "state", "suspension_events", "available_at"},
            "market_state",
        ),
        ("date", "security"),
        pairs,
        "market_state",
    )
    for code in securities:
        life = lifecycle[(code,)]
        listed = _day(life["list_date"], "lifecycle.list_date")
        delisted = (
            _day(life["delist_date"], "lifecycle.delist_date")
            if life["delist_date"] is not None
            else None
        )
        if delisted is not None and delisted <= listed:
            _fail("lifecycle: invalid_listing_interval")
        if (delisted is None) != (life["delist_available_at"] is None):
            _fail("lifecycle: delisting_availability_missing")
        # The entire RAW object is authorized. Metadata never applicable inside
        # this window still must not reveal an announcement from a later scope.
        _visible(life["list_available_at"], max(cutoffs.values()), "lifecycle.list_available_at")
        if life["delist_available_at"] is not None:
            _visible(
                life["delist_available_at"], max(cutoffs.values()), "lifecycle.delist_available_at"
            )
        for day in sessions:
            row = states[(day, code)]
            _visible(row["available_at"], cutoffs[day], "market_state.available_at")
            events = row["suspension_events"]
            if not isinstance(events, list) or events not in ([], ["S"], ["R"]):
                _fail("market_state: explicit_unambiguous_suspension_events_required")
            current = _day(day, "session")
            if current < listed:
                expected = {"NOT_LISTED"}
            elif delisted is not None and current >= delisted:
                expected = {"DELISTED"}
                _visible(life["delist_available_at"], cutoffs[day], "lifecycle.delist_available_at")
            else:
                expected = {"ACTIVE", "SUSPENDED"}
                _visible(life["list_available_at"], cutoffs[day], "lifecycle.list_available_at")
            if row["state"] not in expected:
                _fail("market_state: unknown_or_lifecycle_conflicting_state")
            for field in fields:
                value = observations[(day, code, field)]["value"]
                if row["state"] == "ACTIVE" and value is None:
                    _fail("completeness: active_security_missing_field")
                if row["state"] in {"NOT_LISTED", "DELISTED"} and value is not None:
                    _fail("completeness: observations_outside_listing_lifetime")
    universe = _keyed(
        _rows(
            facts["daily_universe.v1"], {"date", "members", "weights", "available_at"}, "universe"
        ),
        ("date",),
        {(day,) for day in sessions},
        "universe",
    )
    for (day,), row in universe.items():
        _visible(row["available_at"], cutoffs[day], "universe.available_at")
        members = _ordered_strings(row["members"], _SECURITY, "universe.members")
        weights = row["weights"]
        if not isinstance(weights, Mapping) or set(weights) != set(members):
            _fail("universe: exact_member_weights_required")
        if any(_number(value, "universe.weight") <= 0 for value in weights.values()):
            _fail("universe: positive_weights_required")
        if not set(members).issubset(securities) or any(
            states[(day, code)]["state"] in {"NOT_LISTED", "DELISTED"} for code in members
        ):
            _fail("universe: member_outside_visible_lifecycle_or_scope")
    if "daily_corporate_actions.v2" in facts:
        from .corporate_action_evidence import verify_corporate_action_facts

        verify_corporate_action_facts(scope, facts["daily_corporate_actions.v2"])
    else:
        actions = _keyed(
            _rows(
                facts["daily_corporate_actions.v1"],
                {"date", "security", "events", "available_at"},
                "corporate_actions",
            ),
            ("date", "security"),
            pairs,
            "corporate_actions",
        )
        for (day, _code), row in actions.items():
            _visible(row["available_at"], cutoffs[day], "corporate_actions.available_at")
            if row["events"] != []:
                _fail("corporate_actions: event_accounting_evidence_not_supported_by_v1")
    benchmark = _keyed(
        _rows(
            facts["daily_benchmark.v1"],
            {"date", "index_code", "return_basis", "close", "available_at"},
            "benchmark",
        ),
        ("date",),
        {(day,) for day in sessions},
        "benchmark",
    )
    for (day,), row in benchmark.items():
        if (
            row["index_code"] != scope["benchmark_id"]
            or row["return_basis"] != scope["benchmark_return_basis"]
        ):
            _fail("benchmark: code_or_return_basis_mismatch")
        if _number(row["close"], "benchmark.close") <= 0:
            _fail("benchmark: positive_level_required")
        _visible(row["available_at"], cutoffs[day], "benchmark.available_at")


def _read_snapshot_object(root: Path, entry) -> bytes:
    """Bind a regular file's exact size and digest to the descriptor being parsed."""
    path = root / entry.relative_path
    try:
        assert_trusted_creation_boundary(path.parent, label="certified snapshot")
        if not path.resolve().is_relative_to(root.resolve()):
            _fail("snapshot: object_escaped_root")
        descriptor = os.open(
            path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            before = os.fstat(descriptor)
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_nlink != 1
                or before.st_size != entry.size_bytes
            ):
                _fail("snapshot: object_identity_or_size_mismatch")
            chunks, consumed = [], 0
            while True:
                chunk = os.read(descriptor, min(1024 * 1024, entry.size_bytes - consumed + 1))
                if not chunk:
                    break
                consumed += len(chunk)
                if consumed > entry.size_bytes:
                    _fail("snapshot: object_grew_while_reading")
                chunks.append(chunk)
            after = os.fstat(descriptor)
            if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ):
                _fail("snapshot: object_changed_while_reading")
        finally:
            os.close(descriptor)
    except (OSError, ValueError) as exc:
        if isinstance(exc, ResearchDataCertificationError):
            raise
        raise ResearchDataCertificationError("snapshot: unsafe_or_unreadable_object") from exc
    content = b"".join(chunks)
    if hashlib.sha256(content).hexdigest() != entry.content_hash:
        _fail("snapshot: object_content_hash_mismatch")
    return content


def _raw_day(value, label, *, optional=False):
    if value is None or pd.isna(value) or value == "":
        if optional:
            return None
        _fail(f"{label}: missing_date")
    text = str(value)
    if re.fullmatch(r"[0-9]{8}", text):
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    return _day(text, label).isoformat()


def _verify_parquet_metadata(parquet_file, frame, entry):
    """Admit only structural metadata and provider rows reconciled with certified values."""
    metadata = parquet_file.schema_arrow.metadata or {}
    # Arrow reconstructs its schema from ARROW:schema and can hide other footer
    # values. Both physically readable metadata representations must agree.
    expected_footer = dict(metadata)
    expected_footer[b"ARROW:schema"] = base64.b64encode(
        parquet_file.schema_arrow.serialize().to_pybytes()
    )
    if parquet_file.metadata.metadata != expected_footer:
        _fail("snapshot: parquet_footer_differs_from_verified_arrow_schema")
    body_key = b"quantfactory.tushare.response-body.v1"
    info_key = b"quantfactory.tushare.response-info.v1"
    if set(metadata) - {b"pandas", body_key, info_key}:
        _fail("snapshot: unsupported_custom_parquet_metadata")
    if any(field.metadata for field in parquet_file.schema_arrow):
        _fail("snapshot: unsupported_parquet_field_metadata")
    if b"pandas" in metadata:

        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    _fail("snapshot: duplicate_pandas_metadata_key")
                result[key] = value
            return result

        try:
            pandas_info = json.loads(metadata[b"pandas"], object_pairs_hook=unique_object)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ResearchDataCertificationError("snapshot: malformed_pandas_metadata") from exc
        standard_keys = {"index_columns", "column_indexes", "columns", "creator", "pandas_version"}
        # PyArrow versions that preserve DataFrame.attrs include this standard key.
        if isinstance(pandas_info, Mapping) and "attributes" in pandas_info:
            standard_keys.add("attributes")
            if pandas_info["attributes"] != {}:
                _fail("snapshot: uncertified_pandas_attributes")
        _exact(
            pandas_info,
            standard_keys,
            "snapshot.pandas_metadata",
        )
        creator = _exact(pandas_info["creator"], {"library", "version"}, "snapshot.pandas_creator")
        if creator["library"] != "pyarrow" or any(
            not isinstance(version, str) or re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) is None
            for version in (creator["version"], pandas_info["pandas_version"])
        ):
            _fail("snapshot: unsupported_pandas_creator_or_version")
        if pandas_info["index_columns"] != [] or pandas_info["column_indexes"] != []:
            _fail("snapshot: parquet_index_metadata_outside_certified_columns")
        columns = _rows(
            pandas_info["columns"],
            {"name", "field_name", "pandas_type", "numpy_type", "metadata"},
            "snapshot.pandas_columns",
        )
        expected_columns = json.loads(
            pa.Table.from_pandas(frame, preserve_index=False).schema.metadata[b"pandas"]
        )["columns"]
        if columns != expected_columns or any(column["metadata"] is not None for column in columns):
            _fail("snapshot: unverified_pandas_column_metadata")
    body, info = metadata.get(body_key), metadata.get(info_key)
    declared = entry.request.get("provider_response")
    if body is None and info is None and declared is None:
        return
    if body is None or info is None or not isinstance(declared, Mapping):
        _fail("snapshot: provider_response_metadata_not_manifest_bound")
    try:
        # Reuse the publisher's exact metadata schema, request binding and row equality.
        _verify_provider_response_metadata(parquet_file, request=entry.request)
    except SnapshotIntegrityError as exc:
        raise ResearchDataCertificationError(
            "snapshot: invalid_provider_response_metadata"
        ) from exc
    from src.data_layer.staged_ingest import StagedIngestError, _parse_tushare_response_body

    try:
        original = _parse_tushare_response_body(body)
        payload = json.loads(body)
        if set(payload) - {"request_id", "code", "msg", "data"} or payload.get("msg") not in (
            None,
            "",
        ):
            _fail("snapshot: unsupported_provider_response_metadata")
        request_id = payload.get("request_id")
        if request_id is not None and (
            not isinstance(request_id, str) or re.fullmatch(r"[A-Za-z0-9_-]+", request_id) is None
        ):
            _fail("snapshot: unsupported_provider_request_id_metadata")
        data = payload["data"]
        if set(data) - {"fields", "items", "has_more"} or data.get("has_more", False) is not False:
            _fail("snapshot: provider_response_extra_or_incomplete_data")
        pd.testing.assert_frame_equal(original, frame, check_dtype=False, check_exact=True)
    except ResearchDataCertificationError:
        raise
    except (StagedIngestError, ValueError, TypeError, AssertionError, KeyError) as exc:
        raise ResearchDataCertificationError(
            "snapshot: provider_response_fields_or_values_not_certified"
        ) from exc


def _assert_snapshot_inventory(roots, manifest):
    expected_files = {entry.object_key for entry in manifest.entries}
    actual_files = set()
    for root_id, root in roots.items():
        pending = [root]
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as children:
                    for child in children:
                        if child.is_symlink():
                            _fail("snapshot: inventory_contains_symlink")
                        if child.is_dir(follow_symlinks=False):
                            pending.append(Path(child.path))
                        elif child.is_file(follow_symlinks=False):
                            actual_files.add(
                                (root_id, Path(child.path).relative_to(root).as_posix())
                            )
                        else:
                            _fail("snapshot: inventory_contains_nonregular_object")
            except OSError as exc:
                raise ResearchDataCertificationError("snapshot: inventory_unreadable") from exc
    if actual_files != expected_files:
        _fail("snapshot: physical_inventory_differs_from_manifest")


def _verify_physical_snapshot(scope, facts, manifest, roots):
    if not isinstance(roots, Mapping) or set(roots) != {"raw", "qlib"}:
        _fail("snapshot: manifest_verified_raw_and_qlib_roots_required")
    roots = {key: Path(value).absolute() for key, value in roots.items()}
    for root in roots.values():
        assert_trusted_creation_boundary(root, label="certified snapshot root")
    _assert_snapshot_inventory(roots, manifest)
    raw_tables, physical = {}, {}
    allowed_tables = {
        "daily",
        "trade_cal",
        "stock_basic",
        "index_weight",
        "suspend_d",
        "dividend",
        "index_daily",
        "adj_factor",
        "daily_basic",
        "stk_limit",
    }
    for entry in manifest.entries:
        if (
            entry.root_id == "qlib"
            and entry.relative_path not in {"calendars/day.txt", "instruments/all.txt"}
            and _FEATURE.fullmatch(entry.relative_path) is None
        ):
            _fail("snapshot: unsupported_qlib_object_exposes_uncertified_scope")
        content = _read_snapshot_object(roots[entry.root_id], entry)
        physical[entry.object_key] = content
        if entry.root_id == "raw":
            table = entry.source.removeprefix("tushare.")
            if entry.source != f"tushare.{table}" or table not in allowed_tables:
                _fail("snapshot: unsupported_raw_source")
            try:
                parquet_file = pq.ParquetFile(io.BytesIO(content))
                # Metadata must not alter the frame used to validate that same metadata.
                frame = parquet_file.read().to_pandas(ignore_metadata=True)
            except Exception as exc:
                raise ResearchDataCertificationError("snapshot: unreadable_raw_parquet") from exc
            _verify_parquet_metadata(parquet_file, frame, entry)
            if len(frame) != entry.row_count:
                _fail("snapshot: raw_row_count_mismatch")
            raw_tables.setdefault(table, []).append(frame)
    required = {
        "daily",
        "trade_cal",
        "stock_basic",
        "index_weight",
        "suspend_d",
        "dividend",
        "index_daily",
    }
    if not required.issubset(raw_tables):
        _fail(
            "snapshot: raw_market_fact_sources_missing:"
            + ",".join(sorted(required - set(raw_tables)))
        )
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in raw_tables.items()}
    declared_fields = {field.removeprefix("$") for field in scope["fields"]}
    daily_fields = declared_fields & {
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "amount",
        "volume",
    }
    daily_columns = {"vol" if name == "volume" else name for name in daily_fields}
    basic_fields = declared_fields & {
        "turnover_rate",
        "turnover_rate_f",
        "volume_ratio",
        "pe",
        "pe_ttm",
        "pb",
        "ps",
        "ps_ttm",
        "dv_ratio",
        "total_mv",
        "circ_mv",
    }
    supported_columns = {
        "daily": {"ts_code", "trade_date"} | daily_columns,
        "trade_cal": {"exchange", "cal_date", "is_open"},
        "stock_basic": {"ts_code", "list_date", "delist_date"},
        "index_weight": {"index_code", "con_code", "trade_date", "weight"},
        "suspend_d": {"ts_code", "trade_date", "suspend_type"},
        "dividend": {"ts_code", "ex_date", "div_proc", "ann_date"},
        "index_daily": {"ts_code", "trade_date", "close"},
        "daily_basic": {"ts_code", "trade_date"} | basic_fields,
        "adj_factor": {"ts_code", "trade_date", "adj_factor"},
        "stk_limit": {"ts_code", "trade_date", "up_limit", "down_limit"},
    }
    if "suspend_timing" in tables["suspend_d"].columns:
        # An empty provider field conveys no extra market fact. Intraday
        # suspension intervals have no corresponding signed v1/v2 fact schema.
        for value in tables["suspend_d"]["suspend_timing"]:
            if value is None or (isinstance(value, (float, np.floating)) and math.isnan(value)):
                continue
            if not isinstance(value, str) or value != "":
                _fail("snapshot: uncertified_intraday_suspension_timing")
        supported_columns["suspend_d"].add("suspend_timing")
    if "daily_corporate_actions.v2" in facts:
        from .corporate_action_evidence import DIVIDEND_COLUMNS

        supported_columns["dividend"] = set(DIVIDEND_COLUMNS)
        if not {"close", "pre_close"}.issubset(declared_fields) or not declared_fields.intersection(
            {"factor", "adj_factor"}
        ):
            _fail("corporate_actions: certified_close_pre_close_and_factor_fields_required")
    for name, frame in tables.items():
        if set(frame.columns) != supported_columns[name] or frame.columns.duplicated().any():
            _fail(f"snapshot: unsupported_or_uncertified_raw_columns:{name}")
    if "adj_factor" in tables and not declared_fields.intersection({"factor", "adj_factor"}):
        _fail("snapshot: adjustment_factor_not_covered_by_signed_field_journal")
    if "stk_limit" in tables and not {"up_limit", "down_limit"}.issubset(declared_fields):
        _fail("snapshot: limit_prices_not_covered_by_signed_field_journal")
    sessions = sorted(scope["session_cutoffs"])
    calendar_payload = ("\n".join(sessions) + "\n").encode()
    if physical.get(("qlib", "calendars/day.txt")) != calendar_payload:
        _fail("snapshot: calendar_bytes_do_not_match_signed_open_sessions")
    calendar = tables["trade_cal"]
    if not {"exchange", "cal_date", "is_open"}.issubset(calendar.columns):
        _fail("snapshot: unsupported_trade_calendar_schema")
    raw_calendar = {}
    for row in calendar.to_dict("records"):
        if row["exchange"] != "SSE":
            _fail("snapshot: unsupported_calendar_exchange")
        day = _raw_day(row["cal_date"], "trade_cal.cal_date")
        if day in raw_calendar or row["is_open"] not in (0, 1):
            _fail("snapshot: duplicate_or_unknown_calendar_state")
        raw_calendar[day] = bool(row["is_open"])
    declared_calendar = {
        row["date"]: row["is_open"] for row in facts["daily_completeness.v1"]["calendar"]
    }
    if raw_calendar != declared_calendar:
        _fail("snapshot: raw_calendar_conflicts_with_signed_facts")
    observations = {
        (row["date"], row["security"], row["field"]): row["value"]
        for row in facts["daily_completeness.v1"]["observations"]
    }
    feature_keys = {
        (f"{match.group(1)}.{match.group(2).upper()}", f"${match.group(3).lower()}")
        for entry in manifest.entries
        if entry.root_id == "qlib" and (match := _FEATURE.fullmatch(entry.relative_path))
    }
    expected_feature_keys = {
        (code, field)
        for code in scope["securities"]
        for field in scope["fields"]
        if any(observations[(day, code, field)] is not None for day in sessions)
    }
    if feature_keys != expected_feature_keys:
        _fail("snapshot: missing_or_extra_security_field_features")
    for entry in manifest.entries:
        match = _FEATURE.fullmatch(entry.relative_path) if entry.root_id == "qlib" else None
        if match is None:
            continue
        code, field = f"{match.group(1)}.{match.group(2).upper()}", f"${match.group(3).lower()}"
        values = [observations[(day, code, field)] for day in sessions]
        populated = [index for index, value in enumerate(values) if value is not None]
        if not populated:
            _fail("snapshot: feature_object_has_no_signed_values")
        first, last = populated[0], populated[-1]
        array = np.asarray(
            [float("nan") if value is None else value for value in values[first : last + 1]],
            dtype="<f4",
        )
        if np.isinf(array).any():
            _fail("snapshot: feature_value_exceeds_float32")
        expected = struct.pack("<f", first) + array.tobytes()
        if hashlib.sha256(expected).hexdigest() != entry.content_hash:
            _fail("snapshot: feature_value_hash_does_not_match_signed_facts")

    def indexed(name, keys, required_columns):
        frame = tables.get(name)
        if frame is None or not set(required_columns).issubset(frame.columns):
            _fail(f"snapshot: {name}_schema_or_source_missing")
        result = {}
        for raw_row in frame.to_dict("records"):
            row = dict(raw_row)
            for key in keys:
                if key in {"trade_date", "ex_date"}:
                    row[key] = _raw_day(row[key], f"{name}.{key}")
            identity = tuple(row[key] for key in keys)
            if identity in result:
                _fail(f"snapshot: {name}_duplicate_raw_key")
            result[identity] = row
        return result

    daily = indexed("daily", ("trade_date", "ts_code"), {"trade_date", "ts_code", "close"})
    pairs = {(day, code) for day in sessions for code in scope["securities"]}
    if not set(daily).issubset(pairs):
        _fail("snapshot: daily_rows_outside_scope")
    instrument_lines = []
    for code in scope["securities"]:
        observed = sorted(day for day, symbol in daily if symbol == code)
        if observed:
            instrument_lines.append(f"{code}\t{observed[0]}\t{observed[-1]}")
    expected_instruments = ("\n".join(instrument_lines) + "\n").encode()
    if physical.get(("qlib", "instruments/all.txt")) != expected_instruments:
        _fail("snapshot: instrument_inventory_conflicts_with_observed_scope")
    positive = {
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "factor",
        "adj_factor",
        "up_limit",
        "down_limit",
    }
    nonnegative = {
        "volume",
        "amount",
        "turnover_rate",
        "turnover_rate_f",
        "volume_ratio",
        "total_mv",
        "circ_mv",
    }
    for row in daily.values():
        for field in positive.intersection(row):
            if _number(row[field], f"raw_daily.{field}") <= 0:
                _fail("snapshot: nonpositive_raw_price")
        for field in {"vol", "amount"}.intersection(row):
            if _number(row[field], f"raw_daily.{field}") < 0:
                _fail("snapshot: negative_raw_volume_or_amount")
        if {"open", "high", "low", "close"}.issubset(row) and not (
            row["low"]
            <= min(row["open"], row["close"])
            <= max(row["open"], row["close"])
            <= row["high"]
        ):
            _fail("snapshot: inconsistent_raw_ohlc")
    basics = (
        indexed("daily_basic", ("trade_date", "ts_code"), {"trade_date", "ts_code"})
        if "daily_basic" in tables
        else {}
    )
    factors = (
        indexed("adj_factor", ("trade_date", "ts_code"), {"trade_date", "ts_code", "adj_factor"})
        if "adj_factor" in tables
        else {}
    )
    limits = (
        indexed(
            "stk_limit",
            ("trade_date", "ts_code"),
            {"trade_date", "ts_code", "up_limit", "down_limit"},
        )
        if "stk_limit" in tables
        else {}
    )
    if any(not set(table).issubset(pairs) for table in (basics, factors, limits)):
        _fail("snapshot: auxiliary_field_rows_outside_scope")
    for (day, code, field), value in observations.items():
        name = field.removeprefix("$")
        if value is not None and name in positive and value <= 0:
            _fail("snapshot: nonpositive_signed_price_or_factor")
        if value is not None and name in nonnegative and value < 0:
            _fail("snapshot: negative_signed_volume_or_amount")
        key = (day, code)
        if name in {"open", "high", "low", "close", "pre_close", "amount", "volume"}:
            raw_value = daily.get(key, {}).get("vol" if name == "volume" else name)
        elif name in {"factor", "adj_factor"}:
            raw_value = factors.get(key, {}).get("adj_factor")
        elif name in {"up_limit", "down_limit"}:
            raw_value = limits.get(key, {}).get(name)
        elif name in {
            "turnover_rate",
            "turnover_rate_f",
            "volume_ratio",
            "pe",
            "pe_ttm",
            "pb",
            "ps",
            "ps_ttm",
            "dv_ratio",
            "total_mv",
            "circ_mv",
        }:
            raw_value = basics.get(key, {}).get(name)
        else:
            _fail(f"snapshot: unsupported_feature_source_binding:{field}")
        raw_value = (
            None
            if raw_value is None or pd.isna(raw_value)
            else _number(raw_value, "snapshot.raw_field")
        )
        if value != raw_value:
            _fail("snapshot: raw_field_value_does_not_match_signed_facts")
    life = indexed("stock_basic", ("ts_code",), {"ts_code", "list_date", "delist_date"})
    if set(life) != {(code,) for code in scope["securities"]}:
        _fail("snapshot: raw_lifecycle_scope_mismatch")
    for row in facts["security_lifecycle.v1"]:
        raw = life[(row["security"],)]
        if (
            _raw_day(raw["list_date"], "list_date") != row["list_date"]
            or _raw_day(raw["delist_date"], "delist_date", optional=True) != row["delist_date"]
        ):
            _fail("snapshot: raw_lifecycle_conflicts_with_signed_facts")
    weights = indexed(
        "index_weight",
        ("trade_date", "index_code", "con_code"),
        {"trade_date", "index_code", "con_code", "weight"},
    )
    schedules = {}
    for (day, index, code), row in weights.items():
        if (
            index != scope["universe_id"]
            or code not in scope["securities"]
            or day > scope["window"]["end"]
        ):
            _fail("snapshot: raw_index_membership_outside_scope")
        if _number(row["weight"], "index_weight.weight") <= 0:
            _fail("snapshot: nonpositive_index_weight")
        schedules.setdefault(day, {})[code] = row["weight"]
    from src.data_layer.index_universe import index_weight_sum_proof

    if any(not index_weight_sum_proof(values.values())[0] for values in schedules.values()):
        _fail("snapshot: incomplete_index_weight_sum")
    for row in facts["daily_universe.v1"]:
        eligible = [day for day in schedules if day <= row["date"]]
        if not eligible or schedules[max(eligible)] != row["weights"]:
            _fail("snapshot: raw_universe_conflicts_with_signed_facts")
    used_schedule_dates = {max(day for day in schedules if day <= session) for session in sessions}
    if set(schedules) != used_schedule_dates:
        _fail("snapshot: index_weight_rows_not_covered_by_visible_daily_facts")
    suspension = indexed(
        "suspend_d",
        ("trade_date", "ts_code", "suspend_type"),
        {"trade_date", "ts_code", "suspend_type"},
    )
    for day, code, event in suspension:
        if (day, code) not in pairs or event not in {"S", "R"}:
            _fail("snapshot: suspension_event_outside_scope_or_unknown")
    for row in facts["daily_market_state.v1"]:
        key = (row["date"], row["security"])
        events = {event for day, code, event in suspension if (day, code) == key}
        if (
            len(events) > 1
            or events != set(row["suspension_events"])
            or (row["state"] == "SUSPENDED" and (events != {"S"} or key in daily))
            or (row["state"] == "ACTIVE" and ("S" in events or key not in daily))
        ):
            _fail("snapshot: raw_market_state_conflicts_with_signed_facts")
    dividend = tables["dividend"]
    if "daily_corporate_actions.v2" in facts:
        from .corporate_action_evidence import (
            verify_corporate_action_facts,
            verify_corporate_action_market_data,
        )

        verify_corporate_action_market_data(
            scope=scope,
            contract=verify_corporate_action_facts(scope, facts["daily_corporate_actions.v2"]),
            dividend=dividend,
            daily=daily,
            factors=factors,
        )
    else:
        if not {"ts_code", "ex_date"}.issubset(dividend.columns):
            _fail("snapshot: unsupported_dividend_schema")
        if not dividend.empty:
            _fail("snapshot: nonempty_dividend_history_not_supported_by_action_free_verifier")
        for row in dividend.to_dict("records"):
            ex_date = _raw_day(row["ex_date"], "dividend.ex_date", optional=True)
            if row["ts_code"] not in scope["securities"] or ex_date is None:
                _fail("snapshot: unresolved_dividend_event")
            if scope["window"]["start"] <= ex_date <= scope["window"]["end"]:
                _fail("snapshot: action_free_facts_conflict_with_raw_corporate_action")
        for code in scope["securities"]:
            values = [
                row["adj_factor"]
                for (day, symbol), row in sorted(factors.items())
                if symbol == code
            ]
            if values and any(value != values[0] for value in values):
                _fail("snapshot: action_free_scope_contains_factor_change")
    covered_dividend_codes = {
        entry.request.get("params", {}).get("ts_code")
        for entry in manifest.entries
        if entry.source == "tushare.dividend"
    }
    if covered_dividend_codes != set(scope["securities"]):
        _fail("snapshot: dividend_requests_do_not_cover_every_security")
    benchmark = indexed(
        "index_daily", ("trade_date", "ts_code"), {"trade_date", "ts_code", "close"}
    )
    if set(benchmark) != {(day, scope["benchmark_id"]) for day in sessions}:
        _fail("snapshot: raw_benchmark_scope_mismatch")
    for row in facts["daily_benchmark.v1"]:
        if row["close"] != benchmark[(row["date"], row["index_code"])]["close"]:
            _fail("snapshot: raw_benchmark_conflicts_with_signed_facts")
    _assert_snapshot_inventory(roots, manifest)


def verify_research_data_certification(
    request: CertificationRequest | Mapping,
    *,
    evidence_root: str | Path,
    trust_policy: ResearchDataTrustPolicy,
    expected_trust_policy_hash: str,
    expected_protocol_hash: str,
    expected_snapshot_id: str,
    expected_manifest_hash: str,
    snapshot_manifest: DevSnapshotManifest,
    snapshot_roots: Mapping[str, str | Path],
) -> VerifiedResearchDataCertification:
    """Verify every raw-fact category against a pinned scope and trusted source keys.

    ``expected_trust_policy_hash`` must come from a separate, authenticated owner
    approval, not from this request or its evidence files. The verifier rechecks
    actual snapshot bytes through bounded, same-descriptor hash reads, rebuilds
    Qlib bytes, and reconciles the RAW columns and embedded provider responses
    with the signed facts. The snapshot store separately controls publication.
    """
    request = certification_request_from_dict(
        request.to_dict() if isinstance(request, CertificationRequest) else request
    )
    if not isinstance(trust_policy, ResearchDataTrustPolicy):
        _fail("independently_pinned_trust_policy_required")
    policy = trust_policy_from_dict(trust_policy.to_dict())
    if policy.policy_hash != _digest(expected_trust_policy_hash, "expected_trust_policy_hash"):
        _fail("trust_policy: independently_approved_hash_mismatch")
    scope = request.scope
    if policy.protocol_hash != expected_protocol_hash or policy.scope_hash != request.scope_hash:
        _fail("trust_policy: protocol_or_scope_not_independently_approved")
    if (scope["protocol_hash"], scope["snapshot_id"], scope["manifest_hash"]) != (
        expected_protocol_hash,
        expected_snapshot_id,
        expected_manifest_hash,
    ):
        _fail("certification: protocol_or_snapshot_identity_mismatch")
    if (
        not isinstance(snapshot_manifest, DevSnapshotManifest)
        or snapshot_manifest.manifest_hash != expected_manifest_hash
        or snapshot_manifest.snapshot_id != expected_snapshot_id
    ):
        _fail("certification: verified_snapshot_manifest_required")
    if scope["window"] != snapshot_manifest.coverage.to_dict():
        _fail("certification: full_snapshot_window_required")
    features = [
        match
        for entry in snapshot_manifest.entries
        if entry.root_id == "qlib" and (match := _FEATURE.fullmatch(entry.relative_path))
    ]
    codes = {f"{match.group(1)}.{match.group(2).upper()}" for match in features}
    fields = {f"${match.group(3).lower()}" for match in features}
    if codes != set(scope["securities"]) or fields != set(scope["fields"]):
        _fail("certification: full_snapshot_security_and_field_scope_required")
    for entry in snapshot_manifest.entries:
        if entry.root_id != "raw":
            continue
        params = entry.request.get("params", {})
        code = params.get("ts_code") if isinstance(params, Mapping) else None
        if isinstance(code, str) and _SECURITY.fullmatch(code) and code not in codes:
            _fail("certification: raw_security_outside_certified_scope")
    required_kinds = (
        CORPORATE_ACTION_EVIDENCE_KINDS
        if request.verifier_version == CORPORATE_ACTION_VERIFIER_VERSION
        else REQUIRED_EVIDENCE_KINDS
    )
    missing = required_kinds - {item["kind"] for item in request.evidence}
    if missing:
        raise ResearchDataCertificationError(
            *(f"missing_raw_evidence:{kind}" for kind in sorted(missing))
        )
    root = Path(evidence_root).absolute()
    try:
        assert_trusted_creation_boundary(root, label="research evidence root")
    except (OSError, ValueError) as exc:
        raise ResearchDataCertificationError("evidence_root: unsafe_directory") from exc
    facts, classes = {}, set()
    for entry in request.evidence:
        fact, evidence_class = _authenticated_facts(
            entry, _read_evidence(root, entry), request, policy
        )
        facts[entry["kind"]] = fact
        classes.add(evidence_class)
    _verify_facts(scope, facts)
    _verify_physical_snapshot(scope, facts, snapshot_manifest, snapshot_roots)
    evidence_class = "SYNTHETIC_TEST_ONLY" if "SYNTHETIC_TEST_ONLY" in classes else "PRODUCTION"
    inventory_hash = _hash(
        [
            {"object_key": entry.object_key, "content_hash": entry.content_hash}
            for entry in snapshot_manifest.entries
        ]
    )
    body = {
        "schema_version": 1,
        "verifier_version": request.verifier_version,
        "scope": _plain(scope),
        "request_hash": request.request_hash,
        "trust_policy_hash": policy.policy_hash,
        "snapshot_inventory_hash": inventory_hash,
        "evidence_class": evidence_class,
        "evidence": _plain(request.evidence),
        "checks": {kind: "VERIFIED_SOURCE_FACTS" for kind in sorted(required_kinds)},
        "corporate_action_support": "EXPLICIT_ACTION_FREE_SCOPE_ONLY",
    }
    if request.verifier_version == CORPORATE_ACTION_VERIFIER_VERSION:
        from .corporate_action_evidence import verify_corporate_action_facts

        contract = verify_corporate_action_facts(scope, facts["daily_corporate_actions.v2"])
        body["corporate_action_support"] = contract["support"]
        body["corporate_action_contract"] = contract
        body["corporate_action_contract_hash"] = _hash(contract)
    digest = _hash(body)
    certificate = object.__new__(VerifiedResearchDataCertification)
    values = {
        **{
            name: scope[name]
            for name in (
                "protocol_hash",
                "snapshot_id",
                "manifest_hash",
                "universe_id",
                "benchmark_id",
                "benchmark_return_basis",
            )
        },
        "window": DateWindow(**scope["window"]),
        "securities": tuple(scope["securities"]),
        "fields": tuple(scope["fields"]),
        "scope_hash": request.scope_hash,
        "certificate_hash": digest,
        "trust_policy_hash": policy.policy_hash,
        "snapshot_inventory_hash": inventory_hash,
        "evidence_class": evidence_class,
        "verifier_version": request.verifier_version,
        "_body": _freeze(body),
        "_signature": hmac.new(_TOKEN_SECRET, digest.encode(), hashlib.sha256).hexdigest(),
    }
    for name, value in values.items():
        object.__setattr__(certificate, name, value)
    assert_verified_research_data_certification(certificate)
    return certificate
