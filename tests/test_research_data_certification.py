"""Synthetic raw facts exercise engineering contracts, never production certification."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.data_access.snapshot import DevSnapshotManifest, DevSnapshotManifestEntry
from src.data_access.types import DateWindow
from src.research_certification import (
    REQUIRED_EVIDENCE_KINDS,
    VERIFIER_VERSION,
    ResearchDataCertificationError,
    VerifiedResearchDataCertification,
    assert_verified_research_data_certification,
    certification_request_from_dict,
    trust_policy_from_dict,
    verify_research_data_certification,
)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def synthetic_certification_fixture(tmp_path: Path) -> dict:
    """A tiny entirely invented source/archive with explicit decision cutoffs."""
    days = ["2024-01-02", "2024-01-03"]
    code = "000001.SZ"
    window = DateWindow(days[0], days[-1])
    cutoffs = {day: f"{day}T15:00:00+08:00" for day in days}
    raw, qlib, evidence = (tmp_path / name for name in ("raw", "qlib", "evidence"))
    for path in (raw, qlib, evidence):
        path.mkdir(parents=True)
    entries = []

    def add(root, relative, payload, source, rows, request=None):
        path = {"raw": raw, "qlib": qlib}[root] / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        entries.append(
            DevSnapshotManifestEntry(
                root_id=root,
                relative_path=relative,
                content_hash=hashlib.sha256(payload).hexdigest(),
                size_bytes=len(payload),
                row_count=rows,
                schema_hash=None,
                source=source,
                event_time=window,
                available_at=cutoffs[days[-1]],
                fetched_at=cutoffs[days[-1]],
                as_of=days[-1],
                request=request or {},
            )
        )

    tables = {
        "daily": pd.DataFrame(
            {"ts_code": [code] * 2, "trade_date": ["20240102", "20240103"], "close": [10.0, 11.0]}
        ),
        "trade_cal": pd.DataFrame(
            {"exchange": ["SSE"] * 2, "cal_date": ["20240102", "20240103"], "is_open": [1, 1]}
        ),
        "stock_basic": pd.DataFrame(
            {"ts_code": [code], "list_date": ["20200101"], "delist_date": [""]}
        ),
        "index_weight": pd.DataFrame(
            {
                "index_code": ["000300.SH"] * 2,
                "con_code": [code] * 2,
                "trade_date": ["20240102", "20240103"],
                "weight": [100.0, 100.0],
            }
        ),
        "suspend_d": pd.DataFrame(columns=["ts_code", "trade_date", "suspend_type"]),
        "dividend": pd.DataFrame(columns=["ts_code", "ex_date", "div_proc", "ann_date"]),
        "index_daily": pd.DataFrame(
            {
                "ts_code": ["000300.SH"] * 2,
                "trade_date": ["20240102", "20240103"],
                "close": [3000.0, 3001.0],
            }
        ),
    }
    for name, frame in tables.items():
        add(
            "raw",
            f"{name}/part.parquet",
            frame.to_parquet(index=False),
            f"tushare.{name}",
            len(frame),
            {"endpoint": name, "params": {"ts_code": code} if name == "dividend" else {}},
        )
    add("qlib", "calendars/day.txt", ("\n".join(days) + "\n").encode(), "qlib.convert", 2)
    add(
        "qlib",
        "instruments/all.txt",
        f"{code}\t{days[0]}\t{days[-1]}\n".encode(),
        "qlib.convert",
        1,
    )
    add(
        "qlib",
        "features/000001.sz/close.day.bin",
        struct.pack("<3f", 0.0, 10.0, 11.0),
        "qlib.convert",
        2,
    )
    manifest = DevSnapshotManifest(
        snapshot_id="synthetic-certification-fixture",
        created_at=cutoffs[days[-1]],
        coverage=window,
        max_event_date=days[-1],
        entries=tuple(entries),
        audit_event_hash="a" * 64,
    )
    scope = {
        "protocol_hash": "b" * 64,
        "snapshot_id": manifest.snapshot_id,
        "manifest_hash": manifest.manifest_hash,
        "window": window.to_dict(),
        "securities": [code],
        "fields": ["$close"],
        "universe_id": "000300.SH",
        "benchmark_id": "000300.SH",
        "benchmark_return_basis": "PRICE_INDEX",
        "session_cutoffs": cutoffs,
    }
    facts = {
        "availability_revision_journal.v1": [
            {
                "date": day,
                "security": code,
                "field": "$close",
                "revisions": [{"revision": 0, "published_at": cutoffs[day], "value": 10.0 + i}],
            }
            for i, day in enumerate(days)
        ],
        "security_lifecycle.v1": [
            {
                "security": code,
                "list_date": "2020-01-01",
                "list_available_at": "2019-12-31T09:00:00+08:00",
                "delist_date": None,
                "delist_available_at": None,
            }
        ],
        "daily_universe.v1": [
            {"date": day, "members": [code], "weights": {code: 100.0}, "available_at": cutoffs[day]}
            for day in days
        ],
        "daily_market_state.v1": [
            {
                "date": day,
                "security": code,
                "state": "ACTIVE",
                "suspension_events": [],
                "available_at": cutoffs[day],
            }
            for day in days
        ],
        "daily_corporate_actions.v1": [
            {"date": day, "security": code, "events": [], "available_at": cutoffs[day]}
            for day in days
        ],
        "daily_benchmark.v1": [
            {
                "date": day,
                "index_code": "000300.SH",
                "return_basis": "PRICE_INDEX",
                "close": 3000.0 + i,
                "available_at": cutoffs[day],
            }
            for i, day in enumerate(days)
        ],
        "daily_completeness.v1": {
            "calendar": [{"date": day, "is_open": True} for day in days],
            "observations": [
                {"date": day, "security": code, "field": "$close", "value": 10.0 + i}
                for i, day in enumerate(days)
            ],
        },
    }
    private_key = Ed25519PrivateKey.from_private_bytes(b"\x01" * 32)
    public = private_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    policy_payload = {
        "schema_version": 1,
        "protocol_hash": scope["protocol_hash"],
        "scope_hash": hashlib.sha256(canonical(scope)).hexdigest(),
        "sources": [
            {
                "source_id": "synthetic-test-source",
                "public_key": base64.b64encode(public).decode(),
                "evidence_class": "SYNTHETIC_TEST_ONLY",
                "kinds": sorted(REQUIRED_EVIDENCE_KINDS),
            }
        ],
    }
    bundle = {
        "scope": scope,
        "facts": facts,
        "private_key": private_key,
        "policy_payload": policy_payload,
        "manifest": manifest,
        "roots": {"raw": raw, "qlib": qlib},
        "evidence_root": evidence,
    }
    refresh_evidence(bundle)
    return bundle


def refresh_evidence(bundle):
    entries = []
    scope_hash = hashlib.sha256(canonical(bundle["scope"])).hexdigest()
    for kind, facts in sorted(bundle["facts"].items()):
        body = {
            "schema_version": 1,
            "kind": kind,
            "source_id": "synthetic-test-source",
            "scope_hash": scope_hash,
            "evidence_class": "SYNTHETIC_TEST_ONLY",
            "facts": facts,
        }
        payload = canonical(
            {
                "body": body,
                "signature": base64.b64encode(bundle["private_key"].sign(canonical(body))).decode(),
            }
        )
        relative = kind + ".json"
        (bundle["evidence_root"] / relative).write_bytes(payload)
        entries.append(
            {"kind": kind, "relative_path": relative, "sha256": hashlib.sha256(payload).hexdigest()}
        )
    bundle["request"] = {
        "schema_version": 1,
        "verifier_version": VERIFIER_VERSION,
        "scope": bundle["scope"],
        "evidence": entries,
    }
    policy = trust_policy_from_dict(bundle["policy_payload"])
    bundle["kwargs"] = {
        "evidence_root": bundle["evidence_root"],
        "trust_policy": policy,
        "expected_trust_policy_hash": policy.policy_hash,
        "expected_protocol_hash": bundle["scope"]["protocol_hash"],
        "expected_snapshot_id": bundle["manifest"].snapshot_id,
        "expected_manifest_hash": bundle["manifest"].manifest_hash,
        "snapshot_manifest": bundle["manifest"],
        "snapshot_roots": bundle["roots"],
    }


def rebind_snapshot_object(bundle, root, relative_path, payload, *, row_count=None, request=None):
    """Simulate a different approved synthetic snapshot, preserving invalid facts."""
    path = bundle["roots"][root] / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    entries = list(bundle["manifest"].entries)
    original = next((entry for entry in entries if entry.object_key == (root, relative_path)), None)
    template = original or next(entry for entry in entries if entry.root_id == root)
    changed = replace(
        template,
        relative_path=relative_path,
        content_hash=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        row_count=template.row_count if row_count is None else row_count,
        request=template.request if request is None else request,
    )
    if original is not None:
        entries.remove(original)
    entries.append(changed)
    bundle["manifest"] = replace(bundle["manifest"], entries=tuple(entries))
    bundle["scope"]["manifest_hash"] = bundle["manifest"].manifest_hash
    bundle["policy_payload"]["scope_hash"] = hashlib.sha256(canonical(bundle["scope"])).hexdigest()
    refresh_evidence(bundle)


def test_signed_consistent_facts_cannot_disagree_with_the_snapshot_values(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    bundle["facts"]["availability_revision_journal.v1"][0]["revisions"][0]["value"] = 99.0
    bundle["facts"]["daily_completeness.v1"]["observations"][0]["value"] = 99.0
    refresh_evidence(bundle)

    with pytest.raises(ResearchDataCertificationError, match="snapshot.*(value|feature|hash)"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_synthetic_certificate_is_repeatable_but_never_production(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    first = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    second = verify_research_data_certification(bundle["request"], **bundle["kwargs"])

    assert first.certificate_hash == second.certificate_hash
    assert first.to_dict() == second.to_dict()
    assert first.evidence_class == "SYNTHETIC_TEST_ONLY"
    assert first.window == bundle["manifest"].coverage
    assert_verified_research_data_certification(first)
    with pytest.raises(TypeError, match="only be issued"):
        VerifiedResearchDataCertification()
    with pytest.raises(ResearchDataCertificationError, match="required"):
        assert_verified_research_data_certification(first.to_dict())
    object.__setattr__(first, "evidence_class", "PRODUCTION")
    with pytest.raises(ResearchDataCertificationError, match="tampered"):
        assert_verified_research_data_certification(first)


def test_empty_provider_suspension_timing_column_adds_no_uncertified_information(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    frame = pd.DataFrame(columns=["ts_code", "trade_date", "suspend_timing", "suspend_type"])
    rebind_snapshot_object(
        bundle, "raw", "suspend_d/part.parquet", frame.to_parquet(index=False), row_count=0
    )
    certificate = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    assert certificate.evidence_class == "SYNTHETIC_TEST_ONLY"


@pytest.mark.parametrize("timing", [None, "", float("nan")])
def test_null_suspension_timing_keeps_the_signed_daily_event_exact(tmp_path, timing):
    bundle = synthetic_certification_fixture(tmp_path)
    bundle["facts"]["daily_market_state.v1"][0]["suspension_events"] = ["R"]
    frame = pd.DataFrame(
        [
            {
                "ts_code": "000001.SZ",
                "trade_date": "20240102",
                "suspend_timing": timing,
                "suspend_type": "R",
            }
        ]
    )
    rebind_snapshot_object(
        bundle, "raw", "suspend_d/part.parquet", frame.to_parquet(index=False), row_count=1
    )
    certificate = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    assert certificate.evidence_class == "SYNTHETIC_TEST_ONLY"


@pytest.mark.parametrize("timing", ["09:30-10:00", "NaN", "null", " ", False, 0])
def test_nonempty_suspension_timing_cannot_escape_daily_source_fact_contract(tmp_path, timing):
    bundle = synthetic_certification_fixture(tmp_path)
    frame = pd.DataFrame(
        [
            {
                "ts_code": "000001.SZ",
                "trade_date": "20240102",
                "suspend_timing": timing,
                "suspend_type": "S",
            }
        ]
    )
    rebind_snapshot_object(
        bundle, "raw", "suspend_d/part.parquet", frame.to_parquet(index=False), row_count=1
    )
    with pytest.raises(ResearchDataCertificationError, match="uncertified_intraday"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


@pytest.mark.parametrize("kind", sorted(REQUIRED_EVIDENCE_KINDS))
def test_missing_raw_fact_category_is_never_a_pass(tmp_path, kind):
    bundle = synthetic_certification_fixture(tmp_path)
    bundle["request"]["evidence"] = [
        row for row in bundle["request"]["evidence"] if row["kind"] != kind
    ]
    with pytest.raises(ResearchDataCertificationError, match="missing_raw_evidence"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


@pytest.mark.parametrize("kind", sorted(REQUIRED_EVIDENCE_KINDS - {"daily_completeness.v1"}))
def test_each_fact_scope_must_be_complete(tmp_path, kind):
    bundle = synthetic_certification_fixture(tmp_path)
    bundle["facts"][kind] = []
    refresh_evidence(bundle)
    with pytest.raises(ResearchDataCertificationError, match="coverage"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_future_availability_cannot_be_hidden_by_a_valid_source_signature(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    bundle["facts"]["availability_revision_journal.v1"][0]["revisions"][0][
        "published_at"
    ] = "2024-01-02T15:00:01+08:00"
    refresh_evidence(bundle)
    with pytest.raises(ResearchDataCertificationError, match="future_available_at"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_missing_revision_and_unknown_corporate_action_remain_blocked(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    bundle["facts"]["availability_revision_journal.v1"][0]["revisions"][0]["revision"] = 1
    refresh_evidence(bundle)
    with pytest.raises(ResearchDataCertificationError, match="missing_or_reordered_revision"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    bundle["facts"]["availability_revision_journal.v1"][0]["revisions"][0]["revision"] = 0
    bundle["facts"]["daily_corporate_actions.v1"][0]["events"] = [{"kind": "UNKNOWN"}]
    refresh_evidence(bundle)
    with pytest.raises(
        ResearchDataCertificationError, match="event_accounting_evidence_not_supported"
    ):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_source_key_cannot_be_self_replaced_or_reclassified(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    pinned = bundle["kwargs"]["expected_trust_policy_hash"]
    modified = copy.deepcopy(bundle["policy_payload"])
    modified["sources"][0]["evidence_class"] = "PRODUCTION"
    bundle["kwargs"]["trust_policy"] = trust_policy_from_dict(modified)
    assert bundle["kwargs"]["expected_trust_policy_hash"] == pinned
    with pytest.raises(ResearchDataCertificationError, match="approved_hash_mismatch"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_boolean_ready_unknown_kind_and_unversioned_inputs_cannot_certify(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    request = copy.deepcopy(bundle["request"])
    request["ready"] = True
    with pytest.raises(ResearchDataCertificationError, match="unsupported_or_missing_fields"):
        certification_request_from_dict(request)
    request = copy.deepcopy(bundle["request"])
    request["evidence"][0]["kind"] = "owner_says_ready"
    with pytest.raises(ResearchDataCertificationError, match="unsupported_evidence_kind"):
        certification_request_from_dict(request)
    request = copy.deepcopy(bundle["request"])
    request["verifier_version"] = "unknown-v2"
    with pytest.raises(ResearchDataCertificationError, match="unsupported_verifier_version"):
        certification_request_from_dict(request)


def test_evidence_hash_signature_and_path_replacement_are_rejected(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    row = bundle["request"]["evidence"][0]
    path = bundle["evidence_root"] / row["relative_path"]
    original = path.read_bytes()
    path.write_bytes(original + b" ")
    with pytest.raises(ResearchDataCertificationError, match="content_hash_mismatch"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    path.write_bytes(original)
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(original)
    path.unlink()
    path.symlink_to(replacement)
    with pytest.raises(ResearchDataCertificationError, match="unsafe_or_unreadable"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


@pytest.mark.parametrize(
    ("kind", "field", "value", "match"),
    [
        ("daily_benchmark.v1", "close", 9000.0, "raw_benchmark_conflicts"),
        ("daily_universe.v1", "weights", {"000001.SZ": 99.0}, "raw_universe_conflicts"),
        ("daily_market_state.v1", "suspension_events", ["R"], "raw_market_state_conflicts"),
        ("security_lifecycle.v1", "list_date", "2018-01-01", "raw_lifecycle_conflicts"),
    ],
)
def test_signed_nonprice_facts_must_match_actual_snapshot_bytes(
    tmp_path, kind, field, value, match
):
    bundle = synthetic_certification_fixture(tmp_path)
    bundle["facts"][kind][0][field] = value
    refresh_evidence(bundle)
    with pytest.raises(ResearchDataCertificationError, match=match):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


@pytest.mark.parametrize(
    ("relative", "payload", "match"),
    [
        ("calendars/day.txt", b"2024-01-02\n2024-01-03\n2024-01-04\n", "calendar_bytes"),
        ("instruments/all.txt", b"000002.SZ\t2024-01-02\t2024-01-03\n", "instrument_inventory"),
        ("future/private.bin", b"unseen future data", "unsupported_qlib_object"),
    ],
)
def test_qllib_whole_root_cannot_expose_undeclared_objects_or_scope(
    tmp_path, relative, payload, match
):
    bundle = synthetic_certification_fixture(tmp_path)
    rebind_snapshot_object(bundle, "qlib", relative, payload)
    with pytest.raises(ResearchDataCertificationError, match=match):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_uncertified_raw_column_and_raw_corporate_action_are_blocked(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    frame = pd.read_parquet(bundle["roots"]["raw"] / "daily/part.parquet")
    frame["future_pe"] = 999.0
    rebind_snapshot_object(bundle, "raw", "daily/part.parquet", frame.to_parquet(index=False))
    with pytest.raises(ResearchDataCertificationError, match="uncertified_raw_columns"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])

    other = synthetic_certification_fixture(tmp_path / "corporate")
    event = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "ex_date": ["20240102"],
            "div_proc": ["实施"],
            "ann_date": ["20240101"],
        }
    )
    rebind_snapshot_object(
        other, "raw", "dividend/part.parquet", event.to_parquet(index=False), row_count=1
    )
    with pytest.raises(ResearchDataCertificationError, match="nonempty_dividend_history"):
        verify_research_data_certification(other["request"], **other["kwargs"])


def test_numerically_consistent_negative_price_is_still_blocked(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    bundle["facts"]["availability_revision_journal.v1"][0]["revisions"][0]["value"] = -10.0
    bundle["facts"]["daily_completeness.v1"]["observations"][0]["value"] = -10.0
    raw = pd.read_parquet(bundle["roots"]["raw"] / "daily/part.parquet")
    raw.loc[0, "close"] = -10.0
    rebind_snapshot_object(bundle, "raw", "daily/part.parquet", raw.to_parquet(index=False))
    rebind_snapshot_object(
        bundle, "qlib", "features/000001.sz/close.day.bin", struct.pack("<3f", 0.0, -10.0, 11.0)
    )
    with pytest.raises(ResearchDataCertificationError, match="nonpositive_raw_price"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_snapshot_file_replacement_after_manifest_is_checked_again(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    (bundle["roots"]["qlib"] / "features/000001.sz/close.day.bin").write_bytes(
        struct.pack("<3f", 0.0, 99.0, 11.0)
    )
    with pytest.raises(ResearchDataCertificationError, match="object_content_hash_mismatch"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


@pytest.mark.parametrize("event", ["list", "delist"])
def test_lifecycle_metadata_unavailable_throughout_scope_is_rejected(tmp_path, event):
    bundle = synthetic_certification_fixture(tmp_path)
    life = bundle["facts"]["security_lifecycle.v1"][0]
    life[f"{event}_date"] = "2025-01-01"
    life[f"{event}_available_at"] = "2024-12-31T15:00:00+08:00"
    raw = pd.read_parquet(bundle["roots"]["raw"] / "stock_basic/part.parquet")
    raw.loc[0, f"{event}_date"] = "20250101"
    rebind_snapshot_object(bundle, "raw", "stock_basic/part.parquet", raw.to_parquet(index=False))

    with pytest.raises(
        ResearchDataCertificationError, match=f"{event}_available_at.*future_available_at"
    ):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_unmanifested_file_cannot_hide_below_the_full_qlib_root(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    (bundle["roots"]["qlib"] / "unregistered-future-data.txt").write_text(
        "hidden future observation"
    )
    with pytest.raises(ResearchDataCertificationError, match="inventory"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_parquet_metadata_cannot_hide_an_unverified_provider_response(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    frame = pd.read_parquet(bundle["roots"]["raw"] / "daily/part.parquet")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"quantfactory.tushare.response-body.v1"] = canonical(
        {
            "code": 0,
            "data": {"fields": ["future_price"], "items": [[9999.0]]},
        }
    )
    sink = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), sink)
    rebind_snapshot_object(bundle, "raw", "daily/part.parquet", sink.getvalue().to_pybytes())

    with pytest.raises(ResearchDataCertificationError, match="metadata|provider_response"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_cutoff_session_date_uses_the_sse_market_timezone(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    payload = copy.deepcopy(bundle["request"])
    payload["scope"]["session_cutoffs"]["2024-01-02"] = "2024-01-02T23:59:00-12:00"
    with pytest.raises(ResearchDataCertificationError, match="cutoff_outside"):
        certification_request_from_dict(payload)
    payload["scope"]["session_cutoffs"]["2024-01-02"] = "2024-01-02T07:00:00+00:00"
    assert (
        certification_request_from_dict(payload).scope["session_cutoffs"]["2024-01-02"]
        == "2024-01-02T07:00:00+00:00"
    )


def _write_provider_metadata(bundle, mutation=None):
    frame = pd.read_parquet(bundle["roots"]["raw"] / "daily/part.parquet")
    payload = {
        "request_id": "synthetic-request-1",
        "code": 0,
        "msg": "",
        "data": {"fields": list(frame.columns), "items": frame.values.tolist()},
    }
    if mutation == "field":
        payload["data"]["fields"].append("future_close")
        for row in payload["data"]["items"]:
            row.append(999.0)
    elif mutation == "row":
        payload["data"]["items"].append(["000001.SZ", "20250101", 999.0])
    elif mutation == "value":
        payload["data"]["items"][0][-1] = 999.0
    elif mutation == "request_id":
        payload["request_id"] = {"future_returns": [99, 100]}
    elif mutation == "data_extra":
        payload["data"]["future_returns"] = [99, 100]
    body = canonical(payload)
    request = {"endpoint": "daily", "params": {}}
    info = {
        "format": "tushare-http-json-body-v1",
        "storage": "parquet_arrow_schema_metadata",
        "metadata_key": "quantfactory.tushare.response-body.v1",
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "body_size": len(body),
        "http_status": 200,
        "content_type": "application/json",
        "request_hash": hashlib.sha256(canonical(request)).hexdigest(),
    }
    if mutation == "info_extra":
        info["future_returns"] = [99, 100]
    elif mutation == "request_hash":
        info["request_hash"] = "f" * 64
    request["provider_response"] = info
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"quantfactory.tushare.response-body.v1"] = body
    metadata[b"quantfactory.tushare.response-info.v1"] = canonical(info)
    sink = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), sink)
    rebind_snapshot_object(
        bundle,
        "raw",
        "daily/part.parquet",
        sink.getvalue().to_pybytes(),
        request=request,
    )


def test_manifest_bound_provider_metadata_matches_all_certified_values(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    _write_provider_metadata(bundle)
    certificate = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    assert certificate.evidence_class == "SYNTHETIC_TEST_ONLY"


@pytest.mark.parametrize(
    "mutation", ["field", "row", "value", "request_id", "data_extra", "info_extra", "request_hash"]
)
def test_even_manifest_bound_provider_metadata_cannot_expose_uncertified_data(tmp_path, mutation):
    bundle = synthetic_certification_fixture(tmp_path)
    _write_provider_metadata(bundle, mutation)
    with pytest.raises(ResearchDataCertificationError, match="provider_response|request_id"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


@pytest.mark.parametrize(
    "mutation",
    ["attributes", "creator", "creator_version", "pandas_version", "dtype", "field", "duplicate"],
)
def test_structural_parquet_metadata_cannot_hide_uncertified_values(tmp_path, mutation):
    bundle = synthetic_certification_fixture(tmp_path)
    frame = pd.read_parquet(bundle["roots"]["raw"] / "daily/part.parquet")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    pandas_info = json.loads(metadata[b"pandas"])
    if mutation == "attributes":
        pandas_info["attributes"] = {"future_returns": [99, 100]}
    elif mutation == "creator":
        pandas_info["creator"] = {"future_returns": [99, 100]}
    elif mutation == "creator_version":
        pandas_info["creator"]["version"] = {"future_returns": [99, 100]}
    elif mutation == "pandas_version":
        pandas_info["pandas_version"] = {"future_returns": [99, 100]}
    elif mutation == "dtype":
        pandas_info["columns"][0]["numpy_type"] = "future_returns_99_100"
    elif mutation == "field":
        fields = list(table.schema)
        fields[0] = fields[0].with_metadata({b"future_returns": b"99,100"})
        table = pa.Table.from_arrays(table.columns, schema=pa.schema(fields, metadata=metadata))
    metadata[b"pandas"] = canonical(pandas_info)
    if mutation == "duplicate":
        metadata[b"pandas"] = b'{"creator":{"future_returns":[99,100]},' + metadata[b"pandas"][1:]
    sink = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), sink)
    rebind_snapshot_object(bundle, "raw", "daily/part.parquet", sink.getvalue().to_pybytes())
    with pytest.raises(ResearchDataCertificationError, match="pandas|field_metadata"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_standard_pandas_metadata_without_attributes_is_supported(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    frame = pd.read_parquet(bundle["roots"]["raw"] / "daily/part.parquet")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    pandas_info = json.loads(metadata[b"pandas"])
    pandas_info.pop("attributes", None)
    metadata[b"pandas"] = canonical(pandas_info)
    sink = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), sink)
    rebind_snapshot_object(bundle, "raw", "daily/part.parquet", sink.getvalue().to_pybytes())
    certificate = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    assert certificate.evidence_class == "SYNTHETIC_TEST_ONLY"


@pytest.mark.parametrize("mutation", ["extra", "pandas", "body", "arrow_schema"])
def test_parquet_footer_cannot_hide_values_outside_the_verified_arrow_schema(tmp_path, mutation):
    bundle = synthetic_certification_fixture(tmp_path)
    if mutation == "body":
        _write_provider_metadata(bundle)
    table = pq.read_table(bundle["roots"]["raw"] / "daily/part.parquet")
    if mutation == "extra":
        additional = {b"future_returns_2028": b"[99,100]"}
    elif mutation == "pandas":
        additional = {b"pandas": b'{"future_returns_2028":[99,100]}'}
    elif mutation == "body":
        additional = {b"quantfactory.tushare.response-body.v1": b'{"future_returns":[99,100]}'}
    else:
        additional = {
            b"ARROW:schema": base64.b64encode(
                table.schema.serialize().to_pybytes() + b"future_returns_2028=[99,100]"
            )
        }
    sink = pa.BufferOutputStream()
    with pq.ParquetWriter(sink, table.schema) as writer:
        writer.write_table(table)
        writer.add_key_value_metadata(additional)
    rebind_snapshot_object(bundle, "raw", "daily/part.parquet", sink.getvalue().to_pybytes())
    with pytest.raises(ResearchDataCertificationError, match="footer"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])
