"""Atomic, content-verified publication of immutable DEV data snapshots.

This module is the filesystem publication slice of M1.  It deliberately does
not expose a network client or make the legacy mutable cache publishable by
default.  A future ingest pipeline must first create isolated ``raw`` and
``qlib`` staging roots and provenance for every object.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import struct
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType

import pandas as pd
from pyarrow import parquet

from .audit import AuditDecision, AuditIntegrityError, AuditLedger
from .fs_safety import UnsafeFilesystemBoundary, assert_trusted_directory_ancestors
from .gateway import (
    DataAccessDenied,
    DevSnapshot,
    DevSnapshotAttestation,
    _attest_dev_snapshot,
    _root_identities,
)
from .types import (
    AccessPurpose,
    DataPlane,
    DateWindow,
    RunDataContext,
    is_sha256,
    market_date,
    parse_date,
)

SNAPSHOT_MANIFEST_NAME = "manifest.json"
SNAPSHOT_SCHEMA_VERSION = 1
# A production CSI300 snapshot contains one provenance entry per captured
# response and per Qlib object (currently about 16k entries).  The original
# 64 MiB read cap was smaller than a manifest the same writer could publish,
# making a successfully committed snapshot unreadable.  Keep a finite local
# DoS bound, but apply the same bound on both write and read paths.
MAX_SNAPSHOT_MANIFEST_BYTES = 256 * 1024 * 1024

_SNAPSHOT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
_ROOT_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_DATE_COLUMNS = frozenset(
    {
        "trade_date",
        "cal_date",
        "date",
        "ann_date",
        "f_ann_date",
        "list_date",
        "delist_date",
        "ex_date",
        "record_date",
        "pay_date",
        "end_date",
        "div_listdate",
        "imp_ann_date",
        "base_date",
        "pretrade_date",
    }
)
_RAW_PARQUET_DATE_CONTRACTS: Mapping[
    str,
    tuple[frozenset[str], frozenset[str], frozenset[str]],
] = {
    "tushare.daily": (
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
    ),
    "tushare.adj_factor": (
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
    ),
    "tushare.daily_basic": (
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
    ),
    "tushare.stk_limit": (
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
    ),
    "tushare.suspend_d": (
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
    ),
    "tushare.index_daily": (
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
    ),
    "tushare.index_weight": (
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
        frozenset({"trade_date"}),
    ),
    "tushare.trade_cal": (
        frozenset({"cal_date"}),
        frozenset({"cal_date", "pretrade_date"}),
        frozenset({"cal_date", "pretrade_date"}),
    ),
    "tushare.stock_basic": (
        frozenset({"list_date"}),
        frozenset({"list_date", "delist_date"}),
        frozenset({"list_date", "delist_date"}),
    ),
    "tushare.dividend": (
        frozenset({"ann_date"}),
        frozenset(
            {
                "end_date",
                "ann_date",
                "record_date",
                "ex_date",
                "pay_date",
                "div_listdate",
                "imp_ann_date",
                "base_date",
            }
        ),
        # record/ex/pay/list are operational dates and may legitimately be
        # announced before a locked boundary.  Only announcement/implementation
        # announcement dates participate in the information watermark.
        frozenset({"ann_date", "imp_ann_date"}),
    ),
}
_STAGED_QLIB_TRANSFORM_SOURCE = "quantfactory.qlib-daily-v1"
_PROVIDER_RESPONSE_FORMAT = "tushare-http-json-body-v1"
_PROVIDER_RESPONSE_METADATA_KEY = b"quantfactory.tushare.response-body.v1"
_PROVIDER_RESPONSE_INFO_KEY = b"quantfactory.tushare.response-info.v1"
_PROVIDER_RESPONSE_KEYS = frozenset(
    {
        "format",
        "storage",
        "metadata_key",
        "body_sha256",
        "body_size",
        "http_status",
        "content_type",
        "request_hash",
    }
)
_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "snapshot_id",
        "created_at",
        "coverage",
        "max_event_date",
        "entries",
        "audit_event_hash",
        "manifest_hash",
    }
)
_ENTRY_KEYS = frozenset(
    {
        "root_id",
        "relative_path",
        "content_hash",
        "size_bytes",
        "row_count",
        "schema_hash",
        "source",
        "event_time",
        "available_at",
        "fetched_at",
        "as_of",
        "request",
    }
)


class SnapshotIntegrityError(DataAccessDenied):
    """A snapshot could not be published or verified safely."""


@dataclass(frozen=True, slots=True)
class SnapshotObjectProvenance:
    """Required point-in-time provenance for one staged regular file."""

    root_id: str
    relative_path: str
    source: str
    event_time: DateWindow
    available_at: datetime | str
    fetched_at: datetime | str
    as_of: date | str
    request: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "root_id", _validate_root_id(self.root_id))
        object.__setattr__(self, "relative_path", _validate_relative_path(self.relative_path))
        object.__setattr__(self, "source", _required_text(self.source, "source"))
        if not isinstance(self.event_time, DateWindow):
            raise TypeError("event_time 必须是 DateWindow")
        available_at = _parse_timestamp(self.available_at, "available_at")
        fetched_at = _parse_timestamp(self.fetched_at, "fetched_at")
        as_of = parse_date(self.as_of, "as_of")
        if available_at > fetched_at:
            raise ValueError("available_at 不得晚于 fetched_at")
        if as_of > market_date(fetched_at, "fetched_at"):
            raise ValueError("as_of 不得晚于 fetched_at 的日期")
        if not isinstance(self.request, Mapping):
            raise TypeError("request 必须是 JSON object")
        request = _freeze_json(_normalize_json(dict(self.request), "request"))
        object.__setattr__(self, "available_at", available_at)
        object.__setattr__(self, "fetched_at", fetched_at)
        object.__setattr__(self, "as_of", as_of)
        object.__setattr__(self, "request", request)

    @property
    def object_key(self) -> tuple[str, str]:
        return self.root_id, self.relative_path


@dataclass(frozen=True, slots=True)
class DevSnapshotManifestEntry:
    """Canonical metadata and content digest for one published object."""

    root_id: str
    relative_path: str
    content_hash: str
    size_bytes: int
    row_count: int
    schema_hash: str | None
    source: str
    event_time: DateWindow
    available_at: datetime | str
    fetched_at: datetime | str
    as_of: date | str
    request: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "root_id", _validate_root_id(self.root_id))
        object.__setattr__(self, "relative_path", _validate_relative_path(self.relative_path))
        if not is_sha256(self.content_hash):
            raise ValueError("content_hash 必须是完整 SHA-256")
        for name in ("size_bytes", "row_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} 必须是整数")
            if value < 0:
                raise ValueError(f"{name} 不得为负数")
        if self.schema_hash is not None and not is_sha256(self.schema_hash):
            raise ValueError("schema_hash 必须是完整 SHA-256")
        object.__setattr__(self, "source", _required_text(self.source, "source"))
        if not isinstance(self.event_time, DateWindow):
            raise TypeError("event_time 必须是 DateWindow")
        available_at = _parse_timestamp(self.available_at, "available_at")
        fetched_at = _parse_timestamp(self.fetched_at, "fetched_at")
        as_of = parse_date(self.as_of, "as_of")
        if available_at > fetched_at:
            raise ValueError("available_at 不得晚于 fetched_at")
        if as_of > market_date(fetched_at, "fetched_at"):
            raise ValueError("as_of 不得晚于 fetched_at 的日期")
        if not isinstance(self.request, Mapping):
            raise TypeError("request 必须是 JSON object")
        request = _freeze_json(_normalize_json(dict(self.request), "request"))
        object.__setattr__(self, "available_at", available_at)
        object.__setattr__(self, "fetched_at", fetched_at)
        object.__setattr__(self, "as_of", as_of)
        object.__setattr__(self, "request", request)

    @property
    def object_key(self) -> tuple[str, str]:
        return self.root_id, self.relative_path

    @property
    def information_date(self) -> date:
        """Return the conservative last date whose information is present."""
        return max(
            self.event_time.end,
            market_date(self.available_at, "available_at"),
            market_date(self.fetched_at, "fetched_at"),
            self.as_of,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "root_id": self.root_id,
            "relative_path": self.relative_path,
            "content_hash": self.content_hash,
            "size_bytes": self.size_bytes,
            "row_count": self.row_count,
            "schema_hash": self.schema_hash,
            "source": self.source,
            "event_time": self.event_time.to_dict(),
            "available_at": _timestamp_text(self.available_at),
            "fetched_at": _timestamp_text(self.fetched_at),
            "as_of": self.as_of.isoformat(),
            "request": _thaw_json(self.request),
        }


@dataclass(frozen=True, slots=True)
class DevSnapshotManifest:
    """Self-hashed manifest for one atomically published DEV snapshot."""

    snapshot_id: str
    created_at: datetime | str
    coverage: DateWindow
    max_event_date: date | str
    entries: tuple[DevSnapshotManifestEntry, ...]
    audit_event_hash: str
    schema_version: int = SNAPSHOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "snapshot_id", _validate_snapshot_id(self.snapshot_id))
        created_at = _parse_timestamp(self.created_at, "created_at")
        if not isinstance(self.coverage, DateWindow):
            raise TypeError("coverage 必须是 DateWindow")
        max_event_date = parse_date(self.max_event_date, "max_event_date")
        entries = tuple(self.entries)
        if not entries:
            raise ValueError("DEV snapshot manifest 至少需要一个 entry")
        if any(not isinstance(entry, DevSnapshotManifestEntry) for entry in entries):
            raise TypeError("entries 必须是 DevSnapshotManifestEntry")
        keys = [entry.object_key for entry in entries]
        if len(keys) != len(set(keys)):
            raise ValueError("manifest object path 不得重复")
        if {entry.root_id for entry in entries}.issuperset({"raw", "qlib"}) is False:
            raise ValueError("DEV snapshot 必须同时包含 raw 和 qlib root")
        calendar_entries = [
            entry
            for entry in entries
            if entry.root_id == "qlib" and entry.relative_path == "calendars/day.txt"
        ]
        if len(calendar_entries) != 1:
            raise ValueError("DEV snapshot 必须有且仅有一个 Qlib day calendar")
        # Executable coverage belongs to the market calendar, not to reference
        # metadata such as a security's historical list_date.
        expected_coverage = calendar_entries[0].event_time
        expected_max = max(entry.information_date for entry in entries)
        if self.coverage != expected_coverage:
            raise ValueError("coverage 与 manifest entries 不一致")
        if max_event_date != expected_max:
            raise ValueError("max_event_date 与 manifest entries 不一致")
        if not is_sha256(self.audit_event_hash):
            raise ValueError("audit_event_hash 必须是完整 SHA-256")
        if self.schema_version != SNAPSHOT_SCHEMA_VERSION:
            raise ValueError(f"不支持的 snapshot schema_version: {self.schema_version}")
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "max_event_date", max_event_date)
        object.__setattr__(
            self, "entries", tuple(sorted(entries, key=lambda item: item.object_key))
        )

    @property
    def manifest_hash(self) -> str:
        return hashlib.sha256(_canonical_json(self._body_dict()).encode("utf-8")).hexdigest()

    @property
    def file_count(self) -> int:
        return len(self.entries)

    @property
    def total_bytes(self) -> int:
        return sum(entry.size_bytes for entry in self.entries)

    def coverage_report(self) -> dict[str, object]:
        """Return a deterministic acquisition/derived-object coverage summary.

        The report deliberately exposes unresolved facts without guessing why
        an instrument/date has no row.  Suspension, listing state, provider
        failure, and true missing data remain distinct future M1 datasets.
        """
        raw_entries_by_source: dict[str, list[DevSnapshotManifestEntry]] = {}
        requested_securities: set[str] = set()
        requested_indices: set[str] = set()
        feature_securities: set[str] = set()
        feature_fields: set[str] = set()
        qlib_object_count = 0
        feature_file_count = 0
        calendar_sessions = 0
        instrument_count = 0
        qlib_limit_reference_validation: dict[str, object] | None = None

        for entry in self.entries:
            if entry.root_id == "raw":
                raw_entries_by_source.setdefault(entry.source, []).append(entry)
                continue

            if entry.root_id != "qlib":
                continue
            qlib_object_count += 1
            validation = entry.request.get("limit_reference_validation")
            if isinstance(validation, Mapping):
                normalized_validation = _thaw_json(validation)
                if not isinstance(normalized_validation, dict):
                    raise SnapshotIntegrityError("qlib limit_reference_validation 非法")
                if (
                    qlib_limit_reference_validation is not None
                    and normalized_validation != qlib_limit_reference_validation
                ):
                    raise SnapshotIntegrityError("qlib limit_reference_validation 不一致")
                qlib_limit_reference_validation = normalized_validation
            if entry.relative_path == "calendars/day.txt":
                calendar_sessions = entry.row_count
            elif entry.relative_path == "instruments/all.txt":
                instrument_count = entry.row_count
            else:
                parts = Path(entry.relative_path).parts
                if len(parts) == 3 and parts[0] == "features" and parts[2].endswith(".day.bin"):
                    feature_file_count += 1
                    feature_securities.add(parts[1])
                    feature_fields.add(parts[2][: -len(".day.bin")])

        normalized_sources: dict[str, object] = {}
        for source, source_entries in sorted(raw_entries_by_source.items()):
            source_securities: set[str] = set()
            source_indices: set[str] = set()
            list_statuses: set[str] = set()
            for entry in source_entries:
                params = entry.request.get("params")
                if not isinstance(params, Mapping):
                    continue
                code = params.get("ts_code")
                if isinstance(code, str) and code:
                    if source == "tushare.index_daily":
                        source_indices.add(code)
                        requested_indices.add(code)
                    else:
                        source_securities.add(code)
                        requested_securities.add(code)
                index_code = params.get("index_code")
                if isinstance(index_code, str) and index_code:
                    source_indices.add(index_code)
                    requested_indices.add(index_code)
                list_status = params.get("list_status")
                if isinstance(list_status, str) and list_status:
                    list_statuses.add(list_status)
            source_report = {
                "request_count": len(source_entries),
                "row_count": sum(entry.row_count for entry in source_entries),
                "empty_response_count": sum(entry.row_count == 0 for entry in source_entries),
                "event_coverage": {
                    "start": min(entry.event_time.start for entry in source_entries).isoformat(),
                    "end": max(entry.event_time.end for entry in source_entries).isoformat(),
                },
                "requested_securities": sorted(source_securities),
                "list_statuses": sorted(list_statuses),
            }
            if source_indices:
                source_report["requested_indices"] = sorted(source_indices)
            if source == "tushare.dividend":
                semantics = [entry.request.get("response_semantics") for entry in source_entries]
                if not all(isinstance(item, Mapping) for item in semantics):
                    raise SnapshotIntegrityError("dividend coverage 缺少 response_semantics")
                source_report.update(
                    {
                        "knowledge_coverage": source_report["event_coverage"],
                        "operational_coverage": _semantic_window_union(
                            semantics,
                            "operational_window",
                        ),
                        "reference_coverage": _semantic_window_union(
                            semantics,
                            "reference_window",
                        ),
                        "scope": "provider_documented_all_history_by_ts_code",
                        "completeness": "UNVERIFIED",
                        "truncation": ("INDETERMINATE_NO_DOCUMENTED_CAP_OR_PAGINATION"),
                        "trust": "DEMO_UNVERIFIED",
                        "exact_duplicate_row_count": sum(
                            int(item.get("exact_duplicate_row_count", 0)) for item in semantics
                        ),
                        "exact_duplicate_excess_count": sum(
                            int(item.get("exact_duplicate_excess_count", 0)) for item in semantics
                        ),
                        "exact_duplicate_pattern_count": sum(
                            int(item.get("exact_duplicate_pattern_count", 0)) for item in semantics
                        ),
                        "exact_duplicate_policy": ("PRESERVE_RAW_AND_BLOCK_AMBIGUOUS_CONSUMPTION"),
                    }
                )
            elif source == "tushare.index_daily":
                semantics = [entry.request.get("benchmark_semantics") for entry in source_entries]
                if not all(isinstance(item, Mapping) for item in semantics):
                    raise SnapshotIntegrityError("index_daily coverage 缺少 benchmark_semantics")
                source_report.update(
                    {
                        "value_type": "PROVIDER_INDEX_LEVEL",
                        "return_basis": "UNVERIFIED_PRICE_OR_TOTAL_RETURN",
                        "dividend_treatment": "UNVERIFIED",
                        "historical_availability": "UNVERIFIED",
                        "request_completeness": "UNVERIFIED_NO_DOCUMENTED_ROW_CAP",
                        "trust": "DEMO_UNVERIFIED",
                    }
                )
            elif source == "tushare.suspend_d":
                semantics = [entry.request.get("suspension_semantics") for entry in source_entries]
                if not all(isinstance(item, Mapping) for item in semantics):
                    raise SnapshotIntegrityError("suspend_d coverage 缺少 suspension_semantics")
                source_report.update(
                    {
                        "scope": "PER_SECURITY_DATE_WINDOW",
                        "provider_update_frequency": "IRREGULAR",
                        "request_completeness": "UNVERIFIED_NO_DOCUMENTED_ROW_CAP",
                        "timing_interpretation": "UNINTERPRETED_PROVIDER_TEXT",
                        "trust": "ACCOUNT_CAPABILITY_VERIFIED_COMPLETENESS_UNVERIFIED",
                    }
                )
            elif source == "tushare.stk_limit":
                semantics = [entry.request.get("limit_semantics") for entry in source_entries]
                if not all(isinstance(item, Mapping) for item in semantics):
                    raise SnapshotIntegrityError("stk_limit coverage 缺少 limit_semantics")
                source_report.update(
                    {
                        "up_down_limits_source": "PROVIDER_OBSERVED",
                        "missing_pre_close_count": sum(
                            int(item.get("missing_pre_close_count", 0)) for item in semantics
                        ),
                        "missing_pre_close_policy": (
                            "USE_OFFICIAL_LIMITS_AND_CROSS_CHECK_REFERENCE_WHEN_AVAILABLE"
                        ),
                    }
                )
            normalized_sources[source] = source_report

        return {
            "snapshot_id": self.snapshot_id,
            "manifest_hash": self.manifest_hash,
            "market_coverage": self.coverage.to_dict(),
            "max_information_date": self.max_event_date.isoformat(),
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "captured_response_count": sum(
                len(source_entries) for source_entries in raw_entries_by_source.values()
            ),
            "requested_security_count": len(requested_securities),
            "requested_securities": sorted(requested_securities),
            "requested_index_count": len(requested_indices),
            "requested_indices": sorted(requested_indices),
            "raw_sources": normalized_sources,
            "qlib": {
                "object_count": qlib_object_count,
                "calendar_sessions": calendar_sessions,
                "instrument_count": instrument_count,
                "feature_file_count": feature_file_count,
                "feature_security_count": len(feature_securities),
                "feature_securities": sorted(feature_securities),
                "feature_fields": sorted(feature_fields),
                "limit_reference_validation": qlib_limit_reference_validation,
            },
            "unresolved": [
                "空响应只证明该请求未返回行，不能自行解释为停牌、未上市或数据缺失",
                "单快照不能识别供应商历史修订，需与另一已封存快照比较",
                "完整 PIT 状态、公司行动和基准覆盖仍需后续 M1 数据集",
            ],
        }

    def _body_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id,
            "created_at": _timestamp_text(self.created_at),
            "coverage": self.coverage.to_dict(),
            "max_event_date": self.max_event_date.isoformat(),
            "entries": [entry.to_dict() for entry in self.entries],
            "audit_event_hash": self.audit_event_hash,
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._body_dict(), "manifest_hash": self.manifest_hash}


def _semantic_window_union(
    semantics: Iterable[object],
    field: str,
) -> dict[str, str] | None:
    starts: list[str] = []
    ends: list[str] = []
    for item in semantics:
        if not isinstance(item, Mapping):
            continue
        window = item.get(field)
        if window is None:
            continue
        if not isinstance(window, Mapping):
            raise SnapshotIntegrityError(f"response_semantics.{field} 必须是 window/null")
        start = window.get("start")
        end = window.get("end")
        if not isinstance(start, str) or not isinstance(end, str):
            raise SnapshotIntegrityError(f"response_semantics.{field} 日期无效")
        parsed = DateWindow(start, end)
        starts.append(parsed.start.isoformat())
        ends.append(parsed.end.isoformat())
    return {"start": min(starts), "end": max(ends)} if starts else None


@dataclass(frozen=True, slots=True)
class PublishedDevSnapshot:
    """Verified paths and metadata returned by the immutable store."""

    snapshot_root: Path
    roots: Mapping[str, Path]
    manifest: DevSnapshotManifest
    attestation: DevSnapshotAttestation

    def __post_init__(self) -> None:
        normalized = {key: Path(value) for key, value in self.roots.items()}
        if not isinstance(self.attestation, DevSnapshotAttestation):
            raise TypeError("attestation 必须是 DevSnapshotAttestation")
        object.__setattr__(self, "snapshot_root", Path(self.snapshot_root))
        object.__setattr__(self, "roots", MappingProxyType(normalized))

    @property
    def snapshot(self) -> DevSnapshot:
        return DevSnapshot(
            snapshot_id=self.manifest.snapshot_id,
            max_event_date=self.manifest.max_event_date,
            manifest_hash=self.manifest.manifest_hash,
        )

    @property
    def manifest_hash(self) -> str:
        return self.manifest.manifest_hash

    @property
    def max_event_date(self) -> date:
        return self.manifest.max_event_date


@dataclass(frozen=True, slots=True)
class _SourceFile:
    root_id: str
    root: Path
    relative_path: str
    path: Path
    identity: tuple[int, int, int, int, int, int]

    @property
    def object_key(self) -> tuple[str, str]:
        return self.root_id, self.relative_path


@dataclass(frozen=True, slots=True)
class _Inspection:
    row_count: int
    observed_event_time: DateWindow | None
    schema_hash: str | None


class ImmutableDevSnapshotStore:
    """Publish new snapshot directories exactly once and verify them on load."""

    def __init__(self, root: str | Path, *, audit: AuditLedger) -> None:
        if not isinstance(audit, AuditLedger):
            raise TypeError("audit 必须是 AuditLedger")
        self._audit = audit
        self.root = _prepare_store_root(root)
        root_stat = self.root.stat(follow_symlinks=False)
        self._root_identity = (root_stat.st_dev, root_stat.st_ino)

    @property
    def audit(self) -> AuditLedger:
        """Return the ledger shared with sessions consuming this store."""
        return self._audit

    def assert_can_publish(self, *, context: RunDataContext) -> None:
        """Fail before expensive ingest work when this snapshot cannot be published.

        This is only a preflight check.  :meth:`publish` repeats every check and
        remains authoritative because another process may publish the same ID
        after this method returns.
        """
        try:
            self._validate_publish_context(context)
            self._verify_store_root()
            if _lexists(self.root / context.snapshot_id):
                raise SnapshotIntegrityError("snapshot_id 已发布，不得覆盖")
            self._audit.append(
                context=context,
                action="dev.snapshot.publish.preflight",
                decision=AuditDecision.ALLOW,
                reason="snapshot ID and immutable store preflight passed",
                details={"snapshot_id": context.snapshot_id},
            )
        except SnapshotIntegrityError as exc:
            self._record_denial(context, exc.reason, action="dev.snapshot.publish.preflight")
            raise

    def publish(
        self,
        *,
        context: RunDataContext,
        source_roots: Mapping[str, str | Path],
        provenance: Iterable[SnapshotObjectProvenance],
    ) -> PublishedDevSnapshot:
        """Copy isolated staging roots, seal a manifest, and atomically publish."""
        self._validate_publish_context(context)
        self._verify_store_root()
        snapshot_id = context.snapshot_id
        final = self.root / snapshot_id
        if _lexists(final):
            self._deny(context, "snapshot_id 已发布，不得覆盖")

        start_event = self._audit.append(
            context=context,
            action="dev.snapshot.publish.start",
            decision=AuditDecision.ALLOW,
            reason="immutable DEV snapshot staging authorized",
            details={"snapshot_id": snapshot_id},
        )
        del start_event

        staging: Path | None = None
        try:
            normalized_roots = self._normalize_source_roots(source_roots)
            files = _inventory_source_roots(normalized_roots)
            provenance_by_key = _normalize_provenance(provenance)
            file_keys = {item.object_key for item in files}
            provenance_keys = set(provenance_by_key)
            if file_keys != provenance_keys:
                missing = sorted(file_keys - provenance_keys)
                extra = sorted(provenance_keys - file_keys)
                raise SnapshotIntegrityError(
                    "provenance 必须与 staged objects 一一对应"
                    f" (missing={_preview_keys(missing)}, extra={_preview_keys(extra)})"
                )

            staging = Path(tempfile.mkdtemp(prefix=f".staging-{snapshot_id}-", dir=self.root))
            objects = staging / "objects"
            objects.mkdir(mode=0o700)

            copied: dict[tuple[str, str], tuple[Path, str, int]] = {}
            for source_file in files:
                destination = objects / source_file.root_id / source_file.relative_path
                content_hash, size_bytes = _copy_regular_file(source_file, destination)
                copied[source_file.object_key] = (destination, content_hash, size_bytes)

            _assert_source_inventory_unchanged(normalized_roots, files)
            qlib_calendar = _load_qlib_calendar(objects / "qlib")
            entries: list[DevSnapshotManifestEntry] = []
            for source_file in files:
                item_provenance = provenance_by_key[source_file.object_key]
                destination, content_hash, size_bytes = copied[source_file.object_key]
                destination_stat = destination.stat(follow_symlinks=False)
                staged_file = _SourceFile(
                    root_id=source_file.root_id,
                    root=objects / source_file.root_id,
                    relative_path=source_file.relative_path,
                    path=destination,
                    identity=_stat_identity(destination_stat),
                )
                inspection = _inspect_source_file(
                    staged_file,
                    qlib_calendar,
                    provenance=item_provenance,
                )
                event_time = inspection.observed_event_time or item_provenance.event_time
                if not item_provenance.event_time.contains(event_time):
                    raise SnapshotIntegrityError(
                        f"observed event_time 超出 provenance: "
                        f"{source_file.root_id}/{source_file.relative_path}"
                    )
                entries.append(
                    DevSnapshotManifestEntry(
                        root_id=source_file.root_id,
                        relative_path=source_file.relative_path,
                        content_hash=content_hash,
                        size_bytes=size_bytes,
                        row_count=inspection.row_count,
                        schema_hash=inspection.schema_hash,
                        source=item_provenance.source,
                        event_time=event_time,
                        available_at=item_provenance.available_at,
                        fetched_at=item_provenance.fetched_at,
                        as_of=item_provenance.as_of,
                        request=item_provenance.request,
                    )
                )

            _validate_captured_request_plan(entries)
            _validate_staged_transform_binding(entries)
            raw_market_entries = [
                entry
                for entry in entries
                if entry.root_id == "raw" and entry.source in {"tushare.daily", "tushare.trade_cal"}
            ]
            if not raw_market_entries:
                raise SnapshotIntegrityError("snapshot 缺少权威 daily/trade_cal market coverage")
            raw_market_coverage = DateWindow(
                min(entry.event_time.start for entry in raw_market_entries),
                max(entry.event_time.end for entry in raw_market_entries),
            )
            for entry in entries:
                if entry.root_id == "qlib" and not raw_market_coverage.contains(entry.event_time):
                    raise SnapshotIntegrityError(
                        "qlib event_time 超出 raw authoritative coverage: " f"{entry.relative_path}"
                    )
            calendar_entry = next(
                entry
                for entry in entries
                if entry.root_id == "qlib" and entry.relative_path == "calendars/day.txt"
            )
            coverage = calendar_entry.event_time
            max_event_date = max(entry.information_date for entry in entries)
            content_set_hash = hashlib.sha256(
                _canonical_json([entry.to_dict() for entry in entries]).encode("utf-8")
            ).hexdigest()
            commit_event = self._audit.append(
                context=context,
                action="dev.snapshot.publish.commit",
                decision=AuditDecision.ALLOW,
                reason="atomic DEV snapshot publish authorized",
                details={
                    "snapshot_id": snapshot_id,
                    "file_count": len(entries),
                    "max_event_date": max_event_date.isoformat(),
                    "content_set_hash": content_set_hash,
                },
            )
            manifest = DevSnapshotManifest(
                snapshot_id=snapshot_id,
                created_at=datetime.now(UTC),
                coverage=coverage,
                max_event_date=max_event_date,
                entries=tuple(entries),
                audit_event_hash=commit_event.event_hash,
            )
            _write_manifest(staging / SNAPSHOT_MANIFEST_NAME, manifest)
            _verify_snapshot_tree(staging, manifest, require_read_only=False)
            _fsync_tree_directories(staging)
            _make_tree_read_only(staging)
            verified_root_identities = _verify_snapshot_tree(
                staging,
                manifest,
                require_read_only=True,
            )

            self._verify_store_root()
            try:
                os.rename(staging, final)
            except FileExistsError as exc:
                raise SnapshotIntegrityError("snapshot_id 已被并发发布") from exc
            _fsync_directory(self.root)
            staging = None
            return _published(
                final,
                manifest,
                verified_root_identities=verified_root_identities,
            )
        except SnapshotIntegrityError as exc:
            self._record_denial(context, exc.reason)
            raise
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            denial = SnapshotIntegrityError(f"snapshot 发布失败: {type(exc).__name__}: {exc}")
            self._record_denial(context, denial.reason)
            raise denial from exc
        finally:
            if staging is not None and _lexists(staging):
                try:
                    _remove_private_staging(staging)
                except OSError:
                    # Preserve the security refusal that prevented publication.
                    # A dot-prefixed orphan is never a registered snapshot and
                    # can be removed by an explicit recovery tool later.
                    pass

    def load(
        self,
        *,
        context: RunDataContext,
        window: DateWindow,
        locked_oos_start: date | str | None,
    ) -> PublishedDevSnapshot:
        """Verify metadata boundary first, then hash every published object."""
        self._validate_read_context(context)
        self._verify_store_root()
        if not isinstance(window, DateWindow):
            raise TypeError("window 必须是 DateWindow")
        snapshot_root = self.root / context.snapshot_id
        try:
            # Only the redacted manifest is opened before boundary checks.  No
            # market object or directory enumeration happens before this point.
            manifest_path = _resolve_manifest_metadata_path(self.root, context.snapshot_id)
            manifest = _read_manifest(manifest_path)
            if manifest.snapshot_id != context.snapshot_id:
                raise SnapshotIntegrityError("context snapshot_id 与 manifest 不一致")
            _authorize_manifest_boundary(
                context=context,
                window=window,
                manifest=manifest,
                locked_oos_start=locked_oos_start,
            )
            _verify_publish_audit(self._audit, manifest)
            verified_root_identities = _verify_snapshot_tree(
                snapshot_root,
                manifest,
                require_read_only=True,
            )
            self._audit.append(
                context=context,
                action="dev.snapshot.verify",
                decision=AuditDecision.ALLOW,
                reason="immutable DEV snapshot verified",
                details={
                    "snapshot_id": context.snapshot_id,
                    "manifest_hash": manifest.manifest_hash,
                    "window": window.to_dict(),
                },
            )
            return _published(
                snapshot_root,
                manifest,
                verified_root_identities=verified_root_identities,
            )
        except SnapshotIntegrityError as exc:
            self._record_denial(context, exc.reason, action="dev.snapshot.verify")
            raise
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            denial = SnapshotIntegrityError(f"snapshot 校验失败: {type(exc).__name__}: {exc}")
            self._record_denial(context, denial.reason, action="dev.snapshot.verify")
            raise denial from exc

    def _normalize_source_roots(
        self,
        source_roots: Mapping[str, str | Path],
    ) -> dict[str, Path]:
        if not isinstance(source_roots, Mapping):
            raise TypeError("source_roots 必须是 mapping")
        if set(source_roots) != {"raw", "qlib"}:
            raise SnapshotIntegrityError("M1 垂直切片要求 source_roots 恰为 raw 和 qlib")
        normalized: dict[str, Path] = {}
        for root_id, raw_path in source_roots.items():
            root_id = _validate_root_id(root_id)
            root = _resolve_existing_directory_without_symlinks(raw_path, f"source root {root_id}")
            normalized[root_id] = root
        values = list(normalized.values())
        if (
            values[0] == values[1]
            or _contains(values[0], values[1])
            or _contains(values[1], values[0])
        ):
            raise SnapshotIntegrityError("source roots 不得重叠")
        for source in values:
            if _contains(source, self.root) or _contains(self.root, source):
                raise SnapshotIntegrityError("snapshot store 与 source root 不得相互包含")
        return normalized

    def _verify_store_root(self) -> None:
        _reject_existing_symlink_components(self.root)
        if self.root.is_symlink():
            raise SnapshotIntegrityError("snapshot store 不得是 symlink")
        try:
            resolved = self.root.resolve(strict=True)
            root_stat = resolved.stat(follow_symlinks=False)
        except OSError as exc:
            raise SnapshotIntegrityError("snapshot store 已失效") from exc
        if (
            resolved != self.root
            or not stat.S_ISDIR(root_stat.st_mode)
            or (root_stat.st_dev, root_stat.st_ino) != self._root_identity
        ):
            raise SnapshotIntegrityError("snapshot store 在构造后发生替换")
        _assert_trusted_owner(root_stat, "snapshot store")
        if root_stat.st_mode & 0o022:
            raise SnapshotIntegrityError("snapshot store 不得 group/world writable")
        try:
            assert_trusted_directory_ancestors(resolved, label="snapshot store")
        except UnsafeFilesystemBoundary as exc:
            raise SnapshotIntegrityError(str(exc)) from exc

    @staticmethod
    def _validate_publish_context(context: RunDataContext) -> None:
        if not isinstance(context, RunDataContext):
            raise TypeError("context 必须是 RunDataContext")
        if context.plane is not DataPlane.DEV or context.purpose is not AccessPurpose.INGEST:
            raise SnapshotIntegrityError("snapshot publish 必须使用 DEV/INGEST context")
        if context.protocol_hash == "UNSEALED-DEMO":
            raise SnapshotIntegrityError("snapshot publish 要求完整 protocol/provenance hash")
        _validate_snapshot_id(context.snapshot_id)

    @staticmethod
    def _validate_read_context(context: RunDataContext) -> None:
        if not isinstance(context, RunDataContext):
            raise TypeError("context 必须是 RunDataContext")
        if context.plane is not DataPlane.DEV:
            raise SnapshotIntegrityError("DEV snapshot store 不得读取 LOCKED plane")
        if context.purpose in {
            AccessPurpose.INGEST,
            AccessPurpose.LOCKED_ADMIN,
            AccessPurpose.LOCKED_EVAL,
        }:
            raise SnapshotIntegrityError("context purpose 不允许读取 DEV snapshot")
        _validate_snapshot_id(context.snapshot_id)

    def _deny(self, context: RunDataContext, reason: str) -> None:
        self._record_denial(context, reason)
        raise SnapshotIntegrityError(reason)

    def _record_denial(
        self,
        context: RunDataContext,
        reason: str,
        *,
        action: str = "dev.snapshot.publish",
    ) -> None:
        try:
            self._audit.append(
                context=context,
                action=action,
                decision=AuditDecision.DENY,
                reason=reason,
                details={"snapshot_id": context.snapshot_id},
            )
        except (AuditIntegrityError, OSError, sqlite3.Error, ValueError):
            return


def _authorize_manifest_boundary(
    *,
    context: RunDataContext,
    window: DateWindow,
    manifest: DevSnapshotManifest,
    locked_oos_start: date | str | None,
) -> None:
    if not manifest.coverage.contains(window):
        raise SnapshotIntegrityError("requested window 超出 snapshot coverage")
    if locked_oos_start is None:
        if context.purpose is not AccessPurpose.DEMO:
            raise SnapshotIntegrityError("locked_oos_start 未确定时仅允许 DEMO")
        return
    boundary = parse_date(locked_oos_start, "locked_oos_start")
    if manifest.max_event_date >= boundary:
        raise SnapshotIntegrityError("DEV snapshot 信息水位触及 locked OOS")
    if window.start >= boundary or window.end >= boundary:
        raise SnapshotIntegrityError("requested window 触及 locked OOS")


def _verify_publish_audit(audit: AuditLedger, manifest: DevSnapshotManifest) -> None:
    event = next(
        (
            candidate
            for candidate in audit.events()
            if candidate.event_hash == manifest.audit_event_hash
        ),
        None,
    )
    if event is None:
        raise SnapshotIntegrityError("snapshot publish audit event 不存在")
    content_set_hash = hashlib.sha256(
        _canonical_json([entry.to_dict() for entry in manifest.entries]).encode("utf-8")
    ).hexdigest()
    if (
        event.action != "dev.snapshot.publish.commit"
        or event.decision is not AuditDecision.ALLOW
        or event.context.plane is not DataPlane.DEV
        or event.context.purpose is not AccessPurpose.INGEST
        or event.context.snapshot_id != manifest.snapshot_id
        or event.details.get("snapshot_id") != manifest.snapshot_id
        or event.details.get("file_count") != manifest.file_count
        or event.details.get("max_event_date") != manifest.max_event_date.isoformat()
        or event.details.get("content_set_hash") != content_set_hash
    ):
        raise SnapshotIntegrityError("snapshot manifest 与 publish audit event 不一致")


def _normalize_provenance(
    provenance: Iterable[SnapshotObjectProvenance],
) -> dict[tuple[str, str], SnapshotObjectProvenance]:
    if isinstance(provenance, (str, bytes, Mapping)):
        raise TypeError("provenance 必须是 SnapshotObjectProvenance iterable")
    normalized: dict[tuple[str, str], SnapshotObjectProvenance] = {}
    for item in provenance:
        if not isinstance(item, SnapshotObjectProvenance):
            raise TypeError("provenance item 必须是 SnapshotObjectProvenance")
        if item.object_key in normalized:
            raise SnapshotIntegrityError("provenance object path 不得重复")
        normalized[item.object_key] = item
    return normalized


def _validate_captured_request_plan(entries: list[DevSnapshotManifestEntry]) -> None:
    """Prove that a staged capture did not silently lose one planned response.

    Every production capture shard carries the hash and cardinality of both
    its endpoint request set and the complete Tushare request set.  Recompute
    those identities from the manifest before publication; deleting a shard
    together with its provenance must not produce a smaller self-consistent
    snapshot.
    """
    raw_entries = [entry for entry in entries if entry.root_id == "raw"]
    captured: list[tuple[DevSnapshotManifestEntry, dict[str, object]]] = []
    for entry in raw_entries:
        request = _thaw_json(entry.request)
        if not isinstance(request, dict):
            raise SnapshotIntegrityError("RAW request 必须是 object")
        if request.get("capture_format") == "tushare-dataframe-parquet-v1":
            captured.append((entry, request))
    if not captured:
        return
    if len(captured) != len(raw_entries):
        raise SnapshotIntegrityError("staged Tushare capture 不得与未绑定 RAW 来源混用")

    plan_hashes = {request.get("plan_hash") for _entry, request in captured}
    plan_counts = {request.get("plan_request_count") for _entry, request in captured}
    if len(plan_hashes) != 1 or not all(
        isinstance(value, str) and is_sha256(value) for value in plan_hashes
    ):
        raise SnapshotIntegrityError("staged capture plan_hash 缺失或不一致")
    if len(plan_counts) != 1:
        raise SnapshotIntegrityError("staged capture plan_request_count 不一致")
    expected_total = next(iter(plan_counts))
    if (
        not isinstance(expected_total, int)
        or isinstance(expected_total, bool)
        or expected_total != len(captured)
    ):
        raise SnapshotIntegrityError("staged capture request 集合数量不完整")

    payload: list[dict[str, object]] = []
    by_endpoint: dict[str, list[tuple[DevSnapshotManifestEntry, dict[str, object]]]] = {}
    for entry, request in captured:
        endpoint = request.get("endpoint")
        sequence = request.get("endpoint_sequence")
        params = request.get("params")
        if not isinstance(endpoint, str) or not endpoint:
            raise SnapshotIntegrityError("staged capture endpoint 无效")
        if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence <= 0:
            raise SnapshotIntegrityError("staged capture endpoint_sequence 无效")
        if not isinstance(params, dict):
            raise SnapshotIntegrityError("staged capture params 必须是 object")
        expected_path = f"{endpoint}/request-{sequence:06d}.parquet"
        if entry.relative_path != expected_path or entry.source != f"tushare.{endpoint}":
            raise SnapshotIntegrityError("staged capture endpoint/sequence/path/source 不一致")
        payload.append(
            {
                "endpoint": endpoint,
                "sequence": sequence,
                "params": params,
                "relative_path": entry.relative_path,
            }
        )
        by_endpoint.setdefault(endpoint, []).append((entry, request))

    if _captured_request_payload_hash(payload) != next(iter(plan_hashes)):
        raise SnapshotIntegrityError("staged capture 完整 plan_hash 校验失败")

    for endpoint, group in by_endpoint.items():
        expected_counts = {request.get("endpoint_request_count") for _entry, request in group}
        expected_hashes = {request.get("endpoint_plan_hash") for _entry, request in group}
        if len(expected_counts) != 1 or next(iter(expected_counts)) != len(group):
            raise SnapshotIntegrityError(f"{endpoint} capture request 集合数量不完整")
        if len(expected_hashes) != 1 or not all(
            isinstance(value, str) and is_sha256(value) for value in expected_hashes
        ):
            raise SnapshotIntegrityError(f"{endpoint} capture plan_hash 缺失或不一致")
        sequences = sorted(int(request["endpoint_sequence"]) for _entry, request in group)
        if sequences != list(range(1, len(group) + 1)):
            raise SnapshotIntegrityError(f"{endpoint} capture sequence 不连续")
        endpoint_payload = [item for item in payload if item["endpoint"] == endpoint]
        if _captured_request_payload_hash(endpoint_payload) != next(iter(expected_hashes)):
            raise SnapshotIntegrityError(f"{endpoint} capture endpoint_plan_hash 校验失败")
        if endpoint == "index_daily":
            expected_semantics = {
                "value_type": "PROVIDER_INDEX_LEVEL",
                "return_basis": "UNVERIFIED_PRICE_OR_TOTAL_RETURN",
                "dividend_treatment": "UNVERIFIED",
                "historical_availability": "UNVERIFIED",
                "request_completeness": "UNVERIFIED_NO_DOCUMENTED_ROW_CAP",
                "trust": "DEMO_UNVERIFIED",
            }
            if any(
                request.get("benchmark_semantics") != expected_semantics
                for _entry, request in group
            ):
                raise SnapshotIntegrityError("index_daily benchmark_semantics 无效")
        elif endpoint == "suspend_d":
            expected_semantic_fields = {
                "scope",
                "event_type_counts",
                "provider_update_frequency",
                "request_completeness",
                "timing_interpretation",
                "trust",
            }
            for _entry, request in group:
                semantics = request.get("suspension_semantics")
                if not isinstance(semantics, dict) or set(semantics) != expected_semantic_fields:
                    raise SnapshotIntegrityError("suspend_d suspension_semantics 无效")
                if (
                    semantics.get("scope") != "PER_SECURITY_DATE_WINDOW"
                    or semantics.get("provider_update_frequency") != "IRREGULAR"
                    or semantics.get("request_completeness") != "UNVERIFIED_NO_DOCUMENTED_ROW_CAP"
                    or semantics.get("timing_interpretation") != "UNINTERPRETED_PROVIDER_TEXT"
                    or semantics.get("trust")
                    != "ACCOUNT_CAPABILITY_VERIFIED_COMPLETENESS_UNVERIFIED"
                ):
                    raise SnapshotIntegrityError("suspend_d suspension_semantics 合约无效")
                counts = semantics.get("event_type_counts")
                if not isinstance(counts, dict) or set(counts) != {"S", "R"}:
                    raise SnapshotIntegrityError("suspend_d event_type_counts 无效")
        elif endpoint == "stk_limit":
            for entry, request in group:
                semantics = request.get("limit_semantics")
                if not isinstance(semantics, dict) or set(semantics) != {
                    "missing_pre_close_count",
                    "missing_pre_close_dates",
                    "missing_pre_close_policy",
                    "up_down_limits_source",
                }:
                    raise SnapshotIntegrityError("stk_limit limit_semantics 无效")
                missing_count = semantics.get("missing_pre_close_count")
                missing_dates = semantics.get("missing_pre_close_dates")
                if (
                    not isinstance(missing_count, int)
                    or isinstance(missing_count, bool)
                    or missing_count < 0
                    or missing_count > entry.row_count
                    or not isinstance(missing_dates, list)
                    or missing_dates != sorted(set(missing_dates))
                    or len(missing_dates) != missing_count
                    or any(not isinstance(value, str) for value in missing_dates)
                    or semantics.get("missing_pre_close_policy")
                    != "USE_OFFICIAL_LIMITS_AND_CROSS_CHECK_REFERENCE_WHEN_AVAILABLE"
                    or semantics.get("up_down_limits_source") != "PROVIDER_OBSERVED"
                ):
                    raise SnapshotIntegrityError("stk_limit limit_semantics 合约无效")


def _captured_request_payload_hash(payload: Iterable[Mapping[str, object]]) -> str:
    ordered = sorted(
        (_normalize_json(dict(item), "capture request identity") for item in payload),
        key=lambda item: (
            str(item["endpoint"]),
            int(item["sequence"]),
            str(item["relative_path"]),
        ),
    )
    return hashlib.sha256(_canonical_json(ordered).encode("utf-8")).hexdigest()


def _validate_staged_transform_binding(entries: list[DevSnapshotManifestEntry]) -> None:
    """Bind the registered staged Qlib output to the exact RAW/Qlib object sets."""
    qlib_entries = [entry for entry in entries if entry.root_id == "qlib"]
    registered = [entry for entry in qlib_entries if entry.source == _STAGED_QLIB_TRANSFORM_SOURCE]
    if not registered:
        return
    if len(registered) != len(qlib_entries):
        raise SnapshotIntegrityError("staged Qlib transform source 不得与其他来源混用")

    requests = [_thaw_json(entry.request) for entry in registered]
    canonical_requests = {_canonical_json(request) for request in requests}
    if len(canonical_requests) != 1:
        raise SnapshotIntegrityError("staged Qlib entries 的 transform request 必须一致")
    request = requests[0]
    if not isinstance(request, dict):
        raise SnapshotIntegrityError("staged Qlib transform request 必须是 object")

    raw_hash = request.get("raw_source_set_hash")
    qlib_hash = request.get("qlib_content_set_hash")
    if not isinstance(raw_hash, str) or not is_sha256(raw_hash):
        raise SnapshotIntegrityError("staged Qlib 缺少有效 raw_source_set_hash")
    if not isinstance(qlib_hash, str) or not is_sha256(qlib_hash):
        raise SnapshotIntegrityError("staged Qlib 缺少有效 qlib_content_set_hash")
    if raw_hash != _manifest_root_content_set_hash(entries, root_id="raw"):
        raise SnapshotIntegrityError("staged Qlib 绑定的 RAW object set 不一致")
    if qlib_hash != _manifest_root_content_set_hash(entries, root_id="qlib"):
        raise SnapshotIntegrityError("staged Qlib content set 与 transform proof 不一致")
    validation = request.get("limit_reference_validation")
    if not isinstance(validation, dict) or set(validation) != {
        "row_count",
        "provider_pre_close_observed_count",
        "daily_pre_close_fallback_count",
        "unmatched_reference_count",
        "unmatched_reference_sample",
        "policy",
    }:
        raise SnapshotIntegrityError("staged Qlib limit_reference_validation 无效")
    counts = [
        validation.get("row_count"),
        validation.get("provider_pre_close_observed_count"),
        validation.get("daily_pre_close_fallback_count"),
        validation.get("unmatched_reference_count"),
    ]
    sample = validation.get("unmatched_reference_sample")
    raw_limit_rows = sum(
        entry.row_count for entry in entries if entry.source == "tushare.stk_limit"
    )
    if (
        any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts)
        or counts[0] != raw_limit_rows
        or counts[1] + counts[2] + counts[3] != counts[0]
        or not isinstance(sample, list)
        or len(sample) > 20
        or len(sample) > counts[3]
        or any(
            not isinstance(item, dict)
            or set(item) != {"ts_code", "trade_date"}
            or not isinstance(item["ts_code"], str)
            or not isinstance(item["trade_date"], str)
            for item in sample
        )
        or validation.get("policy") != "OFFICIAL_LIMITS_WITH_REFERENCE_WHEN_AVAILABLE"
    ):
        raise SnapshotIntegrityError("staged Qlib limit_reference_validation 合约无效")


def _manifest_root_content_set_hash(
    entries: Iterable[DevSnapshotManifestEntry],
    *,
    root_id: str,
) -> str:
    objects = [
        {
            "path": entry.relative_path,
            "sha256": entry.content_hash,
            "size": entry.size_bytes,
        }
        for entry in sorted(entries, key=lambda item: item.relative_path)
        if entry.root_id == root_id
    ]
    return hashlib.sha256(_canonical_json(objects).encode("utf-8")).hexdigest()


def _inventory_source_roots(roots: Mapping[str, Path]) -> tuple[_SourceFile, ...]:
    files: list[_SourceFile] = []
    for root_id, root in sorted(roots.items()):
        _walk_source(root_id, root, root, files)
        if not any(item.root_id == root_id for item in files):
            raise SnapshotIntegrityError(f"source root 不得为空: {root_id}")
    keys = [item.object_key for item in files]
    if len(keys) != len(set(keys)):
        raise SnapshotIntegrityError("source object path 不得重复")
    return tuple(sorted(files, key=lambda item: item.object_key))


def _walk_source(root_id: str, root: Path, directory: Path, out: list[_SourceFile]) -> None:
    try:
        entries = sorted(os.scandir(directory), key=lambda item: item.name)
    except OSError as exc:
        raise SnapshotIntegrityError(f"source directory 无法枚举: {root_id}") from exc
    for entry in entries:
        relative = Path(entry.path).relative_to(root).as_posix()
        _validate_relative_path(relative)
        try:
            item_stat = entry.stat(follow_symlinks=False)
        except OSError as exc:
            raise SnapshotIntegrityError(f"source object 无法 stat: {root_id}/{relative}") from exc
        if stat.S_ISLNK(item_stat.st_mode) or entry.is_symlink():
            raise SnapshotIntegrityError(f"source 禁止 symlink: {root_id}/{relative}")
        if stat.S_ISDIR(item_stat.st_mode):
            _walk_source(root_id, root, Path(entry.path), out)
            continue
        if not stat.S_ISREG(item_stat.st_mode):
            raise SnapshotIntegrityError(f"source 只允许 regular file: {root_id}/{relative}")
        if item_stat.st_nlink != 1:
            raise SnapshotIntegrityError(f"source 禁止 hardlink: {root_id}/{relative}")
        out.append(
            _SourceFile(
                root_id=root_id,
                root=root,
                relative_path=relative,
                path=Path(entry.path),
                identity=_stat_identity(item_stat),
            )
        )


def _assert_source_inventory_unchanged(
    roots: Mapping[str, Path],
    original: tuple[_SourceFile, ...],
) -> None:
    current = _inventory_source_roots(roots)
    before = {item.object_key: item.identity for item in original}
    after = {item.object_key: item.identity for item in current}
    if before != after:
        raise SnapshotIntegrityError("source tree 在 snapshot 发布期间发生变化")


def _load_qlib_calendar(qlib_root: Path) -> tuple[date, ...]:
    path = qlib_root / "calendars" / "day.txt"
    if not path.exists():
        raise SnapshotIntegrityError("qlib 缺少 calendars/day.txt")
    _reject_symlink_components(qlib_root, Path("calendars/day.txt"))
    dates = _parse_date_lines(path)
    if not dates:
        raise SnapshotIntegrityError("qlib calendar 不得为空")
    if tuple(sorted(set(dates))) != dates:
        raise SnapshotIntegrityError("qlib calendar 必须严格递增且无重复")
    return dates


def _inspect_source_file(
    source: _SourceFile,
    qlib_calendar: tuple[date, ...],
    *,
    provenance: SnapshotObjectProvenance,
) -> _Inspection:
    suffix = source.path.suffix.lower()
    if source.root_id == "raw":
        if suffix != ".parquet":
            raise SnapshotIntegrityError("M1 staged raw 目前只允许有端点 schema 合约的 parquet")
        return _inspect_parquet(
            source.path,
            source=provenance.source,
            request=provenance.request,
        )
    if source.relative_path == "calendars/day.txt" and source.root_id == "qlib":
        return _Inspection(
            row_count=len(qlib_calendar),
            observed_event_time=DateWindow(qlib_calendar[0], qlib_calendar[-1]),
            schema_hash=None,
        )
    if source.relative_path == "instruments/all.txt" and source.root_id == "qlib":
        return _inspect_qlib_instruments(source.path)
    relative = Path(source.relative_path)
    if (
        suffix == ".bin"
        and source.root_id == "qlib"
        and len(relative.parts) >= 3
        and relative.parts[0] == "features"
        and relative.name.endswith(".day.bin")
    ):
        return _inspect_qlib_bin(source.path, qlib_calendar)
    raise SnapshotIntegrityError(
        f"qlib object 不符合 calendar/instruments/day.bin 布局: {source.relative_path}"
    )


def _inspect_parquet(
    path: Path,
    *,
    source: str,
    request: Mapping[str, object],
) -> _Inspection:
    try:
        parquet_file = parquet.ParquetFile(path)
        _verify_provider_response_metadata(parquet_file, request=request)
        row_count = parquet_file.metadata.num_rows
        schema_text = "\n".join(f"{field.name}:{field.type}" for field in parquet_file.schema_arrow)
        schema_hash = hashlib.sha256(schema_text.encode("utf-8")).hexdigest()
        contract = _RAW_PARQUET_DATE_CONTRACTS.get(source)
        if contract is None:
            raise SnapshotIntegrityError(f"raw parquet source 未注册 schema 合约: {source}")
        required_dates, allowed_dates, information_dates = contract
        names_by_lower: dict[str, str] = {}
        for name in parquet_file.schema_arrow.names:
            lowered = name.lower()
            if lowered in names_by_lower:
                raise SnapshotIntegrityError("parquet 字段名大小写冲突")
            names_by_lower[lowered] = name
        missing = required_dates - set(names_by_lower)
        if missing:
            raise SnapshotIntegrityError(f"raw parquet 缺少 source 必需日期列: {sorted(missing)}")
        likely_time_columns = {
            name
            for name in names_by_lower
            if name in _DATE_COLUMNS
            or name == "period"
            or name.endswith(("_date", "_time", "_timestamp", "_at"))
        }
        unknown_time_columns = likely_time_columns - allowed_dates
        if unknown_time_columns:
            raise SnapshotIntegrityError(
                "raw parquet 含未注册时间列: " f"{sorted(unknown_time_columns)}"
            )
        date_columns = [
            names_by_lower[name] for name in sorted(allowed_dates & set(names_by_lower))
        ]
        observed: list[date] = []
        if date_columns:
            frame = parquet_file.read(columns=date_columns).to_pandas()
            for column in date_columns:
                for value in frame[column].dropna().tolist():
                    parsed = _parse_observed_date(value, f"{path.name}:{column}")
                    if parsed is not None and column.lower() in information_dates:
                        observed.append(parsed)
    except SnapshotIntegrityError:
        raise
    except Exception as exc:
        raise SnapshotIntegrityError(f"parquet 无法校验: {path.name}") from exc
    window = DateWindow(min(observed), max(observed)) if observed else None
    return _Inspection(row_count=row_count, observed_event_time=window, schema_hash=schema_hash)


def _verify_provider_response_metadata(
    parquet_file,
    *,
    request: Mapping[str, object],
) -> None:
    """Bind the exact provider JSON body to its manifest request and Parquet rows."""
    metadata = parquet_file.schema_arrow.metadata or {}
    body = metadata.get(_PROVIDER_RESPONSE_METADATA_KEY)
    info = metadata.get(_PROVIDER_RESPONSE_INFO_KEY)
    declared = request.get("provider_response")
    if declared is None:
        if body is not None or info is not None:
            raise SnapshotIntegrityError("Parquet 含未在 provenance 声明的 provider response")
        return
    if not isinstance(declared, Mapping):
        raise SnapshotIntegrityError("provider_response provenance 必须是 object")
    declared_dict = _normalize_json(declared, "provider_response")
    if not isinstance(declared_dict, dict) or set(declared_dict) != _PROVIDER_RESPONSE_KEYS:
        raise SnapshotIntegrityError("provider_response provenance 字段集无效")
    if body is None or info is None:
        raise SnapshotIntegrityError("Parquet 缺少 provider response schema metadata")
    if info != _canonical_json(declared_dict).encode("utf-8"):
        raise SnapshotIntegrityError("Parquet provider response info 与 provenance 不一致")
    if (
        declared_dict.get("format") != _PROVIDER_RESPONSE_FORMAT
        or declared_dict.get("storage") != "parquet_arrow_schema_metadata"
        or declared_dict.get("metadata_key") != _PROVIDER_RESPONSE_METADATA_KEY.decode("ascii")
        or declared_dict.get("http_status") != 200
    ):
        raise SnapshotIntegrityError("provider response capture 合约无效")
    body_size = declared_dict.get("body_size")
    body_hash = declared_dict.get("body_sha256")
    content_type = declared_dict.get("content_type")
    request_hash = declared_dict.get("request_hash")
    if (
        not isinstance(body_size, int)
        or isinstance(body_size, bool)
        or body_size <= 0
        or body_size != len(body)
        or not isinstance(body_hash, str)
        or not is_sha256(body_hash)
        or hashlib.sha256(body).hexdigest() != body_hash
        or not isinstance(content_type, str)
        or not content_type.endswith(("/json", "+json"))
        or not isinstance(request_hash, str)
        or not is_sha256(request_hash)
    ):
        raise SnapshotIntegrityError("provider response body/hash/media 合约无效")
    endpoint = request.get("endpoint")
    params = request.get("params")
    if not isinstance(endpoint, str) or not isinstance(params, Mapping):
        raise SnapshotIntegrityError("provider response 缺少 endpoint/params 绑定")
    expected_request_hash = hashlib.sha256(
        _canonical_json(
            {"endpoint": endpoint, "params": _normalize_json(params, "request.params")}
        ).encode("utf-8")
    ).hexdigest()
    if request_hash != expected_request_hash:
        raise SnapshotIntegrityError("provider response request_hash 与 provenance 不一致")

    response_frame = _provider_body_frame(body)
    empty_schema = request.get("provider_empty_schema")
    if response_frame.empty and len(response_frame.columns) == 0 and empty_schema is not None:
        if not isinstance(empty_schema, Mapping):
            raise SnapshotIntegrityError("provider_empty_schema 必须是 object")
        materialized = empty_schema.get("materialized_columns")
        if (
            empty_schema.get("reported_columns") != ()
            and empty_schema.get("reported_columns") != []
        ):
            raise SnapshotIntegrityError("provider_empty_schema reported_columns 无效")
        if not isinstance(materialized, (list, tuple)) or any(
            not isinstance(column, str) or not column for column in materialized
        ):
            raise SnapshotIntegrityError("provider_empty_schema materialized_columns 无效")
        response_frame = pd.DataFrame(columns=list(materialized))
    parquet_frame = parquet_file.read().to_pandas()
    try:
        pd.testing.assert_frame_equal(
            response_frame.reset_index(drop=True),
            parquet_frame.reset_index(drop=True),
            check_dtype=True,
            check_exact=True,
        )
    except AssertionError as exc:
        raise SnapshotIntegrityError(
            "provider response body 与封存 Parquet DataFrame 不一致"
        ) from exc


def _provider_body_frame(body: bytes) -> pd.DataFrame:
    try:
        payload = json.loads(
            body,
            object_pairs_hook=_reject_duplicate_json_object,
            parse_constant=_reject_provider_json_constant,
        )
    except SnapshotIntegrityError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise SnapshotIntegrityError("provider response JSON 无法严格解析") from exc
    if not isinstance(payload, dict):
        raise SnapshotIntegrityError("provider response JSON root 无效")
    code = payload.get("code")
    data = payload.get("data")
    if (
        code != 0
        or isinstance(code, bool)
        or not isinstance(code, int)
        or not isinstance(data, dict)
    ):
        raise SnapshotIntegrityError("provider response code/data 无效")
    fields = data.get("fields")
    items = data.get("items")
    if (
        not isinstance(fields, list)
        or any(not isinstance(field, str) or not field for field in fields)
        or len(fields) != len(set(fields))
        or not isinstance(items, list)
        or any(not isinstance(row, list) or len(row) != len(fields) for row in items)
    ):
        raise SnapshotIntegrityError("provider response fields/items 无效")
    return pd.DataFrame(items, columns=fields)


def _reject_provider_json_constant(value: str) -> object:
    raise SnapshotIntegrityError(f"provider response JSON 含非标准常量: {value}")


def _inspect_qlib_instruments(path: Path) -> _Inspection:
    lines = _nonempty_text_lines(path)
    if not lines:
        raise SnapshotIntegrityError("qlib instruments 不得为空")
    dates: list[date] = []
    for line in lines:
        parts = line.split("\t")
        if len(parts) != 3 or not parts[0].strip():
            raise SnapshotIntegrityError("qlib instruments 行格式无效")
        start = _parse_observed_date(parts[1], "instrument start")
        end = _parse_observed_date(parts[2], "instrument end")
        if start is None or end is None or start > end:
            raise SnapshotIntegrityError("qlib instrument 日期无效")
        dates.extend((start, end))
    return _Inspection(len(lines), DateWindow(min(dates), max(dates)), None)


def _inspect_qlib_bin(path: Path, calendar: tuple[date, ...]) -> _Inspection:
    size = path.stat(follow_symlinks=False).st_size
    if size < 8 or size % 4 != 0:
        raise SnapshotIntegrityError(f"qlib bin 长度无效: {path.name}")
    with path.open("rb") as stream:
        raw = stream.read(4)
    start_value = struct.unpack("<f", raw)[0]
    if not math.isfinite(start_value) or start_value < 0 or not start_value.is_integer():
        raise SnapshotIntegrityError(f"qlib bin start index 无效: {path.name}")
    start_index = int(start_value)
    row_count = size // 4 - 1
    end_index = start_index + row_count - 1
    if start_index >= len(calendar) or end_index >= len(calendar):
        raise SnapshotIntegrityError(f"qlib bin 超出 calendar: {path.name}")
    return _Inspection(
        row_count=row_count,
        observed_event_time=DateWindow(calendar[start_index], calendar[end_index]),
        schema_hash=None,
    )


def _inspect_csv(path: Path) -> _Inspection:
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise SnapshotIntegrityError(f"CSV 无法校验: {path.name}") from exc
    row_count = max(0, len(rows) - 1) if rows else 0
    return _Inspection(row_count, None, None)


def _inspect_json(path: Path) -> _Inspection:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SnapshotIntegrityError(f"JSON 无法校验: {path.name}") from exc
    if isinstance(payload, list):
        row_count = len(payload)
    elif isinstance(payload, dict):
        row_count = 1
    else:
        raise SnapshotIntegrityError("snapshot JSON 根必须是 object 或 array")
    return _Inspection(row_count, None, None)


def _inspect_jsonl(path: Path) -> _Inspection:
    lines = _nonempty_text_lines(path)
    try:
        for line in lines:
            json.loads(line)
    except json.JSONDecodeError as exc:
        raise SnapshotIntegrityError(f"JSONL 无法校验: {path.name}") from exc
    return _Inspection(len(lines), None, None)


def _copy_regular_file(source: _SourceFile, destination: Path) -> tuple[str, int]:
    _assert_source_file_identity(source)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    source_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    destination_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    source_fd = os.open(source.path, source_flags)
    destination_fd: int | None = None
    digest = hashlib.sha256()
    copied = 0
    try:
        before = os.fstat(source_fd)
        if _stat_identity(before) != source.identity or not stat.S_ISREG(before.st_mode):
            raise SnapshotIntegrityError(
                f"source object 在打开前发生替换: {source.root_id}/{source.relative_path}"
            )
        destination_fd = os.open(destination, destination_flags, 0o600)
        while True:
            chunk = os.read(source_fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            view = memoryview(chunk)
            while view:
                written = os.write(destination_fd, view)
                view = view[written:]
            copied += len(chunk)
        os.fsync(destination_fd)
        after = os.fstat(source_fd)
        if _stat_identity(after) != source.identity or copied != source.identity[3]:
            raise SnapshotIntegrityError(
                f"source object 在复制期间发生变化: {source.root_id}/{source.relative_path}"
            )
    finally:
        os.close(source_fd)
        if destination_fd is not None:
            os.close(destination_fd)
    return digest.hexdigest(), copied


def _assert_source_file_identity(source: _SourceFile) -> None:
    _reject_symlink_components(source.root, Path(source.relative_path))
    try:
        resolved = source.path.resolve(strict=True)
        resolved.relative_to(source.root)
        current = os.stat(resolved, follow_symlinks=False)
    except (OSError, ValueError) as exc:
        raise SnapshotIntegrityError(
            f"source object 已失效: {source.root_id}/{source.relative_path}"
        ) from exc
    if _stat_identity(current) != source.identity:
        raise SnapshotIntegrityError(
            f"source object 发生替换: {source.root_id}/{source.relative_path}"
        )


def _write_manifest(path: Path, manifest: DevSnapshotManifest) -> None:
    payload = json.dumps(
        manifest.to_dict(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    encoded_size = len(payload.encode("utf-8")) + 1
    if encoded_size > MAX_SNAPSHOT_MANIFEST_BYTES:
        raise SnapshotIntegrityError("snapshot manifest 过大")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _read_manifest(path: Path) -> DevSnapshotManifest:
    if path.is_symlink():
        raise SnapshotIntegrityError("snapshot manifest 不得是 symlink")
    try:
        item_stat = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise SnapshotIntegrityError("snapshot manifest 不存在") from exc
    if not stat.S_ISREG(item_stat.st_mode) or item_stat.st_nlink != 1:
        raise SnapshotIntegrityError("snapshot manifest 必须是唯一 regular file")
    _assert_trusted_owner(item_stat, "snapshot manifest")
    if item_stat.st_size > MAX_SNAPSHOT_MANIFEST_BYTES:
        raise SnapshotIntegrityError("snapshot manifest 过大")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened_stat = os.fstat(descriptor)
        if _stat_identity(opened_stat) != _stat_identity(item_stat):
            raise SnapshotIntegrityError("snapshot manifest 在打开前发生替换")
        with os.fdopen(descriptor, "r", encoding="utf-8", closefd=False) as stream:
            payload = json.load(stream, object_pairs_hook=_reject_duplicate_json_object)
        if _stat_identity(os.fstat(descriptor)) != _stat_identity(item_stat):
            raise SnapshotIntegrityError("snapshot manifest 在读取期间发生变化")
    finally:
        os.close(descriptor)
    if not isinstance(payload, dict) or set(payload) != _MANIFEST_KEYS:
        raise SnapshotIntegrityError("snapshot manifest 字段集无效")
    claimed_hash = payload.pop("manifest_hash")
    manifest = _manifest_from_dict(payload)
    if claimed_hash != manifest.manifest_hash:
        raise SnapshotIntegrityError("snapshot manifest_hash 校验失败")
    return manifest


def _manifest_from_dict(payload: Mapping[str, object]) -> DevSnapshotManifest:
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list):
        raise SnapshotIntegrityError("snapshot entries 必须是 array")
    entries: list[DevSnapshotManifestEntry] = []
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, dict) or set(raw_entry) != _ENTRY_KEYS:
            raise SnapshotIntegrityError("snapshot entry 字段集无效")
        event_time = _window_from_dict(raw_entry["event_time"], "entry.event_time")
        request = raw_entry["request"]
        if not isinstance(request, dict):
            raise SnapshotIntegrityError("snapshot entry request 必须是 object")
        entries.append(
            DevSnapshotManifestEntry(
                root_id=raw_entry["root_id"],  # type: ignore[arg-type]
                relative_path=raw_entry["relative_path"],  # type: ignore[arg-type]
                content_hash=raw_entry["content_hash"],  # type: ignore[arg-type]
                size_bytes=raw_entry["size_bytes"],  # type: ignore[arg-type]
                row_count=raw_entry["row_count"],  # type: ignore[arg-type]
                schema_hash=raw_entry["schema_hash"],  # type: ignore[arg-type]
                source=raw_entry["source"],  # type: ignore[arg-type]
                event_time=event_time,
                available_at=raw_entry["available_at"],  # type: ignore[arg-type]
                fetched_at=raw_entry["fetched_at"],  # type: ignore[arg-type]
                as_of=raw_entry["as_of"],  # type: ignore[arg-type]
                request=request,
            )
        )
    return DevSnapshotManifest(
        schema_version=payload["schema_version"],  # type: ignore[arg-type]
        snapshot_id=payload["snapshot_id"],  # type: ignore[arg-type]
        created_at=payload["created_at"],  # type: ignore[arg-type]
        coverage=_window_from_dict(payload["coverage"], "coverage"),
        max_event_date=payload["max_event_date"],  # type: ignore[arg-type]
        entries=tuple(entries),
        audit_event_hash=payload["audit_event_hash"],  # type: ignore[arg-type]
    )


def _window_from_dict(value: object, field: str) -> DateWindow:
    if not isinstance(value, dict) or set(value) != {"start", "end"}:
        raise SnapshotIntegrityError(f"{field} 必须是完整日期窗口")
    return DateWindow(value["start"], value["end"])


def _verify_snapshot_tree(
    snapshot_root: Path,
    manifest: DevSnapshotManifest,
    *,
    require_read_only: bool,
) -> tuple[tuple[str, int, int], ...]:
    if snapshot_root.is_symlink():
        raise SnapshotIntegrityError("snapshot root 不得是 symlink")
    try:
        root_stat = snapshot_root.stat(follow_symlinks=False)
    except OSError as exc:
        raise SnapshotIntegrityError("snapshot root 不存在") from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise SnapshotIntegrityError("snapshot root 必须是目录")
    _assert_trusted_owner(root_stat, "snapshot root")

    expected_files = {SNAPSHOT_MANIFEST_NAME}
    expected_directories = {"objects"}
    by_key = {entry.object_key: entry for entry in manifest.entries}
    for entry in manifest.entries:
        object_path = Path("objects") / entry.root_id / entry.relative_path
        expected_files.add(object_path.as_posix())
        current = object_path.parent
        while current != Path("."):
            expected_directories.add(current.as_posix())
            current = current.parent

    actual_files: set[str] = set()
    actual_directories: set[str] = set()
    for directory, directory_names, file_names in os.walk(snapshot_root, followlinks=False):
        directory_path = Path(directory)
        relative_directory = directory_path.relative_to(snapshot_root)
        if relative_directory != Path("."):
            actual_directories.add(relative_directory.as_posix())
        for name in directory_names:
            child = directory_path / name
            if child.is_symlink():
                raise SnapshotIntegrityError("published snapshot 禁止 symlink")
            child_stat = child.stat(follow_symlinks=False)
            if not stat.S_ISDIR(child_stat.st_mode):
                raise SnapshotIntegrityError("snapshot directory entry 类型无效")
            _assert_trusted_owner(child_stat, "snapshot directory")
            if require_read_only and child_stat.st_mode & 0o222:
                raise SnapshotIntegrityError("published snapshot directory 必须只读")
        for name in file_names:
            child = directory_path / name
            relative = child.relative_to(snapshot_root).as_posix()
            child_stat = child.stat(follow_symlinks=False)
            if (
                child.is_symlink()
                or not stat.S_ISREG(child_stat.st_mode)
                or child_stat.st_nlink != 1
            ):
                raise SnapshotIntegrityError("published snapshot 只允许唯一 regular files")
            _assert_trusted_owner(child_stat, "snapshot file")
            if require_read_only and child_stat.st_mode & 0o222:
                raise SnapshotIntegrityError("published snapshot file 必须只读")
            actual_files.add(relative)
    if require_read_only and root_stat.st_mode & 0o222:
        raise SnapshotIntegrityError("published snapshot root 必须只读")
    if actual_files != expected_files or actual_directories != expected_directories:
        raise SnapshotIntegrityError("snapshot tree 与 manifest object set 不一致")

    root_ids = sorted({entry.root_id for entry in manifest.entries})
    roots = {root_id: snapshot_root / "objects" / root_id for root_id in root_ids}
    initial_root_identities = _root_identities(roots)

    for (root_id, relative_path), entry in by_key.items():
        path = snapshot_root / "objects" / root_id / relative_path
        item_stat = path.stat(follow_symlinks=False)
        if item_stat.st_size != entry.size_bytes:
            raise SnapshotIntegrityError(
                f"snapshot object size 校验失败: {root_id}/{relative_path}"
            )
        if _hash_file(path, expected_stat=item_stat) != entry.content_hash:
            raise SnapshotIntegrityError(
                f"snapshot object hash 校验失败: {root_id}/{relative_path}"
            )
    final_root_identities = _root_identities(roots)
    if final_root_identities != initial_root_identities:
        raise SnapshotIntegrityError("snapshot roots 在 tree 校验期间发生替换")
    return final_root_identities


def _published(
    snapshot_root: Path,
    manifest: DevSnapshotManifest,
    *,
    verified_root_identities: tuple[tuple[str, int, int], ...],
) -> PublishedDevSnapshot:
    root_ids = sorted({entry.root_id for entry in manifest.entries})
    roots = {root_id: snapshot_root / "objects" / root_id for root_id in root_ids}
    snapshot = DevSnapshot(
        snapshot_id=manifest.snapshot_id,
        max_event_date=manifest.max_event_date,
        manifest_hash=manifest.manifest_hash,
    )
    return PublishedDevSnapshot(
        snapshot_root=snapshot_root,
        roots=roots,
        manifest=manifest,
        attestation=_attest_dev_snapshot(
            snapshot,
            roots,
            expected_root_identities=verified_root_identities,
        ),
    )


def _attest_read_only_snapshot_tree(
    snapshot_root: str | Path,
    *,
    expected_snapshot_id: str,
) -> PublishedDevSnapshot:
    """Verify and attest a tree already authenticated by an outer trust domain.

    This private entry exists for the isolated LOCKED evaluator, whose signed
    outer manifest authenticates every byte.  Unlike ``ImmutableDevSnapshotStore``
    it does not claim a DEV publication event; callers must first supply a
    separately authenticated container and must compare its exact object set.
    Keeping attestation issuance here preserves the single snapshot authority.
    """
    _validate_snapshot_id(expected_snapshot_id)
    candidate = Path(snapshot_root).expanduser().absolute()
    if candidate.is_symlink():
        raise SnapshotIntegrityError("read-only snapshot root 不得是 symlink")
    try:
        resolved = candidate.resolve(strict=True)
        assert_trusted_directory_ancestors(
            resolved,
            label="authenticated read-only snapshot",
        )
    except (OSError, UnsafeFilesystemBoundary) as exc:
        raise SnapshotIntegrityError(
            f"read-only snapshot filesystem boundary 不可信: {exc}"
        ) from None
    manifest = _read_manifest(resolved / SNAPSHOT_MANIFEST_NAME)
    if manifest.snapshot_id != expected_snapshot_id:
        raise SnapshotIntegrityError("read-only snapshot_id 与外层身份不一致")
    identities = _verify_snapshot_tree(resolved, manifest, require_read_only=True)
    return _published(
        resolved,
        manifest,
        verified_root_identities=identities,
    )


def _make_tree_read_only(root: Path) -> None:
    directories: list[Path] = []
    for directory, _directory_names, file_names in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        directories.append(directory_path)
        for name in file_names:
            os.chmod(directory_path / name, 0o444, follow_symlinks=False)
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        os.chmod(directory, 0o555, follow_symlinks=False)


def _remove_private_staging(root: Path) -> None:
    for directory, directory_names, file_names in os.walk(root, topdown=False, followlinks=False):
        directory_path = Path(directory)
        for name in file_names:
            os.chmod(directory_path / name, 0o600, follow_symlinks=False)
        for name in directory_names:
            os.chmod(directory_path / name, 0o700, follow_symlinks=False)
        os.chmod(directory_path, 0o700, follow_symlinks=False)
    shutil.rmtree(root)


def _prepare_store_root(value: str | Path) -> Path:
    path = Path(value).expanduser().absolute()
    if path == Path(path.anchor):
        raise ValueError("snapshot store 不得是文件系统根")
    _reject_existing_symlink_components(path)
    existing_ancestor = path
    while not _lexists(existing_ancestor):
        existing_ancestor = existing_ancestor.parent
    if not existing_ancestor.is_dir():
        raise ValueError("snapshot store 的最近现存祖先必须是目录")
    try:
        assert_trusted_directory_ancestors(
            existing_ancestor.resolve(strict=True),
            label="snapshot store creation boundary",
        )
    except UnsafeFilesystemBoundary as exc:
        raise ValueError(str(exc)) from exc
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    _reject_existing_symlink_components(path)
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError("snapshot store 必须是目录")
    root_stat = resolved.stat(follow_symlinks=False)
    _assert_trusted_owner(root_stat, "snapshot store")
    if root_stat.st_mode & 0o022:
        raise ValueError("snapshot store 不得 group/world writable")
    try:
        assert_trusted_directory_ancestors(resolved, label="snapshot store")
    except UnsafeFilesystemBoundary as exc:
        raise ValueError(str(exc)) from exc
    return resolved


def _resolve_manifest_metadata_path(store_root: Path, snapshot_id: str) -> Path:
    """Confine the one pre-boundary metadata read to a direct snapshot child."""
    _validate_snapshot_id(snapshot_id)
    snapshot_root = store_root / snapshot_id
    if snapshot_root.is_symlink():
        raise SnapshotIntegrityError("snapshot root 不得是 symlink")
    try:
        root_stat = snapshot_root.stat(follow_symlinks=False)
    except OSError as exc:
        raise SnapshotIntegrityError("snapshot root 不存在") from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise SnapshotIntegrityError("snapshot root 必须是目录")
    try:
        resolved = snapshot_root.resolve(strict=True)
        resolved.relative_to(store_root)
    except (OSError, ValueError) as exc:
        raise SnapshotIntegrityError("snapshot root 越出 store") from exc
    if resolved.parent != store_root:
        raise SnapshotIntegrityError("snapshot root 必须是 store 的直接子目录")
    manifest_path = resolved / SNAPSHOT_MANIFEST_NAME
    if manifest_path.is_symlink():
        raise SnapshotIntegrityError("snapshot manifest 不得是 symlink")
    return manifest_path


def _resolve_existing_directory_without_symlinks(value: str | Path, field: str) -> Path:
    path = Path(value).expanduser().absolute()
    _reject_existing_symlink_components(path)
    if path.is_symlink():
        raise SnapshotIntegrityError(f"{field} 不得是 symlink")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise SnapshotIntegrityError(f"{field} 不存在") from exc
    if not resolved.is_dir():
        raise SnapshotIntegrityError(f"{field} 必须是目录")
    try:
        assert_trusted_directory_ancestors(resolved, label=field)
    except UnsafeFilesystemBoundary as exc:
        raise SnapshotIntegrityError(str(exc)) from exc
    return resolved


def _reject_existing_symlink_components(path: Path) -> None:
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        if not _lexists(current):
            continue
        if current.is_symlink():
            raise SnapshotIntegrityError(f"路径组件是 symlink: {part}")


def _reject_symlink_components(root: Path, relative: Path) -> None:
    current = root
    if current.is_symlink():
        raise SnapshotIntegrityError("root 不得是 symlink")
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise SnapshotIntegrityError(f"路径组件是 symlink: {part}")


def _hash_file(path: Path, *, expected_stat: os.stat_result | None = None) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        if expected_stat is not None and _stat_identity(os.fstat(descriptor)) != _stat_identity(
            expected_stat
        ):
            raise SnapshotIntegrityError("snapshot object 在打开前发生替换")
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        if expected_stat is not None and _stat_identity(os.fstat(descriptor)) != _stat_identity(
            expected_stat
        ):
            raise SnapshotIntegrityError("snapshot object 在读取期间发生变化")
    finally:
        os.close(descriptor)
    return digest.hexdigest()


def _parse_date_lines(path: Path) -> tuple[date, ...]:
    values: list[date] = []
    for line in _nonempty_text_lines(path):
        parsed = _parse_observed_date(line, path.name)
        if parsed is None:
            raise SnapshotIntegrityError(f"日期文件含空值: {path.name}")
        values.append(parsed)
    return tuple(values)


def _nonempty_text_lines(path: Path) -> list[str]:
    try:
        return [
            line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    except (OSError, UnicodeError) as exc:
        raise SnapshotIntegrityError(f"文本文件无法校验: {path.name}") from exc


def _parse_observed_date(value: object, field: str) -> date | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not value.is_integer():
            raise SnapshotIntegrityError(f"{field} 含非整数日期")
        value = int(value)
    if isinstance(value, int):
        text = str(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nan", "nat", "none"}:
            return None
    else:
        text = str(value).strip()
    try:
        if len(text) == 8 and text.isdigit():
            return date.fromisoformat(f"{text[:4]}-{text[4:6]}-{text[6:8]}")
        return date.fromisoformat(text[:10])
    except ValueError as exc:
        raise SnapshotIntegrityError(f"{field} 含非法日期: {text!r}") from exc


def _parse_timestamp(value: datetime | str, field: str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} 必须是带时区 ISO datetime") from exc
    else:
        raise TypeError(f"{field} 必须是带时区 datetime")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} 必须带时区")
    return parsed.astimezone(UTC)


def _timestamp_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _validate_snapshot_id(value: object) -> str:
    if not isinstance(value, str) or _SNAPSHOT_ID_RE.fullmatch(value) is None:
        raise ValueError("snapshot_id 只允许 1-128 位字母、数字、._-")
    return value


def _validate_root_id(value: object) -> str:
    if not isinstance(value, str) or _ROOT_ID_RE.fullmatch(value) is None:
        raise ValueError("root_id 必须是规范小写标识符")
    return value


def _validate_relative_path(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("relative_path 不得为空")
    if any(ord(character) < 32 for character in value):
        raise ValueError("relative_path 不得含控制字符")
    candidate = Path(value)
    if candidate.is_absolute() or candidate == Path(".") or ".." in candidate.parts:
        raise ValueError("relative_path 必须是无穿越的相对路径")
    normalized = candidate.as_posix()
    if normalized != value or "\\" in value:
        raise ValueError("relative_path 必须使用规范 POSIX 格式")
    return normalized


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 不得为空")
    if any(ord(character) < 32 for character in value):
        raise ValueError(f"{field} 不得含控制字符")
    return value.strip()


def _normalize_json(value: object, field: str) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field} 不得含 NaN/Infinity")
        return value
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item, field) for item in value]
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{field} 的 key 必须是字符串")
            normalized[key] = _normalize_json(item, field)
        return normalized
    raise TypeError(f"{field} 只允许 JSON 值")


def _freeze_json(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _reject_duplicate_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise SnapshotIntegrityError(f"snapshot JSON 禁止重复 key: {key}")
        result[key] = value
    return result


def _stat_identity(item_stat: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        item_stat.st_dev,
        item_stat.st_ino,
        item_stat.st_mode,
        item_stat.st_size,
        item_stat.st_mtime_ns,
        item_stat.st_nlink,
    )


def _assert_trusted_owner(item_stat: os.stat_result, field: str) -> None:
    get_effective_uid = getattr(os, "geteuid", None)
    if get_effective_uid is not None and item_stat.st_uid != get_effective_uid():
        raise SnapshotIntegrityError(f"{field} 必须由当前 OS identity 持有")


def _contains(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _preview_keys(keys: list[tuple[str, str]]) -> list[str]:
    return [f"{root_id}/{relative}" for root_id, relative in keys[:5]]


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_tree_directories(root: Path) -> None:
    directories = [Path(directory) for directory, _names, _files in os.walk(root)]
    for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        _fsync_directory(directory)
