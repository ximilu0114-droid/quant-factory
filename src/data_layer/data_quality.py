"""Manifest-bound M1 data-quality and cross-snapshot revision diagnostics.

The report is descriptive and deliberately non-compensating.  Missing daily
rows are never guessed to be suspensions, and changed provider responses are
never promoted to a known business revision without a provider revision
contract.  Every parsed byte is obtained through ``DevDataSession``'s sealed
same-file-descriptor verifier.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import pairwise
from types import MappingProxyType

import pandas as pd

from src.data_access import DataAccessDenied, DateWindow, DevDataSession
from src.data_layer.benchmark import (
    BenchmarkDataError,
    validate_sealed_trade_calendar_shards,
)
from src.data_layer.suspensions import (
    SuspensionDataError,
    load_sealed_suspension_schedule,
)

_SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_A_SHARE_CODE_RE = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
_CAPTURE_FORMAT = "tushare-dataframe-parquet-v1"
_DAILY_FIELDS = "ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount"
_STK_LIMIT_FIELDS = "ts_code,trade_date,pre_close,up_limit,down_limit"
_REGISTERED_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "stock_basic": (
            "ts_code",
            "name",
            "industry",
            "market",
            "exchange",
            "list_status",
            "list_date",
            "delist_date",
        ),
        "trade_cal": ("exchange", "cal_date", "is_open", "pretrade_date"),
        "daily": (
            "ts_code",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "change",
            "pct_chg",
            "vol",
            "amount",
        ),
        "adj_factor": ("ts_code", "trade_date", "adj_factor"),
        "daily_basic": (
            "ts_code",
            "trade_date",
            "close",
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
        ),
        "stk_limit": ("ts_code", "trade_date", "pre_close", "up_limit", "down_limit"),
        "suspend_d": ("ts_code", "trade_date", "suspend_timing", "suspend_type"),
        "index_daily": (
            "ts_code",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "change",
            "pct_chg",
            "vol",
            "amount",
        ),
        "index_weight": ("index_code", "con_code", "trade_date", "weight"),
        "dividend": (
            "ts_code",
            "end_date",
            "ann_date",
            "div_proc",
            "stk_div",
            "stk_bo_rate",
            "stk_co_rate",
            "cash_div",
            "cash_div_tax",
            "record_date",
            "ex_date",
            "pay_date",
            "div_listdate",
            "imp_ann_date",
            "base_date",
            "base_share",
        ),
    }
)


class M1DataQualityError(DataAccessDenied):
    """A sealed acquisition contract cannot be assessed without guessing."""


@dataclass(frozen=True, slots=True)
class M1SnapshotQualityReport:
    """Deterministic data-grid report for one sealed DEV snapshot."""

    snapshot_id: str
    manifest_hash: str
    authorized_window: DateWindow
    request_plan_hash: str
    request_count: int
    calendar_hash: str
    session_count: int
    requested_securities: tuple[str, ...]
    state_counts: Mapping[str, int]
    securities: tuple[Mapping[str, object], ...]
    raw_sources: Mapping[str, object]
    anomalies: tuple[Mapping[str, object], ...]
    research_blockers: tuple[str, ...]
    schema_version: int = _SCHEMA_VERSION

    def __post_init__(self) -> None:
        if _SHA256_RE.fullmatch(self.manifest_hash) is None:
            raise ValueError("manifest_hash 必须是 SHA-256")
        if _SHA256_RE.fullmatch(self.request_plan_hash) is None:
            raise ValueError("request_plan_hash 必须是 SHA-256")
        if _SHA256_RE.fullmatch(self.calendar_hash) is None:
            raise ValueError("calendar_hash 必须是 SHA-256")
        object.__setattr__(self, "state_counts", _freeze_json(self.state_counts))
        object.__setattr__(
            self, "securities", tuple(_freeze_json(item) for item in self.securities)
        )
        object.__setattr__(self, "raw_sources", _freeze_json(self.raw_sources))
        object.__setattr__(self, "anomalies", tuple(_freeze_json(item) for item in self.anomalies))

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def report_hash(self) -> str:
        return _sha256_json(self._body())

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id,
            "manifest_hash": self.manifest_hash,
            "authorized_window": self.authorized_window.to_dict(),
            "request_plan_hash": self.request_plan_hash,
            "request_count": self.request_count,
            "calendar_hash": self.calendar_hash,
            "session_count": self.session_count,
            "requested_security_count": len(self.requested_securities),
            "requested_securities": list(self.requested_securities),
            "state_counts": _thaw_json(self.state_counts),
            "securities": [_thaw_json(item) for item in self.securities],
            "raw_sources": _thaw_json(self.raw_sources),
            "anomalies": [_thaw_json(item) for item in self.anomalies],
            "research_ready": False,
            "research_blockers": list(self.research_blockers),
            "revision_status": "REQUIRES_ANOTHER_SEALED_SNAPSHOT",
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "report_hash": self.report_hash}

    def assert_research_ready(self) -> None:
        raise M1DataQualityError(
            "M1 snapshot 质量报告仍有未认证语义: " + ", ".join(self.research_blockers)
        )


def m1_snapshot_quality_report_from_dict(
    payload: Mapping[str, object],
) -> M1SnapshotQualityReport:
    """Strictly reconstruct and rehash a persisted M1 quality report."""
    expected = {
        "schema_version",
        "snapshot_id",
        "manifest_hash",
        "authorized_window",
        "request_plan_hash",
        "request_count",
        "calendar_hash",
        "session_count",
        "requested_security_count",
        "requested_securities",
        "state_counts",
        "securities",
        "raw_sources",
        "anomalies",
        "research_ready",
        "research_blockers",
        "revision_status",
        "report_hash",
    }
    if not isinstance(payload, Mapping) or set(payload) != expected:
        raise M1DataQualityError("M1 quality report 字段集非法")
    if (
        payload.get("schema_version") != _SCHEMA_VERSION
        or payload.get("research_ready") is not False
        or payload.get("revision_status") != "REQUIRES_ANOTHER_SEALED_SNAPSHOT"
    ):
        raise M1DataQualityError("M1 quality report 固定语义非法")
    window = payload.get("authorized_window")
    if not isinstance(window, Mapping) or set(window) != {"start", "end"}:
        raise M1DataQualityError("M1 quality report authorized_window 非法")
    requested = payload.get("requested_securities")
    requested_count = payload.get("requested_security_count")
    if (
        not isinstance(requested, list)
        or requested != sorted(set(requested))
        or any(
            not isinstance(code, str) or _A_SHARE_CODE_RE.fullmatch(code) is None
            for code in requested
        )
        or isinstance(requested_count, bool)
        or not isinstance(requested_count, int)
        or requested_count != len(requested)
    ):
        raise M1DataQualityError("M1 quality report requested securities 非法")
    request_count = _positive_integer(payload.get("request_count"), "request_count")
    session_count = _positive_integer(payload.get("session_count"), "session_count")
    state_counts = payload.get("state_counts")
    if (
        not isinstance(state_counts, Mapping)
        or any(
            not isinstance(key, str)
            or not key
            or isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for key, value in state_counts.items()
        )
        or sum(state_counts.values()) != session_count * len(requested)
    ):
        raise M1DataQualityError("M1 quality report state_counts 与网格不一致")
    securities = payload.get("securities")
    raw_sources = payload.get("raw_sources")
    anomalies = payload.get("anomalies")
    blockers = payload.get("research_blockers")
    if (
        not isinstance(securities, list)
        or len(securities) != len(requested)
        or any(not isinstance(item, Mapping) for item in securities)
        or not isinstance(raw_sources, Mapping)
        or not isinstance(anomalies, list)
        or any(not isinstance(item, Mapping) for item in anomalies)
        or not isinstance(blockers, list)
        or not blockers
        or len(blockers) != len(set(blockers))
        or any(not isinstance(item, str) or not item for item in blockers)
    ):
        raise M1DataQualityError("M1 quality report 诊断负载非法")
    try:
        report = M1SnapshotQualityReport(
            snapshot_id=str(payload["snapshot_id"]),
            manifest_hash=str(payload["manifest_hash"]),
            authorized_window=DateWindow(window["start"], window["end"]),
            request_plan_hash=str(payload["request_plan_hash"]),
            request_count=request_count,
            calendar_hash=str(payload["calendar_hash"]),
            session_count=session_count,
            requested_securities=tuple(requested),
            state_counts=state_counts,
            securities=tuple(securities),
            raw_sources=raw_sources,
            anomalies=tuple(anomalies),
            research_blockers=tuple(blockers),
        )
    except (TypeError, ValueError) as exc:
        raise M1DataQualityError(f"M1 quality report 不可重建: {type(exc).__name__}") from None
    if payload.get("report_hash") != report.report_hash or dict(payload) != report.to_dict():
        raise M1DataQualityError("M1 quality report hash/规范内容不一致")
    return report


@dataclass(frozen=True, slots=True)
class M1SnapshotRevisionReport:
    """Request-scope content differences between two sealed snapshots."""

    previous_identity: Mapping[str, object]
    current_identity: Mapping[str, object]
    unchanged_response_count: int
    changed_responses: tuple[Mapping[str, object], ...]
    added_request_scopes: tuple[Mapping[str, object], ...]
    removed_request_scopes: tuple[Mapping[str, object], ...]
    status: str
    research_blockers: tuple[str, ...]
    schema_version: int = _SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "previous_identity", _freeze_json(self.previous_identity))
        object.__setattr__(self, "current_identity", _freeze_json(self.current_identity))
        object.__setattr__(
            self,
            "changed_responses",
            tuple(_freeze_json(item) for item in self.changed_responses),
        )
        object.__setattr__(
            self,
            "added_request_scopes",
            tuple(_freeze_json(item) for item in self.added_request_scopes),
        )
        object.__setattr__(
            self,
            "removed_request_scopes",
            tuple(_freeze_json(item) for item in self.removed_request_scopes),
        )

    @property
    def report_hash(self) -> str:
        return _sha256_json(self._body())

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "previous_identity": _thaw_json(self.previous_identity),
            "current_identity": _thaw_json(self.current_identity),
            "unchanged_response_count": self.unchanged_response_count,
            "changed_response_count": len(self.changed_responses),
            "changed_responses": [_thaw_json(item) for item in self.changed_responses],
            "added_request_scope_count": len(self.added_request_scopes),
            "added_request_scopes": [_thaw_json(item) for item in self.added_request_scopes],
            "removed_request_scope_count": len(self.removed_request_scopes),
            "removed_request_scopes": [_thaw_json(item) for item in self.removed_request_scopes],
            "status": self.status,
            "research_ready": False,
            "research_blockers": list(self.research_blockers),
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "report_hash": self.report_hash}


@dataclass(frozen=True, slots=True)
class _RequestEvidence:
    endpoint: str
    params: Mapping[str, object]
    relative_path: str
    content_hash: str
    tabular_content_hash: str
    provider_response_body_hash: str | None
    row_count: int
    available_at: datetime

    @property
    def scope_key(self) -> tuple[str, str]:
        return self.endpoint, _canonical_json(_thaw_json(self.params))

    def scope_dict(self) -> dict[str, object]:
        return {
            "endpoint": self.endpoint,
            "params": _thaw_json(self.params),
            "relative_path": self.relative_path,
            "content_hash": self.content_hash,
            "tabular_content_hash": self.tabular_content_hash,
            "provider_response_body_hash": self.provider_response_body_hash,
            "row_count": self.row_count,
            "available_at": self.available_at.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class _LoadedEvidence:
    identity: Mapping[str, object]
    tables: Mapping[str, tuple[object, ...]]
    requests: Mapping[tuple[str, str], _RequestEvidence]
    plan_hash: str
    request_count: int
    provider_response_body_complete: bool


def assess_sealed_snapshot_quality(data_session: DevDataSession) -> M1SnapshotQualityReport:
    """Assess one sealed snapshot without assigning causes to missing rows."""
    evidence = _load_verified_evidence(data_session)
    calendar_shards = evidence.tables.get("trade_cal", ())
    daily_shards = evidence.tables.get("daily", ())
    if not calendar_shards or not daily_shards:
        raise M1DataQualityError("M1 质量报告需要 sealed trade_cal 和 daily")
    try:
        sessions = validate_sealed_trade_calendar_shards(
            calendar_shards,
            window=data_session.window,
        )
    except BenchmarkDataError as exc:
        raise M1DataQualityError(str(exc)) from exc

    daily, requested_codes, anomalies = _validated_daily_rows(
        daily_shards,
        window=data_session.window,
        sessions=sessions,
    )
    limit_reference_candidates = _stk_limit_reference_anomalies(
        evidence.tables.get("stk_limit", ()),
        daily=daily,
        window=data_session.window,
    )
    lifecycle, lifecycle_anomalies = _load_lifecycle(
        evidence.tables.get("stock_basic", ()),
        requested_codes=requested_codes,
    )
    anomalies.extend(lifecycle_anomalies)
    suspension_schedule = None
    if evidence.tables.get("suspend_d"):
        try:
            suspension_schedule = load_sealed_suspension_schedule(
                data_session,
                codes=requested_codes,
            )
        except SuspensionDataError as exc:
            raise M1DataQualityError(str(exc)) from exc
        anomalies.extend(
            {
                "kind": "AMBIGUOUS_SUSPEND_RESUME_EVENTS",
                "code": code,
                "trade_date": day.isoformat(),
            }
            for code, day in suspension_schedule.ambiguous_event_dates
        )
    limit_reference_anomalies = _actionable_stk_limit_reference_anomalies(
        limit_reference_candidates,
        lifecycle=lifecycle,
        suspension_schedule=suspension_schedule,
    )
    anomalies.extend(limit_reference_anomalies)

    state_counts: Counter[str] = Counter()
    security_reports: list[dict[str, object]] = []
    for code in requested_codes:
        code_states: Counter[str] = Counter()
        unknown_dates: list[date] = []
        listed, delisted, list_status = lifecycle.get(code, (None, None, None))
        observed_dates = sorted(
            day
            for observed_code, day in daily
            if observed_code == code and data_session.window.start <= day <= data_session.window.end
        )
        suspension_dates: list[date] = []
        for day in sessions:
            row = daily.get((code, day))
            suspension_events = (
                suspension_schedule.events.get((code, day), frozenset())
                if suspension_schedule is not None
                else frozenset()
            )
            if row is not None:
                state = "ACTIVE_OBSERVED"
                row_anomalies = _daily_row_anomalies(row)
                if row_anomalies:
                    state = "INVALID_OBSERVED"
                    anomalies.extend(
                        {
                            "kind": finding,
                            "code": code,
                            "trade_date": day.isoformat(),
                        }
                        for finding in row_anomalies
                    )
                if listed is not None and day < listed:
                    anomalies.append(
                        {
                            "kind": "QUOTE_BEFORE_LIST_DATE",
                            "code": code,
                            "trade_date": day.isoformat(),
                        }
                    )
                if delisted is not None and day >= delisted:
                    anomalies.append(
                        {
                            "kind": "QUOTE_ON_OR_AFTER_DELIST_DATE",
                            "code": code,
                            "trade_date": day.isoformat(),
                        }
                    )
            elif listed is not None and day < listed:
                state = "NOT_LISTED"
            elif delisted is not None and day >= delisted:
                state = "DELISTED"
            elif suspension_events == frozenset({"S"}):
                state = "SUSPENDED_OBSERVED"
                suspension_dates.append(day)
            else:
                state = "UNKNOWN_NO_QUOTE"
                unknown_dates.append(day)
                if suspension_events == frozenset({"R"}):
                    anomalies.append(
                        {
                            "kind": "RESUMPTION_EVENT_WITHOUT_DAILY_QUOTE",
                            "code": code,
                            "trade_date": day.isoformat(),
                        }
                    )
            state_counts[state] += 1
            code_states[state] += 1

        security_reports.append(
            {
                "code": code,
                "list_status": list_status,
                "list_date": listed.isoformat() if listed is not None else None,
                "delist_date": delisted.isoformat() if delisted is not None else None,
                "observed_daily_rows": len(observed_dates),
                "first_observed_date": observed_dates[0].isoformat() if observed_dates else None,
                "last_observed_date": observed_dates[-1].isoformat() if observed_dates else None,
                "state_counts": dict(sorted(code_states.items())),
                "blocked_event_count": len(unknown_dates),
                "blocked_event_dates": [day.isoformat() for day in unknown_dates],
                "blocked_event_dates_hash": _sha256_json(
                    [day.isoformat() for day in unknown_dates]
                ),
                "observed_suspension_count": len(suspension_dates),
                "observed_suspension_dates_hash": _sha256_json(
                    [day.isoformat() for day in suspension_dates]
                ),
            }
        )

    anomaly_payload = sorted(
        anomalies,
        key=lambda item: (
            str(item.get("kind", "")),
            str(item.get("code", "")),
            str(item.get("trade_date", "")),
        ),
    )
    blockers = [
        "historical_field_available_at_unverified",
        "provider_revision_history_unavailable",
        "stock_basic_point_in_time_unverified",
    ]
    blockers.append(
        "suspension_source_completeness_unverified"
        if suspension_schedule is not None
        else "suspension_source_unavailable"
    )
    if not evidence.provider_response_body_complete:
        blockers.append("provider_raw_http_bytes_not_preserved")
    if not evidence.tables.get("stock_basic"):
        blockers.append("stock_basic_missing")
    if state_counts["UNKNOWN_NO_QUOTE"]:
        blockers.append("unknown_no_quote_events_present")
    if limit_reference_anomalies:
        blockers.append("stk_limit_reference_unavailable")
    if anomaly_payload:
        blockers.append("market_data_anomalies_present")

    return M1SnapshotQualityReport(
        snapshot_id=str(evidence.identity["snapshot_id"]),
        manifest_hash=str(evidence.identity["manifest_hash"]),
        authorized_window=data_session.window,
        request_plan_hash=evidence.plan_hash,
        request_count=evidence.request_count,
        calendar_hash=_sha256_json([day.isoformat() for day in sessions]),
        session_count=len(sessions),
        requested_securities=requested_codes,
        state_counts=dict(sorted(state_counts.items())),
        securities=tuple(security_reports),
        raw_sources=_source_summaries(evidence.tables),
        anomalies=tuple(anomaly_payload),
        research_blockers=tuple(blockers),
    )


def compare_sealed_snapshot_revisions(
    previous_session: DevDataSession,
    current_session: DevDataSession,
) -> M1SnapshotRevisionReport:
    """Compare identical request scopes while keeping scope changes separate."""
    previous = _load_verified_evidence(previous_session)
    current = _load_verified_evidence(current_session)
    previous_keys = set(previous.requests)
    current_keys = set(current.requests)
    common = sorted(previous_keys & current_keys)
    changed: list[dict[str, object]] = []
    unchanged = 0
    capture_basis_changed = False
    for key in common:
        before = previous.requests[key]
        after = current.requests[key]
        same_table = (
            before.tabular_content_hash == after.tabular_content_hash
            and before.row_count == after.row_count
        )
        before_has_body = before.provider_response_body_hash is not None
        after_has_body = after.provider_response_body_hash is not None
        if before_has_body != after_has_body:
            capture_basis_changed = True
            interpretation = (
                "CAPTURE_EVIDENCE_FORMAT_CHANGED_TABULAR_CONTENT_UNCHANGED"
                if same_table
                else "CAPTURE_EVIDENCE_FORMAT_CHANGED_TABULAR_CONTENT_CHANGED"
            )
        elif before_has_body and after_has_body:
            if before.provider_response_body_hash == after.provider_response_body_hash:
                unchanged += 1
                continue
            interpretation = (
                "PROVIDER_HTTP_BODY_CHANGED_TABULAR_CONTENT_UNCHANGED"
                if same_table
                else "PROVIDER_RESPONSE_CONTENT_CHANGED_REVISION_SEMANTICS_UNVERIFIED"
            )
        elif same_table:
            unchanged += 1
            continue
        else:
            interpretation = "LEGACY_TABULAR_CONTENT_CHANGED_REVISION_SEMANTICS_UNVERIFIED"
        changed.append(
            {
                "endpoint": before.endpoint,
                "params": _thaw_json(before.params),
                "previous_content_hash": before.content_hash,
                "current_content_hash": after.content_hash,
                "previous_tabular_content_hash": before.tabular_content_hash,
                "current_tabular_content_hash": after.tabular_content_hash,
                "previous_provider_response_body_hash": before.provider_response_body_hash,
                "current_provider_response_body_hash": after.provider_response_body_hash,
                "previous_row_count": before.row_count,
                "current_row_count": after.row_count,
                "previous_available_at": before.available_at.isoformat(),
                "current_available_at": after.available_at.isoformat(),
                "interpretation": interpretation,
            }
        )
    added = tuple(
        current.requests[key].scope_dict() for key in sorted(current_keys - previous_keys)
    )
    removed = tuple(
        previous.requests[key].scope_dict() for key in sorted(previous_keys - current_keys)
    )
    if capture_basis_changed:
        status = "CAPTURE_EVIDENCE_FORMAT_CHANGED_NOT_A_PROVIDER_REVISION"
    elif changed:
        status = "PROVIDER_RESPONSE_CHANGE_OBSERVED_UNVERIFIED_SEMANTICS"
    else:
        status = "NO_COMMON_SCOPE_CONTENT_CHANGE_OBSERVED"
    blockers = [
        "provider_revision_ordering_unverified",
        "historical_available_at_unverified",
        "scope_add_remove_is_not_a_provider_revision",
        "row_business_keys_not_uniform_across_endpoints",
    ]
    if capture_basis_changed:
        blockers.append("capture_format_change_is_not_a_provider_revision")
    return M1SnapshotRevisionReport(
        previous_identity=previous.identity,
        current_identity=current.identity,
        unchanged_response_count=unchanged,
        changed_responses=tuple(changed),
        added_request_scopes=added,
        removed_request_scopes=removed,
        status=status,
        research_blockers=tuple(blockers),
    )


def _load_verified_evidence(data_session: DevDataSession) -> _LoadedEvidence:
    if not isinstance(data_session, DevDataSession):
        raise M1DataQualityError("M1 质量报告需要 DEV data session")
    identity = data_session.to_manifest_dict()
    manifest_hash = identity.get("manifest_hash")
    if not isinstance(manifest_hash, str) or _SHA256_RE.fullmatch(manifest_hash) is None:
        raise M1DataQualityError("M1 质量报告只允许 sealed DEV snapshot")
    if identity.get("authorized_window") != data_session.window.to_dict():
        raise M1DataQualityError("data session manifest window 身份不一致")

    try:
        table_names = data_session.sealed_raw_tables()
    except DataAccessDenied as exc:
        raise M1DataQualityError(str(exc)) from exc
    unknown = sorted(set(table_names) - set(_REGISTERED_COLUMNS))
    if unknown:
        raise M1DataQualityError(f"sealed snapshot 含未登记 RAW table: {unknown}")

    tables: dict[str, tuple[object, ...]] = {}
    requests: dict[tuple[str, str], _RequestEvidence] = {}
    plan_hashes: set[str] = set()
    plan_counts: set[int] = set()
    global_payload: list[dict[str, object]] = []
    provider_response_body_complete = True
    for table in table_names:
        shards = data_session.read_sealed_raw_parquet_table(table)
        if not shards:
            raise M1DataQualityError(f"manifest 声明 RAW table 但无对象: {table}")
        tables[table] = shards
        endpoint_hashes: set[str] = set()
        endpoint_counts: set[int] = set()
        endpoint_sequences: list[int] = []
        endpoint_payload: list[dict[str, object]] = []
        expected_columns = _REGISTERED_COLUMNS[table]
        for shard in shards:
            request = getattr(shard, "request", None)
            frame = getattr(shard, "frame", None)
            relative_path = str(getattr(shard, "relative_path", ""))
            if not isinstance(request, Mapping) or not isinstance(frame, pd.DataFrame):
                raise M1DataQualityError(f"{table} shard 缺少 request/frame")
            if tuple(frame.columns) != expected_columns:
                raise M1DataQualityError(f"{table} schema 与已登记契约不一致")
            if request.get("endpoint") != table or request.get("capture_format") != _CAPTURE_FORMAT:
                raise M1DataQualityError(f"{table} request endpoint/capture_format 不一致")
            declared_response = request.get("provider_response")
            response_body = getattr(shard, "provider_response_body", None)
            verified_response = getattr(shard, "provider_response", None)
            if declared_response is None and response_body is None and verified_response is None:
                provider_response_body_complete = False
            elif (
                not isinstance(declared_response, Mapping)
                or not isinstance(response_body, bytes)
                or not response_body
                or not isinstance(verified_response, Mapping)
                or _canonical_json(_thaw_json(declared_response))
                != _canonical_json(_thaw_json(verified_response))
                or hashlib.sha256(response_body).hexdigest() != declared_response.get("body_sha256")
                or len(response_body) != declared_response.get("body_size")
            ):
                raise M1DataQualityError(f"{table} provider response evidence 不完整")
            params = request.get("params")
            if not isinstance(params, Mapping):
                raise M1DataQualityError(f"{table} request.params 缺失")
            sequence = request.get("endpoint_sequence")
            endpoint_count = request.get("endpoint_request_count")
            endpoint_hash = request.get("endpoint_plan_hash")
            plan_hash = request.get("plan_hash")
            plan_count = request.get("plan_request_count")
            if (
                not isinstance(sequence, int)
                or isinstance(sequence, bool)
                or sequence <= 0
                or relative_path != f"{table}/request-{sequence:06d}.parquet"
            ):
                raise M1DataQualityError(f"{table} request sequence/path 无效")
            if (
                not isinstance(endpoint_count, int)
                or isinstance(endpoint_count, bool)
                or endpoint_count <= 0
                or not isinstance(plan_count, int)
                or isinstance(plan_count, bool)
                or plan_count <= 0
            ):
                raise M1DataQualityError(f"{table} request count 无效")
            if (
                not isinstance(endpoint_hash, str)
                or _SHA256_RE.fullmatch(endpoint_hash) is None
                or not isinstance(plan_hash, str)
                or _SHA256_RE.fullmatch(plan_hash) is None
            ):
                raise M1DataQualityError(f"{table} request plan hash 无效")
            content_hash = str(getattr(shard, "content_hash", ""))
            row_count = getattr(shard, "row_count", None)
            available_at = getattr(shard, "available_at", None)
            if (
                _SHA256_RE.fullmatch(content_hash) is None
                or not isinstance(row_count, int)
                or isinstance(row_count, bool)
                or row_count != len(frame)
                or not isinstance(available_at, datetime)
                or available_at.tzinfo is None
            ):
                raise M1DataQualityError(f"{table} shard manifest 身份无效")
            item = {
                "endpoint": table,
                "sequence": sequence,
                "params": _thaw_json(params),
                "relative_path": relative_path,
            }
            endpoint_payload.append(item)
            global_payload.append(item)
            endpoint_hashes.add(endpoint_hash)
            endpoint_counts.add(endpoint_count)
            endpoint_sequences.append(sequence)
            plan_hashes.add(plan_hash)
            plan_counts.add(plan_count)
            request_evidence = _RequestEvidence(
                endpoint=table,
                params=_freeze_json(params),
                relative_path=relative_path,
                content_hash=content_hash,
                tabular_content_hash=_frame_content_hash(frame),
                provider_response_body_hash=(
                    str(declared_response["body_sha256"])
                    if isinstance(declared_response, Mapping)
                    else None
                ),
                row_count=row_count,
                available_at=available_at,
            )
            if request_evidence.scope_key in requests:
                raise M1DataQualityError(f"{table} 含重复 request scope")
            requests[request_evidence.scope_key] = request_evidence

        if (
            endpoint_counts != {len(shards)}
            or sorted(endpoint_sequences) != list(range(1, len(shards) + 1))
            or endpoint_hashes != {_sha256_json(endpoint_payload)}
        ):
            raise M1DataQualityError(f"{table} endpoint request 集合不完整")

    if (
        plan_counts != {len(global_payload)}
        or len(plan_hashes) != 1
        or plan_hashes != {_sha256_json(global_payload)}
    ):
        raise M1DataQualityError("snapshot global request plan 集合不完整")
    plan_hash = next(iter(plan_hashes))
    return _LoadedEvidence(
        identity=MappingProxyType(dict(identity)),
        tables=MappingProxyType(tables),
        requests=MappingProxyType(requests),
        plan_hash=plan_hash,
        request_count=len(global_payload),
        provider_response_body_complete=provider_response_body_complete,
    )


def _validated_daily_rows(
    shards: tuple[object, ...],
    *,
    window: DateWindow,
    sessions: tuple[date, ...],
) -> tuple[dict[tuple[str, date], Mapping[str, object]], tuple[str, ...], list[dict[str, object]]]:
    rows: dict[tuple[str, date], Mapping[str, object]] = {}
    windows_by_code: dict[str, list[DateWindow]] = defaultdict(list)
    anomalies: list[dict[str, object]] = []
    for shard in shards:
        request = shard.request
        params = request["params"]
        if set(params) != {"ts_code", "start_date", "end_date", "fields"}:
            raise M1DataQualityError("daily request.params 不符合固定契约")
        code = str(params["ts_code"]).strip().upper()
        if _A_SHARE_CODE_RE.fullmatch(code) is None or params["fields"] != _DAILY_FIELDS:
            raise M1DataQualityError("daily request code/fields 无效")
        request_window = DateWindow(
            _compact_date(params["start_date"], "daily.start_date"),
            _compact_date(params["end_date"], "daily.end_date"),
        )
        windows_by_code[code].append(request_window)
        for raw in shard.frame.to_dict(orient="records"):
            row_code = str(raw["ts_code"]).strip().upper()
            day = _compact_date(raw["trade_date"], "daily.trade_date")
            if row_code != code or not request_window.contains(DateWindow(day, day)):
                raise M1DataQualityError("daily row 与 request 绑定不一致")
            key = (row_code, day)
            if key in rows:
                raise M1DataQualityError("daily 含跨 shard 重复主键")
            rows[key] = MappingProxyType(dict(raw))

    for code, windows in windows_by_code.items():
        ordered = sorted(windows, key=lambda item: (item.start, item.end))
        if any(
            current.start != previous.end + timedelta(days=1)
            for previous, current in pairwise(ordered)
        ):
            raise M1DataQualityError(f"daily {code} request 窗口不连续")
        coverage = DateWindow(ordered[0].start, ordered[-1].end)
        if not coverage.contains(window):
            raise M1DataQualityError(f"daily {code} request 未覆盖授权窗口")
    if not windows_by_code:
        raise M1DataQualityError("daily 没有已请求证券")
    session_set = set(sessions)
    for code, day in rows:
        if day not in session_set and window.start <= day <= window.end:
            anomalies.append(
                {
                    "kind": "DAILY_ROW_OUTSIDE_AUTHORIZED_SSE_CALENDAR",
                    "code": code,
                    "trade_date": day.isoformat(),
                }
            )
    return rows, tuple(sorted(windows_by_code)), anomalies


def _stk_limit_reference_anomalies(
    shards: tuple[object, ...],
    *,
    daily: Mapping[tuple[str, date], Mapping[str, object]],
    window: DateWindow,
) -> list[dict[str, object]]:
    """Report optional limit references that cannot be cross-checked.

    Official ``up_limit``/``down_limit`` remain usable provider observations;
    this diagnostic only states that neither the optional response
    ``pre_close`` nor a same-day sealed daily row can independently validate
    the pair.
    """
    anomalies: list[dict[str, object]] = []
    seen: set[tuple[str, date]] = set()
    for shard in shards:
        params = shard.request["params"]
        if set(params) != {"ts_code", "start_date", "end_date", "fields"}:
            raise M1DataQualityError("stk_limit request.params 不符合固定契约")
        code = str(params["ts_code"]).strip().upper()
        if _A_SHARE_CODE_RE.fullmatch(code) is None or params["fields"] != _STK_LIMIT_FIELDS:
            raise M1DataQualityError("stk_limit request code/fields 无效")
        request_window = DateWindow(
            _compact_date(params["start_date"], "stk_limit.start_date"),
            _compact_date(params["end_date"], "stk_limit.end_date"),
        )
        if request_window.end < window.start or request_window.start > window.end:
            raise M1DataQualityError("stk_limit request 未覆盖授权窗口")
        for raw in shard.frame.to_dict(orient="records"):
            row_code = str(raw["ts_code"]).strip().upper()
            day = _compact_date(raw["trade_date"], "stk_limit.trade_date")
            if row_code != code or not request_window.contains(DateWindow(day, day)):
                raise M1DataQualityError("stk_limit row 与 request 绑定不一致")
            key = (row_code, day)
            if key in seen:
                raise M1DataQualityError("stk_limit 含跨 shard 重复主键")
            seen.add(key)
            if pd.isna(raw["pre_close"]) and key not in daily:
                anomalies.append(
                    {
                        "kind": "STK_LIMIT_WITHOUT_PRE_CLOSE_OR_DAILY_REFERENCE",
                        "code": row_code,
                        "trade_date": day.isoformat(),
                        "limit_prices_source": "PROVIDER_OBSERVED",
                    }
                )
    return anomalies


def _actionable_stk_limit_reference_anomalies(
    candidates: list[dict[str, object]],
    *,
    lifecycle: Mapping[str, tuple[date | None, date | None, str | None]],
    suspension_schedule: object | None,
) -> list[dict[str, object]]:
    """Keep only missing references that could affect an executable session.

    A provider-observed limit price does not need an independent ``pre_close``
    cross-check on a day that is already proven non-tradable by lifecycle or a
    sealed suspension event.  Ambiguous same-day S/R evidence also makes the
    session non-executable, so the market-state blocker remains authoritative
    without adding a second, misleading limit-reference blocker.
    """
    unresolved: list[dict[str, object]] = []
    events = getattr(suspension_schedule, "events", {}) if suspension_schedule else {}
    for finding in candidates:
        code = str(finding["code"])
        day = date.fromisoformat(str(finding["trade_date"]))
        listed, delisted, _status = lifecycle.get(code, (None, None, None))
        if listed is not None and day < listed:
            continue
        if delisted is not None and day >= delisted:
            continue
        if "S" in events.get((code, day), frozenset()):
            continue
        unresolved.append(finding)
    return unresolved


def _load_lifecycle(
    shards: tuple[object, ...],
    *,
    requested_codes: tuple[str, ...],
) -> tuple[
    dict[str, tuple[date | None, date | None, str | None]],
    list[dict[str, object]],
]:
    lifecycle: dict[str, tuple[date | None, date | None, str | None]] = {}
    anomalies: list[dict[str, object]] = []
    requested = set(requested_codes)
    for shard in shards:
        params = shard.request["params"]
        if set(params) != {"list_status", "fields"}:
            raise M1DataQualityError("stock_basic request.params 不符合固定契约")
        request_status = str(params["list_status"]).strip().upper()
        if request_status not in {"L", "D", "P", "G"}:
            raise M1DataQualityError("stock_basic list_status 无效")
        for raw in shard.frame.to_dict(orient="records"):
            code = str(raw["ts_code"]).strip().upper()
            if code not in requested:
                continue
            status = str(raw["list_status"]).strip().upper()
            if status != request_status:
                raise M1DataQualityError("stock_basic row/request list_status 不一致")
            listed = _optional_compact_date(raw["list_date"], "stock_basic.list_date")
            delisted = _optional_compact_date(raw["delist_date"], "stock_basic.delist_date")
            if code in lifecycle:
                anomalies.append({"kind": "DUPLICATE_LIFECYCLE_ROWS", "code": code})
                continue
            if delisted is not None and (listed is None or delisted < listed):
                anomalies.append({"kind": "INVALID_LIFECYCLE_DATES", "code": code})
            lifecycle[code] = (listed, delisted, status)
    return lifecycle, anomalies


def _daily_row_anomalies(row: Mapping[str, object]) -> tuple[str, ...]:
    values: dict[str, float] = {}
    for field in (
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "change",
        "pct_chg",
        "vol",
        "amount",
    ):
        try:
            value = float(row[field])
        except (KeyError, TypeError, ValueError):
            return ("NON_NUMERIC_DAILY_VALUE",)
        if not math.isfinite(value):
            return ("NON_FINITE_DAILY_VALUE",)
        values[field] = value
    findings: list[str] = []
    if any(values[field] <= 0 for field in ("open", "high", "low", "close", "pre_close")):
        findings.append("NON_POSITIVE_DAILY_PRICE")
    if values["vol"] < 0 or values["amount"] < 0:
        findings.append("NEGATIVE_DAILY_VOLUME_OR_AMOUNT")
    if not (
        values["low"] <= values["open"] <= values["high"]
        and values["low"] <= values["close"] <= values["high"]
    ):
        findings.append("INVALID_DAILY_OHLC_RELATION")
    return tuple(findings)


def _source_summaries(tables: Mapping[str, tuple[object, ...]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for table, shards in sorted(tables.items()):
        fields = sorted({str(column) for shard in shards for column in shard.frame.columns})
        available = sorted(shard.available_at for shard in shards)
        result[f"tushare.{table}"] = {
            "request_count": len(shards),
            "row_count": sum(len(shard.frame) for shard in shards),
            "empty_response_count": sum(shard.frame.empty for shard in shards),
            "fields": fields,
            "first_available_at": available[0].isoformat(),
            "last_available_at": available[-1].isoformat(),
            "available_at_basis": "ACTUAL_CAPTURE_RECEIPT",
            "historical_point_in_time_status": "UNVERIFIED",
            "provider_response_body_count": sum(
                isinstance(getattr(shard, "provider_response_body", None), bytes)
                for shard in shards
            ),
            "provider_response_body_complete": all(
                isinstance(getattr(shard, "provider_response_body", None), bytes)
                for shard in shards
            ),
            "content_set_hash": _sha256_json(
                [
                    {
                        "relative_path": shard.relative_path,
                        "content_hash": shard.content_hash,
                        "row_count": shard.row_count,
                    }
                    for shard in shards
                ]
            ),
        }
    return result


def _frame_content_hash(frame: pd.DataFrame) -> str:
    """Hash validated table semantics independently of Parquet/container metadata."""
    payload = {
        "columns": [str(column) for column in frame.columns],
        "rows": [
            [_canonical_cell(value) for value in row]
            for row in frame.itertuples(index=False, name=None)
        ],
    }
    return _sha256_json(payload)


def _canonical_cell(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not math.isfinite(value):
            raise M1DataQualityError("verified RAW frame 含非有限数")
        return value
    if isinstance(value, (str, bool, int)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        return _canonical_cell(item())
    raise M1DataQualityError(f"verified RAW frame 含不可规范化值: {type(value).__name__}")


def _compact_date(value: object, label: str) -> date:
    text = str(value).strip()
    if len(text) != 8 or not text.isdigit():
        raise M1DataQualityError(f"{label} 必须是 YYYYMMDD")
    try:
        return date.fromisoformat(f"{text[:4]}-{text[4:6]}-{text[6:]}")
    except ValueError as exc:
        raise M1DataQualityError(f"{label} 日期无效") from exc


def _positive_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise M1DataQualityError(f"{label} 必须是正整数")
    return value


def _optional_compact_date(value: object, label: str) -> date | None:
    if value is None or pd.isna(value) or str(value).strip() in {"", "None", "<NA>"}:
        return None
    return _compact_date(value, label)


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(
        _thaw_json(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _freeze_json(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON 值不得含 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze_json(item) for key, item in sorted(value.items())}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    raise TypeError(f"值不可 JSON 序列化: {type(value).__name__}")


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw_json(item) for item in value]
    return value
