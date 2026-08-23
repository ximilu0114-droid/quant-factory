"""Sealed, diagnostic-only A-share dividend event ledger.

Tushare documents ``dividend`` as an all-history endpoint but publishes no
row cap, pagination contract, business key, revision ordering, or historical
availability timestamp.  This module therefore preserves a replayable ledger
and exposes anomalies; it deliberately does not turn provider ``cash_div``
into account cash or claim RESEARCH completeness.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from types import MappingProxyType

import pandas as pd

from src.data_access import DataAccessDenied, DateWindow, DevDataSession

_A_SHARE_CODE_RE = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
_DIVIDEND_COLUMNS = (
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
)
_DATE_COLUMNS = (
    "end_date",
    "ann_date",
    "record_date",
    "ex_date",
    "pay_date",
    "div_listdate",
    "imp_ann_date",
    "base_date",
)
_NUMERIC_COLUMNS = (
    "stk_div",
    "stk_bo_rate",
    "stk_co_rate",
    "cash_div",
    "cash_div_tax",
    "base_share",
)
_EXPECTED_FIELDS = ",".join(_DIVIDEND_COLUMNS)
_SCOPE = "provider_documented_all_history_by_ts_code"
_TRUNCATION = "INDETERMINATE_NO_DOCUMENTED_CAP_OR_PAGINATION"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class CorporateActionDataError(DataAccessDenied):
    """Sealed company-action data is missing, ambiguous, or not research-ready."""


@dataclass(frozen=True, slots=True)
class DividendEventCandidate:
    """One provider row whose process is exactly ``实施``.

    ``available_at`` is the actual snapshot receipt timestamp.  The provider's
    date-only implementation announcement is retained separately and never
    promoted to a fabricated intraday availability timestamp.
    """

    event_id: str
    code: str
    end_date: date | None
    announcement_date: date | None
    implementation_announcement_date: date | None
    record_date: date | None
    ex_date: date | None
    pay_date: date | None
    stock_list_date: date | None
    base_date: date | None
    stock_dividend_rate: float | None
    stock_bonus_rate: float | None
    capital_transfer_rate: float | None
    cash_after_tax_per_share: float | None
    cash_before_tax_per_share: float | None
    base_share_ten_thousand: float | None
    available_at: datetime
    source_relative_path: str
    source_row_ordinal: int
    anomalies: tuple[str, ...]

    @property
    def has_cash(self) -> bool:
        return any(
            value is not None and value > 0
            for value in (self.cash_after_tax_per_share, self.cash_before_tax_per_share)
        )

    @property
    def has_stock(self) -> bool:
        return any(
            value is not None and value > 0
            for value in (
                self.stock_dividend_rate,
                self.stock_bonus_rate,
                self.capital_transfer_rate,
            )
        )


@dataclass(frozen=True, slots=True)
class DividendEventLedger:
    """Manifest-bound event candidates plus explicit completeness blockers."""

    snapshot_id: str
    manifest_hash: str
    authorized_window: DateWindow
    requested_securities: tuple[str, ...]
    candidates: tuple[DividendEventCandidate, ...]
    row_count: int
    process_counts: Mapping[str, int]
    ambiguous_implementation_groups: tuple[tuple[str, str | None], ...]
    row_fingerprints: tuple[str, ...]
    observation_started_at: datetime
    observation_completed_at: datetime
    ledger_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "process_counts", MappingProxyType(dict(self.process_counts)))
        fingerprints = tuple(self.row_fingerprints)
        if fingerprints != tuple(sorted(fingerprints)):
            raise CorporateActionDataError("dividend row fingerprints 必须稳定排序")
        if any(
            not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None
            for value in fingerprints
        ):
            raise CorporateActionDataError("dividend row fingerprint 必须是 SHA-256")
        if self.row_count != len(fingerprints):
            raise CorporateActionDataError("dividend row_count 与 row fingerprints 不一致")
        counts = tuple(self.process_counts.values())
        if (
            any(
                not isinstance(count, int) or isinstance(count, bool) or count < 0
                for count in counts
            )
            or sum(counts) != self.row_count
        ):
            raise CorporateActionDataError("dividend process_counts 与 row_count 不一致")
        requested = tuple(self.requested_securities)
        if requested != tuple(sorted(set(requested))) or any(
            not isinstance(code, str) or _A_SHARE_CODE_RE.fullmatch(code) is None
            for code in requested
        ):
            raise CorporateActionDataError("dividend requested securities 必须规范且唯一排序")
        candidate_ids = {candidate.event_id for candidate in self.candidates}
        if not candidate_ids.issubset(set(fingerprints)):
            raise CorporateActionDataError("dividend candidate 不属于封存 row fingerprints")
        if any(candidate.code not in requested for candidate in self.candidates):
            raise CorporateActionDataError("dividend candidate 不属于请求证券集合")
        started = _utc_observation_time(self.observation_started_at, "observation_started_at")
        completed = _utc_observation_time(
            self.observation_completed_at,
            "observation_completed_at",
        )
        if completed < started:
            raise CorporateActionDataError("dividend observation 时间顺序无效")
        if any(
            not started
            <= _utc_observation_time(candidate.available_at, "candidate.available_at")
            <= completed
            for candidate in self.candidates
        ):
            raise CorporateActionDataError("dividend candidate available_at 超出观测窗口")
        if (
            not isinstance(self.manifest_hash, str)
            or _SHA256_RE.fullmatch(self.manifest_hash) is None
        ):
            raise CorporateActionDataError("dividend manifest_hash 必须是 SHA-256")
        if not isinstance(self.ledger_hash, str) or _SHA256_RE.fullmatch(self.ledger_hash) is None:
            raise CorporateActionDataError("dividend ledger_hash 必须是 SHA-256")
        object.__setattr__(self, "row_fingerprints", fingerprints)
        object.__setattr__(self, "observation_started_at", started)
        object.__setattr__(self, "observation_completed_at", completed)

    @property
    def reconciliation_blockers(self) -> tuple[str, ...]:
        """Data blockers that prevent market-data/event reconciliation certification."""
        blockers = [
            "provider_history_completeness_unverified",
            "provider_revision_history_unavailable",
            "historical_available_at_unverified",
        ]
        if self.ambiguous_implementation_groups:
            blockers.append("ambiguous_implemented_revisions")
        if self.exact_duplicate_excess_count:
            blockers.append("provider_exact_duplicate_rows")
        if any(event.anomalies for event in self.candidates):
            blockers.append("implemented_event_anomalies")
        return tuple(blockers)

    @property
    def exact_duplicate_pattern_count(self) -> int:
        return sum(count > 1 for count in Counter(self.row_fingerprints).values())

    @property
    def exact_duplicate_row_count(self) -> int:
        return sum(count for count in Counter(self.row_fingerprints).values() if count > 1)

    @property
    def exact_duplicate_excess_count(self) -> int:
        return sum(count - 1 for count in Counter(self.row_fingerprints).values() if count > 1)

    @property
    def accounting_blockers(self) -> tuple[str, ...]:
        """Account-specific blockers that do not invalidate price reconciliation."""
        return (
            "account_specific_dividend_tax_lots_not_modeled",
            "stock_delivery_and_fractional_share_rules_unverified",
        )

    @property
    def research_blockers(self) -> tuple[str, ...]:
        return self.reconciliation_blockers + self.accounting_blockers

    def assert_research_ready(self) -> None:
        """Always fail until completeness, PIT revisions, and tax lots are certified."""
        raise CorporateActionDataError(
            "dividend 事件账本仍为 DEMO/UNVERIFIED: " + ", ".join(self.research_blockers)
        )

    def assert_same_data_identity(self, identity: Mapping[str, object]) -> None:
        """Reject quote/event combinations from different session lineages."""
        expected = {
            "snapshot_id": self.snapshot_id,
            "manifest_hash": self.manifest_hash,
            "authorized_window": self.authorized_window.to_dict(),
        }
        if not isinstance(identity, Mapping) or dict(identity) != expected:
            raise CorporateActionDataError("行情与公司行动不是同一 data session/snapshot 身份")

    def implemented_between(
        self,
        start: date | str,
        end: date | str,
    ) -> tuple[DividendEventCandidate, ...]:
        window = DateWindow(start, end)
        if not self.authorized_window.contains(window):
            raise CorporateActionDataError("公司行动查询窗口超出 data session 授权范围")
        return tuple(
            event
            for event in self.candidates
            if event.ex_date is not None and window.start <= event.ex_date <= window.end
        )

    def diagnostics(self) -> dict[str, object]:
        anomaly_counts = Counter(
            anomaly for event in self.candidates for anomaly in event.anomalies
        )
        return {
            "mode": "sealed_dividend_event_ledger",
            "trust": "DEMO_UNVERIFIED",
            "snapshot_id": self.snapshot_id,
            "manifest_hash": self.manifest_hash,
            "authorized_window": self.authorized_window.to_dict(),
            "ledger_hash": self.ledger_hash,
            "observation_started_at": self.observation_started_at.isoformat(),
            "observation_completed_at": self.observation_completed_at.isoformat(),
            "requested_security_count": len(self.requested_securities),
            "raw_row_count": self.row_count,
            "exact_duplicate_row_count": self.exact_duplicate_row_count,
            "exact_duplicate_excess_count": self.exact_duplicate_excess_count,
            "exact_duplicate_pattern_count": self.exact_duplicate_pattern_count,
            "exact_duplicate_policy": "PRESERVE_RAW_AND_BLOCK_AMBIGUOUS_CONSUMPTION",
            "implemented_candidate_count": len(self.candidates),
            "process_counts": dict(self.process_counts),
            "anomaly_counts": dict(sorted(anomaly_counts.items())),
            "ambiguous_implementation_groups": [
                {"ts_code": code, "end_date": end_date}
                for code, end_date in self.ambiguous_implementation_groups
            ],
            "scope": _SCOPE,
            "completeness": "UNVERIFIED",
            "truncation": _TRUNCATION,
            "research_ready": False,
            "research_blockers": list(self.research_blockers),
            "reconciliation_blockers": list(self.reconciliation_blockers),
            "accounting_blockers": list(self.accounting_blockers),
        }


@dataclass(frozen=True, slots=True)
class DividendLedgerSnapshotDiff:
    """Replayable full-row fingerprint multiset difference between sealed captures.

    The provider publishes neither a business key nor a revision sequence.  A
    disappeared fingerprint therefore remains an observation, not evidence of
    cancellation, and an added fingerprint is not labeled as a new revision.
    """

    baseline_snapshot_id: str
    baseline_manifest_hash: str
    baseline_ledger_hash: str
    baseline_observation_started_at: datetime
    baseline_observation_completed_at: datetime
    current_snapshot_id: str
    current_manifest_hash: str
    current_ledger_hash: str
    current_observation_started_at: datetime
    current_observation_completed_at: datetime
    requested_securities: tuple[str, ...]
    added_row_fingerprints: tuple[str, ...]
    disappeared_row_fingerprints: tuple[str, ...]
    diff_hash: str

    @property
    def row_set_changed(self) -> bool:
        return bool(self.added_row_fingerprints or self.disappeared_row_fingerprints)

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def interpretation_blockers(self) -> tuple[str, ...]:
        return (
            "provider_business_key_unavailable",
            "provider_revision_sequence_unavailable",
            "provider_history_completeness_unverified",
            "row_disappearance_is_not_cancellation_proof",
            "historical_available_at_unverified",
        )

    def diagnostics(self) -> dict[str, object]:
        return {
            "mode": "sealed_dividend_full_row_fingerprint_multiset_diff",
            "trust": "DEMO_UNVERIFIED",
            "baseline_snapshot_id": self.baseline_snapshot_id,
            "baseline_manifest_hash": self.baseline_manifest_hash,
            "baseline_ledger_hash": self.baseline_ledger_hash,
            "baseline_observation_started_at": self.baseline_observation_started_at.isoformat(),
            "baseline_observation_completed_at": (
                self.baseline_observation_completed_at.isoformat()
            ),
            "current_snapshot_id": self.current_snapshot_id,
            "current_manifest_hash": self.current_manifest_hash,
            "current_ledger_hash": self.current_ledger_hash,
            "current_observation_started_at": self.current_observation_started_at.isoformat(),
            "current_observation_completed_at": self.current_observation_completed_at.isoformat(),
            "requested_securities": list(self.requested_securities),
            "added_row_count": len(self.added_row_fingerprints),
            "disappeared_row_count": len(self.disappeared_row_fingerprints),
            "added_row_fingerprints": list(self.added_row_fingerprints),
            "disappeared_row_fingerprints": list(self.disappeared_row_fingerprints),
            "row_set_changed": self.row_set_changed,
            "diff_hash": self.diff_hash,
            "research_ready": self.research_ready,
            "interpretation_blockers": list(self.interpretation_blockers),
        }

    def assert_research_ready(self) -> None:
        raise CorporateActionDataError(
            "dividend 跨快照行指纹差异仍为 DEMO/UNVERIFIED: "
            + ", ".join(self.interpretation_blockers)
        )


def compare_dividend_ledger_snapshots(
    baseline: DividendEventLedger,
    current: DividendEventLedger,
) -> DividendLedgerSnapshotDiff:
    """Compare captured row multisets without inventing revision semantics."""
    if not isinstance(baseline, DividendEventLedger) or not isinstance(
        current,
        DividendEventLedger,
    ):
        raise CorporateActionDataError("跨快照分红比较需要两个 DividendEventLedger")
    if baseline.requested_securities != current.requested_securities:
        raise CorporateActionDataError("跨快照分红比较要求完全相同的请求证券集合")
    if current.observation_started_at < baseline.observation_completed_at:
        raise CorporateActionDataError("current dividend snapshot 未在 baseline 观测完成后开始")

    baseline_rows = Counter(baseline.row_fingerprints)
    current_rows = Counter(current.row_fingerprints)
    added = tuple(sorted((current_rows - baseline_rows).elements()))
    disappeared = tuple(sorted((baseline_rows - current_rows).elements()))
    payload = {
        "baseline": {
            "snapshot_id": baseline.snapshot_id,
            "manifest_hash": baseline.manifest_hash,
            "ledger_hash": baseline.ledger_hash,
            "observation_started_at": baseline.observation_started_at.isoformat(),
            "observation_completed_at": baseline.observation_completed_at.isoformat(),
        },
        "current": {
            "snapshot_id": current.snapshot_id,
            "manifest_hash": current.manifest_hash,
            "ledger_hash": current.ledger_hash,
            "observation_started_at": current.observation_started_at.isoformat(),
            "observation_completed_at": current.observation_completed_at.isoformat(),
        },
        "requested_securities": list(baseline.requested_securities),
        "added_row_fingerprints": list(added),
        "disappeared_row_fingerprints": list(disappeared),
    }
    return DividendLedgerSnapshotDiff(
        baseline_snapshot_id=baseline.snapshot_id,
        baseline_manifest_hash=baseline.manifest_hash,
        baseline_ledger_hash=baseline.ledger_hash,
        baseline_observation_started_at=baseline.observation_started_at,
        baseline_observation_completed_at=baseline.observation_completed_at,
        current_snapshot_id=current.snapshot_id,
        current_manifest_hash=current.manifest_hash,
        current_ledger_hash=current.ledger_hash,
        current_observation_started_at=current.observation_started_at,
        current_observation_completed_at=current.observation_completed_at,
        requested_securities=baseline.requested_securities,
        added_row_fingerprints=added,
        disappeared_row_fingerprints=disappeared,
        diff_hash=hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest(),
    )


def load_dividend_event_ledger(data_session: DevDataSession) -> DividendEventLedger:
    """Load every manifest-verified ``dividend`` shard into an immutable ledger."""
    if not isinstance(data_session, DevDataSession):
        raise CorporateActionDataError("加载公司行动需要 DEV data session")
    manifest_hash = data_session.raw_permit.snapshot_manifest_hash
    if manifest_hash is None or data_session.qlib_permit.snapshot_manifest_hash != manifest_hash:
        raise CorporateActionDataError("公司行动只允许从 sealed DEV snapshot 读取")

    try:
        shards = data_session.read_sealed_raw_parquet_table("dividend")
    except DataAccessDenied as exc:
        raise CorporateActionDataError(exc.reason) from exc
    if not shards:
        raise CorporateActionDataError("所选 DEV snapshot 不含 dividend 数据")

    requested_codes: set[str] = set()
    process_counts: Counter[str] = Counter()
    candidates: list[DividendEventCandidate] = []
    row_fingerprints: list[str] = []
    candidate_inputs: dict[
        str,
        tuple[dict[str, object], datetime, str, int],
    ] = {}
    observation_times: list[datetime] = []
    implemented_groups: dict[tuple[str, str | None], set[str]] = defaultdict(set)

    for shard in shards:
        code = _validate_shard_contract(shard)
        available_at = _utc_observation_time(shard.available_at, "shard.available_at")
        observation_times.append(available_at)
        if code in requested_codes:
            raise CorporateActionDataError(f"dividend 含重复 ts_code 请求: {code}")
        requested_codes.add(code)
        frame = shard.frame.copy(deep=True)
        for ordinal, raw_row in enumerate(frame.to_dict(orient="records")):
            normalized = _normalize_row(raw_row, requested_code=code)
            fingerprint = _row_fingerprint(raw_row)
            row_fingerprints.append(fingerprint)
            process = str(normalized["div_proc"])
            process_counts[process] += 1
            if process != "实施":
                continue
            candidate_inputs.setdefault(
                fingerprint,
                (normalized, available_at, str(shard.relative_path), ordinal),
            )

    fingerprint_counts = Counter(row_fingerprints)
    for fingerprint, candidate_input in candidate_inputs.items():
        normalized, available_at, relative_path, ordinal = candidate_input
        event = _event_candidate(
            normalized,
            event_id=fingerprint,
            available_at=available_at,
            source_relative_path=relative_path,
            source_row_ordinal=ordinal,
            additional_anomalies=(
                ("provider_exact_duplicate_row",) if fingerprint_counts[fingerprint] > 1 else ()
            ),
        )
        candidates.append(event)
        implemented_groups[(event.code, _date_text(event.end_date))].add(fingerprint)

    ambiguous = tuple(
        sorted(
            (group for group, fingerprints in implemented_groups.items() if len(fingerprints) > 1),
            key=lambda group: (group[0], group[1] or ""),
        )
    )
    ledger_payload = {
        "snapshot_id": data_session.context.snapshot_id,
        "manifest_hash": manifest_hash,
        "authorized_window": data_session.window.to_dict(),
        "requested_securities": sorted(requested_codes),
        "row_fingerprints": sorted(row_fingerprints),
        "observation_started_at": min(observation_times).isoformat(),
        "observation_completed_at": max(observation_times).isoformat(),
    }
    ledger_hash = hashlib.sha256(_canonical_json(ledger_payload).encode("utf-8")).hexdigest()
    return DividendEventLedger(
        snapshot_id=data_session.context.snapshot_id,
        manifest_hash=manifest_hash,
        authorized_window=data_session.window,
        requested_securities=tuple(sorted(requested_codes)),
        candidates=tuple(sorted(candidates, key=_candidate_sort_key)),
        row_count=len(row_fingerprints),
        process_counts=dict(sorted(process_counts.items())),
        ambiguous_implementation_groups=ambiguous,
        row_fingerprints=tuple(sorted(row_fingerprints)),
        observation_started_at=min(observation_times),
        observation_completed_at=max(observation_times),
        ledger_hash=ledger_hash,
    )


def _validate_shard_contract(shard: object) -> str:
    frame = getattr(shard, "frame", None)
    request = getattr(shard, "request", None)
    if not isinstance(frame, pd.DataFrame) or not isinstance(request, Mapping):
        raise CorporateActionDataError("dividend shard 缺少 sealed frame/request 身份")
    if tuple(frame.columns) != _DIVIDEND_COLUMNS:
        raise CorporateActionDataError(f"dividend schema 必须精确为 {list(_DIVIDEND_COLUMNS)}")
    if request.get("endpoint") != "dividend":
        raise CorporateActionDataError("dividend shard request endpoint 不一致")
    params = request.get("params")
    if not isinstance(params, Mapping) or set(params) != {"ts_code", "fields"}:
        raise CorporateActionDataError("dividend request 必须是单证券全历史固定字段请求")
    code = str(params.get("ts_code", "")).strip().upper()
    if _A_SHARE_CODE_RE.fullmatch(code) is None or params.get("fields") != _EXPECTED_FIELDS:
        raise CorporateActionDataError("dividend request ts_code/fields 不符合封存契约")
    semantics = request.get("response_semantics")
    if not isinstance(semantics, Mapping):
        raise CorporateActionDataError("dividend shard 缺少 response_semantics")
    if (
        semantics.get("scope") != _SCOPE
        or semantics.get("completeness") != "UNVERIFIED"
        or semantics.get("truncation") != _TRUNCATION
        or semantics.get("trust") != "DEMO_UNVERIFIED"
    ):
        raise CorporateActionDataError("dividend shard 完整性/信任标签无效")
    expected_empty = "EMPTY_OBSERVED_AT_FETCH" if frame.empty else None
    if semantics.get("empty_response") != expected_empty:
        raise CorporateActionDataError("dividend shard empty_response 语义与内容不一致")
    duplicate_mask = frame.duplicated(keep=False)
    expected_duplicate_metrics = {
        "exact_duplicate_row_count": int(duplicate_mask.sum()),
        "exact_duplicate_excess_count": int(len(frame) - len(frame.drop_duplicates())),
        "exact_duplicate_pattern_count": int(frame.loc[duplicate_mask].drop_duplicates().shape[0]),
    }
    for field, expected in expected_duplicate_metrics.items():
        if field not in semantics:
            if expected:
                raise CorporateActionDataError(f"dividend shard 缺少 {field}")
            continue  # Backward-compatible zero for older sealed snapshots.
        actual = semantics.get(field)
        if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
            raise CorporateActionDataError(f"dividend shard {field} 与内容不一致")
    duplicate_policy = semantics.get("exact_duplicate_policy")
    expected_policy = "PRESERVE_RAW_AND_BLOCK_AMBIGUOUS_CONSUMPTION"
    if duplicate_policy not in (None, expected_policy) or (
        expected_duplicate_metrics["exact_duplicate_excess_count"] and duplicate_policy is None
    ):
        raise CorporateActionDataError("dividend shard exact_duplicate_policy 无效")
    expected_windows = {
        "knowledge_window": _frame_date_window(frame, ("ann_date", "imp_ann_date")),
        "operational_window": _frame_date_window(
            frame,
            ("record_date", "ex_date", "pay_date", "div_listdate"),
        ),
        "reference_window": _frame_date_window(frame, ("end_date", "base_date")),
    }
    for field, expected in expected_windows.items():
        actual = semantics.get(field)
        normalized_actual = dict(actual) if isinstance(actual, Mapping) else actual
        if normalized_actual != expected:
            raise CorporateActionDataError(f"dividend shard {field} 与内容不一致")
    available_at = getattr(shard, "available_at", None)
    if (
        not isinstance(available_at, datetime)
        or available_at.tzinfo is None
        or available_at.utcoffset() is None
    ):
        raise CorporateActionDataError("dividend shard 缺少实际 available_at")
    return code


def _frame_date_window(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
) -> dict[str, str] | None:
    observed: list[date] = []
    for column in columns:
        observed.extend(
            parsed
            for value in frame[column].tolist()
            if (parsed := _optional_compact_date(value, f"dividend.{column}")) is not None
        )
    if not observed:
        return None
    return {"start": min(observed).isoformat(), "end": max(observed).isoformat()}


def _normalize_row(row: Mapping[str, object], *, requested_code: str) -> dict[str, object]:
    if set(row) != set(_DIVIDEND_COLUMNS):
        raise CorporateActionDataError("dividend row 字段集不一致")
    code = _required_text(row["ts_code"], "dividend.ts_code").upper()
    if code != requested_code or _A_SHARE_CODE_RE.fullmatch(code) is None:
        raise CorporateActionDataError("dividend row ts_code 与 request 不一致")
    process = _required_text(row["div_proc"], "dividend.div_proc")
    normalized: dict[str, object] = {"ts_code": code, "div_proc": process}
    for column in _DATE_COLUMNS:
        normalized[column] = _optional_compact_date(row[column], f"dividend.{column}")
    for column in _NUMERIC_COLUMNS:
        normalized[column] = _optional_nonnegative_float(row[column], f"dividend.{column}")
    if not any(normalized[column] is not None for column in _DATE_COLUMNS):
        raise CorporateActionDataError("dividend row 至少需要一个可审计日期")
    return normalized


def _event_candidate(
    row: Mapping[str, object],
    *,
    event_id: str,
    available_at: datetime,
    source_relative_path: str,
    source_row_ordinal: int,
    additional_anomalies: tuple[str, ...] = (),
) -> DividendEventCandidate:
    anomalies: list[str] = list(additional_anomalies)
    ann = _as_date(row["ann_date"])
    imp_ann = _as_date(row["imp_ann_date"])
    record = _as_date(row["record_date"])
    ex_date = _as_date(row["ex_date"])
    pay = _as_date(row["pay_date"])
    stock_list = _as_date(row["div_listdate"])
    if imp_ann is None:
        anomalies.append("missing_implementation_announcement_date")
    if record is None:
        anomalies.append("missing_record_date")
    if ex_date is None:
        anomalies.append("missing_ex_date")
    if ann is not None and imp_ann is not None and ann > imp_ann:
        anomalies.append("announcement_after_implementation_announcement")
    if imp_ann is not None and record is not None and imp_ann > record:
        anomalies.append("implementation_announcement_after_record_date")
    if record is not None and ex_date is not None and record > ex_date:
        anomalies.append("record_date_after_ex_date")
    if ex_date is not None and pay is not None and ex_date > pay:
        anomalies.append("pay_date_before_ex_date")
    if ex_date is not None and stock_list is not None and ex_date > stock_list:
        anomalies.append("stock_list_date_before_ex_date")

    cash_after = _as_float(row["cash_div"])
    cash_before = _as_float(row["cash_div_tax"])
    stock_rates = (
        _as_float(row["stk_div"]),
        _as_float(row["stk_bo_rate"]),
        _as_float(row["stk_co_rate"]),
    )
    has_cash = any(value is not None and value > 0 for value in (cash_after, cash_before))
    has_stock = any(value is not None and value > 0 for value in stock_rates)
    if has_cash and pay is None:
        anomalies.append("cash_action_missing_pay_date")
    if has_stock and stock_list is None:
        anomalies.append("stock_action_missing_list_date")
    if has_cash and cash_before is None:
        anomalies.append("cash_action_missing_gross_amount")
    if not has_cash and not has_stock:
        anomalies.append("implemented_action_has_zero_entitlement")

    return DividendEventCandidate(
        event_id=event_id,
        code=str(row["ts_code"]),
        end_date=_as_date(row["end_date"]),
        announcement_date=ann,
        implementation_announcement_date=imp_ann,
        record_date=record,
        ex_date=ex_date,
        pay_date=pay,
        stock_list_date=stock_list,
        base_date=_as_date(row["base_date"]),
        stock_dividend_rate=stock_rates[0],
        stock_bonus_rate=stock_rates[1],
        capital_transfer_rate=stock_rates[2],
        cash_after_tax_per_share=cash_after,
        cash_before_tax_per_share=cash_before,
        base_share_ten_thousand=_as_float(row["base_share"]),
        available_at=available_at,
        source_relative_path=str(source_relative_path),
        source_row_ordinal=int(source_row_ordinal),
        anomalies=tuple(sorted(anomalies)),
    )


def _row_fingerprint(row: Mapping[str, object]) -> str:
    if set(row) != set(_DIVIDEND_COLUMNS):
        raise CorporateActionDataError("dividend row fingerprint 字段集不一致")
    payload = {
        column: _raw_fingerprint_value(row[column], column=column) for column in _DIVIDEND_COLUMNS
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _raw_fingerprint_value(value: object, *, column: str) -> dict[str, object]:
    """Canonicalize a captured cell while preserving null versus empty text."""
    if value is None or pd.isna(value):
        return {"kind": "null"}
    if column in _NUMERIC_COLUMNS:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise CorporateActionDataError(f"dividend.{column} 无法生成稳定行指纹") from exc
        if not math.isfinite(number):
            raise CorporateActionDataError(f"dividend.{column} 无法生成稳定行指纹")
        if number == 0:
            number = 0.0
        return {"kind": "number", "value": number}
    if not isinstance(value, str):
        raise CorporateActionDataError(f"dividend.{column} 无法生成稳定行指纹")
    return {"kind": "string", "value": value}


def _candidate_sort_key(event: DividendEventCandidate) -> tuple[str, date, str]:
    return event.code, event.ex_date or date.max, event.event_id


def _required_text(value: object, label: str) -> str:
    if value is None or pd.isna(value):
        raise CorporateActionDataError(f"{label} 不得为空")
    text = str(value).strip()
    if not text:
        raise CorporateActionDataError(f"{label} 不得为空")
    return text


def _optional_compact_date(value: object, label: str) -> date | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    text = str(value).strip()
    if not re.fullmatch(r"\d{8}", text):
        raise CorporateActionDataError(f"{label} 必须是 YYYYMMDD")
    try:
        return date.fromisoformat(f"{text[:4]}-{text[4:6]}-{text[6:8]}")
    except ValueError as exc:
        raise CorporateActionDataError(f"{label} 必须是有效 YYYYMMDD 日期") from exc


def _optional_nonnegative_float(value: object, label: str) -> float | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CorporateActionDataError(f"{label} 必须是数值") from exc
    if not math.isfinite(number) or number < 0:
        raise CorporateActionDataError(f"{label} 必须是有限非负数")
    return number


def _as_date(value: object) -> date | None:
    return value if isinstance(value, date) else None


def _as_float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _date_text(value: object) -> str | None:
    return value.isoformat() if isinstance(value, date) else None


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _utc_observation_time(value: object, label: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise CorporateActionDataError(f"dividend {label} 必须是带时区时间")
    return value.astimezone(UTC)
