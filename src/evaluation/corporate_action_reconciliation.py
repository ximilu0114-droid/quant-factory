"""Diagnostic reconciliation of sealed dividend events and daily market data.

This module intentionally does not post cash or shares.  It checks whether a
unique, implemented dividend row can explain the independently observed
ex-right reference price and adjacent raw adjustment factors.  Provider
history completeness, historical availability, tax lots, and delivery rules
remain unverified, so even a fully explained report is DEMO-only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from itertools import pairwise
from types import MappingProxyType

import numpy as np
import pandas as pd

from src.backtest.a_share_rules import DEFAULT_PRICE_TICK, MarketDataState
from src.data_access import DataAccessDenied, DateWindow, DevDataSession
from src.data_layer.corporate_actions import (
    CorporateActionDataError,
    DividendEventCandidate,
    DividendEventLedger,
)

_REQUIRED_QUOTE_COLUMNS = {
    "$close",
    "$pre_close",
    "$factor",
    "factor_source_available",
    "factor_observed",
    "pre_close_source_available",
    "pre_close_observed",
    "pre_close_derived",
    "market_state_code",
}
_BLOCKING_STATUSES = frozenset(
    {
        "UNKNOWN_ACTION",
        "EVENT_MISMATCH",
        "UNVERIFIABLE",
        "PRICE_RELATION_MATCHED_UNVERIFIED_SCOPE",
        "ZERO_TICK_RELATION_MATCHED_UNVERIFIED_SCOPE",
    }
)
_PRICE_TICK = Decimal(str(DEFAULT_PRICE_TICK))
_A_SHARE_CODE_RE = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
_SECURITY_DAILY_PARAMS = {"ts_code", "start_date", "end_date", "fields"}
_DAILY_COLUMNS = (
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
)
_ADJ_FACTOR_COLUMNS = ("ts_code", "trade_date", "adj_factor")
_DAILY_FIELDS = ",".join(_DAILY_COLUMNS)
_ADJ_FACTOR_FIELDS = ",".join(_ADJ_FACTOR_COLUMNS)
_SPECIAL_FORMULA_REASON = (
    "standard_formula_relation_matches_but_differential_or_special_formula_scope_is_unverified"
)


class CorporateActionReconciliationError(CorporateActionDataError):
    """The quote/event inputs cannot form a trustworthy reconciliation report."""


@dataclass(frozen=True, slots=True)
class _DailyMarketEvidence:
    close: float
    pre_close: float


@dataclass(frozen=True, slots=True)
class _SealedMarketEvidence:
    daily: Mapping[tuple[str, date], _DailyMarketEvidence]
    factors: Mapping[tuple[str, date], float]
    request_windows: tuple[DateWindow, ...]
    evidence_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "daily", MappingProxyType(dict(self.daily)))
        object.__setattr__(self, "factors", MappingProxyType(dict(self.factors)))


@dataclass(frozen=True, slots=True)
class CorporateActionReconciliationObservation:
    """One non-trivial daily reconciliation result."""

    code: str
    trade_date: date
    status: str
    reasons: tuple[str, ...]
    event_ids: tuple[str, ...]
    previous_close: float | None
    observed_pre_close: float | None
    expected_event_pre_close: float | None
    factor_implied_pre_close: float | None
    previous_factor: float | None
    current_factor: float | None

    @property
    def blocking(self) -> bool:
        return self.status in _BLOCKING_STATUSES

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["trade_date"] = self.trade_date.isoformat()
        payload["blocking"] = self.blocking
        return payload


@dataclass(frozen=True, slots=True)
class CorporateActionReconciliationReport:
    """Manifest-bound, replayable result of a full-pool daily scan."""

    snapshot_id: str
    manifest_hash: str
    authorized_window: DateWindow
    reconciliation_window: DateWindow
    ledger_hash: str
    market_evidence_hash: str
    quote_codes: tuple[str, ...]
    checked_calendar_rows: int
    checked_active_rows: int
    no_action_rows: int
    observations: tuple[CorporateActionReconciliationObservation, ...]
    status_counts: Mapping[str, int]
    scan_hash: str
    report_hash: str
    ledger_reconciliation_blockers: tuple[str, ...]
    accounting_blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "status_counts", MappingProxyType(dict(self.status_counts)))

    @property
    def unexplained_observation_count(self) -> int:
        return sum(observation.blocking for observation in self.observations)

    @property
    def reconciliation_passed(self) -> bool:
        return self.unexplained_observation_count == 0

    @property
    def research_ready(self) -> bool:
        # A clean price/factor match cannot certify an undocumented provider cap,
        # historical revision stream, PIT availability, or account tax/delivery.
        return False

    @property
    def research_blockers(self) -> tuple[str, ...]:
        blockers = list(self.ledger_reconciliation_blockers)
        if not self.reconciliation_passed:
            blockers.append("unexplained_or_unverifiable_company_actions")
        blockers.extend(self.accounting_blockers)
        return tuple(dict.fromkeys(blockers))

    def diagnostics(self) -> dict[str, object]:
        return {
            "mode": "sealed_dividend_market_reconciliation",
            "trust": "DEMO_UNVERIFIED",
            "snapshot_id": self.snapshot_id,
            "manifest_hash": self.manifest_hash,
            "authorized_window": self.authorized_window.to_dict(),
            "reconciliation_window": self.reconciliation_window.to_dict(),
            "ledger_hash": self.ledger_hash,
            "market_evidence_hash": self.market_evidence_hash,
            "scan_hash": self.scan_hash,
            "report_hash": self.report_hash,
            "quote_security_count": len(self.quote_codes),
            "checked_calendar_rows": self.checked_calendar_rows,
            "checked_active_rows": self.checked_active_rows,
            "no_action_rows": self.no_action_rows,
            "observation_count": len(self.observations),
            "status_counts": dict(self.status_counts),
            "unexplained_observation_count": self.unexplained_observation_count,
            "reconciliation_passed": self.reconciliation_passed,
            "research_ready": self.research_ready,
            "ledger_reconciliation_blockers": list(self.ledger_reconciliation_blockers),
            "accounting_blockers": list(self.accounting_blockers),
            "research_blockers": list(self.research_blockers),
            "observations": [observation.to_dict() for observation in self.observations],
        }

    def assert_research_ready(self) -> None:
        raise CorporateActionReconciliationError(
            "公司行动对账仍为 DEMO/UNVERIFIED: " + ", ".join(self.research_blockers)
        )


def reconcile_dividend_market_data(
    exchange: object,
    ledger: DividendEventLedger,
    *,
    window: DateWindow,
) -> CorporateActionReconciliationReport:
    """Reconcile all loaded securities over an explicit run-defined window.

    The function requires the exact sealed lineage, an independent official
    ``pre_close`` observation, and adjacent observed factors.  Derived
    ``pre_close`` values are deliberately rejected to prevent circular proof.
    """
    if not isinstance(ledger, DividendEventLedger):
        raise CorporateActionReconciliationError("公司行动对账需要 DividendEventLedger")
    if not isinstance(window, DateWindow):
        raise CorporateActionReconciliationError("公司行动对账必须显式提供 DateWindow")
    if not ledger.authorized_window.contains(window):
        raise CorporateActionReconciliationError("公司行动对账窗口超出 data session 授权范围")

    identity = getattr(exchange, "data_manifest", None)
    try:
        ledger.assert_same_data_identity(identity)
    except CorporateActionDataError as exc:
        raise CorporateActionReconciliationError(str(exc)) from exc

    quote_df = getattr(exchange, "_quote_df_raw", None)
    if not isinstance(quote_df, pd.DataFrame):
        raise CorporateActionReconciliationError("Exchange 缺少原始 quote frame")
    frame = _validated_quote_frame(quote_df)
    quote_codes = tuple(
        sorted(frame.index.get_level_values("instrument").astype(str).unique().tolist())
    )
    if quote_codes != tuple(sorted(ledger.requested_securities)):
        raise CorporateActionReconciliationError(
            "dividend 请求证券集必须与 Exchange 加载股票池完全一致"
        )
    data_session = getattr(exchange, "data_session", None)
    if not isinstance(data_session, DevDataSession):
        raise CorporateActionReconciliationError(
            "公司行动对账必须从 Exchange 的 sealed DevDataSession 读取 RAW 证据"
        )
    if data_session.to_manifest_dict() != identity:
        raise CorporateActionReconciliationError(
            "Exchange data_session 与记录的 data manifest 不一致"
        )
    evidence = _load_sealed_market_evidence(data_session, quote_codes)

    events_by_key: dict[tuple[str, date], list[DividendEventCandidate]] = defaultdict(list)
    for event in ledger.candidates:
        if event.ex_date is not None and window.start <= event.ex_date <= window.end:
            events_by_key[(event.code, event.ex_date)].append(event)

    observations: list[CorporateActionReconciliationObservation] = []
    status_counts: Counter[str] = Counter()
    scan_rows: list[dict[str, object]] = []
    seen_event_keys: set[tuple[str, date]] = set()
    checked_calendar_rows = 0
    checked_active_rows = 0
    no_action_rows = 0

    for code in quote_codes:
        code_frame = frame.xs(code, level="instrument").sort_index()
        prior_close, prior_factor = _seed_before_window(
            code_frame,
            window.start,
            code=code,
            evidence=evidence,
        )
        before_window = code_frame[code_frame.index.date < window.start]
        previous_calendar_date = (
            pd.Timestamp(before_window.index[-1]).date() if not before_window.empty else None
        )
        in_window = code_frame[
            (code_frame.index.date >= window.start) & (code_frame.index.date <= window.end)
        ]
        if in_window.empty:
            raise CorporateActionReconciliationError(
                f"quote frame 在对账窗口内缺少 {code} 交易日历行"
            )
        for timestamp, row in in_window.iterrows():
            trade_date = pd.Timestamp(timestamp).date()
            checked_calendar_rows += 1
            event_key = (code, trade_date)
            events = tuple(sorted(events_by_key.get(event_key, ()), key=lambda item: item.event_id))
            if events:
                seen_event_keys.add(event_key)

            daily = evidence.daily.get((code, trade_date))
            current_factor = evidence.factors.get((code, trade_date))
            close = daily.close if daily is not None else None
            if close is None:
                observation = _reconcile_no_close_row(
                    code=code,
                    trade_date=trade_date,
                    row=row,
                    events=events,
                    previous_close=prior_close,
                    previous_factor=prior_factor,
                    current_factor=current_factor,
                    previous_calendar_date=previous_calendar_date,
                )
                if observation is None:
                    status_counts["NO_MARKET_EXPECTED"] += 1
                    scan_rows.append(
                        {
                            "code": code,
                            "trade_date": trade_date.isoformat(),
                            "status": "NO_MARKET_EXPECTED",
                            "market_state_code": int(row["market_state_code"]),
                            "previous_factor": prior_factor,
                            "current_factor": current_factor,
                        }
                    )
                else:
                    observations.append(observation)
                    status_counts[observation.status] += 1
                    scan_rows.append(observation.to_dict())
                # Factor adjacency follows every exchange calendar session;
                # a missing raw factor deliberately breaks the next pair.
                prior_factor = current_factor
                previous_calendar_date = trade_date
                continue

            checked_active_rows += 1
            observation = _reconcile_active_row(
                code=code,
                trade_date=trade_date,
                row=row,
                events=events,
                previous_close=prior_close,
                previous_factor=prior_factor,
                current_factor=current_factor,
                raw_close=close,
                raw_pre_close=daily.pre_close,
                previous_calendar_date=previous_calendar_date,
            )
            if observation is None:
                no_action_rows += 1
                status_counts["NO_ACTION"] += 1
                scan_rows.append(
                    {
                        "code": code,
                        "trade_date": trade_date.isoformat(),
                        "status": "NO_ACTION",
                        "close": close,
                        "pre_close": daily.pre_close,
                        "factor": current_factor,
                    }
                )
            else:
                observations.append(observation)
                status_counts[observation.status] += 1
                scan_rows.append(observation.to_dict())

            # The current active row may seed the next active trading day even
            # when its Qlib execution view was unavailable.  Raw factor
            # adjacency follows each exchange calendar row without fallback.
            prior_close = close
            prior_factor = current_factor
            previous_calendar_date = trade_date

    for event_key, events in sorted(events_by_key.items()):
        if event_key in seen_event_keys:
            continue
        code, trade_date = event_key
        observation = _observation(
            code,
            trade_date,
            "UNVERIFIABLE",
            ("implemented_event_date_absent_from_quote_calendar",),
            tuple(events),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        observations.append(observation)
        status_counts[observation.status] += 1
        scan_rows.append(observation.to_dict())

    observations.sort(key=lambda item: (item.code, item.trade_date, item.status, item.event_ids))
    scan_rows.sort(key=_scan_sort_key)
    scan_hash = _sha256_json(scan_rows)
    status_payload = dict(sorted(status_counts.items()))
    report_payload = {
        "snapshot_id": ledger.snapshot_id,
        "manifest_hash": ledger.manifest_hash,
        "authorized_window": ledger.authorized_window.to_dict(),
        "reconciliation_window": window.to_dict(),
        "ledger_hash": ledger.ledger_hash,
        "market_evidence_hash": evidence.evidence_hash,
        "quote_codes": list(quote_codes),
        "checked_calendar_rows": checked_calendar_rows,
        "checked_active_rows": checked_active_rows,
        "no_action_rows": no_action_rows,
        "status_counts": status_payload,
        "scan_hash": scan_hash,
        "observations": [observation.to_dict() for observation in observations],
        "ledger_reconciliation_blockers": list(ledger.reconciliation_blockers),
        "accounting_blockers": list(ledger.accounting_blockers),
    }
    return CorporateActionReconciliationReport(
        snapshot_id=ledger.snapshot_id,
        manifest_hash=ledger.manifest_hash,
        authorized_window=ledger.authorized_window,
        reconciliation_window=window,
        ledger_hash=ledger.ledger_hash,
        market_evidence_hash=evidence.evidence_hash,
        quote_codes=quote_codes,
        checked_calendar_rows=checked_calendar_rows,
        checked_active_rows=checked_active_rows,
        no_action_rows=no_action_rows,
        observations=tuple(observations),
        status_counts=status_payload,
        scan_hash=scan_hash,
        report_hash=_sha256_json(report_payload),
        ledger_reconciliation_blockers=ledger.reconciliation_blockers,
        accounting_blockers=ledger.accounting_blockers,
    )


def _validated_quote_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame.index, pd.MultiIndex) or set(frame.index.names) != {
        "datetime",
        "instrument",
    }:
        raise CorporateActionReconciliationError(
            "quote frame 必须使用 (datetime, instrument) MultiIndex"
        )
    missing = sorted(_REQUIRED_QUOTE_COLUMNS - set(frame.columns))
    if missing:
        raise CorporateActionReconciliationError(f"quote frame 缺少对账字段: {missing}")
    if frame.index.has_duplicates:
        raise CorporateActionReconciliationError("quote frame 含重复证券交易日")
    normalized = frame.copy(deep=False)
    datetimes = pd.to_datetime(normalized.index.get_level_values("datetime"), errors="coerce")
    if datetimes.isna().any():
        raise CorporateActionReconciliationError("quote frame 含无效交易日")
    if any(
        timestamp.time() != pd.Timestamp(timestamp).normalize().time() for timestamp in datetimes
    ):
        raise CorporateActionReconciliationError("日频 quote frame 不得含日内时刻")
    return normalized.sort_index()


def _load_sealed_market_evidence(
    data_session: DevDataSession,
    quote_codes: tuple[str, ...],
) -> _SealedMarketEvidence:
    daily_rows, daily_windows, daily_inventory = _load_security_daily_table(
        data_session,
        endpoint="daily",
        expected_columns=_DAILY_COLUMNS,
        expected_fields=_DAILY_FIELDS,
        quote_codes=quote_codes,
    )
    factor_rows, factor_windows, factor_inventory = _load_security_daily_table(
        data_session,
        endpoint="adj_factor",
        expected_columns=_ADJ_FACTOR_COLUMNS,
        expected_fields=_ADJ_FACTOR_FIELDS,
        quote_codes=quote_codes,
    )
    if daily_windows != factor_windows:
        raise CorporateActionReconciliationError("sealed daily/adj_factor 请求窗口不一致")

    daily: dict[tuple[str, date], _DailyMarketEvidence] = {}
    for key, row in daily_rows.items():
        close = _positive_float(row["close"])
        pre_close = _positive_float(row["pre_close"])
        if close is None or pre_close is None:
            raise CorporateActionReconciliationError("sealed daily close/pre_close 必须为有限正数")
        daily[key] = _DailyMarketEvidence(close=close, pre_close=pre_close)

    factors: dict[tuple[str, date], float] = {}
    for key, row in factor_rows.items():
        factor = _positive_float(row["adj_factor"])
        if factor is None:
            raise CorporateActionReconciliationError("sealed adj_factor 必须为有限正数")
        factors[key] = factor

    evidence_payload = {
        "identity": data_session.to_manifest_dict(),
        "request_windows": [item.to_dict() for item in daily_windows],
        "daily_inventory": daily_inventory,
        "factor_inventory": factor_inventory,
        "daily_rows": [
            {
                "code": code,
                "trade_date": trade_date.isoformat(),
                "close": value.close,
                "pre_close": value.pre_close,
            }
            for (code, trade_date), value in sorted(daily.items())
        ],
        "factor_rows": [
            {
                "code": code,
                "trade_date": trade_date.isoformat(),
                "adj_factor": value,
            }
            for (code, trade_date), value in sorted(factors.items())
        ],
    }
    return _SealedMarketEvidence(
        daily=daily,
        factors=factors,
        request_windows=daily_windows,
        evidence_hash=_sha256_json(evidence_payload),
    )


def _load_security_daily_table(
    data_session: DevDataSession,
    *,
    endpoint: str,
    expected_columns: tuple[str, ...],
    expected_fields: str,
    quote_codes: tuple[str, ...],
) -> tuple[
    dict[tuple[str, date], dict[str, object]],
    tuple[DateWindow, ...],
    list[dict[str, object]],
]:
    try:
        shards = data_session.read_sealed_raw_parquet_table(endpoint)
    except DataAccessDenied as exc:
        raise CorporateActionReconciliationError(
            f"sealed {endpoint} RAW 证据读取失败: {type(exc).__name__}"
        ) from None
    if not shards:
        raise CorporateActionReconciliationError(f"sealed snapshot 缺少 {endpoint} RAW 证据")

    rows: dict[tuple[str, date], dict[str, object]] = {}
    windows_by_code: dict[str, list[DateWindow]] = defaultdict(list)
    requested_codes: set[str] = set()
    endpoint_payload: list[dict[str, object]] = []
    endpoint_hashes: set[str] = set()
    endpoint_counts: set[int] = set()
    sequences: list[int] = []
    inventory: list[dict[str, object]] = []

    for shard in shards:
        request = getattr(shard, "request", None)
        frame = getattr(shard, "frame", None)
        relative_path = str(getattr(shard, "relative_path", ""))
        if (
            not isinstance(request, Mapping)
            or not isinstance(frame, pd.DataFrame)
            or getattr(shard, "source", None) != f"tushare.{endpoint}"
        ):
            raise CorporateActionReconciliationError(f"{endpoint} shard 缺少 sealed 来源身份")
        if request.get("capture_format") != "tushare-dataframe-parquet-v1":
            raise CorporateActionReconciliationError(f"{endpoint} shard capture_format 不一致")
        if request.get("endpoint") != endpoint:
            raise CorporateActionReconciliationError(f"{endpoint} shard endpoint 不一致")
        params = request.get("params")
        if not isinstance(params, Mapping) or set(params) != _SECURITY_DAILY_PARAMS:
            raise CorporateActionReconciliationError(f"{endpoint} request params 不符合固定契约")
        code = str(params.get("ts_code", "")).strip().upper()
        if _A_SHARE_CODE_RE.fullmatch(code) is None or code not in quote_codes:
            raise CorporateActionReconciliationError(f"{endpoint} request 含股票池外证券")
        if params.get("fields") != expected_fields:
            raise CorporateActionReconciliationError(f"{endpoint} request fields 不符合固定契约")
        request_window = DateWindow(
            _parse_compact_date(params.get("start_date"), f"{endpoint}.start_date"),
            _parse_compact_date(params.get("end_date"), f"{endpoint}.end_date"),
        )
        requested_codes.add(code)
        windows_by_code[code].append(request_window)

        sequence = request.get("endpoint_sequence")
        count = request.get("endpoint_request_count")
        endpoint_hash = request.get("endpoint_plan_hash")
        if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence <= 0:
            raise CorporateActionReconciliationError(f"{endpoint} endpoint_sequence 无效")
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise CorporateActionReconciliationError(f"{endpoint} endpoint_request_count 无效")
        if (
            not isinstance(endpoint_hash, str)
            or re.fullmatch(r"[0-9a-f]{64}", endpoint_hash) is None
        ):
            raise CorporateActionReconciliationError(f"{endpoint} endpoint_plan_hash 无效")
        expected_path = f"{endpoint}/request-{sequence:06d}.parquet"
        if relative_path != expected_path:
            raise CorporateActionReconciliationError(f"{endpoint} shard path/sequence 不一致")
        sequences.append(sequence)
        endpoint_counts.add(count)
        endpoint_hashes.add(endpoint_hash)
        payload_item = {
            "endpoint": endpoint,
            "sequence": sequence,
            "params": dict(params),
            "relative_path": relative_path,
        }
        endpoint_payload.append(payload_item)

        if tuple(frame.columns) != expected_columns:
            raise CorporateActionReconciliationError(
                f"{endpoint} schema 必须精确为 {list(expected_columns)}"
            )
        for raw_row in frame.to_dict(orient="records"):
            row_code = str(raw_row["ts_code"]).strip().upper()
            trade_date = _parse_compact_date(
                raw_row["trade_date"],
                f"{endpoint}.trade_date",
            )
            if row_code != code or not request_window.contains(DateWindow(trade_date, trade_date)):
                raise CorporateActionReconciliationError(f"{endpoint} row 与 request 绑定不一致")
            key = (row_code, trade_date)
            if key in rows:
                raise CorporateActionReconciliationError(f"{endpoint} 含跨 shard 重复主键")
            rows[key] = raw_row

        inventory.append(
            {
                "relative_path": relative_path,
                "content_hash": str(getattr(shard, "content_hash", "")),
                "row_count": int(getattr(shard, "row_count", -1)),
                "request": payload_item,
            }
        )

    if requested_codes != set(quote_codes):
        raise CorporateActionReconciliationError(f"{endpoint} 请求证券集与 Exchange 不一致")
    if endpoint_counts != {len(shards)} or sequences != list(range(1, len(shards) + 1)):
        raise CorporateActionReconciliationError(f"{endpoint} endpoint request 序列不完整")
    if len(endpoint_hashes) != 1 or _sha256_json(endpoint_payload) not in endpoint_hashes:
        raise CorporateActionReconciliationError(f"{endpoint} endpoint_plan_hash 复验失败")

    common_windows: tuple[DateWindow, ...] | None = None
    for code in quote_codes:
        windows = tuple(sorted(windows_by_code[code], key=lambda item: (item.start, item.end)))
        for previous, current in pairwise(windows):
            if current.start != previous.end + timedelta(days=1):
                raise CorporateActionReconciliationError(f"{endpoint} {code} 请求窗口不连续")
        if not windows:
            raise CorporateActionReconciliationError(f"{endpoint} {code} 没有请求覆盖")
        if common_windows is None:
            common_windows = windows
        elif windows != common_windows:
            raise CorporateActionReconciliationError(f"{endpoint} 各证券请求窗口不一致")
    assert common_windows is not None
    coverage = DateWindow(common_windows[0].start, common_windows[-1].end)
    if not coverage.contains(data_session.window):
        raise CorporateActionReconciliationError(f"{endpoint} 请求窗口未覆盖 data session")
    inventory.sort(key=lambda item: str(item["relative_path"]))
    return rows, common_windows, inventory


def _seed_before_window(
    frame: pd.DataFrame,
    start: date,
    *,
    code: str,
    evidence: _SealedMarketEvidence,
) -> tuple[float | None, float | None]:
    previous = frame[frame.index.date < start]
    if previous.empty:
        return None, None
    immediate_previous_date = pd.Timestamp(previous.index[-1]).date()
    immediate_factor = evidence.factors.get((code, immediate_previous_date))
    previous_close: float | None = None
    for timestamp in previous.index[::-1]:
        daily = evidence.daily.get((code, pd.Timestamp(timestamp).date()))
        if daily is not None:
            previous_close = daily.close
            break
    return previous_close, immediate_factor


def _reconcile_no_close_row(
    *,
    code: str,
    trade_date: date,
    row: pd.Series,
    events: tuple[DividendEventCandidate, ...],
    previous_close: float | None,
    previous_factor: float | None,
    current_factor: float | None,
    previous_calendar_date: date | None,
) -> CorporateActionReconciliationObservation | None:
    _validate_qlib_execution_view(
        row,
        raw_close=None,
        raw_pre_close=None,
        raw_factor=current_factor,
    )
    try:
        market_state = MarketDataState(int(row["market_state_code"]))
    except (TypeError, ValueError) as exc:
        raise CorporateActionReconciliationError("market_state_code 无效") from exc

    reasons: list[str] = []
    if events:
        reasons.append("implemented_event_has_no_raw_daily_close")
        if any(event.record_date != previous_calendar_date for event in events):
            reasons.append("record_date_is_not_previous_exchange_trading_day")
        if any(event.anomalies for event in events):
            reasons.append("implemented_event_has_anomalies")
    if previous_factor is not None and current_factor is not None:
        if _decimal(previous_factor) != _decimal(current_factor):
            reasons.append("factor_transition_on_no_close_row")
    elif market_state not in {MarketDataState.NOT_LISTED, MarketDataState.DELISTED}:
        reasons.append("unknown_no_quote_missing_adjacent_raw_factor")

    if market_state not in {MarketDataState.NOT_LISTED, MarketDataState.DELISTED}:
        reasons.append("no_quote_state_is_not_lifecycle_explained")
    if not reasons:
        return None
    status = (
        "UNKNOWN_ACTION"
        if not events and "factor_transition_on_no_close_row" in reasons
        else "UNVERIFIABLE"
    )
    return _observation(
        code,
        trade_date,
        status,
        tuple(sorted(set(reasons))),
        events,
        previous_close,
        None,
        None,
        None,
        previous_factor,
        current_factor,
    )


def _validate_qlib_execution_view(
    row: pd.Series,
    *,
    raw_close: float | None,
    raw_pre_close: float | None,
    raw_factor: float | None,
) -> None:
    qlib_close = _positive_float(row["$close"])
    if (raw_close is None) != (qlib_close is None):
        raise CorporateActionReconciliationError("sealed RAW daily 与 Qlib close 可用性不一致")
    if (
        raw_close is not None
        and qlib_close is not None
        and _price_tick_units(raw_close) != _price_tick_units(qlib_close)
    ):
        raise CorporateActionReconciliationError("sealed RAW daily 与 Qlib close 价格档不一致")

    pre_source = _strict_bool(row["pre_close_source_available"], "pre_close_source_available")
    pre_observed = _strict_bool(row["pre_close_observed"], "pre_close_observed")
    pre_derived = _strict_bool(row["pre_close_derived"], "pre_close_derived")
    if raw_pre_close is not None:
        qlib_pre_close = _positive_float(row["$pre_close"])
        if not pre_source or not pre_observed or pre_derived or qlib_pre_close is None:
            raise CorporateActionReconciliationError(
                "sealed RAW pre_close 未在 Qlib 执行视图中保留独立观测身份"
            )
        if _price_tick_units(raw_pre_close) != _price_tick_units(qlib_pre_close):
            raise CorporateActionReconciliationError(
                "sealed RAW daily 与 Qlib pre_close 价格档不一致"
            )

    factor_source = _strict_bool(row["factor_source_available"], "factor_source_available")
    factor_observed = _strict_bool(row["factor_observed"], "factor_observed")
    qlib_factor = _positive_float(row["$factor"])
    if raw_factor is None:
        if factor_observed:
            raise CorporateActionReconciliationError(
                "Qlib factor 标记为 observed，但 sealed RAW 没有同日 adj_factor"
            )
        return
    if not factor_source or not factor_observed or qlib_factor is None:
        raise CorporateActionReconciliationError(
            "sealed RAW adj_factor 未在 Qlib 执行视图中保留 observed 身份"
        )
    expected_float32 = float(np.float32(raw_factor))
    if _decimal(qlib_factor) != _decimal(expected_float32):
        raise CorporateActionReconciliationError(
            "sealed RAW adj_factor 与 Qlib float32 执行视图不一致"
        )


def _reconcile_active_row(
    *,
    code: str,
    trade_date: date,
    row: pd.Series,
    events: tuple[DividendEventCandidate, ...],
    previous_close: float | None,
    previous_factor: float | None,
    current_factor: float | None,
    raw_close: float,
    raw_pre_close: float,
    previous_calendar_date: date | None,
) -> CorporateActionReconciliationObservation | None:
    reasons: list[str] = []
    if code.endswith(".BJ"):
        reasons.append("bse_ex_right_rule_not_certified")
    if previous_close is None or previous_factor is None:
        reasons.append("missing_observed_pre_window_seed")

    pre_close = _positive_float(raw_pre_close)
    pre_source = _strict_bool(row["pre_close_source_available"], "pre_close_source_available")
    pre_observed = _strict_bool(row["pre_close_observed"], "pre_close_observed")
    pre_derived = _strict_bool(row["pre_close_derived"], "pre_close_derived")
    if pre_observed and (not pre_source or pre_derived):
        raise CorporateActionReconciliationError("pre_close 来源标记自相矛盾")
    if not pre_observed or pre_close is None:
        reasons.append("official_pre_close_not_observed")
    if pre_derived:
        reasons.append("pre_close_is_factor_derived")

    _validate_qlib_execution_view(
        row,
        raw_close=raw_close,
        raw_pre_close=pre_close,
        raw_factor=current_factor,
    )
    if current_factor is None:
        reasons.append("current_raw_factor_not_observed")
    if len(events) > 1:
        reasons.append("multiple_implemented_events_on_same_ex_date")
    if events and any(event.anomalies for event in events):
        reasons.append("implemented_event_has_anomalies")
    if events and any(event.record_date != previous_calendar_date for event in events):
        reasons.append("record_date_is_not_previous_exchange_trading_day")
    if reasons:
        return _observation(
            code,
            trade_date,
            "UNVERIFIABLE",
            tuple(sorted(set(reasons))),
            events,
            previous_close,
            pre_close,
            None,
            None,
            previous_factor,
            current_factor,
        )

    assert previous_close is not None
    assert previous_factor is not None
    assert pre_close is not None
    assert current_factor is not None
    observed_tick = _price_tick_units(pre_close)
    previous_tick = _price_tick_units(previous_close)
    factor_implied = _factor_implied_pre_close(previous_close, previous_factor, current_factor)
    factor_tick = _price_tick_units(factor_implied)
    factor_changed = _decimal(previous_factor) != _decimal(current_factor)

    if not events:
        if observed_tick == previous_tick and factor_tick == previous_tick and not factor_changed:
            return None
        unknown_reasons: list[str] = []
        if observed_tick != previous_tick:
            unknown_reasons.append("reference_price_changed_without_unique_event")
        if factor_changed:
            unknown_reasons.append("factor_transition_without_unique_event")
        if factor_tick != observed_tick:
            unknown_reasons.append("factor_and_official_reference_price_disagree")
        return _observation(
            code,
            trade_date,
            "UNKNOWN_ACTION",
            tuple(unknown_reasons),
            events,
            previous_close,
            pre_close,
            None,
            factor_implied,
            previous_factor,
            current_factor,
        )

    event = events[0]
    expected, formula_reasons = _event_reference_price(previous_close, event)
    if formula_reasons:
        return _observation(
            code,
            trade_date,
            "UNVERIFIABLE",
            formula_reasons,
            events,
            previous_close,
            pre_close,
            expected,
            factor_implied,
            previous_factor,
            current_factor,
        )
    assert expected is not None
    expected_tick = _price_tick_units(expected)
    mismatch_reasons: list[str] = []
    if observed_tick != expected_tick:
        mismatch_reasons.append("official_reference_price_does_not_match_event_formula")
    if factor_tick != expected_tick:
        mismatch_reasons.append("factor_implied_price_does_not_match_event_formula")
    if mismatch_reasons:
        return _observation(
            code,
            trade_date,
            "EVENT_MISMATCH",
            tuple(mismatch_reasons),
            events,
            previous_close,
            pre_close,
            expected,
            factor_implied,
            previous_factor,
            current_factor,
        )
    status = (
        "ZERO_TICK_RELATION_MATCHED_UNVERIFIED_SCOPE"
        if expected_tick == previous_tick
        else "PRICE_RELATION_MATCHED_UNVERIFIED_SCOPE"
    )
    return _observation(
        code,
        trade_date,
        status,
        (_SPECIAL_FORMULA_REASON,),
        events,
        previous_close,
        pre_close,
        expected,
        factor_implied,
        previous_factor,
        current_factor,
    )


def _event_reference_price(
    previous_close: float,
    event: DividendEventCandidate,
) -> tuple[float | None, tuple[str, ...]]:
    reasons: list[str] = []
    cash = event.cash_before_tax_per_share
    total_stock = event.stock_dividend_rate
    bonus = event.stock_bonus_rate
    transfer = event.capital_transfer_rate
    if cash is None:
        reasons.append("gross_cash_per_share_missing_null_is_not_zero")
    if total_stock is None or bonus is None or transfer is None:
        reasons.append("stock_rate_component_missing_null_is_not_zero")
    elif _decimal(total_stock) != _decimal(bonus) + _decimal(transfer):
        reasons.append("stock_total_does_not_equal_bonus_plus_transfer")
    if reasons:
        return None, tuple(reasons)

    assert cash is not None
    assert total_stock is not None
    numerator = _decimal(previous_close) - _decimal(cash)
    denominator = Decimal(1) + _decimal(total_stock)
    if numerator <= 0 or denominator <= 0:
        return None, ("event_formula_produces_non_positive_reference_price",)
    return float(numerator / denominator), ()


def _factor_implied_pre_close(
    previous_close: float,
    previous_factor: float,
    current_factor: float,
) -> float:
    return float(_decimal(previous_close) * _decimal(previous_factor) / _decimal(current_factor))


def _strict_bool(value: object, label: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise CorporateActionReconciliationError(f"{label} 必须是 bool")


def _parse_compact_date(value: object, label: str) -> date:
    text = str(value).strip()
    if re.fullmatch(r"\d{8}", text) is None:
        raise CorporateActionReconciliationError(f"{label} 必须是 YYYYMMDD")
    try:
        return date.fromisoformat(f"{text[:4]}-{text[4:6]}-{text[6:8]}")
    except ValueError as exc:
        raise CorporateActionReconciliationError(f"{label} 必须是有效日期") from exc


def _positive_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _decimal(value: float) -> Decimal:
    try:
        result = Decimal(str(float(value)))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise CorporateActionReconciliationError("对账数值无法转为 Decimal") from exc
    if not result.is_finite():
        raise CorporateActionReconciliationError("对账数值必须有限")
    return result


def _price_tick_units(value: float) -> int:
    price = _decimal(value)
    if price <= 0:
        raise CorporateActionReconciliationError("对账价格必须为正数")
    return int((price / _PRICE_TICK).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _observation(
    code: str,
    trade_date: date,
    status: str,
    reasons: tuple[str, ...],
    events: tuple[DividendEventCandidate, ...],
    previous_close: float | None,
    observed_pre_close: float | None,
    expected_event_pre_close: float | None,
    factor_implied_pre_close: float | None,
    previous_factor: float | None,
    current_factor: float | None,
) -> CorporateActionReconciliationObservation:
    return CorporateActionReconciliationObservation(
        code=code,
        trade_date=trade_date,
        status=status,
        reasons=tuple(reasons),
        event_ids=tuple(sorted(event.event_id for event in events)),
        previous_close=previous_close,
        observed_pre_close=observed_pre_close,
        expected_event_pre_close=expected_event_pre_close,
        factor_implied_pre_close=factor_implied_pre_close,
        previous_factor=previous_factor,
        current_factor=current_factor,
    )


def _scan_sort_key(payload: Mapping[str, object]) -> tuple[str, str, str]:
    return (
        str(payload.get("code", "")),
        str(payload.get("trade_date", "")),
        str(payload.get("status", "")),
    )


def _sha256_json(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
