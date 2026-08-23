"""Manifest-bound Tushare suspension events for daily execution.

The provider documents ``S``/``R`` event rows but does not document a response
cap or a machine-readable interpretation for ``suspend_timing``.  This loader
therefore exposes only exact observed events.  Missing rows remain unknown and
are never converted into an implicit "not suspended" claim.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise
from types import MappingProxyType

import pandas as pd

from src.data_access import DataAccessDenied, DateWindow, DevDataSession

_A_SHARE_CODE_RE = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
_FIELDS = "ts_code,trade_date,suspend_timing,suspend_type"
_COLUMNS = tuple(_FIELDS.split(","))


class SuspensionDataError(DataAccessDenied):
    """A sealed suspension schedule cannot be consumed without guessing."""


@dataclass(frozen=True, slots=True)
class SealedSuspensionSchedule:
    """Exact provider events plus their proven request coverage."""

    window: DateWindow
    requested_codes: tuple[str, ...]
    events: Mapping[tuple[str, date], frozenset[str]]
    ambiguous_event_dates: tuple[tuple[str, date], ...]

    def status_for_index(self, index: pd.MultiIndex) -> pd.Series:
        """Return nullable daily status aligned to ``(datetime, instrument)``.

        Exactly one ``S`` event proves suspension and exactly one ``R`` event
        proves resumption.  No row, or both event types on one date, stays
        unknown because the provider's intraday timing text is not interpreted.
        """
        if not isinstance(index, pd.MultiIndex) or not {
            "datetime",
            "instrument",
        }.issubset(index.names):
            raise SuspensionDataError("suspension status 要求 (datetime, instrument) MultiIndex")
        dates = pd.to_datetime(index.get_level_values("datetime"))
        codes = index.get_level_values("instrument").astype(str)
        values: list[object] = []
        for timestamp, code in zip(dates, codes, strict=True):
            kinds = self.events.get((code, timestamp.date()), frozenset())
            if kinds == frozenset({"S"}):
                values.append(True)
            elif kinds == frozenset({"R"}):
                values.append(False)
            else:
                values.append(pd.NA)
        return pd.Series(values, index=index, dtype="boolean")


def load_sealed_suspension_schedule(
    data_session: DevDataSession,
    *,
    codes: Iterable[str],
) -> SealedSuspensionSchedule:
    """Load exact ``suspend_d`` shards through same-fd manifest verification."""
    if not isinstance(data_session, DevDataSession):
        raise SuspensionDataError("suspend_d 需要 DEV data session")
    identity = data_session.to_manifest_dict()
    if not isinstance(identity.get("manifest_hash"), str):
        raise SuspensionDataError("suspend_d 只允许 sealed DEV snapshot")
    requested = tuple(sorted({_normalize_code(code) for code in codes}))
    if not requested:
        raise SuspensionDataError("suspend_d 证券集不得为空")
    shards = data_session.read_sealed_raw_parquet_table("suspend_d")
    if not shards:
        raise SuspensionDataError("sealed snapshot 不含 suspend_d")

    windows_by_code: dict[str, list[DateWindow]] = defaultdict(list)
    events: dict[tuple[str, date], set[str]] = defaultdict(set)
    for shard in shards:
        if tuple(shard.frame.columns) != _COLUMNS:
            raise SuspensionDataError("suspend_d schema 与登记合约不一致")
        request = shard.request
        if not isinstance(request, Mapping) or request.get("endpoint") != "suspend_d":
            raise SuspensionDataError("suspend_d shard 缺少 endpoint 绑定")
        params = request.get("params")
        if not isinstance(params, Mapping) or set(params) != {
            "ts_code",
            "start_date",
            "end_date",
            "fields",
        }:
            raise SuspensionDataError("suspend_d request.params 不符合固定合约")
        code = _normalize_code(params["ts_code"])
        if params["fields"] != _FIELDS:
            raise SuspensionDataError("suspend_d request.fields 不符合固定合约")
        request_window = DateWindow(
            _compact_date(params["start_date"], "start_date"),
            _compact_date(params["end_date"], "end_date"),
        )
        windows_by_code[code].append(request_window)
        semantics = request.get("suspension_semantics")
        if not isinstance(semantics, Mapping) or (
            semantics.get("request_completeness") != "UNVERIFIED_NO_DOCUMENTED_ROW_CAP"
            or semantics.get("trust") != "ACCOUNT_CAPABILITY_VERIFIED_COMPLETENESS_UNVERIFIED"
        ):
            raise SuspensionDataError("suspend_d 完整性/信任声明缺失")
        _collect_rows(
            shard.frame,
            request_code=code,
            request_window=request_window,
            events=events,
        )

    missing_codes = sorted(set(requested) - set(windows_by_code))
    if missing_codes:
        raise SuspensionDataError(f"suspend_d 未覆盖运行证券: {missing_codes[:3]}")
    for code in requested:
        ordered = sorted(windows_by_code[code], key=lambda item: (item.start, item.end))
        if any(
            current.start != previous.end + timedelta(days=1)
            for previous, current in pairwise(ordered)
        ):
            raise SuspensionDataError(f"suspend_d {code} request 窗口不连续")
        coverage = DateWindow(ordered[0].start, ordered[-1].end)
        if not coverage.contains(data_session.window):
            raise SuspensionDataError(f"suspend_d {code} request 未覆盖授权窗口")

    frozen_events = MappingProxyType(
        {key: frozenset(value) for key, value in sorted(events.items())}
    )
    ambiguous = tuple(key for key, kinds in frozen_events.items() if len(kinds) != 1)
    return SealedSuspensionSchedule(
        window=data_session.window,
        requested_codes=requested,
        events=frozen_events,
        ambiguous_event_dates=ambiguous,
    )


def _collect_rows(
    frame: pd.DataFrame,
    *,
    request_code: str,
    request_window: DateWindow,
    events: dict[tuple[str, date], set[str]],
) -> None:
    seen: set[tuple[str, date, str]] = set()
    for raw in frame.to_dict(orient="records"):
        code = _normalize_code(raw.get("ts_code"))
        day = _compact_date(raw.get("trade_date"), "trade_date")
        event_type = str(raw.get("suspend_type", "")).strip().upper()
        timing = raw.get("suspend_timing")
        if code != request_code or not request_window.contains(DateWindow(day, day)):
            raise SuspensionDataError("suspend_d row 与 request code/date 不一致")
        if event_type not in {"S", "R"}:
            raise SuspensionDataError("suspend_d.suspend_type 只允许 S/R")
        if timing is not None and not isinstance(timing, str):
            raise SuspensionDataError("suspend_d.suspend_timing 必须是字符串或空")
        key = (code, day, event_type)
        if key in seen:
            raise SuspensionDataError("suspend_d shard 含重复证券日期事件")
        seen.add(key)
        if event_type in events[(code, day)]:
            raise SuspensionDataError("suspend_d 含跨 shard 重复证券日期事件")
        events[(code, day)].add(event_type)


def _normalize_code(value: object) -> str:
    code = str(value).strip().upper()
    if _A_SHARE_CODE_RE.fullmatch(code) is None:
        raise SuspensionDataError(f"suspend_d 含非规范 A 股代码: {value!r}")
    return code


def _compact_date(value: object, field: str) -> date:
    try:
        return pd.to_datetime(str(value), format="%Y%m%d", errors="raise").date()
    except (TypeError, ValueError):
        raise SuspensionDataError(f"suspend_d.{field} 必须是 YYYYMMDD") from None
