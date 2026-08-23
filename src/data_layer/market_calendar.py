"""Manifest-bound SSE trading calendars for research partitioning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.data_access import DateWindow, DevDataSession
from src.data_access.gateway import DataAccessDenied
from src.data_layer.benchmark import (
    BenchmarkDataError,
    validate_sealed_trade_calendar_shards,
)


class MarketCalendarError(DataAccessDenied):
    """A sealed calendar cannot prove the requested SSE session mask."""


@dataclass(frozen=True, slots=True)
class SealedMarketCalendar:
    snapshot_id: str
    manifest_hash: str
    window: DateWindow
    sessions: tuple[date, ...]
    calendar_hash: str

    def datetime_index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(list(self.sessions)))

    def to_dict(self) -> dict[str, object]:
        return {
            "snapshot_id": self.snapshot_id,
            "manifest_hash": self.manifest_hash,
            "window": self.window.to_dict(),
            "sessions": [value.isoformat() for value in self.sessions],
            "calendar_hash": self.calendar_hash,
            "exchange": "SSE",
            "source": "sealed_tushare.trade_cal",
        }


def load_sealed_market_calendar(
    data_session: DevDataSession,
    *,
    start: date | str | None = None,
    end: date | str | None = None,
) -> SealedMarketCalendar:
    """Load exact SSE open sessions through manifest-verified RAW shard reads."""
    if not isinstance(data_session, DevDataSession):
        raise MarketCalendarError("market calendar 需要显式 DEV data session")
    manifest_hash = data_session.raw_permit.snapshot_manifest_hash
    if manifest_hash is None or data_session.qlib_permit.snapshot_manifest_hash != manifest_hash:
        raise MarketCalendarError("market calendar 只允许 sealed DEV snapshot")
    requested = DateWindow(
        start if start is not None else data_session.window.start,
        end if end is not None else data_session.window.end,
    )
    if not data_session.window.contains(requested):
        raise MarketCalendarError("market calendar 请求越出 data session 授权窗口")
    shards = data_session.read_sealed_raw_parquet_table("trade_cal")
    if not shards:
        raise MarketCalendarError("sealed DEV snapshot 不含 trade_cal")
    try:
        sessions = validate_sealed_trade_calendar_shards(shards, window=requested)
    except BenchmarkDataError as exc:
        raise MarketCalendarError(str(exc)) from exc
    payload = {
        "snapshot_id": data_session.context.snapshot_id,
        "manifest_hash": manifest_hash,
        "window": requested.to_dict(),
        "sessions": [value.isoformat() for value in sessions],
        "exchange": "SSE",
    }
    calendar_hash = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return SealedMarketCalendar(
        snapshot_id=data_session.context.snapshot_id,
        manifest_hash=manifest_hash,
        window=requested,
        sessions=sessions,
        calendar_hash=calendar_hash,
    )
