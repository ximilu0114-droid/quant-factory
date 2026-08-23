from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from src.data_access import DateWindow, DevDataSession
from src.data_layer import benchmark as benchmark_module
from src.data_layer.market_calendar import MarketCalendarError, load_sealed_market_calendar


def _shard():
    params = {
        "exchange": "SSE",
        "start_date": "20240101",
        "end_date": "20240105",
        "is_open": "1",
        "fields": benchmark_module._TRADE_CAL_FIELDS,
    }
    relative_path = "trade_cal/request-000001.parquet"
    plan = [
        {
            "endpoint": "trade_cal",
            "sequence": 1,
            "params": params,
            "relative_path": relative_path,
        }
    ]
    return SimpleNamespace(
        relative_path=relative_path,
        source="tushare.trade_cal",
        request={
            "endpoint": "trade_cal",
            "params": params,
            "capture_format": benchmark_module._CAPTURE_FORMAT,
            "endpoint_sequence": 1,
            "endpoint_request_count": 1,
            "endpoint_plan_hash": benchmark_module._request_payload_hash(plan),
        },
        frame=pd.DataFrame(
            {
                "exchange": ["SSE"] * 4,
                "cal_date": ["20240102", "20240103", "20240104", "20240105"],
                "is_open": [1] * 4,
                "pretrade_date": [""] * 4,
            },
            columns=benchmark_module._TRADE_CAL_COLUMNS,
        ),
    )


def _session(monkeypatch: pytest.MonkeyPatch) -> DevDataSession:
    session = object.__new__(DevDataSession)
    object.__setattr__(session, "raw_permit", SimpleNamespace(snapshot_manifest_hash="a" * 64))
    object.__setattr__(session, "qlib_permit", SimpleNamespace(snapshot_manifest_hash="a" * 64))
    object.__setattr__(session, "context", SimpleNamespace(snapshot_id="snapshot-1"))
    object.__setattr__(session, "window", DateWindow("2024-01-01", "2024-01-05"))
    monkeypatch.setattr(
        DevDataSession,
        "read_sealed_raw_parquet_table",
        lambda _self, table: (_shard(),) if table == "trade_cal" else (),
    )
    return session


def test_loads_exact_requested_sse_sessions_and_stable_hash(monkeypatch) -> None:
    session = _session(monkeypatch)

    first = load_sealed_market_calendar(session, start="2024-01-03", end="2024-01-05")
    second = load_sealed_market_calendar(session, start="2024-01-03", end="2024-01-05")

    assert first.sessions == tuple(pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05"]).date)
    assert first.calendar_hash == second.calendar_hash
    assert first.datetime_index().equals(pd.bdate_range("2024-01-03", "2024-01-05"))


def test_rejects_legacy_or_out_of_session_calendar(monkeypatch) -> None:
    session = _session(monkeypatch)
    object.__setattr__(session, "raw_permit", SimpleNamespace(snapshot_manifest_hash=None))
    with pytest.raises(MarketCalendarError, match="sealed DEV snapshot"):
        load_sealed_market_calendar(session)

    session = _session(monkeypatch)
    with pytest.raises(MarketCalendarError, match="越出"):
        load_sealed_market_calendar(session, start="2023-12-31", end="2024-01-05")


def test_rejects_tampered_trade_calendar_plan(monkeypatch) -> None:
    session = _session(monkeypatch)
    bad = _shard()
    bad.request["endpoint_plan_hash"] = "b" * 64
    monkeypatch.setattr(
        DevDataSession,
        "read_sealed_raw_parquet_table",
        lambda _self, _table: (bad,),
    )

    with pytest.raises(MarketCalendarError, match="endpoint_plan_hash"):
        load_sealed_market_calendar(session)
