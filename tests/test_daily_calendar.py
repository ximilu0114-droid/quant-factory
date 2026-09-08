"""Calendar scheduling uses an audited SSE response, including holiday gaps."""

from datetime import UTC, date, datetime

import pandas as pd
import pytest

from src.data_access import AccessPurpose, AuditLedger, DataPlane, RunDataContext
from src.data_layer import daily_calendar
from src.data_layer.staged_ingest import StagedIngestError
from tests.test_staged_tushare_ingest import CapturedFakeClient


@pytest.mark.parametrize(
    "today,is_open,previous",
    [
        (date(2024, 1, 5), True, "2024-01-04"),
        (date(2024, 1, 6), False, "2024-01-05"),
        (date(2024, 1, 8), True, "2024-01-05"),
    ],
)
def test_calendar_handles_weekend_without_business_day_guess(
    tmp_path, monkeypatch, today, is_open, previous
):
    def mutate(endpoint, params, frame):
        dates = list(pd.date_range("2024-01-02", today))
        previous = "20231229"
        rows = []
        for day in dates:
            opened = int(day.weekday() < 5)
            rows.append(
                {
                    "exchange": "SSE",
                    "cal_date": day.strftime("%Y%m%d"),
                    "is_open": opened,
                    "pretrade_date": previous,
                }
            )
            if opened:
                previous = day.strftime("%Y%m%d")
        return pd.DataFrame(rows)

    client = CapturedFakeClient(mutate=mutate)
    monkeypatch.setattr(daily_calendar, "_open_environment_client", lambda: client)
    result = daily_calendar.capture_daily_calendar(
        context=RunDataContext(
            run_id="daily-calendar-test",
            actor="pytest",
            protocol_hash="a" * 64,
            snapshot_id="daily-calendar-test",
            plane=DataPlane.DEV,
            purpose=AccessPurpose.INGEST,
        ),
        audit=AuditLedger(tmp_path / "audit.sqlite3"),
        start=date(2024, 1, 2),
        today=today,
        locked_oos_start=None,
    )
    assert result["is_open"] == is_open
    assert result["signal_session"] == previous
    assert result["provider_response"]["body_sha256"]
    assert result["response_body"]
    assert len(client.calls) == 1


@pytest.mark.parametrize("invalid", ["empty", "gap", "locked"])
def test_calendar_errors_fail_closed_before_orders(tmp_path, monkeypatch, invalid):
    def mutate(endpoint, params, frame):
        if invalid == "empty":
            return frame.iloc[:0]
        frame["pretrade_date"] = "20200101"
        return frame

    client = CapturedFakeClient(mutate=mutate)
    monkeypatch.setattr(daily_calendar, "_open_environment_client", lambda: client)
    monkeypatch.setattr(daily_calendar, "_utc_now", lambda: datetime(2024, 1, 4, 1, tzinfo=UTC))
    with pytest.raises(StagedIngestError):
        daily_calendar.capture_daily_calendar(
            context=RunDataContext(
                run_id="daily-calendar-test",
                actor="pytest",
                protocol_hash="a" * 64,
                snapshot_id="daily-calendar-test",
                plane=DataPlane.DEV,
                purpose=AccessPurpose.INGEST,
            ),
            audit=AuditLedger(tmp_path / "audit.sqlite3"),
            start=date(2024, 1, 2),
            today=date(2024, 1, 4),
            locked_oos_start="2024-01-04" if invalid == "locked" else None,
        )
    if invalid == "locked":
        assert not client.calls
