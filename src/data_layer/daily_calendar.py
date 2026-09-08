"""Audited SSE calendar lookup for daily scheduling, outside strategy inputs."""

from __future__ import annotations

import time
from datetime import date, timedelta

from src.data_access import AuditDecision, AuditLedger, DateWindow, RunDataContext
from src.data_layer.staged_ingest import (
    _ENDPOINT_FIELDS,
    CapturedTushareResponse,
    StagedIngestError,
    _assert_before_locked_boundary,
    _create_scoped_client,
    _normalize_provider_response,
    _open_environment_client,
    _PlannedRequest,
    _provider_response_metadata,
    _request_with_retry,
    _utc_now,
    _validate_ingest_context,
)
from src.data_layer.tushare_policy import TushareEndpoint, assert_tushare_endpoint_allowed


def capture_daily_calendar(
    *,
    context: RunDataContext,
    audit: AuditLedger,
    start: date,
    today: date,
    locked_oos_start: str | None,
) -> dict:
    """Record an exact, rate-limited calendar response; never infer business days."""
    _validate_ingest_context(context)
    window = DateWindow(start, today)
    boundary = date.fromisoformat(locked_oos_start) if locked_oos_start else None
    _assert_before_locked_boundary(window, _utc_now(), boundary)
    endpoint = TushareEndpoint.TRADE_CAL
    request = _PlannedRequest(
        endpoint=endpoint,
        permission=assert_tushare_endpoint_allowed(endpoint),
        sequence=1,
        params={
            "exchange": "SSE",
            "start_date": start.strftime("%Y%m%d"),
            "end_date": today.strftime("%Y%m%d"),
            "fields": ",".join(_ENDPOINT_FIELDS[endpoint]),
        },
        relative_path="trade_cal/daily-schedule.parquet",
    )
    response, attempts = _request_with_retry(
        context=context,
        client=_create_scoped_client(_open_environment_client),
        request=request,
        audit=audit,
        sleep=time.sleep,
    )
    frame, captured = _normalize_provider_response(request, response)
    if not isinstance(captured, CapturedTushareResponse):
        raise StagedIngestError("每日交易日历缺少原始响应证据")
    expected_columns = set(_ENDPOINT_FIELDS[endpoint])
    if set(frame.columns) != expected_columns:
        raise StagedIngestError("每日交易日历字段不完整")
    rows = sorted(frame.to_dict("records"), key=lambda row: str(row["cal_date"]))
    expected_dates = [start + timedelta(days=i) for i in range((today - start).days + 1)]
    actual_dates = [str(row["cal_date"]).replace("-", "") for row in rows]
    if actual_dates != [day.strftime("%Y%m%d") for day in expected_dates]:
        raise StagedIngestError("每日交易日历缺少日期或含重复日期，不能判定休市")
    sessions = []
    for day, row in zip(expected_dates, rows, strict=True):
        if row["exchange"] != "SSE" or str(row["is_open"]) not in {"0", "1"}:
            raise StagedIngestError("每日交易日历市场或开市状态非法")
        if sessions and str(row["pretrade_date"]).replace("-", "") != sessions[-1].strftime(
            "%Y%m%d"
        ):
            raise StagedIngestError("交易日历前后不连续，不能生成每日计划")
        if str(row["is_open"]) == "1":
            sessions.append(day)
    is_open = today in sessions
    previous = [day for day in sessions if day < today]
    if is_open and not previous:
        raise StagedIngestError("交易日历缺少上一交易日")
    result = {
        "today": today.isoformat(),
        "is_open": is_open,
        "signal_session": previous[-1].isoformat() if previous else None,
        "sessions": [day.isoformat() for day in sessions],
        "captured_at": _utc_now().isoformat(),
        "params": dict(request.params),
        "attempts": attempts,
        "provider_response": _provider_response_metadata(captured),
        "response_body": captured.body.decode("utf-8"),
    }
    _assert_before_locked_boundary(window, _utc_now(), boundary)
    audit.append(
        context=context,
        action="dev.daily-calendar.capture",
        decision=AuditDecision.ALLOW,
        reason="SSE scheduling calendar; never exposed to strategy",
        details={key: value for key, value in result.items() if key != "response_body"},
    )
    return result
