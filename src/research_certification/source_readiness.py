"""Small real-source capture diagnostics; never issue a research certificate.

The report distinguishes successful transport and locally checked raw values
from historical source facts. Local observation timestamps are never rewritten
as historical publication times. No snapshot, strategy, or Locked data is read.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import ssl
from datetime import UTC, datetime, timedelta
from numbers import Real
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener, getproxies

import pandas as pd
from dotenv import dotenv_values

from src.data_access import DateWindow
from src.data_access.types import parse_date
from src.data_layer.staged_ingest import (
    CapturedTushareResponse,
    _assert_before_locked_boundary,
    _NoRedirectHandler,
    _normalize_tushare_api_url,
    _open_environment_client,
    _parse_tushare_response_body,
    _provider_request_hash,
    _validate_proxy_mode,
)
from src.data_layer.tushare_policy import (
    PROJECT_TUSHARE_POINT_LIMIT,
    TushareEndpoint,
    assert_tushare_endpoint_allowed,
)
from src.research_protocol.runtime import authorize_run
from src.utils.paths import PROJECT_ROOT
from src.utils.redaction import redact_secrets

_CALENDAR_FIELDS = ("exchange", "cal_date", "is_open")
_DAILY_FIELDS = (
    "ts_code",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "vol",
    "amount",
)
_CERTIFICATION_BLOCKERS = (
    "historical_publication_times_and_revision_chain_not_proven",
    "source_identity_and_independent_capture_witness_not_verified",
    "security_lifecycle_and_daily_market_state_not_checked",
    "point_in_time_universe_and_benchmark_not_checked",
    "corporate_action_completeness_and_accounting_not_checked",
    "full_snapshot_raw_qlib_reconciliation_not_performed",
)


def sanitized_transport_failure(exc: BaseException) -> dict[str, object]:
    """Return diagnostic classes/SSL codes without exception text or payloads."""
    chain = []
    seen = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        record = {"exception_type": type(current).__name__}
        if isinstance(current, ssl.SSLError):
            record["ssl_reason"] = str(getattr(current, "reason", "UNAVAILABLE"))
        chain.append(record)
        reason = getattr(current, "reason", None)
        current = reason if isinstance(reason, BaseException) else current.__cause__
    return {"status": "BLOCKED", "exception_chain": chain}


def probe_tushare_https(*, proxy_mode: str) -> dict[str, object]:
    """Probe the fixed SDK host without credentials using one explicit route."""
    _validate_proxy_mode(proxy_mode)
    from tushare.pro.client import DataApi

    base_url, _ = _normalize_tushare_api_url(getattr(DataApi, "_DataApi__http_url", None))
    report: dict[str, object] = {
        "url": f"{base_url}/trade_cal",
        "proxy_mode": proxy_mode,
        "system_https_proxy_configured": bool(getproxies().get("https")),
        "started_at": datetime.now(UTC).isoformat(),
        "credential_used": False,
        "certificate_verification": True,
        "redirects_allowed": False,
        "global_proxy_configuration_changed": False,
    }
    handlers = [_NoRedirectHandler()]
    if proxy_mode == "direct":
        handlers.append(ProxyHandler({}))
    try:
        with build_opener(*handlers).open(
            Request(str(report["url"]), method="HEAD"), timeout=8
        ) as response:
            report.update(status="TLS_ESTABLISHED", http_status=int(response.getcode()))
    except HTTPError as exc:
        report.update(status="TLS_ESTABLISHED_HTTP_REJECTED", http_status=int(exc.code))
        exc.close()
    except Exception as exc:  # noqa: BLE001 - never expose provider exception payloads
        report.update(sanitized_transport_failure(exc))
    report["completed_at"] = datetime.now(UTC).isoformat()
    return report


def _json_write_new(path: Path, payload: object) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    if redact_secrets(encoded) != encoded:
        raise ValueError("credential-like content refused in source diagnostic")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def _validate_capture(
    capture: CapturedTushareResponse, endpoint: TushareEndpoint, params: dict[str, object]
) -> pd.DataFrame:
    if not isinstance(capture, CapturedTushareResponse):
        raise TypeError("exact raw HTTP capture is required")
    if capture.request_hash != _provider_request_hash(endpoint, params):
        raise ValueError("captured request identity mismatch")
    frame = _parse_tushare_response_body(capture.body)
    pd.testing.assert_frame_equal(frame, capture.frame, check_dtype=True, check_exact=True)
    if list(frame.columns) != str(params["fields"]).split(","):
        raise ValueError("response fields differ from the requested closed schema")
    return frame


def assess_tushare_sample(
    *, calendar: pd.DataFrame, daily: pd.DataFrame, window: DateWindow, ts_code: str
) -> dict[str, object]:
    """Check a single-security sample without inferring missing market events."""
    if list(calendar.columns) != list(_CALENDAR_FIELDS) or list(daily.columns) != list(
        _DAILY_FIELDS
    ):
        raise ValueError("sample fields do not match the closed diagnostic schema")
    expected_dates = {
        (window.start + timedelta(days=offset)).strftime("%Y%m%d")
        for offset in range((window.end - window.start).days + 1)
    }
    if (
        calendar["cal_date"].duplicated().any()
        or set(calendar["cal_date"]) != expected_dates
        or set(calendar["exchange"]) != {"SSE"}
        or any(isinstance(value, bool) or value not in (0, 1) for value in calendar["is_open"])
    ):
        raise ValueError("calendar coverage, exchange, or open-state values are invalid")
    open_dates = set(calendar.loc[calendar["is_open"] == 1, "cal_date"])
    actual_dates = set(daily["trade_date"])
    if (
        daily["trade_date"].duplicated().any()
        or not actual_dates.issubset(open_dates)
        or (not daily.empty and set(daily["ts_code"]) != {ts_code})
    ):
        raise ValueError("daily rows are duplicate, out of range, or for another security")
    for row in daily.to_dict(orient="records"):
        for name in _DAILY_FIELDS[2:]:
            value = row[name]
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError("daily values must be finite numeric source values")
            if value < 0 or (name not in {"vol", "amount"} and value == 0):
                raise ValueError("daily price/volume/amount values are invalid")
        if not (
            row["low"] <= row["open"] <= row["high"] and row["low"] <= row["close"] <= row["high"]
        ):
            raise ValueError("daily OHLC range is inconsistent")
    missing = sorted(open_dates - actual_dates)
    return {
        "status": "SAMPLE_VALUES_CHECKED" if not missing else "MISSING_DAILY_ROWS_UNEXPLAINED",
        "calendar_days": len(calendar),
        "open_days": len(open_dates),
        "daily_rows": len(daily),
        "missing_open_dates": missing,
        "missing_rows_inferred_as_suspension": False,
        "volume_unit": "TUSHARE_HAND_100_SHARES",
        "amount_unit": "TUSHARE_THOUSAND_CNY",
        "price_adjustment": "UNADJUSTED_SOURCE_DAILY",
        "research_ready": False,
    }


def capture_tushare_readiness(
    *,
    output_root: Path,
    window: DateWindow,
    ts_code: str,
    proxy_mode: str,
    protocol_path: Path | None = None,
) -> dict[str, object]:
    """Capture at most two sample responses after protocol and HTTPS preflight.

    The 31-calendar-day cap limits this diagnostic's operational request scope;
    it is not a research sample-size criterion. Raw bytes remain create-only
    local evidence and do not constitute an independent timestamp attestation.
    """
    _validate_proxy_mode(proxy_mode)
    if not isinstance(window, DateWindow) or (window.end - window.start).days > 30:
        raise ValueError("source diagnostic requires an explicit window of at most 31 days")
    if not isinstance(ts_code, str) or not re.fullmatch(r"[0-9]{6}\.(SH|SZ)", ts_code):
        raise ValueError("source diagnostic currently supports one explicit SH/SZ security")
    authorization = authorize_run(
        mode="demo",
        purpose="data_pull",
        protocol_path=protocol_path,
        start=window.start,
        end=window.end,
    )
    boundary = (
        parse_date(authorization.locked_oos_start, "locked_oos_start")
        if authorization.locked_oos_start
        else None
    )
    _assert_before_locked_boundary(window, datetime.now(UTC), boundary)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    report: dict[str, object] = {
        "schema_version": "quantfactory.tushare-source-readiness.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "authorization": authorization.to_dict(),
        "window": {"start": window.start.isoformat(), "end": window.end.isoformat()},
        "ts_code": ts_code,
        "project_point_limit": PROJECT_TUSHARE_POINT_LIMIT,
        "completed_stage": "PREFLIGHT",
        "requests_attempted": 0,
        "captures": [],
        "proxy_mode": proxy_mode,
        "research_ready": False,
        "certificate_issued": False,
        "snapshot_published": False,
        "locked_access": False,
        "certification_blockers": list(_CERTIFICATION_BLOCKERS),
    }
    try:
        probe = probe_tushare_https(proxy_mode=proxy_mode)
        report["transport"] = probe
        _json_write_new(output_root / "transport.json", probe)
        report["completed_stage"] = "TRANSPORT_DIAGNOSTIC"
        if not str(probe["status"]).startswith("TLS_ESTABLISHED"):
            report["status"] = "TRANSPORT_BLOCKED"
        else:
            report["verified_route"] = (
                "DIRECT_VERIFIED" if proxy_mode == "direct" else "SYSTEM_PROXY_VERIFIED"
            )
            token = os.getenv("TUSHARE_TOKEN", "").strip()
            if not token:
                token = str(dotenv_values(PROJECT_ROOT / ".env").get("TUSHARE_TOKEN") or "").strip()
            if not token:
                raise ValueError("TUSHARE_TOKEN is not configured")
            os.environ["TUSHARE_TOKEN"] = token
            token = ""
            client = _open_environment_client(proxy_mode=proxy_mode)
            captures = {}
            last_observed = datetime.now(UTC)
            for endpoint, fields, extra in (
                (TushareEndpoint.TRADE_CAL, _CALENDAR_FIELDS, {"exchange": "SSE"}),
                (TushareEndpoint.DAILY, _DAILY_FIELDS, {"ts_code": ts_code}),
            ):
                permission = assert_tushare_endpoint_allowed(endpoint)
                params = {
                    "start_date": window.start.strftime("%Y%m%d"),
                    "end_date": window.end.strftime("%Y%m%d"),
                    "fields": ",".join(fields),
                    **extra,
                }
                started = datetime.now(UTC)
                if started < last_observed:
                    raise ValueError("source capture clock moved backwards between requests")
                _assert_before_locked_boundary(window, started, boundary)
                report["requests_attempted"] = int(report["requests_attempted"]) + 1
                capture = client.request(endpoint, params=params)
                observed = datetime.now(UTC)
                _assert_before_locked_boundary(window, observed, boundary)
                if observed < started:
                    raise ValueError("source capture clock moved backwards")
                last_observed = observed
                frame = _validate_capture(capture, endpoint, params)
                metadata = {
                    "endpoint": endpoint.value,
                    "params": params,
                    "request_hash": capture.request_hash,
                    "response_sha256": hashlib.sha256(capture.body).hexdigest(),
                    "body_path": f"{endpoint.value}.response.json",
                    "request_started_at": started.isoformat(),
                    "locally_observed_at": observed.isoformat(),
                    "available_at": observed.isoformat(),
                    "availability_basis": "LOCAL_CAPTURE_ONLY_NOT_HISTORICAL_PUBLICATION",
                    "source_publication_time": None,
                    "source_revision": None,
                    "provider_signature": None,
                    "capture_witness": None,
                    "http_status": capture.status_code,
                    "content_type": capture.content_type,
                    "rows": len(frame),
                    "permission_ceiling": permission.access_ceiling,
                    "official_document": permission.official_document,
                }
                with (output_root / str(metadata["body_path"])).open("xb") as stream:
                    stream.write(capture.body)
                _json_write_new(output_root / f"{endpoint.value}.capture.json", metadata)
                report["captures"].append(metadata)
                report["completed_stage"] = f"CAPTURED_{endpoint.value.upper()}"
                captures[endpoint] = frame
            report["sample_checks"] = assess_tushare_sample(
                calendar=captures[TushareEndpoint.TRADE_CAL],
                daily=captures[TushareEndpoint.DAILY],
                window=window,
                ts_code=ts_code,
            )
            report["completed_stage"] = "SAMPLE_CHECKS"
            report["status"] = (
                "LIVE_SAMPLE_CAPTURED_UNCERTIFIED"
                if report["sample_checks"]["status"] == "SAMPLE_VALUES_CHECKED"
                else "LIVE_SAMPLE_CAPTURED_WITH_GAPS"
            )
    except Exception as exc:  # noqa: BLE001 - preserve safe partial evidence without secrets
        report["status"] = "SOURCE_CAPTURE_BLOCKED"
        report["failure"] = sanitized_transport_failure(exc)
    report["completed_at"] = datetime.now(UTC).isoformat()
    _json_write_new(output_root / "readiness.json", report)
    return report
