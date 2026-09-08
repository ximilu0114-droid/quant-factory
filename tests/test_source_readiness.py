"""Local diagnostics cannot mint historical availability or research authority."""

from __future__ import annotations

import json
import ssl
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from urllib.error import URLError

import pandas as pd
import pytest

from cli import source_readiness as cli
from src.data_access import DateWindow
from src.data_layer import staged_ingest
from src.data_layer.staged_ingest import CapturedTushareResponse
from src.data_layer.tushare_policy import TushareEndpoint
from src.research_certification import source_readiness as source


def _frames():
    return {
        TushareEndpoint.TRADE_CAL: pd.DataFrame(
            [["SSE", "20240102", 1], ["SSE", "20240103", 1]],
            columns=source._CALENDAR_FIELDS,
        ),
        TushareEndpoint.DAILY: pd.DataFrame(
            [
                ["000001.SZ", "20240102", 10.0, 11.0, 9.0, 10.2, 10.0, 1000.0, 1000.0],
                ["000001.SZ", "20240103", 10.2, 11.0, 9.0, 10.4, 10.2, 2000.0, 2000.0],
            ],
            columns=source._DAILY_FIELDS,
        ),
    }


def _capture(endpoint, params, frame):
    body = json.dumps(
        {
            "code": 0,
            "msg": "",
            "data": {"fields": list(frame.columns), "items": frame.values.tolist()},
        }
    ).encode()
    return CapturedTushareResponse(
        frame=staged_ingest._parse_tushare_response_body(body),
        body=body,
        status_code=200,
        content_type="application/json",
        request_hash=staged_ingest._provider_request_hash(endpoint, params),
    )


@pytest.fixture
def capture_setup(monkeypatch, tmp_path):
    calls = []
    frames = _frames()
    monkeypatch.setenv("TUSHARE_TOKEN", "synthetic-test-token-never-print")
    monkeypatch.setattr(
        source,
        "probe_tushare_https",
        lambda **kwargs: {"status": "TLS_ESTABLISHED", **kwargs},
    )

    def request(endpoint, *, params):
        calls.append((endpoint, params))
        return _capture(endpoint, params, frames[endpoint])

    def factory(**kwargs):
        assert kwargs == {"proxy_mode": "direct"}
        return SimpleNamespace(request=request)

    monkeypatch.setattr(source, "_open_environment_client", factory)
    return {
        "kwargs": {
            "window": DateWindow("2024-01-02", "2024-01-03"),
            "ts_code": "000001.SZ",
            "proxy_mode": "direct",
            "output_root": tmp_path / "capture",
        },
        "calls": calls,
        "frames": frames,
    }


def test_capture_records_real_observation_basis_without_certifying_history(capture_setup):
    before = datetime.now(UTC)
    report = source.capture_tushare_readiness(**capture_setup["kwargs"])
    after = datetime.now(UTC)
    assert report["status"] == "LIVE_SAMPLE_CAPTURED_UNCERTIFIED"
    assert report["verified_route"] == "DIRECT_VERIFIED"
    assert report["project_point_limit"] == 2100
    assert report["requests_attempted"] == 2
    assert report["sample_checks"]["missing_open_dates"] == []
    for flag in ("research_ready", "certificate_issued", "snapshot_published", "locked_access"):
        assert report[flag] is False
    assert (
        "historical_publication_times_and_revision_chain_not_proven"
        in report["certification_blockers"]
    )
    for metadata in report["captures"]:
        assert before <= datetime.fromisoformat(metadata["available_at"]) <= after
        assert metadata["available_at"] == metadata["locally_observed_at"]
        assert metadata["source_publication_time"] is None
        assert metadata["source_revision"] is None
        assert metadata["provider_signature"] is None
        assert metadata["capture_witness"] is None
        raw = capture_setup["kwargs"]["output_root"] / metadata["body_path"]
        assert source.hashlib.sha256(raw.read_bytes()).hexdigest() == metadata["response_sha256"]
        assert "synthetic-test-token" not in raw.read_text()


def test_transport_failure_never_opens_credentials_or_business_client(monkeypatch, capture_setup):
    monkeypatch.setattr(
        source, "probe_tushare_https", lambda **kwargs: {"status": "BLOCKED", **kwargs}
    )
    monkeypatch.setattr(source, "dotenv_values", lambda *_: pytest.fail("credential read"))
    report = source.capture_tushare_readiness(**capture_setup["kwargs"])
    assert report["status"] == "TRANSPORT_BLOCKED"
    assert report["requests_attempted"] == 0
    assert capture_setup["calls"] == []


def test_response_request_hash_mismatch_is_blocked(monkeypatch, capture_setup):
    def request(endpoint, *, params):
        return replace(
            _capture(endpoint, params, capture_setup["frames"][endpoint]), request_hash="0" * 64
        )

    monkeypatch.setattr(
        source, "_open_environment_client", lambda **_: SimpleNamespace(request=request)
    )
    report = source.capture_tushare_readiness(**capture_setup["kwargs"])
    assert report["status"] == "SOURCE_CAPTURE_BLOCKED"
    assert report["captures"] == []


def test_provider_frame_body_mismatch_is_blocked(monkeypatch, capture_setup):
    def request(endpoint, *, params):
        capture = _capture(endpoint, params, capture_setup["frames"][endpoint])
        capture.frame.iloc[0, 0] = "CHANGED"
        return capture

    monkeypatch.setattr(
        source, "_open_environment_client", lambda **_: SimpleNamespace(request=request)
    )
    report = source.capture_tushare_readiness(**capture_setup["kwargs"])
    assert report["status"] == "SOURCE_CAPTURE_BLOCKED"
    assert report["captures"] == []


def test_even_small_numeric_frame_body_difference_is_rejected():
    params = {"fields": ",".join(source._DAILY_FIELDS)}
    capture = _capture(TushareEndpoint.DAILY, params, _frames()[TushareEndpoint.DAILY])
    capture.frame.loc[0, "close"] += 0.00000001
    with pytest.raises(AssertionError):
        source._validate_capture(capture, TushareEndpoint.DAILY, params)


def test_partial_business_failure_keeps_first_raw_response_without_secret(
    monkeypatch, capture_setup
):
    def request(endpoint, *, params):
        if endpoint == TushareEndpoint.DAILY:
            raise RuntimeError("synthetic-test-token-never-print Authorization: Bearer also-secret")
        return _capture(endpoint, params, capture_setup["frames"][endpoint])

    monkeypatch.setattr(
        source, "_open_environment_client", lambda **_: SimpleNamespace(request=request)
    )
    report = source.capture_tushare_readiness(**capture_setup["kwargs"])
    assert report["status"] == "SOURCE_CAPTURE_BLOCKED"
    assert report["requests_attempted"] == 2
    assert len(report["captures"]) == 1
    persisted = (capture_setup["kwargs"]["output_root"] / "readiness.json").read_text()
    assert "also-secret" not in persisted
    assert "synthetic-test-token-never-print" not in persisted


def test_existing_capture_directory_is_not_overwritten(capture_setup):
    directory = capture_setup["kwargs"]["output_root"]
    directory.mkdir()
    sentinel = directory / "readiness.json"
    sentinel.write_text("original")
    with pytest.raises(FileExistsError):
        source.capture_tushare_readiness(**capture_setup["kwargs"])
    assert sentinel.read_text() == "original"
    assert capture_setup["calls"] == []


@pytest.mark.parametrize("locked_start", ["2024-01-03", "2025-01-01"])
def test_known_locked_boundary_blocks_request_or_current_information_watermark(
    monkeypatch, capture_setup, locked_start
):
    monkeypatch.setattr(
        source,
        "authorize_run",
        lambda **_: SimpleNamespace(locked_oos_start=locked_start),
    )
    with pytest.raises(staged_ingest.StagedIngestError, match="locked OOS"):
        source.capture_tushare_readiness(**capture_setup["kwargs"])
    assert capture_setup["calls"] == []
    assert not capture_setup["kwargs"]["output_root"].exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"proxy_mode": "auto"},
        {"ts_code": "000001.SZ,600000.SH"},
        {"ts_code": "http://external.example/"},
        {"window": DateWindow("2024-01-01", "2024-02-01")},
    ],
)
def test_bad_scope_blocks_before_io(capture_setup, changes):
    kwargs = {**capture_setup["kwargs"], **changes}
    with pytest.raises((ValueError, staged_ingest.StagedIngestError)):
        source.capture_tushare_readiness(**kwargs)
    assert capture_setup["calls"] == []
    assert not kwargs["output_root"].exists()


def test_missing_daily_row_is_never_inferred_as_suspension():
    frames = _frames()
    result = source.assess_tushare_sample(
        calendar=frames[TushareEndpoint.TRADE_CAL],
        daily=frames[TushareEndpoint.DAILY].iloc[:1],
        window=DateWindow("2024-01-02", "2024-01-03"),
        ts_code="000001.SZ",
    )
    assert result["status"] == "MISSING_DAILY_ROWS_UNEXPLAINED"
    assert result["missing_open_dates"] == ["20240103"]
    assert result["missing_rows_inferred_as_suspension"] is False
    assert result["research_ready"] is False


def test_captured_business_success_with_missing_daily_rows_reports_gaps(capture_setup):
    capture_setup["frames"][TushareEndpoint.DAILY] = capture_setup["frames"][
        TushareEndpoint.DAILY
    ].iloc[:1]
    report = source.capture_tushare_readiness(**capture_setup["kwargs"])
    assert report["status"] == "LIVE_SAMPLE_CAPTURED_WITH_GAPS"
    assert report["completed_stage"] == "SAMPLE_CHECKS"
    assert report["sample_checks"]["missing_open_dates"] == ["20240103"]
    assert len(report["captures"]) == 2


@pytest.mark.parametrize(
    "endpoint,column,value",
    [
        (TushareEndpoint.TRADE_CAL, "cal_date", "20240104"),
        (TushareEndpoint.TRADE_CAL, "is_open", True),
        (TushareEndpoint.TRADE_CAL, "exchange", "UNKNOWN"),
        (TushareEndpoint.DAILY, "ts_code", "600000.SH"),
        (TushareEndpoint.DAILY, "trade_date", "20240104"),
        (TushareEndpoint.DAILY, "open", float("nan")),
        (TushareEndpoint.DAILY, "open", "10.0"),
        (TushareEndpoint.DAILY, "high", 9.0),
        (TushareEndpoint.DAILY, "pre_close", 0.0),
        (TushareEndpoint.DAILY, "vol", -1.0),
    ],
)
def test_bad_values_are_rejected_without_repair(endpoint, column, value):
    frames = _frames()
    frames[endpoint][column] = frames[endpoint][column].astype(object)
    frames[endpoint].loc[0, column] = value
    with pytest.raises(ValueError):
        source.assess_tushare_sample(
            calendar=frames[TushareEndpoint.TRADE_CAL],
            daily=frames[TushareEndpoint.DAILY],
            window=DateWindow("2024-01-02", "2024-01-03"),
            ts_code="000001.SZ",
        )


def test_ssl_exception_summary_does_not_copy_secret_bearing_text():
    result = source.sanitized_transport_failure(URLError(ssl.SSLEOFError("private-token-value")))
    assert result["status"] == "BLOCKED"
    assert result["exception_chain"][1]["exception_type"] == "SSLEOFError"
    assert "private-token-value" not in json.dumps(result)


def test_cli_does_not_print_raw_source_or_error_payload(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        cli,
        "capture_tushare_readiness",
        lambda **_: (_ for _ in ()).throw(RuntimeError("Authorization: Bearer private-secret")),
    )
    assert (
        cli.main(
            [
                "--start",
                "2024-01-02",
                "--end",
                "2024-01-03",
                "--ts-code",
                "000001.SZ",
                "--proxy-mode",
                "direct",
                "--output-root",
                str(tmp_path / "capture"),
            ]
        )
        == 2
    )
    assert "private-secret" not in capsys.readouterr().out
