"""Credential, clock, and account-rate contracts for real staged ingest wiring."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import pytest
from tushare.pro.client import DataApi

from src.data_layer import staged_ingest
from src.data_layer.tushare_policy import TushareEndpoint


def test_public_publish_signature_does_not_expose_clock_or_sleep_injection() -> None:
    parameters = inspect.signature(staged_ingest.publish_tushare_dev_snapshot).parameters
    assert "now" not in parameters
    assert "sleep" not in parameters


def test_environment_client_requires_token_without_exposing_raw_getters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    monkeypatch.setattr(
        staged_ingest,
        "TUSHARE_RATE_LIMIT_PATH",
        tmp_path / "rate" / "state",
    )

    with pytest.raises(staged_ingest.StagedIngestError, match="TUSHARE_TOKEN") as raised:
        staged_ingest._open_environment_client()

    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None


def test_environment_client_hides_token_and_dispatches_only_allowlisted_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    raw_body = json.dumps(
        {
            "code": 0,
            "msg": "",
            "data": {
                "fields": ["ts_code", "trade_date", "close"],
                "items": [["000001.SZ", "20240102", 10.0]],
            },
        },
        separators=(",", ":"),
    ).encode()

    def fake_post(url: str, payload: dict[str, object]):
        calls.append((url, payload))
        return raw_body, 200, "application/json"

    monkeypatch.setenv("TUSHARE_TOKEN", "secret-token-value")
    monkeypatch.setattr(staged_ingest, "_post_tushare_json", fake_post)
    monkeypatch.setattr(
        staged_ingest,
        "TUSHARE_RATE_LIMIT_PATH",
        tmp_path / "rate" / "state",
    )
    monkeypatch.setattr(staged_ingest.time, "sleep", lambda _seconds: None)

    client = staged_ingest._open_environment_client()
    result = client.request(
        TushareEndpoint.DAILY,
        params={
            "ts_code": "000001.SZ",
            "start_date": "20240102",
            "end_date": "20240103",
            "fields": "ts_code,trade_date,close",
        },
    )

    assert len(calls) == 1
    url, payload = calls[0]
    assert url == "https://api.waditu.com/dataapi/daily"
    assert payload["api_name"] == "daily"
    assert payload["token"] == "secret-token-value"
    assert payload["fields"] == "ts_code,trade_date,close"
    assert payload["params"] == {
        "ts_code": "000001.SZ",
        "start_date": "20240102",
        "end_date": "20240103",
        "ts_type_name": "http://api.waditu.com/dataapi",
    }
    assert result.body == raw_body
    assert result.frame.to_dict(orient="records") == [
        {"ts_code": "000001.SZ", "trade_date": "20240102", "close": 10.0}
    ]
    assert "secret-token-value" not in repr(client)
    assert not hasattr(client, "token")
    assert staged_ingest._has_account_request_start_limiter(client) is True
    assert staged_ingest._has_account_request_start_limiter(object()) is False


def test_environment_sdk_initialization_error_does_not_chain_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TUSHARE_TOKEN", "configured")
    monkeypatch.setattr(DataApi, "_DataApi__http_url", "https://secret-token-value.invalid")

    with pytest.raises(staged_ingest.StagedIngestError) as raised:
        staged_ingest._open_environment_client()

    error = raised.value
    assert "secret-token-value" not in str(error)
    assert error.__cause__ is None
    assert error.__context__ is None


@pytest.mark.parametrize(
    "body",
    [
        b'{"code":0,"code":0,"data":{"fields":[],"items":[]}}',
        b'{"code":0,"data":{"fields":["x"],"items":[[NaN]]}}',
        b'{"code":0,"data":{"fields":["x"],"items":[[]]}}',
    ],
)
def test_provider_response_parser_rejects_ambiguous_or_nonstandard_json(body: bytes) -> None:
    with pytest.raises(staged_ingest.StagedIngestError):
        staged_ingest._parse_tushare_response_body(body)


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/dataapi",
        "http://api.waditu.com/other",
        "https://user@api.waditu.com/dataapi",
        "file:///dataapi",
    ],
)
def test_sdk_discovered_api_url_is_confined_to_known_https_upgrade(url: str) -> None:
    with pytest.raises(staged_ingest.StagedIngestError):
        staged_ingest._normalize_tushare_api_url(url)


def test_account_rate_limiter_serializes_request_starts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    current = [100.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        current[0] += seconds

    monkeypatch.setattr(staged_ingest.time, "time", lambda: current[0])
    monkeypatch.setattr(staged_ingest.time, "sleep", fake_sleep)
    limiter = staged_ingest._AccountRateLimiter(tmp_path / "rate.state")

    limiter.wait()
    current[0] += 0.5
    limiter.wait()

    assert sleeps == [pytest.approx(staged_ingest.MIN_REQUEST_INTERVAL_SECONDS - 0.5)]
    assert float((tmp_path / "rate.state").read_text().strip()) == pytest.approx(101.25)


@pytest.mark.parametrize("payload", ["not-a-number\n", "nan\n", "inf\n"])
def test_account_rate_limiter_rejects_corrupt_or_nonfinite_state(
    tmp_path: Path,
    payload: str,
) -> None:
    state = tmp_path / "rate.state"
    state.write_text(payload, encoding="ascii")
    state.chmod(0o600)

    with pytest.raises(staged_ingest.StagedIngestError, match="state 已损坏"):
        staged_ingest._AccountRateLimiter(state).wait()


def test_account_rate_limiter_rejects_symlink_state(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_text("", encoding="ascii")
    state = tmp_path / "rate.state"
    try:
        state.symlink_to(outside)
    except OSError as exc:  # pragma: no cover - filesystem without symlink support
        pytest.skip(f"symlinks unavailable: {exc}")

    with pytest.raises(OSError):
        staged_ingest._AccountRateLimiter(state).wait()


def test_rate_limit_state_is_private_regular_file(tmp_path: Path) -> None:
    state = tmp_path / "rate.state"
    staged_ingest._AccountRateLimiter(state).wait()

    mode = state.stat(follow_symlinks=False).st_mode
    assert mode & 0o077 == 0
    assert state.stat(follow_symlinks=False).st_uid == os.geteuid()
