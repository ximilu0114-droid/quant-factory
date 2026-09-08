from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pandas as pd
import pytest

from cli import data as data_cli
from src.data_access import AccessPurpose, DataAccessDenied, DateWindow, DevDataSession
from src.data_access.session import VerifiedRawParquetShard
from src.data_layer.data_quality import (
    M1DataQualityError,
    assess_sealed_snapshot_quality,
    compare_sealed_snapshot_revisions,
    m1_snapshot_quality_report_from_dict,
)

SHA = "a" * 64
WINDOW = DateWindow("2024-01-02", "2024-01-04")
NOW = datetime(2026, 8, 16, 2, 0, tzinfo=UTC)
DAILY_FIELDS = "ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount"
STOCK_FIELDS = "ts_code,name,industry,market,exchange,list_status,list_date,delist_date"
CALENDAR_FIELDS = "exchange,cal_date,is_open,pretrade_date"


class _FakeSealedSession(DevDataSession):
    def __init__(
        self,
        tables: dict[str, tuple[VerifiedRawParquetShard, ...]],
        *,
        snapshot_id: str,
        manifest_hash: str = SHA,
    ) -> None:
        object.__setattr__(self, "gateway", None)
        object.__setattr__(
            self, "context", SimpleNamespace(snapshot_id=snapshot_id, purpose=AccessPurpose.DEMO)
        )
        object.__setattr__(self, "window", WINDOW)
        object.__setattr__(
            self,
            "raw_permit",
            SimpleNamespace(snapshot_manifest_hash=manifest_hash),
        )
        object.__setattr__(
            self,
            "qlib_permit",
            SimpleNamespace(snapshot_manifest_hash=manifest_hash),
        )
        object.__setattr__(self, "_sealed_raw_entries", MappingProxyType({}))
        object.__setattr__(self, "_tables", tables)

    def sealed_raw_tables(self) -> tuple[str, ...]:
        return tuple(sorted(self._tables))

    def read_sealed_raw_parquet_table(
        self,
        table: str,
    ) -> tuple[VerifiedRawParquetShard, ...]:
        return self._tables.get(table, ())


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _calendar_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "exchange": ["SSE", "SSE", "SSE"],
            "cal_date": ["20240102", "20240103", "20240104"],
            "is_open": [1, 1, 1],
            "pretrade_date": ["20231229", "20240102", "20240103"],
        }
    )


def _daily_frame(*, last_close: float = 10.2) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "trade_date": ["20240102", "20240104"],
            "open": [10.0, 10.1],
            "high": [10.2, 10.3],
            "low": [9.9, 10.0],
            "close": [10.1, last_close],
            "pre_close": [9.9, 10.1],
            "change": [0.2, last_close - 10.1],
            "pct_chg": [2.02, (last_close / 10.1 - 1) * 100],
            "vol": [100.0, 120.0],
            "amount": [1_000.0, 1_224.0],
        }
    )


def _stock_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "name": ["平安银行"],
            "industry": ["银行"],
            "market": ["主板"],
            "exchange": ["SZSE"],
            "list_status": ["L"],
            "list_date": ["19910403"],
            "delist_date": [None],
        }
    )


def _build_session(
    *,
    snapshot_id: str,
    last_close: float = 10.2,
    include_stock_basic: bool = True,
) -> _FakeSealedSession:
    specs: list[tuple[str, dict[str, object], pd.DataFrame]] = [
        (
            "trade_cal",
            {
                "exchange": "SSE",
                "start_date": "20240102",
                "end_date": "20240104",
                "is_open": "1",
                "fields": CALENDAR_FIELDS,
            },
            _calendar_frame(),
        ),
        (
            "daily",
            {
                "ts_code": "000001.SZ",
                "start_date": "20240102",
                "end_date": "20240104",
                "fields": DAILY_FIELDS,
            },
            _daily_frame(last_close=last_close),
        ),
    ]
    if include_stock_basic:
        specs.append(
            (
                "stock_basic",
                {"list_status": "L", "fields": STOCK_FIELDS},
                _stock_frame(),
            )
        )

    by_endpoint: dict[str, list[tuple[dict[str, object], pd.DataFrame]]] = defaultdict(list)
    for endpoint, params, frame in specs:
        by_endpoint[endpoint].append((params, frame))

    payload: list[dict[str, object]] = []
    endpoint_payloads: dict[str, list[dict[str, object]]] = {}
    for endpoint, endpoint_specs in sorted(by_endpoint.items()):
        endpoint_payloads[endpoint] = []
        for sequence, (params, _frame) in enumerate(endpoint_specs, start=1):
            item = {
                "endpoint": endpoint,
                "sequence": sequence,
                "params": params,
                "relative_path": f"{endpoint}/request-{sequence:06d}.parquet",
            }
            endpoint_payloads[endpoint].append(item)
            payload.append(item)
    plan_hash = _canonical_hash(payload)

    tables: dict[str, tuple[VerifiedRawParquetShard, ...]] = {}
    for endpoint, endpoint_specs in sorted(by_endpoint.items()):
        shards: list[VerifiedRawParquetShard] = []
        endpoint_hash = _canonical_hash(endpoint_payloads[endpoint])
        for sequence, (params, frame) in enumerate(endpoint_specs, start=1):
            relative_path = f"{endpoint}/request-{sequence:06d}.parquet"
            content_hash = _canonical_hash(
                {
                    "endpoint": endpoint,
                    "params": params,
                    "rows": frame.astype("string").fillna("").to_dict(orient="records"),
                }
            )
            shards.append(
                VerifiedRawParquetShard(
                    relative_path=relative_path,
                    content_hash=content_hash,
                    size_bytes=1,
                    row_count=len(frame),
                    schema_hash=None,
                    source=f"tushare.{endpoint}",
                    event_time=WINDOW,
                    available_at=NOW,
                    fetched_at=NOW,
                    as_of=date(2026, 8, 16),
                    request=MappingProxyType(
                        {
                            "endpoint": endpoint,
                            "params": MappingProxyType(dict(params)),
                            "capture_format": "tushare-dataframe-parquet-v1",
                            "plan_hash": plan_hash,
                            "plan_request_count": len(payload),
                            "endpoint_plan_hash": endpoint_hash,
                            "endpoint_request_count": len(endpoint_specs),
                            "endpoint_sequence": sequence,
                        }
                    ),
                    frame=frame,
                )
            )
        tables[endpoint] = tuple(shards)
    return _FakeSealedSession(tables, snapshot_id=snapshot_id)


def test_quality_report_exposes_unknown_rows_without_guessing_suspension() -> None:
    report = assess_sealed_snapshot_quality(_build_session(snapshot_id="quality-one"))

    assert report.session_count == 3
    assert report.requested_securities == ("000001.SZ",)
    assert dict(report.state_counts) == {
        "ACTIVE_OBSERVED": 2,
        "UNKNOWN_NO_QUOTE": 1,
    }
    security = report.to_dict()["securities"][0]
    assert security["blocked_event_dates"] == ["2024-01-03"]
    assert "suspension_source_unavailable" in report.research_blockers
    assert "provider_raw_http_bytes_not_preserved" in report.research_blockers
    assert "unknown_no_quote_events_present" in report.research_blockers
    assert report.raw_sources["tushare.daily"]["provider_response_body_complete"] is False
    assert report.to_dict()["report_hash"] == report.report_hash
    assert m1_snapshot_quality_report_from_dict(report.to_dict()) == report
    tampered = report.to_dict()
    tampered["report_hash"] = "0" * 64
    with pytest.raises(M1DataQualityError, match="hash"):
        m1_snapshot_quality_report_from_dict(tampered)
    with pytest.raises(M1DataQualityError, match="DEMO|M1|\u672a\u8ba4\u8bc1"):
        report.assert_research_ready()


def test_quality_report_marks_invalid_market_rows_and_missing_lifecycle() -> None:
    session = _build_session(snapshot_id="quality-invalid", include_stock_basic=False)
    session._tables["daily"][0].frame.loc[0, "amount"] = -1.0

    report = assess_sealed_snapshot_quality(session)

    assert dict(report.state_counts)["INVALID_OBSERVED"] == 1
    assert report.anomalies[0]["kind"] == "NEGATIVE_DAILY_VOLUME_OR_AMOUNT"
    assert "stock_basic_missing" in report.research_blockers
    assert "market_data_anomalies_present" in report.research_blockers


def test_revision_report_separates_same_scope_content_change() -> None:
    previous = _build_session(snapshot_id="revision-before", last_close=10.2)
    current = _build_session(snapshot_id="revision-after", last_close=10.25)

    report = compare_sealed_snapshot_revisions(previous, current)

    assert report.status == "PROVIDER_RESPONSE_CHANGE_OBSERVED_UNVERIFIED_SEMANTICS"
    assert len(report.changed_responses) == 1
    assert report.changed_responses[0]["endpoint"] == "daily"
    assert report.unchanged_response_count == 2
    assert report.added_request_scopes == ()
    assert report.removed_request_scopes == ()
    assert report.to_dict()["report_hash"] == report.report_hash


def test_revision_report_does_not_call_capture_evidence_upgrade_a_provider_revision() -> None:
    previous = _build_session(snapshot_id="legacy-capture")
    current = _build_session(snapshot_id="http-body-capture")
    upgraded: dict[str, tuple[VerifiedRawParquetShard, ...]] = {}
    for table, shards in current._tables.items():
        converted: list[VerifiedRawParquetShard] = []
        for shard in shards:
            body = f'{{"endpoint":"{table}","path":"{shard.relative_path}"}}'.encode()
            info = {
                "body_sha256": hashlib.sha256(body).hexdigest(),
                "body_size": len(body),
            }
            request = dict(shard.request)
            request["provider_response"] = MappingProxyType(info)
            converted.append(
                replace(
                    shard,
                    content_hash=hashlib.sha256(
                        (shard.content_hash + "container-v2").encode()
                    ).hexdigest(),
                    request=MappingProxyType(request),
                    provider_response_body=body,
                    provider_response=MappingProxyType(info),
                )
            )
        upgraded[table] = tuple(converted)
    object.__setattr__(current, "_tables", upgraded)

    report = compare_sealed_snapshot_revisions(previous, current)

    assert report.status == "CAPTURE_EVIDENCE_FORMAT_CHANGED_NOT_A_PROVIDER_REVISION"
    assert report.unchanged_response_count == 0
    assert len(report.changed_responses) == 3
    assert {item["interpretation"] for item in report.changed_responses} == {
        "CAPTURE_EVIDENCE_FORMAT_CHANGED_TABULAR_CONTENT_UNCHANGED"
    }
    assert "capture_format_change_is_not_a_provider_revision" in report.research_blockers


def test_quality_report_rejects_legacy_session_before_table_read(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    qlib = tmp_path / "qlib"
    raw.mkdir()
    qlib.mkdir()
    legacy = DevDataSession(
        gateway=SimpleNamespace(),
        context=SimpleNamespace(snapshot_id="legacy", purpose=AccessPurpose.DEMO),
        window=WINDOW,
        raw_permit=SimpleNamespace(snapshot_manifest_hash=None),
        qlib_permit=SimpleNamespace(snapshot_manifest_hash=None),
    )

    with pytest.raises(M1DataQualityError, match="sealed"):
        assess_sealed_snapshot_quality(legacy)
    with pytest.raises(DataAccessDenied, match="sealed"):
        legacy.sealed_raw_tables()


def test_assess_snapshot_cli_opens_explicit_snapshot_and_prints_hash(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    authorization = object()
    session = object()
    captured: dict[str, object] = {}
    args = SimpleNamespace(
        start="2024-01-02",
        end="2024-01-04",
        data_snapshot="quality-one",
        snapshot_store="store",
        data_audit_ledger="audit.sqlite3",
    )
    monkeypatch.setattr(data_cli, "preflight", lambda *a, **k: authorization)
    monkeypatch.setattr(
        data_cli,
        "_open_quality_session",
        lambda *a, **k: captured.update(args=a, kwargs=k) or session,
    )
    monkeypatch.setattr(
        data_cli,
        "assess_sealed_snapshot_quality",
        lambda received: SimpleNamespace(
            to_dict=lambda: {"report_hash": "b" * 64, "session": received is session}
        ),
    )

    data_cli.cmd_assess_snapshot(args)

    assert captured["kwargs"] == {
        "snapshot_id": "quality-one",
        "actor": "cli.data.assess_snapshot",
    }
    output = json.loads(capsys.readouterr().out)
    assert output == {"report_hash": "b" * 64, "session": True}


def test_quality_cli_rejects_missing_snapshot_before_runtime_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        data_cli,
        "open_runtime_dev_session",
        lambda *args, **kwargs: pytest.fail("legacy session must not open"),
    )
    args = SimpleNamespace(
        start="2024-01-02",
        end="2024-01-04",
        snapshot_store="store",
        data_audit_ledger=None,
    )

    with pytest.raises(SystemExit, match="sealed --data-snapshot"):
        data_cli._open_quality_session(
            args,
            object(),
            snapshot_id="",
            actor="pytest.quality",
        )
