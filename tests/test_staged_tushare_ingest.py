"""Contracts for the M1 isolated per-request Tushare ingest pipeline."""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.backtest.a_share_rules import MarketDataState
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner, Strategy
from src.data_access import (
    AccessPurpose,
    AuditLedger,
    DataPlane,
    DateWindow,
    ImmutableDevSnapshotStore,
    RunDataContext,
    SnapshotIntegrityError,
    open_sealed_dev_session,
)
from src.data_access import snapshot as snapshot_module
from src.data_layer import staged_ingest, tushare_fetcher
from src.data_layer.benchmark import BenchmarkDataError, load_sealed_benchmark_series
from src.data_layer.corporate_actions import load_dividend_event_ledger
from src.data_layer.data_quality import assess_sealed_snapshot_quality
from src.data_layer.index_universe import IndexUniverseError, load_point_in_time_index_universe
from src.data_layer.tushare_policy import TushareEndpoint, assert_tushare_endpoint_allowed
from src.evaluation.corporate_action_reconciliation import reconcile_dividend_market_data
from src.research_protocol.runtime import RunAuthorization

SHA = "a" * 64
NOW = datetime(2026, 8, 11, 9, 30, tzinfo=UTC)
WINDOW = DateWindow("2024-01-02", "2024-01-03")


def _context(snapshot_id: str = "ingest-20240811") -> RunDataContext:
    return RunDataContext(
        run_id="staged-ingest-test",
        actor="pytest",
        protocol_hash=SHA,
        snapshot_id=snapshot_id,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.INGEST,
    )


def _store(tmp_path: Path) -> ImmutableDevSnapshotStore:
    return ImmutableDevSnapshotStore(
        tmp_path / "snapshots", audit=AuditLedger(tmp_path / "audit.sqlite3")
    )


def _private_parent(tmp_path: Path) -> Path:
    parent = tmp_path / "staging"
    parent.mkdir(mode=0o700, exist_ok=True)
    parent.chmod(0o700)
    return parent


def _daily_frame(params: dict[str, object]) -> pd.DataFrame:
    dates = pd.date_range(
        pd.to_datetime(params["start_date"], format="%Y%m%d"),
        pd.to_datetime(params["end_date"], format="%Y%m%d"),
        freq="D",
    )
    return pd.DataFrame(
        {
            "ts_code": [params["ts_code"]] * len(dates),
            "trade_date": [item.strftime("%Y%m%d") for item in dates],
            "open": [10.0] * len(dates),
            "high": [11.0] * len(dates),
            "low": [9.0] * len(dates),
            "close": [10.5] * len(dates),
            "pre_close": [10.0] * len(dates),
            "change": [0.5] * len(dates),
            "pct_chg": [5.0] * len(dates),
            "vol": [100.0] * len(dates),
            "amount": [1000.0] * len(dates),
        }
    )


def _calendar_frame(params: dict[str, object]) -> pd.DataFrame:
    dates = pd.date_range(
        pd.to_datetime(params["start_date"], format="%Y%m%d"),
        pd.to_datetime(params["end_date"], format="%Y%m%d"),
        freq="D",
    )
    return pd.DataFrame(
        {
            "exchange": ["SSE"] * len(dates),
            "cal_date": [item.strftime("%Y%m%d") for item in dates],
            "is_open": [1] * len(dates),
            "pretrade_date": [""] * len(dates),
        }
    )


def _limit_frame(params: dict[str, object]) -> pd.DataFrame:
    dates = pd.date_range(
        pd.to_datetime(params["start_date"], format="%Y%m%d"),
        pd.to_datetime(params["end_date"], format="%Y%m%d"),
        freq="D",
    )
    return pd.DataFrame(
        {
            "ts_code": [params["ts_code"]] * len(dates),
            "trade_date": [item.strftime("%Y%m%d") for item in dates],
            "pre_close": [10.0] * len(dates),
            "up_limit": [10.8] * len(dates),
            "down_limit": [9.2] * len(dates),
        }
    )


def _suspend_frame(params: dict[str, object]) -> pd.DataFrame:
    del params
    return pd.DataFrame(columns=("ts_code", "trade_date", "suspend_timing", "suspend_type"))


def _adj_factor_frame(params: dict[str, object]) -> pd.DataFrame:
    dates = pd.date_range(
        pd.to_datetime(params["start_date"], format="%Y%m%d"),
        pd.to_datetime(params["end_date"], format="%Y%m%d"),
        freq="D",
    )
    return pd.DataFrame(
        {
            "ts_code": [params["ts_code"]] * len(dates),
            "trade_date": [item.strftime("%Y%m%d") for item in dates],
            "adj_factor": [1.0] + [1.05] * max(len(dates) - 1, 0),
        }
    )


def _index_weight_frame(params: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "index_code": [params["index_code"]],
            "con_code": ["000001.SZ"],
            "trade_date": [params["start_date"]],
            "weight": [100.0],
        }
    )


def _index_daily_frame(params: dict[str, object]) -> pd.DataFrame:
    frame = _daily_frame(params)
    frame["ts_code"] = params["ts_code"]
    return frame


def _stock_basic_frame(params: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "name": ["sample"],
            "industry": ["bank"],
            "market": ["main"],
            "exchange": ["SZSE"],
            "list_status": [params["list_status"]],
            "list_date": ["20000101"],
            "delist_date": [""],
        }
    )


def _dividend_frame(params: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_code": [params["ts_code"]],
            "end_date": ["20231231"],
            "ann_date": ["20231201"],
            "div_proc": ["实施"],
            "stk_div": [0.1],
            "stk_bo_rate": [0.04],
            "stk_co_rate": [0.06],
            "cash_div": [0.08],
            "cash_div_tax": [0.1],
            "record_date": ["20240102"],
            "ex_date": ["20240103"],
            "pay_date": ["20240103"],
            "div_listdate": ["20240103"],
            "imp_ann_date": ["20231225"],
            "base_date": ["20231231"],
            "base_share": [10000.0],
        }
    )


class FakeClient:
    def __init__(self, *, mutate=None, fail_daily_attempts: int = 0) -> None:
        self.calls: list[tuple[TushareEndpoint, dict[str, object]]] = []
        self.mutate = mutate
        self.fail_daily_attempts = fail_daily_attempts

    def request(self, endpoint: TushareEndpoint, *, params: dict[str, object]) -> pd.DataFrame:
        copied = dict(params)
        self.calls.append((endpoint, copied))
        if endpoint is TushareEndpoint.DAILY and self.fail_daily_attempts:
            self.fail_daily_attempts -= 1
            raise ConnectionError("temporary provider failure")
        if endpoint is TushareEndpoint.DAILY:
            frame: object = _daily_frame(copied)
        elif endpoint is TushareEndpoint.TRADE_CAL:
            frame = _calendar_frame(copied)
        elif endpoint is TushareEndpoint.STOCK_BASIC:
            frame = _stock_basic_frame(copied)
        elif endpoint is TushareEndpoint.STK_LIMIT:
            frame = _limit_frame(copied)
        elif endpoint is TushareEndpoint.SUSPEND_D:
            frame = _suspend_frame(copied)
        elif endpoint is TushareEndpoint.ADJ_FACTOR:
            frame = _adj_factor_frame(copied)
        elif endpoint is TushareEndpoint.INDEX_WEIGHT:
            frame = _index_weight_frame(copied)
        elif endpoint is TushareEndpoint.INDEX_DAILY:
            frame = _index_daily_frame(copied)
        elif endpoint is TushareEndpoint.DIVIDEND:
            frame = _dividend_frame(copied)
        else:  # Tests select only the minimum endpoint pair.
            raise AssertionError(f"unexpected endpoint: {endpoint}")
        return self.mutate(endpoint, copied, frame) if self.mutate else frame  # type: ignore[return-value]


class CapturedFakeClient(FakeClient):
    """Build the same response envelope produced by the HTTPS environment adapter."""

    def request(
        self,
        endpoint: TushareEndpoint,
        *,
        params: dict[str, object],
    ) -> staged_ingest.CapturedTushareResponse:
        frame = super().request(endpoint, params=params)
        assert isinstance(frame, pd.DataFrame)
        values = frame.astype(object).where(pd.notna(frame), None).values.tolist()
        body = json.dumps(
            {
                "code": 0,
                "msg": "",
                "data": {"fields": list(frame.columns), "items": values},
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return staged_ingest.CapturedTushareResponse(
            frame=frame,
            body=body,
            status_code=200,
            content_type="application/json",
            request_hash=staged_ingest._provider_request_hash(endpoint, params),
        )


def _publish(
    *,
    tmp_path: Path,
    client: FakeClient,
    context: RunDataContext | None = None,
    snapshot_store: ImmutableDevSnapshotStore | None = None,
    **overrides,
):
    arguments = {
        "context": context or _context(),
        "snapshot_store": snapshot_store or _store(tmp_path),
        "staging_parent": _private_parent(tmp_path),
        "client_factory": lambda: client,
        "window": WINDOW,
        "pool": ("000001.SZ",),
        "tables": ("daily", "trade_cal"),
        "fields": ("close",),
        "locked_oos_start": None,
        "now": lambda: NOW,
        "sleep": lambda _seconds: None,
    }
    arguments.update(overrides)
    return staged_ingest._publish_tushare_dev_snapshot(**arguments)


def _workspace_names(parent: Path) -> list[str]:
    return sorted(item.name for item in parent.iterdir() if item.name.startswith(".ingest-"))


def test_real_client_transport_is_bound_to_new_provenance_without_changing_body_schema(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_post(url, payload, *, proxy_mode):
        assert url.startswith("https://api.waditu.com/dataapi/")
        assert proxy_mode == "direct"
        endpoint = TushareEndpoint(payload["api_name"])
        params = {**payload["params"], "fields": payload["fields"]}
        frame = (
            _calendar_frame(params)
            if endpoint == TushareEndpoint.TRADE_CAL
            else _daily_frame(params)
        )
        body = json.dumps(
            {"code": 0, "data": {"fields": list(frame.columns), "items": frame.values.tolist()}}
        ).encode()
        return body, 200, "application/json"

    monkeypatch.setattr(staged_ingest, "_post_tushare_json", fake_post)
    monkeypatch.setattr(staged_ingest._AccountRateLimiter, "wait", lambda _: None)
    client = staged_ingest._EnvironmentTushareRequestClient(
        token="synthetic-token-not-real",
        base_url="https://api.waditu.com/dataapi",
        route_name="http://api.waditu.com/dataapi",
        limiter=staged_ingest._AccountRateLimiter(tmp_path / "rate.state"),
        proxy_mode="direct",
    )
    published = _publish(tmp_path=tmp_path, client=client)
    entries = [entry for entry in published.manifest.entries if entry.root_id == "raw"]
    assert len(entries) == 2
    for entry in entries:
        assert dict(entry.request["transport"]) == dict(client.transport_identity)
        assert set(entry.request["provider_response"]) == {
            "format",
            "storage",
            "metadata_key",
            "body_sha256",
            "body_size",
            "http_status",
            "content_type",
            "request_hash",
        }
    # Full immutable manifest and existing raw-body validators already ran in publication.
    assert "synthetic-token-not-real" not in str(published.manifest.to_dict())


def test_publish_minimal_snapshot_keeps_one_response_per_request_provenance_and_cleans_workspace(
    tmp_path: Path,
) -> None:
    client = FakeClient()
    parent = _private_parent(tmp_path)
    store = _store(tmp_path)

    published = staged_ingest._publish_tushare_dev_snapshot(
        context=_context(),
        snapshot_store=store,
        staging_parent=parent,
        client_factory=lambda: client,
        window=WINDOW,
        pool=("000001.SZ",),
        tables=("daily", "trade_cal"),
        fields=("close",),
        locked_oos_start=None,
        now=lambda: NOW,
        sleep=lambda _seconds: None,
    )

    assert [endpoint.value for endpoint, _ in client.calls] == ["trade_cal", "daily"]
    raw_entries = [entry for entry in published.manifest.entries if entry.root_id == "raw"]
    assert {entry.relative_path for entry in raw_entries} == {
        "daily/request-000001.parquet",
        "trade_cal/request-000001.parquet",
    }
    by_endpoint = {entry.request["endpoint"]: entry for entry in raw_entries}
    assert by_endpoint["daily"].request["params"] == {
        "ts_code": "000001.SZ",
        "start_date": "20240102",
        "end_date": "20240103",
        "fields": ("ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount"),
    }
    assert by_endpoint["daily"].request["attempts"] == 1
    assert by_endpoint["daily"].request["capture_format"] == "tushare-dataframe-parquet-v1"
    assert by_endpoint["daily"].row_count == 2
    assert (published.roots["raw"] / "daily/request-000001.parquet").is_file()
    coverage = published.manifest.coverage_report()
    assert coverage["requested_securities"] == ["000001.SZ"]
    assert coverage["captured_response_count"] == 2
    assert coverage["raw_sources"]["tushare.daily"] == {
        "request_count": 1,
        "row_count": 2,
        "empty_response_count": 0,
        "event_coverage": {"start": "2024-01-02", "end": "2024-01-03"},
        "requested_securities": ["000001.SZ"],
        "list_statuses": [],
    }
    assert coverage["qlib"]["calendar_sessions"] == 2
    assert coverage["qlib"]["instrument_count"] == 1
    assert coverage["qlib"]["feature_fields"] == ["close"]
    assert _workspace_names(parent) == []


def test_suspend_d_proves_explicit_missing_quote_without_claiming_completeness(
    tmp_path: Path,
) -> None:
    def mutate(endpoint, params, frame):
        if endpoint is TushareEndpoint.DAILY:
            return frame[frame["trade_date"].eq("20240102")].reset_index(drop=True)
        if endpoint is TushareEndpoint.SUSPEND_D:
            return pd.DataFrame(
                {
                    "ts_code": [params["ts_code"]],
                    "trade_date": ["20240103"],
                    "suspend_timing": [None],
                    "suspend_type": ["S"],
                }
            )
        if endpoint is TushareEndpoint.STK_LIMIT:
            return frame.assign(pre_close=[10.0, float("nan")])
        return frame

    context = _context("suspend-source")
    store = _store(tmp_path)
    published = _publish(
        tmp_path=tmp_path,
        client=CapturedFakeClient(mutate=mutate),
        context=context,
        snapshot_store=store,
        tables=("daily", "trade_cal", "stk_limit", "suspend_d"),
        fields=("open", "close", "volume", "up_limit", "down_limit"),
    )
    suspension_entry = next(
        entry for entry in published.manifest.entries if entry.source == "tushare.suspend_d"
    )
    assert suspension_entry.request["permission"] == {
        "minimum_points": None,
        "verified_access_ceiling": 2100,
        "basis": "OWNER_PROJECT_ACCOUNT_LIVE_PROBE",
        "verified_on": "2026-08-16",
    }
    assert suspension_entry.request["suspension_semantics"]["request_completeness"] == (
        "UNVERIFIED_NO_DOCUMENTED_ROW_CAP"
    )

    authorization = RunAuthorization(
        run_id="suspension-quality",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.suspension-quality",
    )
    quality = assess_sealed_snapshot_quality(session)
    assert quality.state_counts == {
        "ACTIVE_OBSERVED": 1,
        "SUSPENDED_OBSERVED": 1,
    }
    assert "suspension_source_unavailable" not in quality.research_blockers
    assert "suspension_source_completeness_unverified" in quality.research_blockers
    assert "unknown_no_quote_events_present" not in quality.research_blockers
    assert "stk_limit_reference_unavailable" not in quality.research_blockers
    assert not any(
        finding["kind"] == "STK_LIMIT_WITHOUT_PRE_CLOSE_OR_DAILY_REFERENCE"
        for finding in quality.anomalies
    )

    exchange = FileFeatureExchange(
        codes=["000001.SZ"],
        start_time=WINDOW.start,
        end_time=WINDOW.end,
        data_session=session,
    )
    row = exchange._quote_df_raw.loc[(pd.Timestamp("2024-01-03"), "000001.SZ")]
    assert row["market_state_code"] == int(MarketDataState.SUSPENDED)
    assert bool(row["market_state_known"])
    assert bool(row["open_suspended"])
    assert exchange.rule_diagnostics["suspension_source"] == "tushare.suspend_d"


def test_http_response_body_is_embedded_manifest_bound_and_quality_verified(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    context = _context("http-response-body")
    published = _publish(
        tmp_path=tmp_path,
        client=CapturedFakeClient(),
        context=context,
        snapshot_store=store,
    )

    raw_entries = [entry for entry in published.manifest.entries if entry.root_id == "raw"]
    assert len(raw_entries) == 2
    assert all(entry.request["provider_response"]["body_size"] > 0 for entry in raw_entries)
    authorization = RunAuthorization(
        run_id="provider-body-quality",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.provider-body-quality",
    )
    daily = session.read_sealed_raw_parquet_table("daily")
    assert len(daily) == 1
    assert daily[0].provider_response_body
    assert daily[0].provider_response == daily[0].request["provider_response"]

    quality = assess_sealed_snapshot_quality(session)
    assert "provider_raw_http_bytes_not_preserved" not in quality.research_blockers
    assert quality.raw_sources["tushare.daily"]["provider_response_body_complete"] is True


def test_http_response_body_dataframe_mismatch_fails_before_publication(tmp_path: Path) -> None:
    class MismatchedBodyClient(CapturedFakeClient):
        def request(self, endpoint, *, params):
            response = super().request(endpoint, params=params)
            if endpoint is not TushareEndpoint.DAILY:
                return response
            payload = json.loads(response.body)
            close_index = payload["data"]["fields"].index("close")
            payload["data"]["items"][0][close_index] = 9999.0
            return staged_ingest.CapturedTushareResponse(
                frame=response.frame,
                body=json.dumps(payload, separators=(",", ":")).encode(),
                status_code=200,
                content_type="application/json",
                request_hash=response.request_hash,
            )

    context = _context("mismatched-provider-body")
    store = _store(tmp_path)
    with pytest.raises(staged_ingest.StagedIngestError, match="body 与 DataFrame 不一致"):
        _publish(
            tmp_path=tmp_path,
            client=MismatchedBodyClient(),
            context=context,
            snapshot_store=store,
        )
    assert not (store.root / context.snapshot_id).exists()


def test_dividend_capture_preserves_one_unfiltered_all_history_response_per_security(
    tmp_path: Path,
) -> None:
    client = FakeClient()
    published = _publish(
        tmp_path=tmp_path,
        client=client,
        tables=("daily", "trade_cal", "dividend"),
    )

    endpoint, params = next(item for item in client.calls if item[0] is TushareEndpoint.DIVIDEND)
    assert endpoint is TushareEndpoint.DIVIDEND
    assert params == {
        "ts_code": "000001.SZ",
        "fields": (
            "ts_code,end_date,ann_date,div_proc,stk_div,stk_bo_rate,stk_co_rate,"
            "cash_div,cash_div_tax,record_date,ex_date,pay_date,div_listdate,"
            "imp_ann_date,base_date,base_share"
        ),
    }
    entry = next(item for item in published.manifest.entries if item.source == "tushare.dividend")
    assert entry.relative_path == "dividend/request-000001.parquet"
    assert entry.event_time.to_dict() == {"start": "2023-12-01", "end": "2023-12-25"}
    assert entry.request["response_semantics"] == {
        "scope": "provider_documented_all_history_by_ts_code",
        "completeness": "UNVERIFIED",
        "truncation": "INDETERMINATE_NO_DOCUMENTED_CAP_OR_PAGINATION",
        "trust": "DEMO_UNVERIFIED",
        "empty_response": None,
        "exact_duplicate_row_count": 0,
        "exact_duplicate_excess_count": 0,
        "exact_duplicate_pattern_count": 0,
        "exact_duplicate_policy": "PRESERVE_RAW_AND_BLOCK_AMBIGUOUS_CONSUMPTION",
        "knowledge_window": {"start": "2023-12-01", "end": "2023-12-25"},
        "operational_window": {"start": "2024-01-02", "end": "2024-01-03"},
        "reference_window": {"start": "2023-12-31", "end": "2023-12-31"},
    }
    restored = pd.read_parquet(published.roots["raw"] / entry.relative_path)
    pd.testing.assert_frame_equal(restored, _dividend_frame(params), check_exact=True)
    dividend_coverage = published.manifest.coverage_report()["raw_sources"]["tushare.dividend"]
    assert dividend_coverage["completeness"] == "UNVERIFIED"
    assert dividend_coverage["knowledge_coverage"] == {
        "start": "2023-12-01",
        "end": "2023-12-25",
    }
    assert dividend_coverage["operational_coverage"] == {
        "start": "2024-01-02",
        "end": "2024-01-03",
    }


def test_sealed_dividend_capture_loads_as_manifest_bound_unverified_ledger(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    context = _context("sealed-dividend-ledger")
    _publish(
        tmp_path=tmp_path,
        client=FakeClient(),
        context=context,
        snapshot_store=store,
        tables=("daily", "trade_cal", "dividend"),
    )
    authorization = RunAuthorization(
        run_id="dividend-ledger-test",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.dividend-ledger",
    )

    ledger = load_dividend_event_ledger(session)

    assert ledger.snapshot_id == context.snapshot_id
    assert ledger.manifest_hash == session.raw_permit.snapshot_manifest_hash
    assert ledger.requested_securities == ("000001.SZ",)
    assert len(ledger.candidates) == 1
    assert ledger.diagnostics()["research_ready"] is False


def test_sealed_dividend_reconciliation_reads_manifest_verified_raw_market_evidence(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    context = _context("sealed-dividend-reconciliation")
    _publish(
        tmp_path=tmp_path,
        client=FakeClient(),
        context=context,
        snapshot_store=store,
        tables=("daily", "trade_cal", "adj_factor", "dividend"),
        fields=(
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "volume",
            "amount",
            "adj_factor",
        ),
    )
    authorization = RunAuthorization(
        run_id="dividend-reconciliation-test",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.dividend-reconciliation",
    )
    exchange = FileFeatureExchange(
        codes=["000001.SZ"],
        start_time=WINDOW.end,
        end_time=WINDOW.end,
        history_start_time=WINDOW.start,
        data_session=session,
    )
    ledger = load_dividend_event_ledger(session)

    report = reconcile_dividend_market_data(
        exchange,
        ledger,
        window=DateWindow(WINDOW.end, WINDOW.end),
    )

    assert report.snapshot_id == context.snapshot_id
    assert report.manifest_hash == session.raw_permit.snapshot_manifest_hash
    assert len(report.market_evidence_hash) == 64
    assert report.checked_calendar_rows == 1
    assert report.observations[0].status == "EVENT_MISMATCH"
    assert report.research_ready is False


def test_capture_plan_hash_detects_a_removed_response_shard(tmp_path: Path) -> None:
    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(),
        context=_context("capture-plan-removal"),
        pool=("000001.SZ", "000002.SZ"),
        tables=("daily", "trade_cal", "dividend"),
    )
    entries = list(published.manifest.entries)
    removed = next(
        entry
        for entry in entries
        if entry.source == "tushare.dividend" and entry.request["params"]["ts_code"] == "000002.SZ"
    )
    entries.remove(removed)

    with pytest.raises(SnapshotIntegrityError, match="request 集合数量不完整"):
        snapshot_module._validate_captured_request_plan(entries)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"ts_code": "000002.SZ"}, "未请求"),
        ({"ann_date": "20241301"}, "YYYYMMDD 日期"),
        ({"cash_div_tax": -0.1}, "不得为负"),
        ({"div_proc": ""}, "div_proc"),
        (
            {
                "ann_date": "",
                "end_date": "",
                "record_date": "",
                "ex_date": "",
                "pay_date": "",
                "div_listdate": "",
                "imp_ann_date": "",
                "base_date": "",
            },
            "至少需要一个可审计日期",
        ),
    ],
)
def test_dividend_response_contract_fails_closed(
    tmp_path: Path,
    mutation: dict[str, object],
    match: str,
) -> None:
    def mutate(endpoint, params, frame):
        return frame.assign(**mutation) if endpoint is TushareEndpoint.DIVIDEND else frame

    with pytest.raises(staged_ingest.StagedIngestError, match=match):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=mutate),
            tables=("daily", "trade_cal", "dividend"),
        )


def test_dividend_future_operational_date_is_known_schedule_not_locked_information(
    tmp_path: Path,
) -> None:
    def mutate(endpoint, params, frame):
        return frame.assign(pay_date="20240201") if endpoint is TushareEndpoint.DIVIDEND else frame

    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=mutate),
        tables=("daily", "trade_cal", "dividend"),
        locked_oos_start="2024-02-01",
        now=lambda: datetime(2024, 1, 4, 9, 30, tzinfo=UTC),
    )

    entry = next(item for item in published.manifest.entries if item.source == "tushare.dividend")
    assert entry.request["response_semantics"]["operational_window"]["end"] == "2024-02-01"
    assert published.max_event_date.isoformat() == "2024-01-04"


def test_dividend_future_knowledge_date_cannot_touch_locked_oos(tmp_path: Path) -> None:
    def mutate(endpoint, params, frame):
        return (
            frame.assign(imp_ann_date="20240201") if endpoint is TushareEndpoint.DIVIDEND else frame
        )

    with pytest.raises(staged_ingest.StagedIngestError, match="event_time 触及 locked OOS"):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=mutate),
            tables=("daily", "trade_cal", "dividend"),
            locked_oos_start="2024-02-01",
            now=lambda: datetime(2024, 1, 4, 9, 30, tzinfo=UTC),
        )


def test_dividend_exact_duplicate_rows_are_preserved_and_labeled(tmp_path: Path) -> None:
    def mutate(endpoint, params, frame):
        if endpoint is TushareEndpoint.DIVIDEND:
            return pd.concat([frame, frame], ignore_index=True)
        return frame

    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=mutate),
        tables=("daily", "trade_cal", "dividend"),
    )

    entry = next(item for item in published.manifest.entries if item.source == "tushare.dividend")
    semantics = entry.request["response_semantics"]
    assert semantics["exact_duplicate_row_count"] == 2
    assert semantics["exact_duplicate_excess_count"] == 1
    assert semantics["exact_duplicate_pattern_count"] == 1
    assert semantics["exact_duplicate_policy"] == ("PRESERVE_RAW_AND_BLOCK_AMBIGUOUS_CONSUMPTION")
    restored = pd.read_parquet(published.roots["raw"] / entry.relative_path)
    assert len(restored) == 2
    pd.testing.assert_series_equal(restored.iloc[0], restored.iloc[1], check_names=False)
    coverage = published.manifest.coverage_report()["raw_sources"]["tushare.dividend"]
    assert coverage["exact_duplicate_row_count"] == 2
    assert coverage["exact_duplicate_excess_count"] == 1
    assert coverage["exact_duplicate_pattern_count"] == 1


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"tables": ("daily",)}, r"daily \+ trade_cal"),
        ({"tables": ("daily", "trade_cal", "stock_st")}, "request plan 拒绝"),
        ({"fields": ("factor",)}, "fields 缺少 staged source tables"),
        ({"locked_oos_start": "2024-01-03"}, "触及 locked OOS"),
    ],
)
def test_invalid_plan_or_locked_boundary_rejects_before_client_and_workspace(
    tmp_path: Path, override: dict[str, object], match: str
) -> None:
    parent = _private_parent(tmp_path)
    called = False

    def forbidden_factory():
        nonlocal called
        called = True
        raise AssertionError("client factory must not run")

    arguments = {
        "context": _context(),
        "snapshot_store": _store(tmp_path),
        "staging_parent": parent,
        "client_factory": forbidden_factory,
        "window": WINDOW,
        "pool": ("000001.SZ",),
        "tables": ("daily", "trade_cal"),
        "fields": ("close",),
        "locked_oos_start": None,
        "now": lambda: NOW,
        "sleep": lambda _seconds: None,
    }
    arguments.update(override)
    with pytest.raises(staged_ingest.StagedIngestError, match=match):
        staged_ingest._publish_tushare_dev_snapshot(**arguments)
    assert not called
    assert _workspace_names(parent) == []


def test_invalid_context_and_duplicate_snapshot_reject_before_client_and_workspace(
    tmp_path: Path,
) -> None:
    parent = _private_parent(tmp_path)
    called = False

    def forbidden_factory():
        nonlocal called
        called = True
        raise AssertionError("client factory must not run")

    invalid_context = RunDataContext(
        run_id="invalid",
        actor="pytest",
        protocol_hash=SHA,
        snapshot_id="invalid-context",
        plane=DataPlane.LOCKED,
        purpose=AccessPurpose.INGEST,
    )
    with pytest.raises(staged_ingest.StagedIngestError, match="DEV/INGEST"):
        staged_ingest._publish_tushare_dev_snapshot(
            context=invalid_context,
            snapshot_store=_store(tmp_path),
            staging_parent=parent,
            client_factory=forbidden_factory,
            window=WINDOW,
            pool=("000001.SZ",),
            tables=("daily", "trade_cal"),
            fields=("close",),
            locked_oos_start=None,
            now=lambda: NOW,
            sleep=lambda _seconds: None,
        )
    assert not called
    assert _workspace_names(parent) == []

    store = _store(tmp_path)
    _publish(tmp_path=tmp_path, client=FakeClient(), snapshot_store=store)
    with pytest.raises(SnapshotIntegrityError, match="snapshot_id 已发布"):
        staged_ingest._publish_tushare_dev_snapshot(
            context=_context(),
            snapshot_store=store,
            staging_parent=parent,
            client_factory=forbidden_factory,
            window=WINDOW,
            pool=("000001.SZ",),
            tables=("daily", "trade_cal"),
            fields=("close",),
            locked_oos_start=None,
            now=lambda: NOW,
            sleep=lambda _seconds: None,
        )
    assert not called
    assert _workspace_names(parent) == []


def test_stock_basic_capture_plans_four_list_status_shards(tmp_path: Path) -> None:
    def distinct_stock_codes(endpoint, params, frame):
        if endpoint is TushareEndpoint.STOCK_BASIC:
            if params["list_status"] == "G":
                return frame.iloc[0:0]
            return frame.assign(
                ts_code={"L": "000001.SZ", "D": "000002.SZ", "P": "000003.SZ"}[
                    params["list_status"]
                ]
            )
        return frame

    client = FakeClient(mutate=distinct_stock_codes)
    published = _publish(
        tmp_path=tmp_path,
        client=client,
        tables=("stock_basic", "daily", "trade_cal"),
    )

    statuses = [
        params["list_status"]
        for endpoint, params in client.calls
        if endpoint is TushareEndpoint.STOCK_BASIC
    ]
    assert statuses == ["L", "D", "P", "G"]
    stock_entries = [
        entry
        for entry in published.manifest.entries
        if entry.root_id == "raw" and entry.source == "tushare.stock_basic"
    ]
    assert [entry.relative_path for entry in stock_entries] == [
        "stock_basic/request-000001.parquet",
        "stock_basic/request-000002.parquet",
        "stock_basic/request-000003.parquet",
        "stock_basic/request-000004.parquet",
    ]
    stock_coverage = published.manifest.coverage_report()["raw_sources"]["tushare.stock_basic"]
    assert stock_coverage["request_count"] == 4
    assert stock_coverage["empty_response_count"] == 1
    assert stock_coverage["list_statuses"] == ["D", "G", "L", "P"]


def test_stock_basic_retains_narrow_legacy_provider_identity_with_warning(tmp_path: Path) -> None:
    def add_legacy_delisted_code(endpoint, params, frame):
        if endpoint is TushareEndpoint.STOCK_BASIC and params["list_status"] == "D":
            legacy = frame.assign(ts_code="T600018.SH")
            return pd.concat([frame.assign(ts_code="000002.SZ"), legacy], ignore_index=True)
        if endpoint is TushareEndpoint.STOCK_BASIC:
            code = {"L": "000001.SZ", "P": "000003.SZ", "G": "000004.SZ"}[params["list_status"]]
            return frame.assign(ts_code=code)
        return frame

    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=add_legacy_delisted_code),
        tables=("stock_basic", "daily", "trade_cal"),
    )

    delisted = next(
        entry
        for entry in published.manifest.entries
        if entry.source == "tushare.stock_basic" and entry.request["params"]["list_status"] == "D"
    )
    semantics = delisted.request["stock_basic_semantics"]
    assert semantics["noncanonical_provider_codes"] == ("T600018.SH",)
    assert semantics["noncanonical_policy"] == ("RETAINED_RAW_EXCLUDED_FROM_CANONICAL_UNIVERSE")
    assert semantics["trust"] == "DEMO_UNVERIFIED"


def test_stock_basic_rejects_unknown_noncanonical_identity(tmp_path: Path) -> None:
    def inject_unknown_code(endpoint, params, frame):
        if endpoint is TushareEndpoint.STOCK_BASIC and params["list_status"] == "D":
            return frame.assign(ts_code="X600018.SH")
        return frame

    with pytest.raises(staged_ingest.StagedIngestError, match="非规范 A 股代码"):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=inject_unknown_code),
            tables=("stock_basic", "daily", "trade_cal"),
        )


def test_stock_basic_g_without_list_date_uses_receipt_market_date(tmp_path: Path) -> None:
    def pending_without_list_date(endpoint, params, frame):
        if endpoint is TushareEndpoint.STOCK_BASIC:
            code = {"L": "000001.SZ", "D": "000002.SZ", "P": "000003.SZ", "G": "000004.SZ"}[
                params["list_status"]
            ]
            frame = frame.assign(ts_code=code)
            if params["list_status"] == "G":
                frame = frame.assign(list_date=None)
        return frame

    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=pending_without_list_date),
        tables=("stock_basic", "daily", "trade_cal"),
    )

    pending = next(
        entry
        for entry in published.manifest.entries
        if entry.source == "tushare.stock_basic" and entry.request["params"]["list_status"] == "G"
    )
    assert pending.event_time == DateWindow("2026-08-11", "2026-08-11")


def test_empty_stock_basic_status_is_preserved_as_auditable_shard(tmp_path: Path) -> None:
    def empty_pending_status(endpoint, params, frame):
        if endpoint is not TushareEndpoint.STOCK_BASIC:
            return frame
        status = params["list_status"]
        if status == "G":
            return frame.iloc[0:0]
        return frame.assign(ts_code={"L": "000001.SZ", "D": "000002.SZ", "P": "000003.SZ"}[status])

    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=empty_pending_status),
        tables=("stock_basic", "daily", "trade_cal"),
    )

    pending = next(
        entry
        for entry in published.manifest.entries
        if entry.source == "tushare.stock_basic" and entry.request["params"]["list_status"] == "G"
    )
    assert pending.row_count == 0


def test_zero_column_empty_provider_response_gets_audited_registered_schema(
    tmp_path: Path,
) -> None:
    def zero_column_pending_status(endpoint, params, frame):
        if endpoint is TushareEndpoint.STOCK_BASIC and params["list_status"] == "G":
            return pd.DataFrame()
        if endpoint is TushareEndpoint.STOCK_BASIC:
            code = {"L": "000001.SZ", "D": "000002.SZ", "P": "000003.SZ"}[params["list_status"]]
            return frame.assign(ts_code=code)
        return frame

    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=zero_column_pending_status),
        tables=("stock_basic", "daily", "trade_cal"),
    )

    pending = next(
        entry
        for entry in published.manifest.entries
        if entry.source == "tushare.stock_basic" and entry.request["params"]["list_status"] == "G"
    )
    assert pending.row_count == 0
    assert pending.request["provider_empty_schema"]["reported_columns"] == ()
    assert pending.request["provider_empty_schema"]["policy"] == (
        "ZERO_ROW_ZERO_COLUMN_RESPONSE_ONLY"
    )
    assert pending.event_time == DateWindow("2026-08-11", "2026-08-11")


def test_empty_daily_request_window_is_preserved_when_later_window_has_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tushare_fetcher, "DAILY_REQUEST_WINDOW_DAYS", 1)

    def empty_first_daily_window(endpoint, params, frame):
        if endpoint is TushareEndpoint.DAILY and params["start_date"] == "20240102":
            return frame.iloc[0:0]
        return frame

    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=empty_first_daily_window),
    )

    daily_entries = [
        entry for entry in published.manifest.entries if entry.source == "tushare.daily"
    ]
    assert [entry.row_count for entry in daily_entries] == [0, 1]
    assert daily_entries[0].event_time == DateWindow("2024-01-02", "2024-01-02")
    assert published.manifest.coverage == WINDOW


def test_stk_limit_is_captured_validated_and_converted_to_qlib(tmp_path: Path) -> None:
    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(),
        tables=("daily", "trade_cal", "stk_limit"),
        fields=("close", "up_limit", "down_limit"),
    )

    raw_limit = next(
        entry for entry in published.manifest.entries if entry.source == "tushare.stk_limit"
    )
    assert raw_limit.row_count == 2
    assert raw_limit.request["permission"]["minimum_points"] == 2000
    assert (published.roots["qlib"] / "features/000001.sz/up_limit.day.bin").is_file()
    assert (published.roots["qlib"] / "features/000001.sz/down_limit.day.bin").is_file()
    assert published.manifest.coverage_report()["qlib"]["feature_fields"] == [
        "close",
        "down_limit",
        "up_limit",
    ]


def test_sealed_stk_limit_prices_reach_exchange_execution_flags(tmp_path: Path) -> None:
    def open_at_each_official_limit(endpoint, _params, frame):
        if endpoint is TushareEndpoint.DAILY:
            return frame.assign(open=[10.8, 9.2])
        return frame

    store = _store(tmp_path)
    context = _context("official-limits-exchange")
    _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=open_at_each_official_limit),
        context=context,
        snapshot_store=store,
        tables=("daily", "trade_cal", "stk_limit"),
        fields=(
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "volume",
            "amount",
            "up_limit",
            "down_limit",
        ),
    )
    authorization = RunAuthorization(
        run_id="official-limits-backtest",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.exchange",
    )

    exchange = FileFeatureExchange(
        codes=["000001.SZ"],
        start_time=WINDOW.start,
        end_time=WINDOW.end,
        data_session=session,
    )
    assert exchange.data_manifest == session.to_manifest_dict()

    first = exchange._quote_df_raw.loc[(pd.Timestamp(WINDOW.start), "000001.SZ")]
    second = exchange._quote_df_raw.loc[(pd.Timestamp(WINDOW.end), "000001.SZ")]
    assert bool(first["official_limit_available"])
    assert first["limit_up_price"] == pytest.approx(10.8)
    assert bool(first["limit_buy"])
    assert not bool(first["limit_sell"])
    assert bool(second["official_limit_available"])
    assert second["limit_down_price"] == pytest.approx(9.2)
    assert not bool(second["limit_buy"])
    assert bool(second["limit_sell"])


def test_sealed_stock_basic_shards_drive_not_listed_market_state(tmp_path: Path) -> None:
    def lifecycle_gap(endpoint, params, frame):
        if endpoint is TushareEndpoint.STOCK_BASIC:
            if params["list_status"] != "L":
                return frame.iloc[0:0]
            return frame.assign(list_date="20240103")
        if endpoint is TushareEndpoint.DAILY:
            return frame.iloc[1:].reset_index(drop=True)
        return frame

    store = _store(tmp_path)
    context = _context("stock-basic-lifecycle")
    _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=lifecycle_gap),
        context=context,
        snapshot_store=store,
        tables=("stock_basic", "daily", "trade_cal"),
        fields=("open", "high", "low", "close", "pre_close", "volume", "amount"),
    )
    authorization = RunAuthorization(
        run_id="stock-basic-lifecycle-backtest",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.exchange",
    )

    exchange = FileFeatureExchange(
        codes=["000001.SZ"],
        start_time=WINDOW.start,
        end_time=WINDOW.end,
        data_session=session,
    )

    before_listing = exchange._quote_df_raw.loc[(pd.Timestamp("2024-01-02"), "000001.SZ")]
    listing_day = exchange._quote_df_raw.loc[(pd.Timestamp("2024-01-03"), "000001.SZ")]
    assert before_listing["market_state_code"] == int(MarketDataState.NOT_LISTED)
    assert bool(before_listing["market_state_known"])
    assert listing_day["market_state_code"] == int(MarketDataState.ACTIVE)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda _endpoint, _params, _frame: "not-a-dataframe", "必须是 DataFrame"),
        (lambda _endpoint, _params, frame: frame.iloc[0:0], "无响应数据"),
        (
            lambda endpoint, _params, frame: (
                frame.assign(ts_code="000002.SZ") if endpoint is TushareEndpoint.DAILY else frame
            ),
            "未请求或非规范 ts_code",
        ),
        (
            lambda endpoint, _params, frame: (
                frame.assign(trade_date="20240104") if endpoint is TushareEndpoint.DAILY else frame
            ),
            "日期越出该请求窗口",
        ),
        (
            lambda endpoint, _params, frame: (
                frame.assign(exchange="SZSE") if endpoint is TushareEndpoint.TRADE_CAL else frame
            ),
            "仅允许 SSE",
        ),
        (
            lambda endpoint, _params, frame: (
                frame.assign(is_open=0) if endpoint is TushareEndpoint.TRADE_CAL else frame
            ),
            "仅允许 is_open=1",
        ),
        (
            lambda endpoint, _params, frame: (
                frame.assign(amount=-1.0) if endpoint is TushareEndpoint.DAILY else frame
            ),
            "vol/amount 不得为负",
        ),
    ],
)
def test_bad_response_fails_closed_and_cleans_partial_workspace(
    tmp_path: Path, mutate, match: str
) -> None:
    parent = _private_parent(tmp_path)
    client = FakeClient(mutate=mutate)
    context = _context("bad-response")

    with pytest.raises(staged_ingest.StagedIngestError, match=match):
        staged_ingest._publish_tushare_dev_snapshot(
            context=context,
            snapshot_store=_store(tmp_path),
            staging_parent=parent,
            client_factory=lambda: client,
            window=WINDOW,
            pool=("000001.SZ",),
            tables=("daily", "trade_cal"),
            fields=("close",),
            locked_oos_start=None,
            now=lambda: NOW,
            sleep=lambda _seconds: None,
        )
    assert not (_store(tmp_path).root / context.snapshot_id).exists()
    assert _workspace_names(parent) == []


def test_stk_limit_rejects_inverted_official_prices(tmp_path: Path) -> None:
    def inverted_limit(endpoint, _params, frame):
        if endpoint is TushareEndpoint.STK_LIMIT:
            return frame.assign(up_limit=9.0)
        return frame

    with pytest.raises(
        staged_ingest.StagedIngestError,
        match="down_limit <= pre_close <= up_limit",
    ):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=inverted_limit),
            context=_context("invalid-stk-limit"),
            tables=("daily", "trade_cal", "stk_limit"),
            fields=("close", "up_limit", "down_limit"),
        )


def test_stk_limit_missing_provider_pre_close_is_bound_to_daily_fallback(
    tmp_path: Path,
) -> None:
    def missing_limit_reference(endpoint, params, frame):
        if endpoint is TushareEndpoint.STK_LIMIT:
            return frame.assign(pre_close=float("nan"))
        return frame

    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=missing_limit_reference),
        context=_context("missing-stk-limit-reference"),
        tables=("daily", "trade_cal", "stk_limit"),
        fields=("close", "up_limit", "down_limit"),
    )

    limit_entry = next(
        entry for entry in published.manifest.entries if entry.source == "tushare.stk_limit"
    )
    semantics = limit_entry.request["limit_semantics"]
    assert semantics["missing_pre_close_count"] == 2
    assert semantics["missing_pre_close_policy"] == (
        "USE_OFFICIAL_LIMITS_AND_CROSS_CHECK_REFERENCE_WHEN_AVAILABLE"
    )
    coverage = published.manifest.coverage_report()
    assert coverage["raw_sources"]["tushare.stk_limit"]["missing_pre_close_count"] == 2
    assert coverage["qlib"]["limit_reference_validation"] == {
        "row_count": 2,
        "provider_pre_close_observed_count": 0,
        "daily_pre_close_fallback_count": 2,
        "unmatched_reference_count": 0,
        "unmatched_reference_sample": [],
        "policy": "OFFICIAL_LIMITS_WITH_REFERENCE_WHEN_AVAILABLE",
    }


def test_stk_limit_without_any_pre_close_reference_is_published_as_quality_anomaly(
    tmp_path: Path,
) -> None:
    window = DateWindow("2024-01-02", "2024-01-04")

    def missing_middle_reference(endpoint, _params, frame):
        if endpoint is TushareEndpoint.DAILY:
            return frame[~frame["trade_date"].eq("20240103")].reset_index(drop=True)
        if endpoint is TushareEndpoint.STK_LIMIT:
            return frame.assign(pre_close=[10.0, float("nan"), 10.0])
        return frame

    store = _store(tmp_path)
    context = _context("unmatched-stk-limit-reference")
    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=missing_middle_reference),
        context=context,
        snapshot_store=store,
        window=window,
        tables=("daily", "trade_cal", "stk_limit"),
        fields=("close", "up_limit", "down_limit"),
    )

    assert published.manifest.coverage_report()["qlib"]["limit_reference_validation"] == {
        "row_count": 3,
        "provider_pre_close_observed_count": 2,
        "daily_pre_close_fallback_count": 0,
        "unmatched_reference_count": 1,
        "unmatched_reference_sample": [{"ts_code": "000001.SZ", "trade_date": "2024-01-03"}],
        "policy": "OFFICIAL_LIMITS_WITH_REFERENCE_WHEN_AVAILABLE",
    }
    authorization = RunAuthorization(
        run_id="unmatched-stk-limit-quality",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=window.start,
        end=window.end,
        actor="pytest.quality",
    )
    quality = assess_sealed_snapshot_quality(session)

    assert {
        "kind": "STK_LIMIT_WITHOUT_PRE_CLOSE_OR_DAILY_REFERENCE",
        "code": "000001.SZ",
        "trade_date": "2024-01-03",
        "limit_prices_source": "PROVIDER_OBSERVED",
    } in [dict(item) for item in quality.anomalies]
    assert "stk_limit_reference_unavailable" in quality.research_blockers


def test_cross_shard_duplicate_is_rejected_and_cleans_workspace(tmp_path: Path) -> None:
    parent = _private_parent(tmp_path)

    def duplicate_stock_basic(endpoint, _params, frame):
        if endpoint is TushareEndpoint.STOCK_BASIC:
            return frame.assign(ts_code="000001.SZ")
        return frame

    with pytest.raises(staged_ingest.StagedIngestError, match="跨请求重复主键"):
        staged_ingest._publish_tushare_dev_snapshot(
            context=_context("duplicate-shard"),
            snapshot_store=_store(tmp_path),
            staging_parent=parent,
            client_factory=lambda: FakeClient(mutate=duplicate_stock_basic),
            window=WINDOW,
            pool=("000001.SZ",),
            tables=("stock_basic", "daily", "trade_cal"),
            fields=("close",),
            locked_oos_start=None,
            now=lambda: NOW,
            sleep=lambda _seconds: None,
        )
    assert _workspace_names(parent) == []


def test_network_retry_rechecks_allowlist_and_records_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    actual_assert = assert_tushare_endpoint_allowed
    checks: list[str] = []
    sleeps: list[float] = []

    def recording_assert(endpoint):
        permission = actual_assert(endpoint)
        checks.append(permission.endpoint)
        return permission

    monkeypatch.setattr(staged_ingest, "assert_tushare_endpoint_allowed", recording_assert)
    client = FakeClient(fail_daily_attempts=1)
    published = _publish(
        tmp_path=tmp_path,
        client=client,
        sleep=sleeps.append,
    )

    assert Counter(checks) == Counter({"daily": 4, "trade_cal": 3})
    daily = next(
        entry
        for entry in published.manifest.entries
        if entry.root_id == "raw" and entry.source == "tushare.daily"
    )
    assert daily.request["attempts"] == 2
    assert sleeps == [
        staged_ingest.MIN_REQUEST_INTERVAL_SECONDS,
        tushare_fetcher.BACKOFF_BASE,
        staged_ingest.MIN_REQUEST_INTERVAL_SECONDS,
    ]


def test_locked_boundary_uses_shanghai_market_date_before_client_or_workspace(
    tmp_path: Path,
) -> None:
    parent = _private_parent(tmp_path)
    called = False

    def forbidden_factory():
        nonlocal called
        called = True
        raise AssertionError("client factory must not run")

    local_midnight = datetime(2026, 8, 11, 0, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
    with pytest.raises(staged_ingest.StagedIngestError, match="information watermark"):
        staged_ingest._publish_tushare_dev_snapshot(
            context=_context("market-date-boundary"),
            snapshot_store=_store(tmp_path),
            staging_parent=parent,
            client_factory=forbidden_factory,
            window=DateWindow("2026-08-09", "2026-08-10"),
            pool=("000001.SZ",),
            tables=("daily", "trade_cal"),
            fields=("close",),
            locked_oos_start="2026-08-11",
            now=lambda: local_midnight,
            sleep=lambda _seconds: None,
        )
    assert not called
    assert _workspace_names(parent) == []


def test_non_sticky_world_writable_ancestor_rejects_before_client(tmp_path: Path) -> None:
    unsafe = tmp_path / "unsafe"
    unsafe.mkdir(mode=0o700)
    staging_parent = unsafe / "owned"
    staging_parent.mkdir(mode=0o700)
    unsafe.chmod(0o777)
    called = False

    def forbidden_factory():
        nonlocal called
        called = True
        raise AssertionError("client factory must not run")

    with pytest.raises(staged_ingest.StagedIngestError, match="可写祖先目录"):
        staged_ingest._publish_tushare_dev_snapshot(
            context=_context("unsafe-staging-ancestor"),
            snapshot_store=_store(tmp_path),
            staging_parent=staging_parent,
            client_factory=forbidden_factory,
            window=WINDOW,
            pool=("000001.SZ",),
            tables=("daily", "trade_cal"),
            fields=("close",),
            locked_oos_start=None,
            now=lambda: NOW,
            sleep=lambda _seconds: None,
        )
    assert not called


def test_cleanup_failure_after_publish_is_audited_without_losing_commit_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(tmp_path)

    def refuse_cleanup(_workspace):
        raise staged_ingest.StagedIngestError("cleanup boom")

    monkeypatch.setattr(staged_ingest.StagedIngestWorkspace, "cleanup", refuse_cleanup)
    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(),
        snapshot_store=store,
        context=_context("cleanup-after-commit"),
    )

    assert published.snapshot_root.is_dir()
    cleanup_event = next(
        event for event in store.audit.events() if event.action == "dev.ingest.workspace.cleanup"
    )
    assert cleanup_event.decision.value == "deny"
    assert cleanup_event.details["published"] is True


def test_capture_detaches_provider_dataframe_before_parquet_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider_frames: list[pd.DataFrame] = []

    def retain_response(_endpoint, _params, frame):
        provider_frames.append(frame)
        return frame

    original_write = staged_ingest._write_verified_parquet

    def mutate_provider_reference_before_write(
        frame,
        destination,
        *,
        workspace,
        provider_response=None,
    ):
        provider_frame = provider_frames[-1]
        if "close" in provider_frame:
            provider_frame.loc[:, "close"] = 9999.0
        return original_write(
            frame,
            destination,
            workspace=workspace,
            provider_response=provider_response,
        )

    monkeypatch.setattr(
        staged_ingest, "_write_verified_parquet", mutate_provider_reference_before_write
    )
    published = _publish(tmp_path=tmp_path, client=FakeClient(mutate=retain_response))

    captured_daily = pd.read_parquet(published.roots["raw"] / "daily/request-000001.parquet")
    assert captured_daily["close"].tolist() == [10.5, 10.5]
    assert provider_frames[-1]["close"].tolist() == [9999.0, 9999.0]
    daily = next(
        entry
        for entry in published.manifest.entries
        if entry.root_id == "raw" and entry.source == "tushare.daily"
    )
    assert daily.row_count == len(captured_daily)
    assert daily.event_time == WINDOW


def test_client_factory_secret_is_sanitized_without_exception_chaining_and_cleans_workspace(
    tmp_path: Path,
) -> None:
    parent = _private_parent(tmp_path)

    def secret_factory():
        raise RuntimeError("secret-token-value")

    with pytest.raises(staged_ingest.StagedIngestError) as raised:
        staged_ingest._publish_tushare_dev_snapshot(
            context=_context("secret-factory"),
            snapshot_store=_store(tmp_path),
            staging_parent=parent,
            client_factory=secret_factory,
            window=WINDOW,
            pool=("000001.SZ",),
            tables=("daily", "trade_cal"),
            fields=("close",),
            locked_oos_start=None,
            now=lambda: NOW,
            sleep=lambda _seconds: None,
        )

    error = raised.value
    assert "secret-token-value" not in str(error)
    assert "secret-token-value" not in repr(error)
    assert error.__cause__ is None
    assert error.__context__ is None
    assert _workspace_names(parent) == []


def test_index_weight_plan_requires_explicit_codes_and_partitions_by_month() -> None:
    with pytest.raises(staged_ingest.StagedIngestError, match="index_weight.*index_codes"):
        staged_ingest.validate_tushare_ingest_plan(
            window=WINDOW,
            pool=("000001.SZ",),
            tables=("daily", "trade_cal", "index_weight"),
            fields=("close",),
        )

    plan = staged_ingest._build_plan(
        window=DateWindow("2024-01-31", "2024-02-02"),
        pool=("000001.SZ",),
        tables=("daily", "trade_cal", "index_weight"),
        fields=("close",),
        index_codes=("000300.SH",),
    )
    requests = [
        dict(request.params)
        for request in plan.requests
        if request.endpoint is TushareEndpoint.INDEX_WEIGHT
    ]
    assert requests == [
        {
            "index_code": "000300.SH",
            "start_date": "20231201",
            "end_date": "20231231",
            "fields": "index_code,con_code,trade_date,weight",
        },
        {
            "index_code": "000300.SH",
            "start_date": "20240101",
            "end_date": "20240131",
            "fields": "index_code,con_code,trade_date,weight",
        },
        {
            "index_code": "000300.SH",
            "start_date": "20240201",
            "end_date": "20240202",
            "fields": "index_code,con_code,trade_date,weight",
        },
    ]


def test_index_daily_plan_requires_explicit_benchmark_codes() -> None:
    with pytest.raises(staged_ingest.StagedIngestError, match="index_daily.*benchmark_codes"):
        staged_ingest.validate_tushare_ingest_plan(
            window=WINDOW,
            pool=("000001.SZ",),
            tables=("daily", "trade_cal", "index_daily"),
            fields=("close",),
        )

    plan = staged_ingest._build_plan(
        window=WINDOW,
        pool=("000001.SZ",),
        tables=("daily", "trade_cal", "index_daily"),
        fields=("close",),
        benchmark_codes=("000300.SH",),
    )
    requests = [
        dict(request.params)
        for request in plan.requests
        if request.endpoint is TushareEndpoint.INDEX_DAILY
    ]
    assert requests == [
        {
            "ts_code": "000300.SH",
            "start_date": "20240102",
            "end_date": "20240103",
            "fields": (
                "ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount"
            ),
        }
    ]


def test_sealed_index_daily_benchmark_is_explicit_and_calendar_aligned(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    context = _context("sealed-benchmark")
    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(),
        context=context,
        snapshot_store=store,
        tables=("daily", "trade_cal", "index_daily"),
        benchmark_codes=("000300.SH",),
    )

    index_entries = [
        entry
        for entry in published.manifest.entries
        if entry.root_id == "raw" and entry.source == "tushare.index_daily"
    ]
    assert len(index_entries) == 1
    assert index_entries[0].request["benchmark_semantics"]["return_basis"] == (
        "UNVERIFIED_PRICE_OR_TOTAL_RETURN"
    )
    coverage = published.manifest.coverage_report()
    assert coverage["requested_securities"] == ["000001.SZ"]
    assert coverage["requested_indices"] == ["000300.SH"]
    assert coverage["raw_sources"]["tushare.index_daily"]["trust"] == "DEMO_UNVERIFIED"

    authorization = RunAuthorization(
        run_id="benchmark-backtest",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.benchmark",
    )
    benchmark = load_sealed_benchmark_series(session, "000300.sh")

    assert benchmark.index_code == "000300.SH"
    assert benchmark.close_series().tolist() == [10.5, 10.5]
    assert benchmark.normalized_nav().tolist() == [1.0, 1.0]
    assert benchmark.diagnostics()["calendar_alignment"] == "EXACT_SSE_OPEN_SESSIONS"
    assert benchmark.research_ready is False
    with pytest.raises(BenchmarkDataError, match="DEMO/UNVERIFIED"):
        benchmark.assert_research_ready()


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"ts_code": "000905.SH"}, "未请求或非规范指数代码"),
        ({"trade_date": "20240201"}, "日期越出该请求窗口"),
        ({"low": 12.0}, "OHLC"),
        ({"close": float("inf")}, "不得为空或非有限数"),
    ],
)
def test_index_daily_response_contract_fails_closed(
    tmp_path: Path,
    mutation: dict[str, object],
    match: str,
) -> None:
    def mutate_index(endpoint, _params, frame):
        return frame.assign(**mutation) if endpoint is TushareEndpoint.INDEX_DAILY else frame

    with pytest.raises(staged_ingest.StagedIngestError, match=match):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=mutate_index),
            context=_context("invalid-index-daily"),
            tables=("daily", "trade_cal", "index_daily"),
            benchmark_codes=("000300.SH",),
        )


def test_response_refusal_identifies_safe_request_without_fields_or_credentials(
    tmp_path: Path,
) -> None:
    def invalid_open(endpoint, _params, frame):
        if endpoint is TushareEndpoint.INDEX_DAILY:
            return frame.assign(open=float("nan"))
        return frame

    with pytest.raises(staged_ingest.StagedIngestError) as raised:
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=invalid_open),
            context=_context("diagnostic-index-daily"),
            tables=("daily", "trade_cal", "index_daily"),
            benchmark_codes=("000300.SH",),
        )

    message = str(raised.value)
    assert "index_daily request 1/1" in message
    assert "path=index_daily/request-000001.parquet" in message
    assert "ts_code=000300.SH" in message
    assert "start_date=20240102" in message
    assert "end_date=20240103" in message
    assert "fields=" not in message
    assert "token" not in message.lower()


def test_explicit_benchmark_must_return_at_least_one_level(tmp_path: Path) -> None:
    def empty_index(endpoint, _params, frame):
        return frame.iloc[0:0] if endpoint is TushareEndpoint.INDEX_DAILY else frame

    with pytest.raises(staged_ingest.StagedIngestError, match="未返回任何可用基准点位"):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=empty_index),
            context=_context("empty-index-daily"),
            tables=("daily", "trade_cal", "index_daily"),
            benchmark_codes=("000300.SH",),
        )


def test_index_weight_is_captured_and_bound_into_snapshot_manifest(tmp_path: Path) -> None:
    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(),
        context=_context("index-weight-snapshot"),
        tables=("daily", "trade_cal", "index_weight"),
        index_codes=("000300.SH",),
    )

    entries = [
        item
        for item in published.manifest.entries
        if item.root_id == "raw" and item.source == "tushare.index_weight"
    ]
    assert [entry.relative_path for entry in entries] == [
        "index_weight/request-000001.parquet",
        "index_weight/request-000002.parquet",
    ]
    assert entries[1].request["params"] == {
        "index_code": "000300.SH",
        "start_date": "20240101",
        "end_date": "20240103",
        "fields": "index_code,con_code,trade_date,weight",
    }
    captured = pd.read_parquet(published.roots["raw"] / entries[1].relative_path)
    assert captured.to_dict("records") == [
        {
            "index_code": "000300.SH",
            "con_code": "000001.SZ",
            "trade_date": "20240101",
            "weight": 100.0,
        }
    ]
    coverage = published.manifest.coverage_report()
    assert coverage["requested_indices"] == ["000300.SH"]
    assert coverage["raw_sources"]["tushare.index_weight"]["requested_indices"] == ["000300.SH"]


def test_sealed_index_schedule_reaches_runner_without_future_member_leakage(
    tmp_path: Path,
) -> None:
    def changing_membership(endpoint, params, frame):
        if endpoint is not TushareEndpoint.INDEX_WEIGHT:
            return frame
        if str(params["start_date"]).startswith("202312"):
            return frame.assign(con_code="000001.SZ", trade_date="20231201")
        return frame.assign(con_code="000002.SZ", trade_date="20240103")

    store = _store(tmp_path)
    context = _context("pit-index-runner")
    _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=changing_membership),
        context=context,
        snapshot_store=store,
        pool=("000001.SZ", "000002.SZ"),
        tables=("daily", "trade_cal", "index_weight"),
        index_codes=("000300.SH",),
        fields=("open", "high", "low", "close", "pre_close", "volume", "amount"),
    )
    authorization = RunAuthorization(
        run_id="pit-index-backtest",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.index-runner",
    )
    universe = load_point_in_time_index_universe(session, "000300.SH")
    exchange = FileFeatureExchange(
        codes=sorted(universe.members_between(WINDOW.start, WINDOW.end)),
        start_time=WINDOW.start,
        end_time=WINDOW.end,
        data_session=session,
        unknown_st_policy="assume_non_st",
    )
    observed: list[set[str]] = []

    class FirstMemberStrategy(Strategy):
        def generate_target(self, trade_date, current_holdings, history, cash):
            observed.append(set(history.index.get_level_values("instrument").astype(str)))
            return {"000001.SZ": 1.0}

    result = DailyBacktestRunner(
        exchange=exchange,
        strategy=FirstMemberStrategy(),
        init_cash=100_000.0,
        start_date=WINDOW.start,
        end_date=WINDOW.end,
        use_adjusted_signal_prices=False,
        corporate_action_mode="none",
        point_in_time_universe=universe,
    ).run()

    assert observed == [{"000001.SZ"}]
    assert result.orders[0].dealt_shares > 0
    assert "execution_day_outside_index_universe" in result.orders[0].reason
    assert result.daily.iloc[-1]["n_holdings_outside_universe"] == 1
    assert result.universe_diagnostics["schedule_hash"] == universe.schedule_hash


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"index_code": "000905.SH"}, "index_code 与请求不一致"),
        ({"con_code": "US.AAPL"}, "非规范 A 股成分代码"),
        ({"trade_date": "20240201"}, "日期越出该月请求窗口"),
        ({"weight": 0.0}, r"weight 必须在 \(0, 100\]"),
        ({"weight": 60.0}, "权重合计 60.*无法证明完整"),
    ],
)
def test_index_weight_response_contract_fails_closed(
    tmp_path: Path,
    mutation: dict[str, object],
    match: str,
) -> None:
    def mutate_index(endpoint, _params, frame):
        return frame.assign(**mutation) if endpoint is TushareEndpoint.INDEX_WEIGHT else frame

    with pytest.raises(staged_ingest.StagedIngestError, match=match):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=mutate_index),
            context=_context("invalid-index-weight"),
            tables=("daily", "trade_cal", "index_weight"),
            index_codes=("000300.SH",),
        )


def test_index_constituents_must_be_in_the_market_data_pool(tmp_path: Path) -> None:
    def outside_pool(endpoint, _params, frame):
        if endpoint is TushareEndpoint.INDEX_WEIGHT:
            return frame.assign(con_code="000002.SZ")
        return frame

    with pytest.raises(staged_ingest.StagedIngestError, match="未完整纳入行情 pool"):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=outside_pool),
            context=_context("index-pool-gap"),
            tables=("daily", "trade_cal", "index_weight"),
            index_codes=("000300.SH",),
        )


def test_explicit_index_must_return_at_least_one_constituent(tmp_path: Path) -> None:
    def empty_index(endpoint, _params, frame):
        return frame.iloc[0:0] if endpoint is TushareEndpoint.INDEX_WEIGHT else frame

    with pytest.raises(staged_ingest.StagedIngestError, match="未返回任何可用成分"):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=empty_index),
            context=_context("empty-index-weight"),
            tables=("daily", "trade_cal", "index_weight"),
            index_codes=("000300.SH",),
        )


def test_complete_index_month_cannot_be_silently_empty(tmp_path: Path) -> None:
    def empty_seed_month(endpoint, params, frame):
        if endpoint is TushareEndpoint.INDEX_WEIGHT and str(params["start_date"]).startswith(
            "202312"
        ):
            return frame.iloc[0:0]
        return frame

    with pytest.raises(staged_ingest.StagedIngestError, match="完整月请求.*空响应"):
        _publish(
            tmp_path=tmp_path,
            client=FakeClient(mutate=empty_seed_month),
            context=_context("empty-complete-index-month"),
            tables=("daily", "trade_cal", "index_weight"),
            index_codes=("000300.SH",),
        )


def test_partial_final_index_month_may_use_previous_complete_month_seed(
    tmp_path: Path,
) -> None:
    def empty_partial_month(endpoint, params, frame):
        if endpoint is TushareEndpoint.INDEX_WEIGHT and str(params["start_date"]).startswith(
            "202401"
        ):
            return frame.iloc[0:0]
        return frame

    store = _store(tmp_path)
    context = _context("empty-partial-index-month")
    _publish(
        tmp_path=tmp_path,
        client=FakeClient(mutate=empty_partial_month),
        context=context,
        snapshot_store=store,
        tables=("daily", "trade_cal", "index_weight"),
        index_codes=("000300.SH",),
    )
    authorization = RunAuthorization(
        run_id="partial-month-backtest",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.partial-index-month",
    )

    universe = load_point_in_time_index_universe(session, "000300.SH")
    assert universe.members_on(WINDOW.end) == frozenset({"000001.SZ"})


def test_index_loader_rejects_in_place_tampering_after_sealed_session_open(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    context = _context("index-weight-runtime-tamper")
    published = _publish(
        tmp_path=tmp_path,
        client=FakeClient(),
        context=context,
        snapshot_store=store,
        tables=("daily", "trade_cal", "index_weight"),
        index_codes=("000300.SH",),
    )
    authorization = RunAuthorization(
        run_id="index-tamper-backtest",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash=SHA,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=context.snapshot_id,
        start=WINDOW.start,
        end=WINDOW.end,
        actor="pytest.index-tamper",
    )
    manifest_hash = session.raw_permit.snapshot_manifest_hash
    target = published.roots["raw"] / "index_weight/request-000002.parquet"
    original_inode = target.stat().st_ino
    os.chmod(target, 0o644)
    try:
        frame = pd.read_parquet(target).assign(con_code="000002.SZ")
        frame.to_parquet(target, index=False)
    finally:
        os.chmod(target, 0o444)

    assert target.stat().st_ino == original_inode
    with pytest.raises(IndexUniverseError, match="content_hash|\u5927\u5c0f.*manifest"):
        load_point_in_time_index_universe(session, "000300.SH")
    assert session.raw_permit.snapshot_manifest_hash == manifest_hash
