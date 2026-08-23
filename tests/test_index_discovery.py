"""Planning-only historical index constituent discovery contracts."""

from __future__ import annotations

import json
import stat
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from cli import data as data_cli
from src.data_access import (
    AccessPurpose,
    AuditLedger,
    DataAccessDenied,
    DataPlane,
    DateWindow,
    RunDataContext,
)
from src.data_layer import index_discovery, staged_ingest
from src.data_layer.index_discovery import (
    IndexDiscoveryError,
    discover_index_pool_from_environment,
    read_index_pool_discovery,
)
from src.data_layer.tushare_policy import TushareEndpoint

SHA = "a" * 64
NOW = datetime(2026, 8, 17, 9, 30, tzinfo=UTC)
WINDOW = DateWindow("2024-01-02", "2024-01-03")


def _context(*, purpose: AccessPurpose = AccessPurpose.INGEST) -> RunDataContext:
    return RunDataContext(
        run_id="index-discovery-test",
        actor="pytest",
        protocol_hash=SHA,
        snapshot_id="csi300-2024",
        plane=DataPlane.DEV,
        purpose=purpose,
    )


def _captured_response(
    endpoint: TushareEndpoint,
    params: dict[str, object],
    rows: list[list[object]],
) -> staged_ingest.CapturedTushareResponse:
    fields = list(staged_ingest._ENDPOINT_FIELDS[endpoint])
    body = json.dumps(
        {"code": 0, "msg": None, "data": {"fields": fields, "items": rows}},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return staged_ingest.CapturedTushareResponse(
        frame=staged_ingest._parse_tushare_response_body(body),
        body=body,
        status_code=200,
        content_type="application/json",
        request_hash=staged_ingest._provider_request_hash(endpoint, params),
    )


class _IndexClient:
    def __init__(self, *, empty_complete_month: bool = False) -> None:
        self.requests: list[dict[str, object]] = []
        self.empty_complete_month = empty_complete_month

    def request(
        self,
        endpoint: TushareEndpoint,
        *,
        params: dict[str, object],
    ) -> staged_ingest.CapturedTushareResponse:
        assert endpoint is TushareEndpoint.INDEX_WEIGHT
        copied = dict(params)
        self.requests.append(copied)
        if str(params["start_date"]) == "20231201":
            rows = (
                []
                if self.empty_complete_month
                else [[params["index_code"], "000001.SZ", "20231229", 100.0]]
            )
        else:
            rows = [[params["index_code"], "600000.SH", "20240102", 100.0]]
        return _captured_response(endpoint, copied, rows)


def _discover(tmp_path: Path, client: _IndexClient | None = None):
    output = tmp_path / "artifacts" / "index-discovery-csi300-2024.json"
    selected = client or _IndexClient()
    result = index_discovery._discover_index_pool(
        context=_context(),
        audit=AuditLedger(tmp_path / "audit.sqlite3"),
        window=WINDOW,
        index_codes=("000300.SH",),
        discovery_id="csi300-2024",
        output_path=output,
        locked_oos_start=None,
        client_factory=lambda: selected,
        now=lambda: NOW,
        sleep=lambda _seconds: None,
    )
    return result, output, selected


def test_discovery_is_create_only_planning_evidence_with_exact_request_hashes(
    tmp_path: Path,
) -> None:
    result, output, client = _discover(tmp_path)

    assert result.research_ready is False
    assert result.constituents == ("000001.SZ", "600000.SH")
    assert result.request_window == DateWindow("2023-12-01", "2024-01-03")
    assert len(client.requests) == len(result.request_evidence) == 2
    assert stat.S_IMODE(output.stat().st_mode) == 0o400
    assert read_index_pool_discovery(output) == result
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "PLANNING_ONLY"
    assert payload["research_ready"] is False
    assert payload["required_next_step"] == "FINAL_SNAPSHOT_MUST_RECAPTURE_INDEX_WEIGHT"
    assert all(
        evidence["provider_response"]["body_sha256"] for evidence in payload["request_evidence"]
    )
    with pytest.raises(IndexDiscoveryError, match="拒绝覆盖"):
        index_discovery.write_index_pool_discovery(result, output)


def test_discovery_rejects_invalid_context_before_output_or_client(tmp_path: Path) -> None:
    created = False

    def factory():
        nonlocal created
        created = True
        return _IndexClient()

    output = tmp_path / "not-created" / "index-discovery-invalid.json"
    with pytest.raises(DataAccessDenied, match="DEV/INGEST"):
        index_discovery._discover_index_pool(
            context=_context(purpose=AccessPurpose.DEMO),
            audit=AuditLedger(tmp_path / "audit.sqlite3"),
            window=WINDOW,
            index_codes=("000300.SH",),
            discovery_id="invalid",
            output_path=output,
            locked_oos_start=None,
            client_factory=factory,
            now=lambda: NOW,
            sleep=lambda _seconds: None,
        )

    assert created is False
    assert not output.parent.exists()


@pytest.mark.parametrize("existing_output", [False, True])
def test_discovery_rejects_boundary_or_existing_output_before_client(
    tmp_path: Path,
    existing_output: bool,
) -> None:
    output = tmp_path / "artifacts" / "index-discovery-preflight.json"
    output.parent.mkdir(mode=0o700)
    if existing_output:
        output.write_text("reserved", encoding="utf-8")
        boundary = None
        expected = "拒绝覆盖"
    else:
        boundary = "2026-08-17"
        expected = "information watermark"
    created = False

    def factory():
        nonlocal created
        created = True
        return _IndexClient()

    with pytest.raises(DataAccessDenied, match=expected):
        index_discovery._discover_index_pool(
            context=_context(),
            audit=AuditLedger(tmp_path / "audit.sqlite3"),
            window=WINDOW,
            index_codes=("000300.SH",),
            discovery_id="preflight",
            output_path=output,
            locked_oos_start=boundary,
            client_factory=factory,
            now=lambda: NOW,
            sleep=lambda _seconds: None,
        )

    assert created is False
    if not existing_output:
        assert not output.exists()


def test_discovery_rejects_complete_month_empty_response_without_artifact(tmp_path: Path) -> None:
    client = _IndexClient(empty_complete_month=True)
    output = tmp_path / "artifacts" / "index-discovery-empty.json"

    with pytest.raises(IndexDiscoveryError, match="完整月请求存在空响应"):
        index_discovery._discover_index_pool(
            context=_context(),
            audit=AuditLedger(tmp_path / "audit.sqlite3"),
            window=WINDOW,
            index_codes=("000300.SH",),
            discovery_id="empty",
            output_path=output,
            locked_oos_start=None,
            client_factory=lambda: client,
            now=lambda: NOW,
            sleep=lambda _seconds: None,
        )

    assert len(client.requests) == 2
    assert not output.exists()


def test_discovery_artifact_rejects_tamper_even_if_outer_hash_is_recomputed(
    tmp_path: Path,
) -> None:
    _, output, _ = _discover(tmp_path)
    output.chmod(0o600)
    payload = json.loads(output.read_text(encoding="utf-8"))
    payload["request_evidence"][0]["params"]["start_date"] = "20231202"
    body = {key: value for key, value in payload.items() if key != "discovery_hash"}
    payload["discovery_hash"] = index_discovery._hash(body)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    output.chmod(0o400)

    with pytest.raises(IndexDiscoveryError, match="请求计划不一致"):
        read_index_pool_discovery(output)


def test_discovery_public_wrapper_has_no_clock_or_sleep_injection() -> None:
    parameters = discover_index_pool_from_environment.__annotations__

    assert "now" not in parameters
    assert "sleep" not in parameters


def test_public_discovery_records_sanitized_denial(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    monkeypatch.setattr(
        index_discovery,
        "_open_environment_client",
        lambda: (_ for _ in ()).throw(RuntimeError("secret-provider-detail")),
    )

    with pytest.raises(IndexDiscoveryError, match="创建失败: RuntimeError") as captured:
        discover_index_pool_from_environment(
            context=_context(),
            audit=audit,
            window=WINDOW,
            index_codes=("000300.SH",),
            discovery_id="sanitized",
            output_path=tmp_path / "index-discovery-sanitized.json",
            locked_oos_start=None,
        )

    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None
    denials = [event for event in audit.events() if event.decision.value == "deny"]
    assert len(denials) == 1
    assert denials[0].action == "dev.index-discovery.pipeline"
    assert "secret-provider-detail" not in denials[0].reason


@pytest.mark.parametrize(
    ("failure", "expected_attempts"),
    [
        (RuntimeError("temporary network failure"), staged_ingest.STAGED_MAX_REQUEST_ATTEMPTS),
        (staged_ingest.StagedIngestError("deterministic provider failure"), 1),
    ],
)
def test_discovery_retries_only_transient_failures(
    tmp_path: Path,
    failure: Exception,
    expected_attempts: int,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    class FailingClient:
        def request(self, *_args, **_kwargs):
            nonlocal attempts
            attempts += 1
            raise failure

    with pytest.raises(DataAccessDenied):
        index_discovery._discover_index_pool(
            context=_context(),
            audit=AuditLedger(tmp_path / "audit.sqlite3"),
            window=WINDOW,
            index_codes=("000300.SH",),
            discovery_id="retry-contract",
            output_path=tmp_path / "index-discovery-retry-contract.json",
            locked_oos_start=None,
            client_factory=FailingClient,
            now=lambda: NOW,
            sleep=sleeps.append,
        )

    assert attempts == expected_attempts
    assert len(sleeps) == expected_attempts - 1
    assert all(value <= staged_ingest.STAGED_MAX_BACKOFF_SECONDS for value in sleeps)


def test_publish_snapshot_reauthorizes_cross_campaign_discovery_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    authorization = SimpleNamespace(
        run_id="publish-run",
        protocol_hash="",
        protocol_provenance_hash=SHA,
        locked_oos_start=None,
    )
    args = SimpleNamespace(
        start="2024-01-02",
        end="2024-01-03",
        pool=None,
        index_discovery="index-discovery-csi300.json",
        tables="daily,trade_cal,index_weight",
        fields="close,volume",
        index_codes="",
        benchmark_codes="",
        snapshot_id="snapshot-cli",
        staging_dir="unused",
        store_dir="unused",
    )
    discovery = SimpleNamespace(
        protocol_hash="b" * 64,
        window=WINDOW,
        constituents=("000001.SZ", "600000.SH"),
        index_codes=("000300.SH",),
    )
    monkeypatch.setattr(data_cli, "preflight", lambda *_args, **_kwargs: authorization)
    monkeypatch.setattr(data_cli, "read_index_pool_discovery", lambda _path: discovery)
    monkeypatch.setattr(
        data_cli,
        "_resolve_pool",
        lambda _args: pytest.fail("discovery path must not fall back to a static pool"),
    )

    def stop_after_validation(**kwargs):
        captured.update(kwargs)
        raise DataAccessDenied("stop after validation")

    monkeypatch.setattr(data_cli, "validate_tushare_ingest_plan", stop_after_validation)
    with pytest.raises(SystemExit, match="stop after validation"):
        data_cli.cmd_publish_snapshot(args)

    assert captured["pool"] == ["000001.SZ", "600000.SH"]
    assert captured["index_codes"] == ("000300.SH",)
    assert captured["window"] == WINDOW


def test_cli_discovery_wires_protocol_provenance_without_printing_members(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    authorization = SimpleNamespace(
        run_id="discovery-run",
        protocol_hash="",
        protocol_provenance_hash=SHA,
        locked_oos_start=None,
    )
    args = SimpleNamespace(
        start="2024-01-02",
        end="2024-01-03",
        discovery_id="csi300-cli",
        index_codes="000300.SH",
        output=str(tmp_path / "index-discovery-csi300-cli.json"),
    )
    result = SimpleNamespace(
        discovery_id="csi300-cli",
        discovery_hash="b" * 64,
        window=WINDOW,
        index_codes=("000300.SH",),
        constituents=("000001.SZ", "600000.SH"),
        request_evidence=({}, {}),
    )
    captured: dict[str, object] = {}
    monkeypatch.setattr(data_cli, "preflight", lambda *_args, **_kwargs: authorization)
    monkeypatch.setattr(data_cli, "default_audit_path", lambda: tmp_path / "audit.sqlite3")
    monkeypatch.setattr(
        data_cli,
        "discover_index_pool_from_environment",
        lambda **kwargs: captured.update(kwargs) or result,
    )

    data_cli.cmd_discover_index_pool(args)

    assert captured["context"].protocol_hash == SHA
    assert captured["context"].purpose is AccessPurpose.INGEST
    assert captured["index_codes"] == ("000300.SH",)
    output = capsys.readouterr().out
    assert "PLANNING_ONLY" in output
    assert "constituent_count" in output
    assert "000001.SZ" not in output


def test_publish_plan_only_reports_cost_without_store_or_network(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    authorization = SimpleNamespace(
        run_id="plan-run",
        protocol_hash="",
        protocol_provenance_hash=SHA,
        locked_oos_start=None,
    )
    args = SimpleNamespace(
        start="2024-01-02",
        end="2024-01-03",
        pool=None,
        index_discovery="index-discovery-csi300.json",
        tables="daily,trade_cal,index_weight",
        fields="close",
        index_codes="",
        benchmark_codes="",
        snapshot_id="snapshot-plan",
        staging_dir="must-not-create",
        store_dir="must-not-create",
        plan_only=True,
    )
    discovery = SimpleNamespace(
        protocol_hash="b" * 64,
        window=WINDOW,
        constituents=("000001.SZ", "600000.SH"),
        index_codes=("000300.SH",),
    )
    monkeypatch.setattr(data_cli, "preflight", lambda *_args, **_kwargs: authorization)
    monkeypatch.setattr(data_cli, "read_index_pool_discovery", lambda _path: discovery)
    monkeypatch.setattr(data_cli, "validate_tushare_ingest_plan", lambda **_kwargs: None)
    monkeypatch.setattr(
        data_cli,
        "describe_tushare_ingest_plan",
        lambda **_kwargs: {
            "request_count": 42,
            "requests_by_endpoint": {"daily": 2},
            "minimum_rate_limit_seconds": 51.25,
        },
    )
    monkeypatch.setattr(
        data_cli,
        "ImmutableDevSnapshotStore",
        lambda *_args, **_kwargs: pytest.fail("plan-only created snapshot store"),
    )
    monkeypatch.setattr(
        data_cli,
        "publish_tushare_dev_snapshot_from_environment",
        lambda **_kwargs: pytest.fail("plan-only started network"),
    )

    data_cli.cmd_publish_snapshot(args)

    output = capsys.readouterr().out
    assert "PLAN_ONLY" in output
    assert "'request_count': 42" in output
    assert "'network_started': False" in output


def test_plan_description_is_redacted_and_deterministic() -> None:
    summary = staged_ingest.describe_tushare_ingest_plan(
        window=WINDOW,
        pool=("000001.SZ",),
        tables=(TushareEndpoint.DAILY, TushareEndpoint.TRADE_CAL),
        fields=("close",),
    )

    assert summary["request_count"] == 2
    assert summary["requests_by_endpoint"] == {"trade_cal": 1, "daily": 1}
    assert summary["minimum_rate_limit_seconds"] == pytest.approx(
        staged_ingest.MIN_REQUEST_INTERVAL_SECONDS
    )
    assert "000001.SZ" not in json.dumps(dict(summary), ensure_ascii=False)
