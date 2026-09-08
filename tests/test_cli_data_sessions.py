"""CLI adapters must bind one DEV data session to each data-consuming run."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from cli import anti_overfit, data, generate, optimize
from src.data_access import DataAccessDenied, DateWindow, open_legacy_dev_session
from src.data_layer.tushare_fetcher import check_daily
from src.data_layer.tushare_policy import TushareEndpoint
from src.research_protocol.runtime import RunAuthorization


def _authorization() -> RunAuthorization:
    return RunAuthorization(
        run_id="cli-data-session",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash="",
        purpose="data_convert",
        mode="demo",
        locked_oos_start=None,
    )


def _data_session(tmp_path: Path):
    raw = tmp_path / "raw"
    qlib = tmp_path / "qlib"
    raw.mkdir()
    qlib.mkdir()
    return open_legacy_dev_session(
        _authorization(),
        start=date.min,
        end=date.max,
        actor="pytest.cli.data",
        raw_dir=raw,
        qlib_dir=qlib,
        audit_path=tmp_path / "audit.sqlite3",
    )


def test_check_daily_refuses_missing_session_before_raw_read(monkeypatch) -> None:
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda *_args, **_kwargs: pytest.fail("check_daily performed RAW I/O"),
    )

    with pytest.raises(DataAccessDenied, match="缺少显式 DEV data session"):
        check_daily()


def test_check_daily_reads_only_session_authorized_daily_file(tmp_path: Path) -> None:
    session = _data_session(tmp_path)
    daily = session.raw_root() / "daily"
    daily.mkdir()
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": ["20240102"],
            "open": [10.0],
            "high": [10.1],
            "low": [9.9],
            "close": [10.0],
            "vol": [100.0],
        }
    ).to_parquet(daily / "all.parquet", index=False)

    report = check_daily(data_session=session)

    assert report["status"] == "ok"
    assert report["rows"] == 1


def test_data_check_forwards_preflight_authorization_to_actor_session(monkeypatch) -> None:
    authorization = object()
    session = object()
    captured = {}
    args = SimpleNamespace(table="daily")

    monkeypatch.setattr(data, "preflight", lambda *_args, **_kwargs: authorization)
    monkeypatch.setattr(
        data,
        "_open_legacy_read_session",
        lambda received, *, actor: captured.update(authorization=received, actor=actor) or session,
    )
    monkeypatch.setattr(
        data,
        "check_daily",
        lambda *, data_session: captured.update(data_session=data_session) or {"status": "ok"},
    )

    data.cmd_check(args)

    assert captured == {
        "authorization": authorization,
        "actor": "cli.data.check",
        "data_session": session,
    }


@pytest.mark.parametrize("proxy_mode", ["system", "direct"])
def test_publish_snapshot_cli_validates_then_wires_sealed_ingest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    proxy_mode: str,
) -> None:
    authorization = SimpleNamespace(
        run_id="publish-run",
        protocol_hash="",
        protocol_provenance_hash="a" * 64,
        locked_oos_start="2026-09-01",
    )
    audit = object()
    store = object()
    captured: dict[str, object] = {}
    args = SimpleNamespace(
        start="2024-01-02",
        end="2024-01-03",
        pool="pool.csv",
        tables="daily,trade_cal",
        fields="close,volume",
        index_codes="",
        snapshot_id="snapshot-cli",
        staging_dir=str(tmp_path / "staging"),
        store_dir=str(tmp_path / "snapshots"),
        proxy_mode=proxy_mode,
    )

    def fake_preflight(received, purpose, **kwargs):
        captured["preflight"] = (received, purpose, kwargs)
        return authorization

    def fake_validate(**kwargs):
        captured["validated"] = kwargs

    def fake_publish(**kwargs):
        captured["published"] = kwargs
        return SimpleNamespace(
            manifest=SimpleNamespace(
                snapshot_id="snapshot-cli",
                coverage=DateWindow("2024-01-02", "2024-01-03"),
                file_count=7,
                coverage_report=lambda: {"captured_response_count": 2},
            ),
            manifest_hash="b" * 64,
            max_event_date=date(2026, 8, 11),
            snapshot_root=tmp_path / "snapshots" / "snapshot-cli",
        )

    def fake_audit(path):
        captured["audit_path"] = path
        return audit

    monkeypatch.setattr(data, "preflight", fake_preflight)
    monkeypatch.setattr(data, "_resolve_pool", lambda _args: ["000001.SZ"])
    monkeypatch.setattr(data, "validate_tushare_ingest_plan", fake_validate)
    monkeypatch.setattr(data, "default_audit_path", lambda: tmp_path / "audit.sqlite3")
    monkeypatch.setattr(data, "AuditLedger", fake_audit)
    monkeypatch.setattr(
        data,
        "ImmutableDevSnapshotStore",
        lambda root, *, audit: captured.update(store_root=root, audit=audit) or store,
    )
    monkeypatch.setattr(data, "publish_tushare_dev_snapshot_from_environment", fake_publish)

    data.cmd_publish_snapshot(args)

    window = DateWindow("2024-01-02", "2024-01-03")
    assert captured["validated"] == {
        "window": window,
        "pool": ["000001.SZ"],
        "tables": (TushareEndpoint.DAILY, TushareEndpoint.TRADE_CAL),
        "fields": ("close", "volume"),
        "index_codes": (),
        "benchmark_codes": (),
    }
    published = captured["published"]
    assert published["context"].snapshot_id == "snapshot-cli"
    assert published["context"].protocol_hash == "a" * 64
    assert published["snapshot_store"] is store
    assert published["window"] == window
    assert published["locked_oos_start"] == "2026-09-01"
    assert published["index_codes"] == ()
    assert published["benchmark_codes"] == ()
    assert published["proxy_mode"] == proxy_mode
    assert captured["store_root"] == tmp_path / "snapshots"
    assert "PUBLISHED" in capsys.readouterr().out


def test_publish_snapshot_cli_rejects_bad_plan_before_persistent_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    args = SimpleNamespace(
        start="2024-01-02",
        end="2024-01-03",
        pool="pool.csv",
        tables="daily",
        fields="close",
        index_codes="",
        snapshot_id="snapshot-cli",
        staging_dir=str(tmp_path / "staging"),
        store_dir=str(tmp_path / "snapshots"),
    )
    monkeypatch.setattr(
        data,
        "preflight",
        lambda *_args, **_kwargs: SimpleNamespace(
            run_id="publish-run",
            protocol_hash="a" * 64,
            locked_oos_start=None,
        ),
    )
    monkeypatch.setattr(data, "_resolve_pool", lambda _args: ["000001.SZ"])
    monkeypatch.setattr(
        data,
        "validate_tushare_ingest_plan",
        lambda **_kwargs: (_ for _ in ()).throw(DataAccessDenied("missing trade calendar")),
    )
    monkeypatch.setattr(
        data,
        "AuditLedger",
        lambda *_args, **_kwargs: pytest.fail("bad plan created persistent audit state"),
    )

    with pytest.raises(SystemExit, match="missing trade calendar"):
        data.cmd_publish_snapshot(args)


def test_publish_snapshot_all_tables_includes_official_price_limits() -> None:
    tables = data._parse_snapshot_tables("all")

    assert tables == data.DEFAULT_SNAPSHOT_ENDPOINTS
    assert TushareEndpoint.STK_LIMIT in tables
    assert TushareEndpoint.SUSPEND_D in tables
    assert TushareEndpoint.DIVIDEND in tables
    assert TushareEndpoint.INDEX_WEIGHT not in tables


def test_legacy_read_session_covers_whole_snapshot_with_distinct_actor(monkeypatch) -> None:
    authorization = object()
    captured = {}

    monkeypatch.setattr(
        data,
        "open_legacy_dev_session",
        lambda received, **kwargs: captured.update(authorization=received, **kwargs) or object(),
    )

    data._open_legacy_read_session(authorization, actor="cli.data.status")

    assert captured == {
        "authorization": authorization,
        "start": date.min,
        "end": date.max,
        "actor": "cli.data.status",
    }


def test_status_raw_scan_rejects_symlink_before_following_it(tmp_path: Path) -> None:
    session = _data_session(tmp_path)
    raw = session.raw_root()
    target = tmp_path / "outside"
    target.mkdir()
    (raw / "daily").symlink_to(target, target_is_directory=True)

    with pytest.raises(DataAccessDenied, match="符号链接"):
        data._authorized_raw_tree(session, raw)


def test_generate_session_covers_established_warmup(monkeypatch) -> None:
    authorization = object()
    session = object()
    captured = {}

    def fake_open(received_authorization, **kwargs):
        captured["authorization"] = received_authorization
        captured.update(kwargs)
        return session

    monkeypatch.setattr(generate, "open_runtime_dev_session", fake_open)

    result = generate._open_backtest_session(
        authorization,
        start="2025-01-02",
        end="2025-12-31",
        actor="cli.generate.test",
    )

    assert result is session
    assert captured == {
        "authorization": authorization,
        "start": "2024-01-03",
        "end": "2025-12-31",
        "actor": "cli.generate.test",
        "snapshot_id": None,
        "snapshot_store_dir": generate.DEV_SNAPSHOTS_DIR,
        "audit_path": None,
    }


def test_generate_backtest_passes_session_without_provider_uri(monkeypatch) -> None:
    data_session = object()
    exchange_kwargs = {}
    runner_kwargs = {}
    expected_result = object()

    class FakeExchange:
        def __init__(self, **kwargs) -> None:
            exchange_kwargs.update(kwargs)

    class FakeRunner:
        def __init__(self, **kwargs) -> None:
            runner_kwargs.update(kwargs)

        def run(self):
            return expected_result

    monkeypatch.setattr(generate, "FileFeatureExchange", FakeExchange)
    monkeypatch.setattr(generate, "DailyBacktestRunner", FakeRunner)

    result = generate._backtest_strategy(
        object(),
        ["000001.SZ"],
        "2025-01-02",
        "2025-01-03",
        1_000_000,
        0.001,
        data_session=data_session,
    )

    assert result is expected_result
    assert exchange_kwargs["data_session"] is data_session
    assert exchange_kwargs["history_start_time"] == "2024-01-03"
    assert "provider_uri" not in exchange_kwargs
    assert runner_kwargs["point_in_time_universe"] is None


def test_generate_rejects_selected_snapshot_before_strategy_generation(monkeypatch) -> None:
    args = SimpleNamespace(
        start="2025-01-02",
        end="2025-12-31",
        backtest=True,
        data_snapshot="missing-snapshot",
        snapshot_store="missing-store",
        request="momentum",
        form="func",
        backend="mock",
        top_n=5,
    )
    monkeypatch.setattr(generate, "preflight", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(generate, "_setup_logger", lambda: None)
    monkeypatch.setattr(
        generate,
        "_open_backtest_session",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            DataAccessDenied("selected snapshot unavailable")
        ),
    )
    monkeypatch.setattr(
        generate,
        "generate_strategy",
        lambda *_args, **_kwargs: pytest.fail("LLM/generator ran before snapshot validation"),
    )

    with pytest.raises(DataAccessDenied, match="selected snapshot unavailable"):
        generate.cmd_one(args)


def test_optimize_context_receives_warmup_scoped_session(monkeypatch) -> None:
    authorization = object()
    data_session = object()
    session_kwargs = {}
    context_kwargs = {}

    def fake_open(received_authorization, **kwargs):
        session_kwargs["authorization"] = received_authorization
        session_kwargs.update(kwargs)
        return data_session

    def fake_context(**kwargs):
        context_kwargs.update(kwargs)
        return kwargs

    monkeypatch.setattr(optimize, "open_runtime_dev_session", fake_open)
    monkeypatch.setattr(optimize, "BacktestContext", fake_context)
    monkeypatch.setattr(optimize, "_resolve_pool", lambda _args: ["000001.SZ"])
    monkeypatch.setattr(optimize, "_build_cost_cfg", lambda _args: object())
    args = SimpleNamespace(
        start="2025-01-02",
        end="2025-12-31",
        warmup_days=10,
        train_end="2025-09-30",
        valid_end="2025-12-31",
        train_ratio=0.7,
        data_audit_ledger="custom-audit.sqlite3",
        signal_price="raw",
        corporate_actions="none",
        unknown_st_policy="block",
        max_stale_mark_sessions=7,
    )

    optimize._build_context(args, authorization)

    assert session_kwargs == {
        "authorization": authorization,
        "start": "2024-12-23",
        "end": "2025-12-31",
        "actor": "cli.optimize.param",
        "snapshot_id": None,
        "snapshot_store_dir": optimize.DEV_SNAPSHOTS_DIR,
        "audit_path": "custom-audit.sqlite3",
    }
    assert context_kwargs["data_session"] is data_session
    assert context_kwargs["point_in_time_universe"] is None
    assert context_kwargs["signal_price"] == "raw"
    assert context_kwargs["corporate_actions"] == "none"
    assert context_kwargs["unknown_st_policy"] == "block"
    assert context_kwargs["max_stale_mark_sessions"] == 7


def test_anti_overfit_session_covers_p5_warmup(monkeypatch) -> None:
    authorization = object()
    session = object()
    captured = {}

    def fake_open(received_authorization, **kwargs):
        captured["authorization"] = received_authorization
        captured.update(kwargs)
        return session

    monkeypatch.setattr(anti_overfit, "open_runtime_dev_session", fake_open)

    result = anti_overfit._open_data_session(
        authorization,
        start="2025-01-02",
        end="2025-12-31",
        audit_path="custom-audit.sqlite3",
    )

    assert result is session
    assert captured == {
        "authorization": authorization,
        "start": "2024-09-04",
        "end": "2025-12-31",
        "actor": "cli.anti_overfit",
        "snapshot_id": None,
        "snapshot_store_dir": anti_overfit.DEV_SNAPSHOTS_DIR,
        "audit_path": "custom-audit.sqlite3",
    }


def test_optimize_code_iter_forwards_session(monkeypatch, tmp_path) -> None:
    authorization = SimpleNamespace(run_id="test-run", label="DEMO")
    experiment_context = object()
    experiment_registry = object()
    data_session = SimpleNamespace(
        context=experiment_context,
        to_manifest_dict=lambda: {"snapshot_id": "test-snapshot"},
    )
    captured = {}
    code_path = tmp_path / "strategy.py"
    code_path.write_text("def strategy(data):\n    return {}\n", encoding="utf-8")
    result = SimpleNamespace(
        initial_code="initial",
        final_code="final",
        initial_value=0.0,
        final_value=0.1,
        family_id="f" * 64,
    )

    monkeypatch.setattr(optimize, "preflight", lambda *_args, **_kwargs: authorization)
    monkeypatch.setattr(optimize, "_setup_logger", lambda: None)
    monkeypatch.setattr(optimize, "_resolve_pool", lambda _args: ["000001.SZ"])
    monkeypatch.setattr(optimize, "_make_out_dir", lambda *_args: tmp_path)
    monkeypatch.setattr(optimize, "write_run_manifest", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(optimize, "_build_cost_cfg", lambda _args: optimize.CostConfig())
    monkeypatch.setattr(optimize, "_open_data_session", lambda *_args, **_kwargs: data_session)
    monkeypatch.setattr(
        optimize,
        "_open_experiment_registry",
        lambda: experiment_registry,
    )
    monkeypatch.setattr(
        optimize,
        "iterate_strategy",
        lambda **kwargs: captured.update(kwargs) or result,
    )
    monkeypatch.setattr(optimize, "summarize_iter", lambda _result: "summary")
    monkeypatch.setattr(
        optimize,
        "save_iter_result",
        lambda *_args: tmp_path / "summary.json",
    )
    monkeypatch.setattr(optimize, "add_context_to_json", lambda *_args, **_kwargs: None)
    args = SimpleNamespace(
        code_file=str(code_path),
        form="func",
        request="improve",
        start="2025-01-02",
        end="2025-12-31",
        warmup_days=10,
        cash=1_000_000,
        backend="mock",
        rounds=1,
        criterion="sharpe",
        min_improvement=0.0,
        top_n=5,
        signal_price="raw",
        corporate_actions="none",
        unknown_st_policy="assume_non_st",
    )

    optimize.cmd_code_iter(args)

    assert captured["data_session"] is data_session
    assert captured["point_in_time_universe"] is None
    assert captured["experiment_registry"] is experiment_registry
    assert captured["experiment_context"] is experiment_context


def test_anti_overfit_run_forwards_session(monkeypatch, tmp_path) -> None:
    authorization = object()
    data_session = SimpleNamespace(to_manifest_dict=lambda: {"snapshot_id": "test-snapshot"})
    captured = {}
    report = SimpleNamespace(to_dict=lambda: {"credibility": "EXPERIMENTAL"})

    async def fake_run(**kwargs):
        captured.update(kwargs)
        return report

    monkeypatch.setattr(anti_overfit, "preflight", lambda *_args, **_kwargs: authorization)
    monkeypatch.setattr(anti_overfit, "_setup_logger", lambda: None)
    monkeypatch.setattr(anti_overfit, "_resolve_pool", lambda _args: ["000001.SZ"])
    monkeypatch.setattr(anti_overfit, "_resolve_strategy_factory", lambda _args: (object, {}))
    monkeypatch.setattr(anti_overfit, "_parse_params", lambda _args: {})
    monkeypatch.setattr(anti_overfit, "_parse_specs", lambda _args: [])
    monkeypatch.setattr(anti_overfit, "_parse_liquidity", lambda _args: None)
    monkeypatch.setattr(anti_overfit, "_open_data_session", lambda *_args, **_kwargs: data_session)
    monkeypatch.setattr(anti_overfit, "run_full_anti_overfit", fake_run)
    monkeypatch.setattr(anti_overfit, "_print_text_summary", lambda _report: None)
    monkeypatch.setattr(anti_overfit, "BACKTEST_REPORTS_DIR", tmp_path)
    monkeypatch.setattr(
        anti_overfit,
        "manifest_payload",
        lambda *_args, **_kwargs: {"credibility": "EXPERIMENTAL"},
    )
    args = SimpleNamespace(
        start="2025-01-02",
        end="2025-12-31",
        params=[],
        spec=[],
        quick=True,
        full=False,
        daily_turnover=0.1,
        annual_volatility=0.2,
        n_windows=3,
        n_cpcv_blocks=5,
        n_cpcv_k=2,
        n_plateau_samples=30,
        strategy="double_ma",
    )

    asyncio.run(anti_overfit.cmd_run(args))

    assert captured["data_session"] is data_session
    assert captured["point_in_time_universe"] is None


@pytest.mark.parametrize(
    ("module", "resolver_name"),
    [
        (generate, "_resolve_backtest_universe"),
        (optimize, "_resolve_optimization_universe"),
        (anti_overfit, "_resolve_anti_overfit_universe"),
    ],
)
def test_research_clis_resolve_explicit_index_to_historical_union_without_static_fallback(
    monkeypatch,
    module,
    resolver_name,
) -> None:
    session = object()
    universe = SimpleNamespace(
        members_between=lambda start, end: frozenset({"000002.SZ", "000001.SZ"}),
    )
    captured = {}

    def fake_load(received_session, index_code):
        captured.update(session=received_session, index_code=index_code)
        return universe

    monkeypatch.setattr(module, "load_point_in_time_index_universe", fake_load)
    monkeypatch.setattr(
        module,
        "_resolve_pool" if hasattr(module, "_resolve_pool") else "get_default_universe",
        lambda _args=None: pytest.fail("index universe 不得回退静态 pool"),
    )
    args = SimpleNamespace(
        index_universe="000300.SH",
        pool=None,
        start="2024-01-02",
        end="2024-12-31",
    )

    codes, resolved = getattr(module, resolver_name)(args, session)

    assert codes == ["000001.SZ", "000002.SZ"]
    assert resolved is universe
    assert captured == {"session": session, "index_code": "000300.SH"}
