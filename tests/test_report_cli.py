from __future__ import annotations

import json
import stat
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import cli.backtest as backtest_cli
from src.backtest.costs import CostConfig
from src.backtest.runner import build_backtest_ledger_payload, hash_backtest_ledger_payload
from src.data_access import DateWindow
from src.data_layer.data_quality import M1SnapshotQualityReport
from src.evaluation.evidence import verify_evidence_bundle


def test_html_flag_implicitly_saves_all_backtest_outputs(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    data_session = SimpleNamespace(
        to_manifest_dict=lambda: {
            "snapshot_id": "test-snapshot",
            "manifest_hash": "a" * 64,
            "authorized_window": {
                "start": "2024-12-23",
                "end": "2025-01-03",
            },
        }
    )
    session_call = {}
    exchange_call = {}
    runner_call = {}
    dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
    daily = pd.DataFrame(
        {
            "nav": [1_000_000.0, 1_010_000.0],
            "total_position_shares": [0.0, 0.0],
            "sellable_shares": [0.0, 0.0],
            "frozen_shares": [0.0, 0.0],
            "settlement_invariant_passed": [True, True],
        },
        index=dates,
    )
    daily.index.name = "date"
    cost_config = CostConfig(
        commission_rate=0.00015,
        commission_min=5.0,
        stamp_tax_rate=0.001,
        stamp_tax_mode="historical",
        transfer_fee_rate=0.00001,
        slippage_rate=0.001,
        impact_rate=0.0,
        trade_unit=100,
        volume_participation=0.10,
        volume_reference="none",
        transfer_fee_mode="historical",
    )
    ledger_payload = build_backtest_ledger_payload(
        daily=daily,
        init_cash=1_000_000.0,
        start_date=dates[0],
        end_date=dates[-1],
        cost_config=cost_config,
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
        holdings=[],
        trades=[],
        orders=[],
        corporate_actions=[],
    )
    result = SimpleNamespace(
        start_date=dates[0],
        end_date=dates[-1],
        n_days=2,
        init_cash=1_000_000.0,
        final_value=1_010_000.0,
        total_return=0.01,
        annual_return=0.01,
        max_drawdown=0.0,
        sharpe=0.0,
        n_trades=0,
        n_buy=0,
        n_sell=0,
        total_commission=0.0,
        total_stamp_tax=0.0,
        total_transfer_fee=0.0,
        total_impact_cost=0.0,
        total_corporate_action_cash=0.0,
        total_corporate_action_receivable=0.0,
        corporate_actions=[],
        trades=[],
        orders=[],
        holdings=[],
        daily=daily,
        ledger_hash=hash_backtest_ledger_payload(ledger_payload),
        ledger_payload=ledger_payload,
    )

    class FakeExchange:
        def __init__(self, **kwargs) -> None:
            exchange_call.update(kwargs)
            self.quote_df = pd.DataFrame({"$close": [1.0]})
            self.factor_diagnostics = {
                "missing_factor_rows": 0,
                "missing_factor_codes": [],
            }
            self.rule_diagnostics = {
                "limit_rule_unknown_rows": 0,
                "rows": 1,
            }

    class FakeRunner:
        def __init__(self, **kwargs) -> None:
            runner_call.update(kwargs)

        def run(self):
            return result

    benchmark_levels = pd.Series([3000.0, 3030.0], index=dates, name="000300.SH")
    benchmark = SimpleNamespace(
        index_code="000300.SH",
        close_series=lambda: benchmark_levels.copy(),
        diagnostics=lambda: {
            "index_code": "000300.SH",
            "return_basis": "UNVERIFIED_PRICE_OR_TOTAL_RETURN",
            "research_ready": False,
        },
    )
    quality_report = M1SnapshotQualityReport(
        snapshot_id="test-snapshot",
        manifest_hash="a" * 64,
        authorized_window=DateWindow("2024-12-23", "2025-01-03"),
        request_plan_hash="b" * 64,
        request_count=1,
        calendar_hash="c" * 64,
        session_count=2,
        requested_securities=("000001.SZ",),
        state_counts={"ACTIVE_OBSERVED": 2},
        securities=(
            {
                "code": "000001.SZ",
                "state_counts": {"ACTIVE_OBSERVED": 2},
                "blocked_event_count": 0,
                "blocked_event_dates": [],
            },
        ),
        raw_sources={},
        anomalies=(),
        research_blockers=("suspension_source_unavailable",),
    )

    def fake_to_parquet(frame, path, *args, **kwargs) -> None:
        Path(path).write_text("parquet placeholder", encoding="utf-8")

    monkeypatch.setattr(backtest_cli, "_setup_logger", lambda: None)
    monkeypatch.setattr(backtest_cli, "_resolve_pool", lambda args: ["000001.SZ"])
    monkeypatch.setattr(
        backtest_cli,
        "_STRATEGY_REGISTRY",
        {"double_ma": lambda **params: object()},
    )
    monkeypatch.setattr(backtest_cli, "FileFeatureExchange", FakeExchange)
    monkeypatch.setattr(backtest_cli, "DailyBacktestRunner", FakeRunner)
    monkeypatch.setattr(
        backtest_cli,
        "load_sealed_benchmark_series",
        lambda session, code: benchmark,
    )
    monkeypatch.setattr(
        backtest_cli,
        "assess_sealed_snapshot_quality",
        lambda session: quality_report,
    )
    monkeypatch.setattr(
        backtest_cli,
        "open_runtime_dev_session",
        lambda authorization, **kwargs: session_call.update(
            authorization=authorization,
            **kwargs,
        )
        or data_session,
    )
    monkeypatch.setattr(
        backtest_cli,
        "BACKTEST_REPORTS_DIR",
        tmp_path / "backtest",
    )
    monkeypatch.setattr(pd.DataFrame, "to_parquet", fake_to_parquet)

    args = SimpleNamespace(
        strategy="double_ma",
        params="",
        start="2025-01-02",
        end="2025-01-03",
        pool=None,
        data_snapshot="test-snapshot",
        snapshot_store=None,
        benchmark_index="000300.SH",
        cash=1_000_000.0,
        commission_rate=0.00015,
        commission_min=5.0,
        stamp_tax_mode="historical",
        stamp_tax_rate=0.001,
        transfer_fee_rate=0.00001,
        slippage=0.001,
        impact_rate=0.0,
        volume_cap=0.10,
        volume_reference="none",
        transfer_fee_mode="historical",
        warmup_days=10,
        signal_price="raw",
        corporate_actions="none",
        unknown_st_policy="assume_non_st",
        max_stale_mark_sessions=20,
        save=False,
        html=True,
    )

    backtest_cli.cmd_run(args)

    assert session_call["start"] == "2024-12-23"
    assert session_call["end"] == "2025-01-03"
    assert session_call["actor"] == "cli.backtest"
    assert exchange_call["data_session"] is data_session
    assert "provider_uri" not in exchange_call
    assert runner_call["point_in_time_universe"] is None
    reports = list(tmp_path.rglob("report.html"))
    assert len(reports) == 1
    output_dir = reports[0].parent
    assert (output_dir / "daily.parquet").exists()
    assert (output_dir / "benchmark.parquet").exists()
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "data_quality_report.json").exists()
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["max_stale_mark_holdings"] == 0
    assert summary["max_unknown_market_state_holdings"] == 0
    assert summary["settlement_model"] == "a_share_equity_t_plus_one.v1"
    assert summary["settlement_invariant_passed"] is True
    assert summary["data_quality_report_hash"] == quality_report.report_hash
    assert summary["data_quality_research_ready"] is False
    assert summary["benchmark_diagnostics"]["index_code"] == "000300.SH"
    assert summary["run_context"]["data_snapshot"] == {
        "snapshot_id": "test-snapshot",
        "manifest_hash": "a" * 64,
        "authorized_window": {
            "start": "2024-12-23",
            "end": "2025-01-03",
        },
    }
    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_snapshot"]["snapshot_id"] == "test-snapshot"
    assert manifest["data_quality"]["report_hash"] == quality_report.report_hash
    evidence = verify_evidence_bundle(output_dir)
    assert evidence.manifest["credibility"] == "DEMO"
    assert evidence.manifest["metrics"]["sharpe"] == {
        "status": "DEFINED",
        "value": 0.0,
    }
    assert "report.html" in {item.relative_path for item in evidence.artifacts}
    assert "data_quality_report.json" in {item.relative_path for item in evidence.artifacts}
    assert "suspension_source_unavailable" in evidence.manifest["blockers"]
    output = capsys.readouterr().out
    assert "HTML 报告:" in output
    assert "证据包:" in output
    assert "报告已保存到:" in output


def test_index_universe_requires_a_sealed_snapshot_and_cannot_mix_with_pool() -> None:
    with pytest.raises(SystemExit, match="--data-snapshot"):
        backtest_cli._validate_universe_args(
            SimpleNamespace(
                index_universe="000300.SH",
                pool=None,
                data_snapshot=None,
            )
        )
    with pytest.raises(SystemExit, match="--benchmark-index.*--data-snapshot"):
        backtest_cli._validate_universe_args(
            SimpleNamespace(
                index_universe=None,
                benchmark_index="000300.SH",
                pool=None,
                data_snapshot=None,
            )
        )
    with pytest.raises(SystemExit, match="不能同时"):
        backtest_cli._validate_universe_args(
            SimpleNamespace(
                index_universe="000300.SH",
                pool="pool.csv",
                data_snapshot="sealed-snapshot",
            )
        )


def test_benchmark_semantics_cli_args_are_explicit_and_paired() -> None:
    with pytest.raises(SystemExit, match="必须成对指定"):
        backtest_cli._validate_universe_args(
            SimpleNamespace(
                benchmark_index="000300.SH",
                benchmark_semantics_evidence="evidence",
                benchmark_max_absolute_error=None,
                data_snapshot="sealed-snapshot",
                index_universe=None,
                pool=None,
            )
        )


def test_forward_close_args_require_artifact_snapshot_and_paired_output() -> None:
    with pytest.raises(SystemExit, match="必须成对"):
        backtest_cli._validate_forward_close_args(
            SimpleNamespace(
                forward_execution_session="2026-08-18",
                forward_decision_output=None,
                data_snapshot="sealed",
            ),
            SimpleNamespace(),
        )
    with pytest.raises(SystemExit, match="--strategy-artifact"):
        backtest_cli._validate_forward_close_args(
            SimpleNamespace(
                forward_execution_session="2026-08-18",
                forward_decision_output="decision.json",
                data_snapshot="sealed",
            ),
            None,
        )
    with pytest.raises(SystemExit, match="sealed --data-snapshot"):
        backtest_cli._validate_forward_close_args(
            SimpleNamespace(
                forward_execution_session="2026-08-18",
                forward_decision_output="decision.json",
                data_snapshot=None,
            ),
            SimpleNamespace(),
        )


def test_forward_close_decision_publish_is_atomic_read_only_and_create_only(
    tmp_path: Path,
) -> None:
    target = tmp_path / "decision.json"
    payload = {
        "signals": {"representation": "RUNNER_CLOSE_DECISION_V1"},
        "target_weights": {},
        "theoretical_orders": [],
    }

    published = backtest_cli._publish_forward_decision(target, payload)

    assert published == target
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert stat.S_IMODE(target.stat().st_mode) == 0o400
    assert target.stat().st_nlink == 1
    assert not tuple(tmp_path.glob(".decision.json.*"))
    with pytest.raises(SystemExit, match="禁止覆盖"):
        backtest_cli._publish_forward_decision(target, payload)


def test_forward_close_publish_does_not_report_failure_after_directory_fsync(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "decision.json"
    payload = {"signals": {}, "target_weights": {}, "theoretical_orders": []}
    real_fsync = backtest_cli.os.fsync
    calls = 0

    def fail_directory_fsync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("directory fsync unavailable")
        real_fsync(descriptor)

    monkeypatch.setattr(backtest_cli.os, "fsync", fail_directory_fsync)

    assert backtest_cli._publish_forward_decision(target, payload) == target
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert target.stat().st_nlink == 1
    assert not tuple(tmp_path.glob(".decision.json.*"))


def test_forward_close_publish_rolls_back_target_when_staging_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "decision.json"
    payload = {"signals": {}, "target_weights": {}, "theoretical_orders": []}
    real_unlink = backtest_cli.os.unlink
    failed = False

    def fail_first_staging_unlink(path) -> None:
        nonlocal failed
        candidate = Path(path)
        if candidate.name.startswith(".decision.json.") and not failed:
            failed = True
            raise OSError("staging cleanup unavailable")
        real_unlink(path)

    monkeypatch.setattr(backtest_cli.os, "unlink", fail_first_staging_unlink)

    with pytest.raises(SystemExit, match="target 已回滚"):
        backtest_cli._publish_forward_decision(target, payload)
    assert not target.exists()
    assert not tuple(tmp_path.glob(".decision.json.*"))
    with pytest.raises(SystemExit, match="显式指定 --benchmark-index"):
        backtest_cli._validate_universe_args(
            SimpleNamespace(
                benchmark_index=None,
                benchmark_semantics_evidence="evidence",
                benchmark_max_absolute_error=0.0,
                data_snapshot="sealed-snapshot",
                index_universe=None,
                pool=None,
            )
        )


def test_index_universe_resolution_uses_historical_union_without_static_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = object()
    universe = SimpleNamespace(
        members_between=lambda start, end: frozenset({"000002.SZ", "000001.SZ"}),
    )
    captured = {}

    def fake_load(received_session, index_code):
        captured.update(session=received_session, index_code=index_code)
        return universe

    monkeypatch.setattr(backtest_cli, "load_point_in_time_index_universe", fake_load)
    monkeypatch.setattr(
        backtest_cli,
        "_resolve_pool",
        lambda _args: pytest.fail("index universe 不得回退静态 pool"),
    )
    args = SimpleNamespace(
        index_universe="000300.SH",
        pool=None,
        start="2024-01-02",
        end="2024-12-31",
    )

    codes, resolved, mode = backtest_cli._resolve_backtest_universe(args, session)

    assert codes == ["000001.SZ", "000002.SZ"]
    assert resolved is universe
    assert mode == "point_in_time_index_weight"
    assert captured == {"session": session, "index_code": "000300.SH"}


def test_index_universe_unverified_semantics_are_evidence_blockers() -> None:
    universe = SimpleNamespace(
        research_blockers=(
            "index_weight_historical_available_at_unverified",
            "index_weight_provider_completeness_unverified",
        )
    )

    assert backtest_cli._universe_research_blockers(universe) == (
        "index_weight_historical_available_at_unverified",
        "index_weight_provider_completeness_unverified",
    )


def test_benchmark_resolution_is_explicit_and_uses_the_same_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = object()
    benchmark = object()
    captured = {}

    def fake_load(received_session, index_code):
        captured.update(session=received_session, index_code=index_code)
        return benchmark

    monkeypatch.setattr(backtest_cli, "load_sealed_benchmark_series", fake_load)

    assert (
        backtest_cli._resolve_backtest_benchmark(
            SimpleNamespace(benchmark_index="000300.SH"),
            session,
        )
        is benchmark
    )
    assert captured == {"session": session, "index_code": "000300.SH"}
    assert (
        backtest_cli._resolve_backtest_benchmark(
            SimpleNamespace(benchmark_index=None),
            session,
        )
        is None
    )


def test_benchmark_resolution_applies_explicit_semantics_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = object()
    loaded = object()
    attested = object()
    captured = {}
    monkeypatch.setattr(
        backtest_cli,
        "load_sealed_benchmark_series",
        lambda received_session, code: captured.update(
            session=received_session,
            code=code,
        )
        or loaded,
    )

    def fake_attest(benchmark, *, evidence_dir, max_absolute_error):
        captured.update(
            benchmark=benchmark,
            evidence_dir=evidence_dir,
            max_absolute_error=max_absolute_error,
        )
        return attested

    monkeypatch.setattr(backtest_cli, "attest_benchmark_semantics", fake_attest)

    resolved = backtest_cli._resolve_backtest_benchmark(
        SimpleNamespace(
            benchmark_index="000300.SH",
            benchmark_semantics_evidence="evidence-dir",
            benchmark_max_absolute_error=0.25,
        ),
        session,
    )

    assert resolved is attested
    assert captured == {
        "session": session,
        "code": "000300.SH",
        "benchmark": loaded,
        "evidence_dir": "evidence-dir",
        "max_absolute_error": 0.25,
    }
