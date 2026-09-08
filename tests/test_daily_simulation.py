"""Daily paper tracking must preserve chronology, orders and failures across days."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import asdict
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backtest.costs import CostConfig
from src.backtest.runner import DailyBacktestRunner, Strategy
from src.data_access import AuditLedger, DateWindow, ImmutableDevSnapshotStore
from src.simulation import daily
from src.simulation.daily_store import DailySimulationError, DailyStore, digest
from src.strategy_factory.artifact import build_strategy_artifact
from src.web.app import create_app
from src.web.services import daily as web_daily


def artifact():
    return build_strategy_artifact(
        json.dumps(
            {
                "schema_version": 1,
                "form": "expr",
                "code": "$close",
                "contract": {
                    "required_fields": ["$close"],
                    "max_signal_lookback_sessions": 2,
                    "signal_time": "close",
                    "execution_time": "next_open",
                    "rebalance_every_sessions": 1,
                    "max_holding_sessions": 2,
                    "selection_count": 1,
                    "parameter_constraints": {},
                },
            }
        ),
        expected_form="expr",
        backend="mock",
        model="fixture",
        prompt="daily-test",
        selection_limit=1,
    )


def config():
    selected = artifact()
    costs = CostConfig(
        commission_rate=0,
        commission_min=0,
        stamp_tax_rate=0,
        transfer_fee_rate=0,
        slippage_rate=0,
        volume_reference="none",
        stamp_tax_mode="fixed",
        transfer_fee_mode="fixed",
    )
    body = {
        "schema_version": "quantfactory.daily-tracking.v1",
        "source_report": "backtest/example",
        "display_name": "测试策略",
        "artifact": selected.to_dict(),
        "parameters": {},
        "history_start": "2024-01-02",
        "data_start": "2024-01-02",
        "capture": {},
        "kernel_hash": daily.kernel_fingerprint(),
        "schedule": {"time": "09:00", "timezone": "Asia/Shanghai", "channel": "workbench"},
        "run_config": {
            "start": "2024-01-02",
            "end": "2024-01-03",
            "cash": 10000,
            "codes": ["000001.SZ"],
            "params": {"artifact_hash": selected.artifact_hash},
            "cost_config": asdict(costs),
            "signal_price": "raw",
            "corporate_actions": "none",
            "unknown_st_policy": "block",
            "max_stale_mark_sessions": 20,
            "strategy_artifact_hash": selected.artifact_hash,
            "universe": {"mode": "static_pool"},
        },
    }
    return {**body, "tracking_id": digest(body), "enabled": True}


def clock(monkeypatch, value="2024-01-04T09:00:00+08:00"):
    now = datetime.fromisoformat(value)
    monkeypatch.setattr(daily, "now_market", lambda: now)
    monkeypatch.setattr(web_daily, "now_market", lambda: now)


def configured(tmp_path):
    store = DailyStore(tmp_path / "daily.sqlite3")
    selected = config()
    store.append("CONFIGURED", selected["tracking_id"], "", selected)
    return store, selected


def calendar(today="2024-01-04", signal="2024-01-03", is_open=True):
    return {
        "today": today,
        "is_open": is_open,
        "signal_session": signal,
        "sessions": pd.date_range("2024-01-02", today).strftime("%Y-%m-%d").tolist(),
    }


def test_store_freezes_decision_and_detects_tampering(tmp_path):
    store, selected = configured(tmp_path)
    first = store.append("PLAN", selected["tracking_id"], "2024-01-04", {"x": 1})
    assert store.append("PLAN", selected["tracking_id"], "2024-01-04", {"x": 1}) == first
    with pytest.raises(DailySimulationError, match="禁止改写"):
        store.append("PLAN", selected["tracking_id"], "2024-01-04", {"x": 2})
    with sqlite3.connect(store.path) as db:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE events SET payload='{}'")
        db.execute("DROP TRIGGER immutable_update")
        db.execute("UPDATE events SET payload='{}' WHERE seq=2")
    with pytest.raises(DailySimulationError, match="校验失败"):
        store.events()


def test_store_cross_process_lock_and_symlink(tmp_path):
    store, _ = configured(tmp_path)
    with (
        store.exclusive(),
        pytest.raises(DailySimulationError, match="正在运行"),
        DailyStore(store.path).exclusive(),
    ):
        pytest.fail("concurrent run")
    alias = tmp_path / "alias.sqlite3"
    alias.symlink_to(store.path)
    with pytest.raises(DailySimulationError, match="不安全"):
        DailyStore(alias)


def test_wait_pause_and_holiday_do_not_pull_quotes(tmp_path, monkeypatch):
    store, selected = configured(tmp_path)
    engine = daily.DailySimulation(store, tmp_path / "audit.sqlite3")
    monkeypatch.setattr(engine, "_capture", lambda *args: pytest.fail("unexpected quote capture"))
    clock(monkeypatch, "2024-01-04T08:59:59+08:00")
    assert engine.run()["status"] == "WAITING"
    clock(monkeypatch)
    monkeypatch.setattr(engine, "_calendar", lambda *args: calendar(is_open=False))
    assert engine.run()["status"] == "MARKET_CLOSED"
    assert engine.run()["status"] == "ALREADY_ATTEMPTED"
    store.append("CONFIGURED", selected["tracking_id"], "", {**selected, "enabled": False})
    assert engine.run(manual=True)["status"] == "PAUSED"


def test_provider_failure_is_visible_and_manual_retry_is_allowed(tmp_path, monkeypatch):
    store, _ = configured(tmp_path)
    engine = daily.DailySimulation(store, tmp_path / "audit.sqlite3")
    clock(monkeypatch)
    calls = []

    def failing_calendar(*args):
        calls.append(1)
        raise DailySimulationError("交易日历不可用")

    monkeypatch.setattr(engine, "_calendar", failing_calendar)
    assert engine.run()["message"] == "交易日历不可用"
    assert engine.run()["status"] == "ALREADY_ATTEMPTED"
    assert len(calls) == 1
    assert engine.run(manual=True)["status"] == "BLOCKED"
    assert len(calls) == 2


def test_late_start_replays_without_making_premarket_orders(tmp_path, monkeypatch):
    store, _ = configured(tmp_path)
    engine = daily.DailySimulation(store, tmp_path / "audit.sqlite3")
    clock(monkeypatch, "2024-01-04T09:30:00+08:00")
    monkeypatch.setattr(engine, "_calendar", lambda *args: calendar())
    monkeypatch.setattr(engine, "_capture", lambda *args: "snapshot")
    monkeypatch.setattr(daily, "open_session", lambda *args: None)
    monkeypatch.setattr(
        daily,
        "assess_sealed_snapshot_quality",
        lambda session: SimpleNamespace(state_counts={}, anomalies=()),
    )
    monkeypatch.setattr(
        daily,
        "load_sealed_market_calendar",
        lambda session: SimpleNamespace(sessions=(date(2024, 1, 2), date(2024, 1, 3))),
    )
    replayed = []
    monkeypatch.setattr(engine, "_replay_pending", lambda *args: replayed.append(1))
    assert engine.run(manual=True)["status"] == "MISSED"
    assert replayed == [1]
    assert not any(event["kind"] == "PLAN" for event in store.events())


def test_kernel_change_blocks_before_network(tmp_path, monkeypatch):
    store, _ = configured(tmp_path)
    engine = daily.DailySimulation(store, tmp_path / "audit.sqlite3")
    clock(monkeypatch)
    monkeypatch.setattr(daily, "kernel_fingerprint", lambda: "changed")
    monkeypatch.setattr(engine, "_calendar", lambda *args: pytest.fail("network before validation"))
    assert "代码已更新" in engine.run()["message"]


def test_missing_quotes_cannot_be_frozen_as_a_rejected_order_replay(tmp_path, monkeypatch):
    store, _ = configured(tmp_path)
    engine = daily.DailySimulation(store, tmp_path / "audit.sqlite3")
    clock(monkeypatch)
    monkeypatch.setattr(engine, "_calendar", lambda *args: calendar())
    monkeypatch.setattr(engine, "_capture", lambda *args: "incomplete")
    monkeypatch.setattr(daily, "open_session", lambda *args: None)
    monkeypatch.setattr(
        daily,
        "assess_sealed_snapshot_quality",
        lambda session: SimpleNamespace(state_counts={"UNKNOWN_NO_QUOTE": 1}, anomalies=()),
    )
    monkeypatch.setattr(
        engine, "_replay_pending", lambda *args: pytest.fail("must not freeze an incomplete replay")
    )
    assert engine.run()["status"] == "BLOCKED"
    assert not any(e["kind"] in {"PLAN", "REPLAY"} for e in store.events())


@pytest.mark.parametrize(
    "target, expected", [(None, "NO_REBALANCE"), ({}, "HOLD"), ({"000001.SZ": 0.5}, "BUY")]
)
def test_projection_uses_real_kernel_orders_and_unknown_execution_price(target, expected):
    class Target(Strategy):
        def generate_target(self, trade_date, current_holdings, history, cash):
            return target

    index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2024-01-03")], ["000001.SZ"]], names=["datetime", "instrument"]
    )
    quotes = pd.DataFrame(
        {
            "$open": 10.0,
            "$close": 10.0,
            "$high": 10.0,
            "$low": 10.0,
            "$volume": 10000.0,
            "suspended": False,
            "limit_buy": False,
            "limit_sell": False,
        },
        index=index,
    )
    exchange = SimpleNamespace(
        quote_df=quotes,
        start_time=pd.Timestamp("2024-01-03"),
        end_time=pd.Timestamp("2024-01-03"),
        data_manifest={
            "snapshot_id": "snapshot",
            "manifest_hash": "a" * 64,
            "authorized_window": {"start": "2024-01-03", "end": "2024-01-03"},
        },
    )
    runner = DailyBacktestRunner(
        exchange=exchange,
        strategy=Target(),
        init_cash=10000,
        cost_cfg=CostConfig(**config()["run_config"]["cost_config"]),
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    )
    result, frozen = runner.run_to_close(
        execution_session="2024-01-04", strategy_artifact_hash=artifact().artifact_hash
    )
    plan = daily.project_plan(
        result, frozen, generated_at=datetime.fromisoformat("2024-01-04T09:00:00+08:00")
    )
    if expected == "BUY":
        assert plan["rows"][0]["action"] == "BUY"
        assert plan["rows"][0]["desired_shares"] == 500
        assert plan["rows"][0]["execution_price"] is None
    else:
        assert plan["rows"] == []
    assert plan["execution_price_known"] is False
    assert plan["research_ready"] is False


@pytest.mark.parametrize("revise_history", [False, True])
def test_two_day_real_snapshot_and_runner_cycle(tmp_path, monkeypatch, revise_history):
    from tests.test_staged_tushare_ingest import CapturedFakeClient, _context, _publish

    store, _ = configured(tmp_path)
    audit_path = tmp_path / "audit.sqlite3"
    snapshots = ImmutableDevSnapshotStore(tmp_path / "snapshots", audit=AuditLedger(audit_path))
    monkeypatch.setattr(daily, "DEV_SNAPSHOTS_DIR", snapshots.root)
    engine = daily.DailySimulation(store, audit_path)

    def response_frame(endpoint, params, frame):
        if endpoint.value == "stock_basic" and params["list_status"] != "L":
            return frame.iloc[0:0]
        if revise_history and endpoint.value == "daily" and params["end_date"] == "20240104":
            frame.loc[frame["trade_date"] == "20240103", "close"] += 0.1
        return frame

    def capture(config, end, log):
        snapshot_id = "daily-test-" + end
        _publish(
            tmp_path=tmp_path,
            client=CapturedFakeClient(mutate=response_frame),
            context=_context(snapshot_id),
            snapshot_store=snapshots,
            window=DateWindow("2024-01-02", end),
            tables=("daily", "trade_cal", "stock_basic", "stk_limit", "suspend_d", "adj_factor"),
            fields=(
                "open",
                "close",
                "high",
                "low",
                "volume",
                "factor",
                "up_limit",
                "down_limit",
                "pre_close",
            ),
        )
        return snapshot_id

    monkeypatch.setattr(engine, "_capture", capture)
    monkeypatch.setattr(engine, "_calendar", lambda *args: calendar())
    clock(monkeypatch)
    first = engine.run(manual=True)
    assert first["status"] == "READY", first
    assert engine.run() == first
    assert len([e for e in store.events() if e["kind"] == "PLAN"]) == 1
    clock(monkeypatch, "2024-01-05T09:00:00+08:00")
    monkeypatch.setattr(engine, "_calendar", lambda *args: calendar("2024-01-05", "2024-01-04"))
    second = engine.run(manual=True)
    if revise_history:
        assert second["status"] == "BLOCKED", second
        assert "不一致" in second["message"]
        assert len([e for e in store.events() if e["kind"] == "PLAN"]) == 1
        return
    assert second["status"] == "READY", second
    assert first["decision"] != second["decision"]
    replays = [e for e in store.events() if e["kind"] == "REPLAY"]
    assert len(replays) == 1
    assert (
        replays[0]["payload"]["proof"]["runner_close_decision_hash"]
        == first["decision"]["decision_hash"]
    )
    assert first == next(e["payload"] for e in store.events() if e["kind"] == "PLAN")


def test_api_no_auto_selection_and_no_stale_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(web_daily, "DAILY_STORE_PATH", tmp_path / "daily.sqlite3")
    monkeypatch.setattr(web_daily, "BACKTEST_REPORTS_DIR", tmp_path / "backtest")
    clock(monkeypatch)
    with TestClient(create_app()) as client:
        assert client.get("/api/daily").json()["status"] == "NOT_CONFIGURED"
        assert client.get("/api/daily/options").json() == {"reports": []}
        assert client.put("/api/daily/configuration", json={"enabled": True}).status_code == 422
        assert (
            client.put(
                "/api/daily/configuration", json={"enabled": True, "report_id": "../../.env"}
            ).status_code
            == 422
        )
        assert client.post("/api/daily/run", headers={"Idempotency-Key": "test"}).status_code == 422
        assert (
            client.put(
                "/api/daily/configuration",
                json={"enabled": True},
                headers={"Origin": "https://example.com"},
            ).status_code
            == 403
        )
    store = DailyStore(web_daily.DAILY_STORE_PATH)
    selected = config()
    store.append("CONFIGURED", selected["tracking_id"], "", selected)
    store.append("PLAN", selected["tracking_id"], "2024-01-03", {"status": "READY"})
    state = asyncio.run(web_daily.summary())
    assert state["status"] == "WAITING"
    assert state["today_plan"] is None
    assert len(state["history"]) == 1


def test_interrupted_process_is_retryable_and_selection_race_is_rejected(tmp_path, monkeypatch):
    store, selected = configured(tmp_path)
    clock(monkeypatch)
    monkeypatch.setattr(web_daily, "DAILY_STORE_PATH", store.path)
    monkeypatch.setattr(web_daily, "_active_job_id", None)
    store.append("STARTED", selected["tracking_id"], "2024-01-04", {"status": "RUNNING"})
    assert asyncio.run(web_daily.summary())["status"] == "INTERRUPTED"
    with store.exclusive():
        assert asyncio.run(web_daily.summary())["status"] == "RUNNING"
    with pytest.raises(DailySimulationError, match="配置已变化"):
        daily.DailySimulation(store, tmp_path / "audit.sqlite3").run(expected_tracking_id="other")


def test_template_copies_exact_costs_and_nested_source_requests(tmp_path, monkeypatch):
    scenario = config()["run_config"]
    scenario["data_snapshot"] = {
        "snapshot_id": "source",
        "manifest_hash": "a" * 64,
        "authorized_window": {"start": "2023-09-01", "end": "2024-01-03"},
    }
    tables = [
        "daily",
        "trade_cal",
        "stock_basic",
        "stk_limit",
        "suspend_d",
        "adj_factor",
        "index_daily",
        "index_weight",
    ]
    entries = [
        SimpleNamespace(
            root_id="raw",
            relative_path=table + "/shard.parquet",
            source="tushare." + table,
            request={"params": {"ts_code": "000300.SH", "index_code": "000300.SH"}},
        )
        for table in tables
    ]
    entries.extend(
        SimpleNamespace(
            root_id="qlib",
            relative_path=f"features/sz000001/{field}.day.bin",
            source="qlib",
            request={},
        )
        for field in (
            "open",
            "close",
            "high",
            "low",
            "volume",
            "factor",
            "up_limit",
            "down_limit",
            "pre_close",
        )
    )
    session = SimpleNamespace(
        _sealed_manifest=SimpleNamespace(entries=entries),
        to_manifest_dict=lambda: scenario["data_snapshot"],
        sealed_raw_tables=lambda: tables,
    )
    monkeypatch.setattr(daily, "open_session", lambda *args: session)
    result = daily.make_configuration(
        {"run_config": scenario},
        artifact().to_dict(),
        report_id="backtest/test",
        audit_path=tmp_path / "audit.sqlite3",
    )
    assert result["capture"]["index_codes"] == ["000300.SH"]
    assert result["capture"]["benchmark_codes"] == ["000300.SH"]
    assert result["run_config"]["cost_config"] == scenario["cost_config"]
    assert result["history_start"] == "2023-09-04"
    daily.validate_configuration(result)
    del scenario["cost_config"]["commission_rate"]
    with pytest.raises(DailySimulationError, match="不能添加默认费率"):
        daily.make_configuration(
            {"run_config": scenario},
            artifact().to_dict(),
            report_id="backtest/test",
            audit_path=tmp_path / "audit.sqlite3",
        )


def test_web_dispatch_binds_selected_scenario_to_terminable_process(tmp_path, monkeypatch):
    store, selected = configured(tmp_path)
    clock(monkeypatch)
    monkeypatch.setattr(web_daily, "DAILY_STORE_PATH", store.path)
    monkeypatch.setattr(web_daily, "_active_job_id", None)
    monkeypatch.setattr(web_daily, "_active_job_scope", None)
    monkeypatch.setattr(web_daily, "_process_environment", lambda: {"LANG": "en_US.UTF-8"})
    captured = []

    async def submit(name, spec, **kwargs):
        captured.append((name, spec, kwargs))
        return SimpleNamespace(job_id="a" * 64)

    monkeypatch.setattr(web_daily, "run_subprocess_as_job", submit)
    result = asyncio.run(web_daily.run(idempotency_key="test", manual=True))
    assert result.job_id == "a" * 64
    assert captured[0][0] == "daily.paper"
    assert "cli.daily" in captured[0][1].argv
    assert "--manual" in captured[0][1].argv
    assert captured[0][1].argv[-2:] == ("--tracking-id", selected["tracking_id"])
    assert captured[0][2]["idempotency_key"] == "test"
