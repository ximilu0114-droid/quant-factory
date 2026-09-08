"""Daily paper plans from a frozen scenario and the existing M2 execution kernel."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, fields
from datetime import date, datetime, time, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd

from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner, frozen_close_decision_from_dict
from src.data_access import (
    AccessPurpose,
    AuditLedger,
    DataPlane,
    DateWindow,
    ImmutableDevSnapshotStore,
    RunDataContext,
    open_runtime_dev_session,
)
from src.data_layer.daily_calendar import capture_daily_calendar
from src.data_layer.data_quality import assess_sealed_snapshot_quality
from src.data_layer.market_calendar import load_sealed_market_calendar
from src.data_layer.staged_ingest import (
    publish_tushare_dev_snapshot_from_environment,
    validate_tushare_ingest_plan,
)
from src.research_protocol import RunPurpose, authorize_run
from src.simulation.daily_store import DailySimulationError, DailyStore, digest
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.artifact import (
    _class_parameters,
    strategy_artifact_from_dict,
    validate_strategy_parameters,
)
from src.utils.paths import DEV_SNAPSHOTS_DIR, INGEST_STAGING_DIR

MARKET_TZ = ZoneInfo("Asia/Shanghai")
RUN_TIME = time(9, 0)
OPEN_TIME = time(9, 30)


def now_market() -> datetime:
    return datetime.now(MARKET_TZ)


def kernel_fingerprint() -> str:
    """Stop an existing tracking scenario when executable semantics change."""
    root = Path(__file__).resolve().parents[1]
    files = sorted(
        path
        for package in ("backtest", "strategy_factory", "data_layer", "simulation")
        for path in (root / package).rglob("*.py")
    )
    return digest(
        {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        }
    )


def authorization(start: str, end: str, purpose=RunPurpose.FORWARD_VALIDATION):
    return authorize_run(mode="demo", purpose=purpose, research_capable=False, start=start, end=end)


def open_session(snapshot_id: str, start: str, end: str, audit_path: Path):
    return open_runtime_dev_session(
        authorization(start, end),
        start=start,
        end=end,
        actor="daily.paper",
        snapshot_id=snapshot_id,
        snapshot_store_dir=DEV_SNAPSHOTS_DIR,
        audit_path=audit_path,
    )


def make_configuration(summary: dict, artifact: dict, *, report_id: str, audit_path: Path) -> dict:
    """Freeze an explicit existing backtest; never invent trading parameters."""
    config = summary.get("run_config")
    if not isinstance(config, dict):
        raise DailySimulationError("回测缺少完整运行配置，请先用当前版本重新回测")
    required = {
        "start",
        "end",
        "cash",
        "codes",
        "params",
        "cost_config",
        "signal_price",
        "corporate_actions",
        "unknown_st_policy",
        "max_stale_mark_sessions",
        "strategy_artifact_hash",
        "data_snapshot",
        "universe",
    }
    if not required <= config.keys():
        raise DailySimulationError("回测配置不完整，请先重新回测")
    selected = strategy_artifact_from_dict(artifact)
    if config["strategy_artifact_hash"] != selected.artifact_hash:
        raise DailySimulationError("回测策略与所选不可变策略不一致")
    if set(config["cost_config"]) != {item.name for item in fields(CostConfig)}:
        raise DailySimulationError("回测费用配置不完整，不能添加默认费率")
    CostConfig(**config["cost_config"])
    if config["universe"].get("mode") not in {"static_pool", "point_in_time_index"}:
        raise DailySimulationError("回测股票池口径不受支持")
    # Capture the original scenario's exact physical warm-up convention as part of the new identity.
    history_start = (date.fromisoformat(config["start"]) - timedelta(days=120)).isoformat()
    data_start = config["data_snapshot"]["authorized_window"]["start"]
    if data_start > history_start:
        raise DailySimulationError("原回测数据未覆盖其预热窗口")
    session = open_session(
        config["data_snapshot"]["snapshot_id"], data_start, config["end"], audit_path
    )
    if session.to_manifest_dict()["manifest_hash"] != config["data_snapshot"]["manifest_hash"]:
        raise DailySimulationError("原回测数据快照身份已变化")
    # The authenticated manifest is already bound to both session permits.
    manifest = session._sealed_manifest
    source_fields = sorted(
        {
            Path(entry.relative_path).name.removesuffix(".day.bin")
            for entry in manifest.entries
            if entry.root_id == "qlib" and entry.relative_path.endswith(".day.bin")
        }
    )
    tables = sorted(session.sealed_raw_tables())
    benchmarks = sorted(
        {
            str(entry.request.get("params", {}).get("ts_code"))
            for entry in manifest.entries
            if entry.source == "tushare.index_daily"
            and entry.request.get("params", {}).get("ts_code")
        }
    )
    index_codes = sorted(
        {
            str(entry.request.get("params", {}).get("index_code"))
            for entry in manifest.entries
            if entry.source == "tushare.index_weight"
            and entry.request.get("params", {}).get("index_code")
        }
    )
    if not {"daily", "trade_cal", "stock_basic", "stk_limit", "suspend_d"} <= set(tables):
        raise DailySimulationError(
            "原快照缺少日线、交易日历、证券信息、涨跌停或停复牌数据，请先补齐"
        )
    validate_tushare_ingest_plan(
        window=DateWindow(data_start, config["end"]),
        pool=config["codes"],
        tables=tables,
        fields=source_fields,
        index_codes=index_codes,
        benchmark_codes=benchmarks,
    )
    params = dict(config["params"])
    params.pop("artifact_hash", None)
    if selected.form == "class" and set(config["params"]) == {"artifact_hash"}:
        # Generated auto-backtests invoked the frozen class with its literal defaults.
        _, params = _class_parameters(selected.code)
    params = validate_strategy_parameters(selected, params)
    body = {
        "schema_version": "quantfactory.daily-tracking.v1",
        "source_report": report_id,
        "display_name": summary.get("display_name") or config.get("strategy"),
        "run_config": config,
        "artifact": selected.to_dict(),
        "parameters": params,
        "history_start": history_start,
        "data_start": data_start,
        "capture": {
            "tables": tables,
            "fields": source_fields,
            "index_codes": index_codes,
            "benchmark_codes": benchmarks,
        },
        "kernel_hash": kernel_fingerprint(),
        "schedule": {"time": "09:00", "timezone": "Asia/Shanghai", "channel": "workbench"},
    }
    return {**body, "tracking_id": digest(body), "enabled": True}


def validate_configuration(config: dict) -> None:
    body = {key: value for key, value in config.items() if key not in {"tracking_id", "enabled"}}
    if digest(body) != config["tracking_id"]:
        raise DailySimulationError("每日跟踪配置身份校验失败")
    if config["kernel_hash"] != kernel_fingerprint():
        raise DailySimulationError("策略运行代码已更新，请从回测结果重新启用跟踪")


def make_runner(config: dict, session, end: str) -> DailyBacktestRunner:
    """Rebuild the original paper account from its unchanged start and cash."""
    scenario = config["run_config"]
    universe = None
    if scenario["universe"]["mode"] == "point_in_time_index":
        from src.data_layer.index_universe import load_point_in_time_index_universe

        universe = load_point_in_time_index_universe(session, scenario["universe"]["index_code"])
        required_codes = universe.members_between(scenario["start"], end)
        if not required_codes <= set(scenario["codes"]):
            raise DailySimulationError("指数新增成分未包含在跟踪股票池，请更新完整股票池后重新回测")
    exchange = FileFeatureExchange(
        codes=scenario["codes"],
        start_time=scenario["start"],
        end_time=end,
        data_session=session,
        history_start_time=config["history_start"],
        deal_price=("$open", "$open"),
        unknown_st_policy=scenario["unknown_st_policy"],
    )
    strategy = instantiate_strategy_artifact(
        strategy_artifact_from_dict(config["artifact"]),
        parameters=config["parameters"] or None,
    )
    return DailyBacktestRunner(
        exchange=exchange,
        strategy=strategy,
        init_cash=scenario["cash"],
        cost_cfg=CostConfig(**scenario["cost_config"]),
        start_date=scenario["start"],
        end_date=end,
        use_adjusted_signal_prices=scenario["signal_price"] == "adjusted",
        corporate_action_mode=scenario["corporate_actions"],
        max_stale_mark_sessions=scenario["max_stale_mark_sessions"],
        point_in_time_universe=universe,
    )


def project_plan(result, decision, *, generated_at: datetime) -> dict:
    """Separate actual holdings, desired orders and unknown next-open execution."""
    if result.daily.empty or result.holdings == []:
        raise DailySimulationError("策略未产生完整的收盘账户")
    snapshot = result.holdings[-1]
    weights = dict(decision.target_weights)
    orders = {order.code: order for order in decision.theoretical_orders}
    codes = sorted(
        set(weights)
        | set(orders)
        | {key.removeprefix("shares_") for key in snapshot if key.startswith("shares_")}
    )
    rows = []
    for code in codes:
        order = orders.get(code)
        shares = int(snapshot.get(f"shares_{code}", 0))
        rows.append(
            {
                "code": code,
                "action": (
                    order.side.upper()
                    if order
                    else ("NO_REBALANCE" if decision.strategy_action == "NO_REBALANCE" else "HOLD")
                ),
                "current_shares": shares,
                "signal_close_sellable_shares": int(snapshot.get(f"sellable_{code}", 0)),
                "signal_close_frozen_shares": int(snapshot.get(f"frozen_{code}", 0)),
                "target_weight": (
                    weights.get(code, 0.0) if decision.strategy_action == "REBALANCE" else None
                ),
                "desired_shares": order.desired_shares if order else 0,
                "execution_price": None,
                "reference_close": (
                    float(snapshot.get(f"value_{code}", 0)) / shares if shares else None
                ),
            }
        )
    return {
        "status": "READY",
        "credibility": "DEMO",
        "research_ready": False,
        "generated_at": generated_at.isoformat(),
        "signal_session": decision.signal_session.date().isoformat(),
        "execution_session": decision.execution_session.date().isoformat(),
        "strategy_action": decision.strategy_action,
        "rows": rows,
        "cash": float(snapshot["cash"]),
        "nav": float(snapshot["nav"]),
        "decision": decision.to_dict(),
        "execution_price_known": False,
    }


class DailySimulation:
    """Run at most one immutable premarket decision per selected scenario/day."""

    def __init__(self, store: DailyStore, audit_path: Path):
        self.store = store
        self.audit_path = audit_path

    def _capture(self, config: dict, end: str, log) -> str:
        auth = authorization(config["data_start"], end, RunPurpose.DATA_PULL)
        snapshot_id = f"daily-{config['tracking_id'][:12]}-{end}-{uuid4().hex[:12]}"
        context = RunDataContext(
            run_id=auth.run_id,
            actor="daily.paper.capture",
            protocol_hash=auth.protocol_provenance_hash or auth.protocol_hash,
            snapshot_id=snapshot_id,
            plane=DataPlane.DEV,
            purpose=AccessPurpose.INGEST,
        )
        log("正在通过 Tushare 发布截至 " + end + " 的不可变数据快照")
        published = publish_tushare_dev_snapshot_from_environment(
            context=context,
            snapshot_store=ImmutableDevSnapshotStore(
                DEV_SNAPSHOTS_DIR, audit=AuditLedger(self.audit_path)
            ),
            staging_parent=INGEST_STAGING_DIR,
            window=DateWindow(config["data_start"], end),
            pool=config["run_config"]["codes"],
            locked_oos_start=auth.locked_oos_start,
            **config["capture"],
        )
        return published.manifest.snapshot_id

    def _calendar(self, config: dict, today: date) -> dict:
        for event in reversed(self.store.events()):
            if (
                event["kind"] == "CALENDAR"
                and event["tracking_id"] == config["tracking_id"]
                and event["session"] == today.isoformat()
            ):
                return event["payload"]
        auth = authorization(config["data_start"], today.isoformat(), RunPurpose.DATA_PULL)
        result = capture_daily_calendar(
            context=RunDataContext(
                run_id=auth.run_id,
                actor="daily.paper.calendar",
                protocol_hash=auth.protocol_provenance_hash or auth.protocol_hash,
                snapshot_id="daily-calendar-" + today.isoformat(),
                plane=DataPlane.DEV,
                purpose=AccessPurpose.INGEST,
            ),
            audit=AuditLedger(self.audit_path),
            start=date.fromisoformat(config["data_start"]),
            today=today,
            locked_oos_start=auth.locked_oos_start,
        )
        self.store.append("CALENDAR", config["tracking_id"], today.isoformat(), result)
        return result

    def _replay_pending(self, config: dict, snapshot_id: str, signal: str, log) -> None:
        events = [e for e in self.store.events() if e["tracking_id"] == config["tracking_id"]]
        completed = {e["session"] for e in events if e["kind"] == "REPLAY"}
        for event in events:
            if (
                event["kind"] != "PLAN"
                or event["session"] > signal
                or event["session"] in completed
            ):
                continue
            end = event["session"]
            log("正在核对 " + end + " 的理论成交、拒单和成本")
            session = open_session(snapshot_id, config["data_start"], end, self.audit_path)
            frozen = frozen_close_decision_from_dict(event["payload"]["decision"])
            result, proof = make_runner(config, session, end).run_forward_replay(frozen)
            orders = [
                _json_record(asdict(order))
                for order in result.orders
                if pd.Timestamp(order.date).date().isoformat() == end
            ]
            trades = [
                _json_record(asdict(trade))
                for trade in result.trades
                if pd.Timestamp(trade.date).date().isoformat() == end
            ]
            self.store.append(
                "REPLAY",
                config["tracking_id"],
                end,
                {
                    "status": "REPLAYED",
                    "proof": proof.to_dict(),
                    "orders": orders,
                    "trades": trades,
                    "nav": float(result.daily.iloc[-1]["nav"]),
                },
            )

    def run(
        self,
        *,
        manual: bool = False,
        log=lambda message: None,
        expected_tracking_id: str | None = None,
    ) -> dict:
        with self.store.exclusive():
            config = self.store.configuration()
            if expected_tracking_id is not None and (
                config is None or config["tracking_id"] != expected_tracking_id
            ):
                raise DailySimulationError("跟踪配置已变化，请重新启动每日任务")
            if config is None or not config["enabled"]:
                return {"status": "NOT_CONFIGURED" if config is None else "PAUSED"}
            now = now_market()
            today = now.date().isoformat()
            tracking = config["tracking_id"]
            if now.time() < RUN_TIME:
                return {"status": "WAITING", "message": "等待交易日 09:00"}
            events = [
                e
                for e in self.store.events()
                if e["tracking_id"] == tracking and e["session"] == today
            ]
            plan = next((e for e in events if e["kind"] == "PLAN"), None)
            if plan:
                return plan["payload"]
            if not manual and any(e["kind"] in {"BLOCKED", "CLOSED", "MISSED"} for e in events):
                return {"status": "ALREADY_ATTEMPTED"}
            try:
                validate_configuration(config)
                self.store.append("STARTED", tracking, today, {"status": "RUNNING"})
                calendar = self._calendar(config, now.date())
                if not calendar["is_open"]:
                    payload = {"status": "MARKET_CLOSED", "message": "今日休市，无需操作"}
                    self.store.append("CLOSED", tracking, today, payload)
                    return payload
                signal = calendar["signal_session"]
                if signal < config["run_config"]["end"]:
                    raise DailySimulationError("原回测结束日晚于盘前数据截止日")
                snapshot_id = self._capture(config, signal, log)
                session = open_session(snapshot_id, config["data_start"], signal, self.audit_path)
                quality = assess_sealed_snapshot_quality(session)
                if quality.state_counts.get("UNKNOWN_NO_QUOTE", 0) or quality.anomalies:
                    raise DailySimulationError("数据存在缺失行情或市场状态异常，等待完整数据后重试")
                sessions = load_sealed_market_calendar(session).sessions
                if not sessions or sessions[-1].isoformat() != signal:
                    raise DailySimulationError("最新快照未覆盖上一交易日，禁止沿用旧行情")
                expected = [s for s in calendar["sessions"] if config["data_start"] <= s <= signal]
                if [day.isoformat() for day in sessions] != expected:
                    raise DailySimulationError("数据快照与盘前交易日历不一致")
                self._replay_pending(config, snapshot_id, signal, log)
                if now_market().date() != now.date() or now_market().time() >= OPEN_TIME:
                    payload = {
                        "status": "MISSED",
                        "message": "已过开盘时点；已完成可用回放，今日未生成盘前操作",
                    }
                    self.store.append("MISSED", tracking, today, payload)
                    return payload
                log("正在运行冻结策略并生成今日操作")
                result, decision = make_runner(config, session, signal).run_to_close(
                    execution_session=today,
                    strategy_artifact_hash=config["artifact"]["artifact_hash"],
                )
                finished = now_market()
                if finished.date() != now.date() or finished.time() >= OPEN_TIME:
                    raise DailySimulationError("计算结束时已过开盘时点，禁止发布为盘前计划")
                # Parse the kernel's own proof before storing any actionable projection.
                frozen_close_decision_from_dict(decision.to_dict())
                payload = project_plan(result, decision, generated_at=finished)
                self.store.append("PLAN", tracking, today, payload)
                return payload
            except Exception as exc:  # noqa: BLE001
                # Persist every failed attempt without emitting actionable orders.
                from src.utils.redaction import redact_secrets

                reason = redact_secrets(exc)
                payload = {"status": "BLOCKED", "message": reason, "error_type": type(exc).__name__}
                self.store.append("BLOCKED", tracking, today, payload)
                log("今日操作未生成：" + reason)
                return payload


def _json_record(record: dict) -> dict:
    out = {}
    for key, value in record.items():
        if isinstance(value, (date, datetime, pd.Timestamp)):
            value = value.isoformat()
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        out[key] = value
    return out
