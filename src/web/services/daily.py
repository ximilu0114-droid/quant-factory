"""Thin workbench adapter for the reusable daily paper simulation service."""

from __future__ import annotations

import asyncio
import sys
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from src.simulation.daily import RUN_TIME, make_configuration, now_market
from src.simulation.daily_store import DailySimulationError, DailyStore
from src.utils.paths import BACKTEST_REPORTS_DIR, FORWARD_DIR, PROJECT_ROOT, REPORTS_DIR
from src.web import jobs
from src.web.process_jobs import TerminableProcessSpec, run_subprocess_as_job
from src.web.runtime_config import data_audit_ledger_path
from src.web.services._paths import resolve_descendant
from src.web.services.data_admin import _process_environment
from src.web.services.optimize import _load_generated_artifact, _strict_json_file

DAILY_STORE_PATH = FORWARD_DIR / "daily-paper.sqlite3"
_active_job_id: str | None = None
_active_job_scope: tuple[str, str] | None = None
_scheduler_instance = uuid4().hex


def _store() -> DailyStore:
    return DailyStore(DAILY_STORE_PATH)


def _source(report_id: str) -> tuple[dict, dict]:
    path = resolve_descendant(REPORTS_DIR, Path(report_id) / "summary.json")
    if BACKTEST_REPORTS_DIR.resolve() not in path.parents:
        raise DailySimulationError("请选择已有日频回测结果")
    summary = _strict_json_file(path)
    if not isinstance(summary, dict):
        raise DailySimulationError("回测结果格式非法")
    artifact_hash = (summary.get("run_config") or {}).get("strategy_artifact_hash")
    if not isinstance(artifact_hash, str):
        raise DailySimulationError("该回测未绑定不可变策略，请先生成策略并回测")
    return summary, _load_generated_artifact(artifact_hash).to_dict()


def _options() -> list[dict]:
    items = []
    for path in sorted(BACKTEST_REPORTS_DIR.glob("*/*/*/summary.json"), reverse=True):
        report_id = str(path.parent.relative_to(REPORTS_DIR))
        try:
            summary, artifact = _source(report_id)
            scenario = summary["run_config"]
            items.append(
                {
                    "report_id": report_id,
                    "display_name": summary.get("display_name"),
                    "artifact_hash": artifact["artifact_hash"],
                    "start": scenario["start"],
                    "end": scenario["end"],
                    "cash": scenario["cash"],
                    "n_stocks": len(scenario["codes"]),
                    "cost_config": scenario["cost_config"],
                    "signal_price": scenario["signal_price"],
                    "corporate_actions": scenario["corporate_actions"],
                }
            )
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return items


def _summary() -> dict:
    store = _store()
    config = store.configuration()
    today = now_market().date().isoformat()
    events = [e for e in store.events() if config and e["tracking_id"] == config["tracking_id"]]
    todays = [e for e in events if e["session"] == today and e["kind"] != "CALENDAR"]
    latest = todays[-1] if todays else None
    status = (
        "NOT_CONFIGURED"
        if config is None
        else (
            "PAUSED"
            if not config["enabled"]
            else latest["payload"]["status"] if latest else "WAITING"
        )
    )
    plans = [e for e in events if e["kind"] == "PLAN"]
    message = latest["payload"].get("message", "") if latest else ""
    if status == "RUNNING" and not store.busy():
        status = "INTERRUPTED"
        message = "上次运行已中断，可点击立即检查与回放重试"
    active_job_id = (
        _active_job_id if config and _active_job_scope == (config["tracking_id"], today) else None
    )
    if active_job_id and config["enabled"]:
        job_history = jobs.get_job_history(active_job_id)
        if (
            job_history
            and job_history.get("job", {}).get("status") in {"error", "interrupted", "cancelled"}
            and status in {"WAITING", "INTERRUPTED"}
        ):
            status = "INTERRUPTED"
            message = "上次运行未完成，可查看运行记录并重试"
    replays = {e["session"]: e["payload"] for e in events if e["kind"] == "REPLAY"}
    return {
        "today": today,
        "status": status,
        "message": message,
        "configuration": (
            {key: value for key, value in config.items() if key != "artifact"} if config else None
        ),
        "today_plan": next((e["payload"] for e in plans if e["session"] == today), None),
        "history": [
            {"session": e["session"], "plan": e["payload"], "replay": replays.get(e["session"])}
            for e in reversed(plans)
        ],
        "schedule": {
            "time": "09:00",
            "timezone": "Asia/Shanghai",
            "channel": "workbench",
            "requires_server": True,
        },
        "job_id": active_job_id,
        "last_event_at": latest["created_at"] if latest else None,
    }


async def summary() -> dict:
    return await asyncio.to_thread(_summary)


async def options() -> dict:
    return {"reports": await asyncio.to_thread(_options)}


async def configure(*, report_id: str | None, enabled: bool) -> dict:
    def save():
        store = _store()
        with store.exclusive():
            if report_id is not None:
                source, artifact = _source(report_id)
                config = make_configuration(
                    source, artifact, report_id=report_id, audit_path=data_audit_ledger_path()
                )
            else:
                config = store.configuration()
                if config is None:
                    raise DailySimulationError("请先选择一个回测结果")
            config = {**config, "enabled": enabled}
            store.append("CONFIGURED", config["tracking_id"], "", config)
        return _summary()

    return await asyncio.to_thread(save)


async def run(*, idempotency_key: str, manual: bool = True):
    global _active_job_id, _active_job_scope
    if _active_job_id:
        active = await jobs.get_job(_active_job_id)
        if active and not active.terminal:
            return active
    config = await asyncio.to_thread(lambda: _store().configuration())
    if config is None or not config["enabled"]:
        raise DailySimulationError("请先启用每日跟踪")
    payload = {
        "tracking_id": config["tracking_id"],
        "date": now_market().date().isoformat(),
        "manual": manual,
    }
    try:
        environment = _process_environment()
    except ValueError as exc:
        _store().append(
            "BLOCKED",
            config["tracking_id"],
            payload["date"],
            {"status": "BLOCKED", "message": str(exc)},
        )
        raise DailySimulationError(str(exc)) from None
    argv = [
        str(Path(sys.executable).resolve()),
        "-B",
        "-m",
        "cli.daily",
        "--store",
        str(DAILY_STORE_PATH),
        "--data-audit-ledger",
        str(data_audit_ledger_path()),
    ]
    if manual:
        argv.append("--manual")
    argv.extend(["--tracking-id", config["tracking_id"]])
    spec = TerminableProcessSpec(
        argv=tuple(argv),
        cwd=PROJECT_ROOT.resolve(),
        termination_grace_seconds=10,
        max_output_bytes=2 * 1024 * 1024,
        environment=environment,
    )
    job = await run_subprocess_as_job(
        "daily.paper",
        spec,
        idempotency_key=idempotency_key,
        request_hash=jobs.canonical_job_request_hash("daily.paper", payload),
    )
    _active_job_id = job.job_id
    _active_job_scope = (config["tracking_id"], payload["date"])
    return job


async def scheduler():
    """Wake locally; calendar and immutable history decide whether work is due."""
    from loguru import logger

    from src.utils.redaction import redact_secrets

    while True:
        try:
            if DAILY_STORE_PATH.exists() and now_market().time() >= RUN_TIME:
                state = await summary()
                config = state["configuration"]
                if (
                    config
                    and config["enabled"]
                    and (
                        state["status"] in {"WAITING", "RUNNING"}
                        or (state["status"] == "INTERRUPTED" and _active_job_id is None)
                    )
                ):
                    await run(
                        idempotency_key=f"daily:{config['tracking_id']}:{state['today']}:{_scheduler_instance}",
                        manual=False,
                    )
        except Exception as exc:  # noqa: BLE001 - keep scheduler alive after a redacted failure
            logger.error("每日模拟盘调度失败: {}", redact_secrets(exc))
        await asyncio.sleep(30)


async def stop_scheduler(task):
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
