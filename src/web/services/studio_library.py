"""Named strategy groups and three recent report references, without deleting trial evidence."""

from __future__ import annotations

import hashlib
import json
import sqlite3

from src.utils.paths import DATA_DIR
from src.web import jobs

LIBRARY_DB = DATA_DIR / "web" / "studio-library.sqlite3"


def identity(result: dict) -> str:
    if result.get("strategy_id"):
        return result["strategy_id"]
    rounds = result.get("rounds") or [{}]
    body = [rounds[0].get("artifact_hash", result.get("artifact_hash")), result.get("idea", "")]
    return hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()


def _names() -> dict:
    if not LIBRARY_DB.exists():
        return {}
    with sqlite3.connect(LIBRARY_DB) as db:
        return dict(db.execute("SELECT strategy_id, name FROM names"))


def rename(strategy_id: str, name: str) -> None:
    if not any(group["strategy_id"] == strategy_id for group in groups()):
        raise ValueError("策略不存在")
    LIBRARY_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(LIBRARY_DB) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS names (strategy_id TEXT PRIMARY KEY, name TEXT NOT NULL)"
        )
        db.execute("INSERT OR REPLACE INTO names VALUES (?, ?)", (strategy_id, name.strip()))


def groups(limit: int | None = 3) -> list[dict]:
    """Group immutable job results; failed attempts remain in the job/experiment ledgers."""
    names = _names()
    collected = {}
    for item in jobs.list_jobs():
        if item["name"] != "studio" or item["status"] != "done":
            continue
        history = jobs.get_job_history(item["job_id"])
        result = history["job"]["result"]
        if result.get("schema_version") != "quantfactory.studio.v1":
            continue
        strategy_id = identity(result)
        group = collected.setdefault(
            strategy_id,
            {
                "strategy_id": strategy_id,
                "name": result.get("strategy_name") or result.get("idea", "未命名策略")[:28],
                "idea": result.get("idea", ""),
                "reports": {},
                "latest_at": "",
                "job_ids": [],
                "job_id": item["job_id"],
            },
        )
        if item["finished_at"] >= group["latest_at"]:
            group["latest_at"] = item["finished_at"]
            group["job_id"] = item["job_id"]
            group["name"] = result.get("strategy_name") or group["name"]
        runs = [
            (
                row.get("backtest"),
                (
                    "完整区间回测"
                    if result.get("replay_full_period")
                    else f"训练 · 第 {row['round']} 轮"
                ),
                row.get("artifact_hash"),
            )
            for row in result.get("rounds", [])
        ]
        runs += [
            (result.get("backtest"), "策略回测", result.get("artifact_hash")),
            (result.get("validation"), "保留时段", result.get("artifact_hash")),
        ]
        for replay, label, artifact_hash in runs:
            if not replay or not replay.get("report_dir"):
                continue
            key = hashlib.sha256(replay["report_dir"].encode()).hexdigest()
            group["reports"].setdefault(
                key,
                {
                    "report_id": key,
                    "job_id": item["job_id"],
                    "label": label,
                    "run_id": replay["run_id"],
                    "metrics": replay["metrics"],
                    "report_dir": replay["report_dir"],
                    "scenario": result["scenario"],
                    "artifact_hash": artifact_hash,
                },
            )
        group["job_ids"].append(item["job_id"])
    output = []
    for group in collected.values():
        group["name"] = names.get(group["strategy_id"], group["name"])
        group["reports"] = sorted(
            group["reports"].values(), key=lambda r: r["run_id"], reverse=True
        )[:limit]
        output.append(group)
    return sorted(output, key=lambda group: group["latest_at"], reverse=True)


def prune_details() -> int:
    """Drop only regenerable HTML older than three reports, retaining accounting evidence."""
    from src.utils.paths import REPORTS_DIR
    from src.web.services._paths import resolve_descendant

    removed = 0
    all_groups = groups(limit=None)
    retained = {r["report_dir"] for group in all_groups for r in group["reports"][:3]}
    for group in all_groups:
        for report in group["reports"][3:]:
            directory = report["report_dir"]
            if directory in retained or not directory.startswith("backtest/"):
                continue
            page = resolve_descendant(REPORTS_DIR, directory + "/report.html")
            if page.is_file():
                page.unlink()
                removed += 1
    return removed


def public_groups() -> list[dict]:
    return [
        {
            **{key: value for key, value in group.items() if key != "reports"},
            "reports": [
                {
                    key: value
                    for key, value in report.items()
                    if key not in {"scenario", "report_dir"}
                }
                for report in group["reports"]
            ],
        }
        for group in groups()
    ]


def strategy_code(job_id: str, artifact_hash: str | None = None) -> dict:
    """Read verified source only for an artifact recorded by this Studio job."""
    import re

    from src.web.services.optimize import _load_generated_artifact

    if not re.fullmatch(r"[0-9a-f]{64}", job_id):
        raise ValueError("策略记录不存在")
    record = (jobs.get_job_history(job_id) or {}).get("job", {})
    result = record.get("result") or {}
    if record.get("name") != "studio" or result.get("schema_version") != "quantfactory.studio.v1":
        raise ValueError("策略代码尚未生成或记录不存在")
    allowed = {result.get("artifact_hash")} | {
        row.get("artifact_hash") for row in result.get("rounds", [])
    }
    selected = artifact_hash or result.get("artifact_hash")
    if not selected or selected not in allowed:
        raise ValueError("代码版本不属于此策略记录")
    artifact = _load_generated_artifact(selected)
    return {
        "artifact_hash": artifact.artifact_hash,
        "name": _names().get(identity(result), result.get("strategy_name") or "AI 策略"),
        "code": artifact.code,
        "form": artifact.form,
        "contract": artifact.to_dict()["contract"],
        "versions": [
            {"round": row["round"], "artifact_hash": row["artifact_hash"]}
            for row in result.get("rounds", [])
            if row.get("artifact_hash")
        ],
        "compatibility": "QuantFactory 策略接口；不能直接粘贴到 JoinQuant 运行。迁移需适配取数、下单、调仓时点和费用，并核对回测结果。",
    }
