"""Idea -> strict daily replay -> bounded training-only AI iteration.

The compact UI supplies no credentials, paths, certificates, or research grants.
Every run pins its scenario before generation and records failed attempts too.
The final development check is descriptive and never enters an AI prompt.
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from src.backtest.core_contract import CORE_EXECUTION_CONTRACT
from src.data_access import AuditLedger, DateWindow, open_runtime_dev_session
from src.data_access.snapshot import _read_manifest
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.optimization.studio_analysis import analyze_training, require_parameter_only
from src.research_protocol import RunPurpose, authorize_run
from src.research_protocol.operator_io import read_operator_json
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.generator import generate_strategy, save_strategy_artifact
from src.utils.paths import (
    DATA_DIR,
    DEV_SNAPSHOTS_DIR,
    EXPERIMENT_REGISTRY_PATH,
    LOGS_DIR,
    REPORTS_DIR,
)
from src.utils.redaction import redact_secrets
from src.web import jobs
from src.web.runtime_config import data_audit_ledger_path
from src.web.services import backtest, settings, studio_activity, studio_library
from src.web.services.optimize import _load_generated_artifact

SCHEMA = "quantfactory.studio.v1"
AUTO_IDEA = "设计一个逻辑简洁、适合 A 股日频交易的策略，说明信号逻辑，避免复杂参数和过度交易。"
PROFILE_PATH = DATA_DIR / "web" / "studio-data-profile.json"


def _profile() -> dict:
    return (
        read_operator_json(PROFILE_PATH, label="studio data profile")
        if PROFILE_PATH.exists()
        else {}
    )


def _prepare_actions(session, scenario):
    from src.data_layer.corporate_action_corrections import load_reviewed_corporate_corrections
    from src.data_layer.corporate_action_readiness import prepare_dev_corporate_actions
    from src.data_layer.corporate_action_references import load_reviewed_corporate_references

    references = tuple(
        reference
        for source in scenario.get("notice_reference_sources", [])
        for reference in load_reviewed_corporate_references(**source)
    )
    corrections = tuple(
        correction
        for directory in scenario.get("notice_correction_directories", [])
        for correction in load_reviewed_corporate_corrections(directory)
    )
    result = prepare_dev_corporate_actions(
        session,
        window=DateWindow(scenario["start"], scenario["end"]),
        index_code=scenario.get("index_universe", "000300.SH"),
        cash_policy="DEV_PROVIDER_REPORTED_NET",
        reviewed_references=references,
        reviewed_corrections=corrections,
        account_class="DEV_RETAIL_PUBLIC_MARKET_NATURAL_PERSON",
    )
    result.require_complete_instructions()
    return result


@lru_cache(maxsize=32)
def _snapshot_metadata(path: Path, identity: tuple) -> dict:
    # Metadata discovery may handle the same bounded manifests as the execution loader.
    # Cached display metadata is never a read permit; run() opens the full snapshot again.
    manifest = _read_manifest(path)
    return {
        "snapshot_id": manifest.snapshot_id,
        "manifest_hash": manifest.manifest_hash,
        "coverage": manifest.coverage.to_dict(),
        "created_at": manifest.created_at.isoformat(),
    }


def _scenario(start: str | None = None, end: str | None = None) -> dict:
    """Discover an original publication ledger; actual opening rechecks all bytes."""
    ledgers = [data_audit_ledger_path(), *sorted(LOGS_DIR.glob("data_access*.sqlite3"))]
    available = []
    for ledger in dict.fromkeys(ledgers):
        if not ledger.is_file() or ledger.is_symlink():
            continue
        try:
            ids = AuditLedger(ledger).published_snapshot_ids()
            for snapshot_id in sorted(ids):
                path = DEV_SNAPSHOTS_DIR / snapshot_id / "manifest.json"
                if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                    continue
                metadata = path.stat()
                item = _snapshot_metadata(
                    path, (metadata.st_ino, metadata.st_mtime_ns, metadata.st_size)
                )
                available.append((item, ledger))
        except (OSError, ValueError, RuntimeError):
            continue
    profile = _profile()
    # Names are discovery hints only. The sealed lifecycle and complete market
    # request coverage are reverified before strategy execution.
    available = [
        (item, ledger)
        for item, ledger in available
        if item["snapshot_id"].startswith("studio-market-")
        or item["snapshot_id"] == profile.get("all_market_snapshot")
    ]
    requested = DateWindow(start or "2024-01-01", end or "2026-01-31")
    required_start = (requested.start - timedelta(days=365)).isoformat()
    available = [
        (item, ledger)
        for item, ledger in available
        if item["coverage"]["start"] <= required_start
        and item["coverage"]["end"] >= str(requested.end)
    ]
    if not available:
        raise ValueError(
            "所选日期的全市场数据尚未准备完成，请在“数据”页查看整理进度；不会用沪深300子集替代全市场。"
        )
    # Prefer the greatest market coverage, independently of any strategy returns.
    available.sort(
        key=lambda pair: (pair[0]["coverage"]["end"], pair[0]["created_at"]), reverse=True
    )
    item, ledger = available[0]
    start, end = requested.start, requested.end
    train_end = start + timedelta(days=int((end - start).days * 0.75))
    return {
        "data_snapshot": item["snapshot_id"],
        "manifest_hash": item["manifest_hash"],
        "audit_path": str(ledger),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "train_end": train_end.isoformat(),
        "validation_start": (train_end + timedelta(days=1)).isoformat(),
        "cash": 1_000_000.0,
        "index_universe": None,
        "universe_mode": "all_a_share",
        "coverage": item["coverage"],
        "execution_contract_hash": CORE_EXECUTION_CONTRACT.contract_hash,
        "notice_reference_sources": profile.get("notice_reference_sources", []),
        "notice_correction_directories": profile.get("notice_correction_directories", []),
        "corporate_action_scenario": "DEV_PROVIDER_REPORTED_NET",
    }


def _backend() -> str:
    configured = settings._env_status()
    preferred = settings._read_settings().get("preferred_llm_backend")
    order = [preferred, "minimax", "openai", "anthropic", "deepseek", "qwen"]
    for backend in order:
        if backend and backend != "mock" and configured.get(f"{backend.upper()}_API_KEY"):
            return str(backend)
    raise ValueError("AI 暂时不可用，请在设置中配置模型密钥。")


def _validation_exposed(scenario: dict) -> bool:
    """Changing the source job must not reopen already displayed development scores."""
    wanted_start, wanted_end = scenario["validation_start"], scenario["end"]
    for item in jobs.list_jobs():
        if item["name"] != "studio" or item["status"] != "done":
            continue
        history = jobs.get_job_history(item["job_id"])
        result = (history or {}).get("job", {}).get("result", {})
        previous = result.get("scenario", {})
        replays = [result.get("validation"), result.get("backtest")]
        replays += [row.get("backtest") for row in result.get("rounds", [])]
        for replay in replays:
            if not replay:
                continue
            metrics = replay.get("metrics", {})
            first = str(metrics.get("start_date") or previous.get("start", ""))[:10]
            last = str(metrics.get("end_date") or previous.get("end", ""))[:10]
            if first and last and first <= wanted_end and last >= wanted_start:
                return True
    return False


def prepare(
    idea: str,
    rounds: int,
    source_job_id: str | None,
    optimization_mode: str = "auto",
    strategy_name: str = "",
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """Freeze server-selected inputs before registering the durable job."""
    source = None
    if source_job_id:
        history = jobs.get_job_history(source_job_id)
        record = (history or {}).get("job", {})
        source = record.get("result", {})
        if record.get("status") != "done" or source.get("schema_version") != SCHEMA:
            raise ValueError("请先完成一次策略回测，再开始优化。")
    if start is not None or end is not None:
        scenario = _scenario(start, end)
    elif source:
        scenario = _scenario(source["scenario"]["start"], source["scenario"]["end"])
    else:
        scenario = _scenario()
    if (
        rounds
        and (date.fromisoformat(scenario["end"]) - date.fromisoformat(scenario["start"])).days < 120
    ):
        raise ValueError("优化至少需要120个日历日；较短时段请使用单独回测。")
    if scenario["execution_contract_hash"] != CORE_EXECUTION_CONTRACT.contract_hash:
        raise ValueError("回测设置已经更新，请重新生成策略。")
    return {
        "idea": source["idea"] if source else idea.strip() or AUTO_IDEA,
        "rounds": rounds,
        "source_job_id": source_job_id,
        "source_artifact_hash": source["artifact_hash"] if source else None,
        "scenario": scenario,
        "backend": "NO_GENERATION" if source and rounds == 0 else _backend(),
        "replay_full_period": rounds == 0,
        "strategy_name": (
            (source.get("strategy_name") or source["idea"][:28])
            if source
            else strategy_name.strip() or idea.strip()[:28] or "AI 自动策略"
        ),
        "strategy_id": studio_library.identity(source) if source else None,
        "optimization_mode": optimization_mode,
        "validation_disabled": bool(source and source.get("optimization_completed"))
        or _validation_exposed(scenario),
    }


async def options() -> dict:
    try:
        scenario, backend = await asyncio.to_thread(lambda: (_scenario(), _backend()))
        return {
            "ready": True,
            "backend": backend,
            "period": f"{scenario['start']} — {scenario['end']}",
            "universe": "全市场 A 股（沪、深、北；按历史上市/退市日期）",
            "start": scenario["start"],
            "end": scenario["end"],
            "data_ready": True,
            "message": "历史行情已就绪",
        }
    except Exception:  # noqa: BLE001 - do not surface infrastructure paths in the simple UI
        return {
            "ready": False,
            "data_ready": False,
            "start": "2024-01-01",
            "end": "2026-01-31",
            "universe": "全市场 A 股（沪、深、北；按历史上市/退市日期）",
            "message": "全市场数据准备中；可以先查看已有策略代码和报告，在数据页查看整理进度。",
        }


def prepare_validation_retry(source_job_id: str) -> dict:
    """Retry only a failed DEV replay, with the winner and all prior trials fixed."""
    history = jobs.get_job_history(source_job_id)
    job = (history or {}).get("job", {})
    frozen = job.get("result", {})
    if (
        job.get("status") != "done"
        or frozen.get("schema_version") != SCHEMA
        or not frozen.get("optimization_completed")
        or not frozen.get("validation_error")
        or frozen.get("validation") is not None
    ):
        raise ValueError("只有未完成的保留时段检查可以重试，已产生的成绩不能重跑。")
    return {
        "idea": frozen["idea"],
        "rounds": len(frozen["rounds"]) - 1,
        "scenario": frozen["scenario"],
        "source_job_id": source_job_id,
        "source_artifact_hash": frozen["artifact_hash"],
        "backend": "NO_GENERATION",
        "frozen_result": frozen,
        "strategy_id": studio_library.identity(frozen),
        "strategy_name": frozen.get("strategy_name") or frozen["idea"][:28],
    }


async def check_data(job: jobs.Job) -> dict:
    scenario = await asyncio.to_thread(_scenario)
    authorization = authorize_run(
        mode="demo",
        purpose=RunPurpose.BACKTEST,
        research_capable=False,
        start=scenario["start"],
        end=scenario["end"],
    )
    await job.send_progress(0, 1, label="检查历史行情")
    session = await asyncio.to_thread(
        open_runtime_dev_session,
        authorization,
        start=(date.fromisoformat(scenario["start"]) - timedelta(days=365)).isoformat(),
        end=scenario["end"],
        actor="web.studio.data_check",
        snapshot_id=scenario["data_snapshot"],
        audit_path=scenario["audit_path"],
    )
    await asyncio.to_thread(
        backtest.resolve_run_universe,
        data_session=session,
        start=scenario["start"],
        end=scenario["end"],
        index_universe=scenario["index_universe"],
        all_market=scenario.get("universe_mode") == "all_a_share",
    )
    await asyncio.to_thread(_prepare_actions, session, scenario)
    return {"message": "历史行情检查完成，可以开始生成和回测。", "research_ready": False}


def _prompt(idea: str, best: dict | None, analysis: dict | None = None, mode: str = "auto") -> str:
    if best is None:
        return idea
    artifact = _load_generated_artifact(best["artifact_hash"])
    return (
        f"原始思路：{idea}\n仅根据以下训练期回测改进策略，保持逻辑简洁；"
        "不得硬编码日期、股票代码或历史答案。收益未改善也不要增加复杂条件。\n"
        f"当前代码：\n{artifact.code}\n"
        f"训练期指标：{json.dumps(best['backtest']['metrics'], ensure_ascii=False, allow_nan=False)}"
        f"\n归因和反方检验：{json.dumps(analysis or {}, ensure_ascii=False)}"
        f"\n优化方式：{mode}。执行 proposed_change 中的一项改动。"
        "parameters 模式只修改数值常量和调仓参数，保持代码结构；logic 模式改进信号逻辑。"
    )


async def run(job: jobs.Job, *, plan: dict) -> dict:
    scenario = plan["scenario"]
    frozen = plan.get("frozen_result")
    validate = bool(plan["rounds"]) and not plan.get("validation_disabled", False)
    steps = 3 if frozen else 4 + 3 * plan["rounds"] + int(validate)

    async def progress(current, label):
        await studio_activity.emit(job, current, steps, label)
        if job.is_cancelled():
            raise jobs.JobCancellationConfirmed

    authorization = authorize_run(
        mode="demo",
        purpose=RunPurpose.GENERATE,
        research_capable=False,
        start=scenario["start"],
        end=scenario["end"],
    )
    await progress(0, "正在准备历史行情")
    session = await asyncio.to_thread(
        open_runtime_dev_session,
        authorization,
        start=(date.fromisoformat(scenario["start"]) - timedelta(days=365)).isoformat(),
        end=scenario["end"],
        actor="web.studio",
        snapshot_id=scenario["data_snapshot"],
        audit_path=scenario["audit_path"],
    )
    if session.to_manifest_dict()["manifest_hash"] != scenario["manifest_hash"]:
        raise ValueError("历史行情发生变化，请重新开始。")
    await progress(1, "核对分红、送转和交易状态")
    prepared_actions = await asyncio.to_thread(_prepare_actions, session, scenario)
    registry = ExperimentRegistry(EXPERIMENT_REGISTRY_PATH)
    family = registry.register_family(
        context=session.context,
        experiment_type="studio",
        definition={
            "schema_version": SCHEMA,
            "job_id": job.job_id,
            "plan": plan,
            "objective": "training_total_return",
            "max_generation_calls_per_round": 2,
            "max_analysis_calls_per_round": 1,
        },
    )
    best = (
        {"artifact_hash": frozen["artifact_hash"], "backtest": frozen["backtest"]}
        if frozen
        else None
    )
    records = list(frozen["rounds"]) if frozen else []
    total = plan["rounds"] + 1

    async def replay(artifact, start, end):
        pool, _, universe = backtest.resolve_run_universe(
            data_session=session,
            start=scenario["start"],
            end=scenario["end"],
            index_universe=scenario["index_universe"],
            all_market=scenario.get("universe_mode") == "all_a_share",
        )
        result = await backtest._run_strategy_backtest(
            instantiate_strategy_artifact(artifact),
            pool,
            start,
            end,
            scenario["cash"],
            CORE_EXECUTION_CONTRACT.slippage_rate,
            data_session=session,
            point_in_time_universe=universe,
            strategy_name=f"generated_{artifact.artifact_hash[:12]}",
            strategy_display_name="AI 策略",
            strategy_artifact_hash=artifact.artifact_hash,
            strategy_params={"artifact_hash": artifact.artifact_hash},
            prepared_corporate_actions=prepared_actions,
            history_start_time=(
                date.fromisoformat(scenario["start"]) - timedelta(days=365)
            ).isoformat(),
        )
        if result.get("error"):
            raise ValueError(result["error"])
        result["metrics"] = {
            key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in result["metrics"].items()
        }
        return result

    for number in range(0 if frozen else total):
        if job.is_cancelled():
            raise jobs.JobCancellationConfirmed
        registry.claim_attempt(
            context=session.context,
            family_id=family.family_id,
            attempt_number=number,
            stage="candidate",
            max_family_size=total,
        )
        artifact = None
        generation_attempts = 0
        analysis = None
        mode = plan.get("optimization_mode", "auto")
        offset = 2 if number == 0 else 4 + 3 * (number - 1)
        try:
            if number > 0 and best is not None:
                await progress(offset, f"第 {number}/{plan['rounds']} 轮：AI 交叉归因与反方检验")
                analysis = await asyncio.to_thread(
                    analyze_training,
                    _load_generated_artifact(best["artifact_hash"]),
                    best["backtest"],
                    backend=plan["backend"],
                    mode=mode,
                )
            await progress(
                offset + int(number > 0),
                (
                    "读取已有策略"
                    if number == 0 and plan["source_artifact_hash"]
                    else (
                        "AI 生成策略"
                        if number == 0
                        else f"第 {number}/{plan['rounds']} 轮：根据归因修改参数或逻辑"
                    )
                ),
            )
            if number == 0 and plan["source_artifact_hash"]:
                artifact = _load_generated_artifact(plan["source_artifact_hash"])
            else:
                generated = await asyncio.to_thread(
                    generate_strategy,
                    _prompt(plan["idea"], best, analysis, mode),
                    form="func",
                    backend=plan["backend"],
                    top_n=20,
                )
                generation_attempts = getattr(generated, "attempts", 1)
                if generated.artifact is None or not generated.validation.ok:
                    raise ValueError(generated.error or "AI 生成的策略未通过检查")
                artifact = generated.artifact
                if best is not None and mode == "parameters":
                    require_parameter_only(
                        _load_generated_artifact(best["artifact_hash"]), artifact
                    )
                # The same code may recur with a different prompt; reuse only verified bytes.
                try:
                    existing = _load_generated_artifact(artifact.artifact_hash)
                except ValueError:
                    save_strategy_artifact(generated, REPORTS_DIR / "generate" / "artifacts")
                else:
                    if existing.to_dict() != artifact.to_dict():
                        raise ValueError("策略内容校验失败")
            await progress(
                offset + 1 + int(number > 0),
                (
                    "正在回测原始策略"
                    if number == 0
                    else f"第 {number}/{plan['rounds']} 轮：回测并比较"
                ),
            )
            training = await replay(
                artifact,
                scenario["start"],
                scenario["end"] if plan.get("replay_full_period") else scenario["train_end"],
            )
            score = float(training["metrics"]["total_return"])
            if not math.isfinite(score):
                raise ValueError("回测收益无效")
            record = {
                "round": number,
                "artifact_hash": artifact.artifact_hash,
                "backtest": training,
                "status": "completed",
                "generation_attempts": generation_attempts,
                "analysis": analysis,
            }
            if best is None or score > best["backtest"]["metrics"]["total_return"]:
                record["selected"] = True
                best = record
            else:
                record["selected"] = False
            registry.record_attempt(
                context=session.context,
                family_id=family.family_id,
                attempt_number=number,
                stage="result",
                status=ExperimentStatus.SUCCESS,
                payload=record,
            )
        except jobs.JobCancellationConfirmed:
            raise
        except Exception as exc:  # noqa: BLE001 - failures consume the fixed round too
            record = {
                "round": number,
                "status": "failed",
                "reason": redact_secrets(exc),
                "artifact_hash": artifact.artifact_hash if artifact is not None else None,
                "generation_attempts": generation_attempts,
                "analysis": analysis,
            }
            registry.record_attempt(
                context=session.context,
                family_id=family.family_id,
                attempt_number=number,
                stage="result",
                status=ExperimentStatus.ERROR,
                payload=record,
            )
        records.append(record)
        await progress(
            4 + 3 * number,
            f"第 {number} 轮："
            + (
                "回测完成" if record["status"] == "completed" else f"未通过检查：{record['reason']}"
            ),
        )
    if best is None:
        raise ValueError("本次生成的策略未能完成有效回测，请换一个思路再试。")
    if job.is_cancelled():
        raise jobs.JobCancellationConfirmed
    validation = None
    validation_error = None
    if plan["rounds"]:
        # Freeze winner BEFORE touching validation; never select a runner-up afterwards.
        registry.record_attempt(
            context=session.context,
            family_id=family.family_id,
            attempt_number=total,
            stage="selection",
            status=ExperimentStatus.FROZEN,
            payload={"artifact_hash": best["artifact_hash"], "feedback": "TRAIN_ONLY"},
        )
    if validate:
        await progress(steps - 1, "优化结束，检查保留时段表现")
        try:
            validation = await replay(
                _load_generated_artifact(best["artifact_hash"]),
                scenario["validation_start"],
                scenario["end"],
            )
        except Exception as exc:  # noqa: BLE001
            validation_error = redact_secrets(exc)
        registry.record_attempt(
            context=session.context,
            family_id=family.family_id,
            attempt_number=total,
            stage="validation",
            status=ExperimentStatus.ERROR if validation_error else ExperimentStatus.SUCCESS,
            payload={"result": validation, "error": validation_error},
        )
    await progress(
        steps, "运行完成" if not validation_error else "优化完成，保留时段检查失败，可重试"
    )
    return {
        "schema_version": SCHEMA,
        "idea": plan["idea"],
        "strategy_name": plan.get("strategy_name") or plan["idea"][:28],
        "strategy_id": plan.get("strategy_id") or job.job_id,
        "scenario": scenario,
        "artifact_hash": best["artifact_hash"],
        "backtest": best["backtest"],
        "baseline": records[0].get("backtest"),
        "validation": validation,
        "validation_error": validation_error,
        "optimization_completed": bool(plan["rounds"]),
        "replay_full_period": bool(plan.get("replay_full_period")),
        "optimization_mode": plan.get("optimization_mode", "auto"),
        "source_job_id": plan.get("source_job_id"),
        "validation_disabled": bool(plan.get("validation_disabled")),
        "rounds": records,
        "family_id": family.family_id,
        "research_ready": False,
        "credibility": "DEMO",
        "note": "历史回测；保留时段属于开发数据，不代表实盘或未见样本。",
    }
