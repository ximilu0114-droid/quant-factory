"""Execute one predeclared DEV screen; this script cannot promote or read Locked data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loguru import logger

from scripts.live_api_audit import _OneRequestClient, _safe_json
from src.backtest.corporate_action_events import FreshAccountCorporateActionInitialization
from src.backtest.costs import CostConfig
from src.backtest.runner import DailyBacktestRunner
from src.data_access import DateWindow, open_runtime_dev_session
from src.data_layer.benchmark import load_sealed_benchmark_series
from src.data_layer.corporate_action_corrections import load_reviewed_corporate_corrections
from src.data_layer.corporate_action_readiness import prepare_dev_corporate_actions
from src.data_layer.corporate_action_references import load_reviewed_corporate_references
from src.data_layer.index_universe import load_point_in_time_index_universe
from src.evaluation.strategy_summary import render_strategy_brief, summarize_strategy_ledger
from src.experiments import ExperimentRegistry
from src.optimization.m6 import build_artifact_candidates
from src.optimization.orchestrator import (
    CandidateEvaluation,
    MetricConstraint,
    MetricObjective,
    OptimizationBudget,
    OptimizationRunContract,
    optimization_result_from_dict,
    run_bounded_optimization,
)
from src.optimization.param_opt import BacktestContext
from src.research_protocol.runtime import authorize_run
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.artifact import strategy_artifact_from_dict
from src.strategy_factory.generator import generate_strategy, save_strategy_artifact
from src.strategy_factory.llm_client import create_client
from src.strategy_factory.strict_runtime import StrictRuntimePolicy
from src.utils.redaction import redact_secrets


def _record_stage_failure(
    error: BaseException, *, output: Path, candidate_id: str, stage: str
) -> None:
    """Best-effort local detail; the orchestrator retains the original error and claim."""
    try:
        BaseException.__getattribute__(error, "__dict__")["evaluation_stage"] = stage
    except BaseException:  # noqa: BLE001, S110 - metadata must preserve the execution exception
        pass
    try:
        _safe_json(
            output,
            {
                "candidate_id": candidate_id,
                "stage": stage,
                "error_type": type(error).__name__,
                "reason": redact_secrets(error),
                "performance_available": False,
                "trial_claim_retained": True,
            },
        )
    except BaseException:  # noqa: BLE001, S110 - the orchestrator records the original failure
        # Broken exception text or disk errors cannot replace the execution error.
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    args.output_root.mkdir(parents=True, exist_ok=False)
    logger.remove()
    _safe_json(args.output_root / "plan.json", plan)
    code_inventory = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in ("src", "cli", "scripts")
        for path in sorted((ROOT / directory).rglob("*.py"))
    }
    _safe_json(args.output_root / "code-inventory.json", code_inventory)
    code_inventory_hash = hashlib.sha256(
        (args.output_root / "code-inventory.json").read_bytes()
    ).hexdigest()
    _safe_json(
        args.output_root / "started.json",
        {
            "plan_hash": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
            "source_script_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "code_inventory_sha256": code_inventory_hash,
            "research_ready": False,
            "locked_oos_executed": False,
        },
    )
    blockers = (
        "行情源历史可见性及完整性尚未认证。",
        "本次使用 DEV 数据作有限开发比较，未执行独立 Locked 测试。",
        "未通过正式 M7；本次筛选结果不能作为合格策略交付。",
        "现金分红按明确的提供商字段情景记账，未建模个人账户卖出时的递延红利税。",
    )
    try:
        authorization = authorize_run(
            mode="demo",
            purpose="optimize",
            start=plan["train_start"],
            end=plan["valid_end"],
        )
        session = open_runtime_dev_session(
            authorization,
            start=plan["history_start"],
            end=plan["valid_end"],
            actor="bounded_strategy_screen",
            snapshot_id=plan["snapshot_id"],
            snapshot_store_dir=ROOT / "data/snapshots/dev",
            audit_path=ROOT / plan["data_audit_ledger"],
        )
        pit = load_point_in_time_index_universe(session, plan["benchmark_index"])
        pool = sorted(pit.members_between(plan["train_start"], plan["valid_end"]))
        reviewed_references = tuple(
            reference
            for source in plan.get("notice_reference_sources", [])
            for reference in load_reviewed_corporate_references(**source)
        )
        reviewed_corrections = tuple(
            correction
            for directory in plan.get("notice_correction_directories", [])
            for correction in load_reviewed_corporate_corrections(directory)
        )
        corporate_actions = prepare_dev_corporate_actions(
            session,
            window=DateWindow(plan["train_start"], plan["valid_end"]),
            index_code=plan["benchmark_index"],
            cash_policy=plan.get("corporate_action_scenario", "UNRESOLVED"),
            reviewed_references=reviewed_references,
            reviewed_corrections=reviewed_corrections,
            account_class=plan.get("account_class"),
        )
        _safe_json(
            args.output_root / "corporate-action-preflight.json", corporate_actions.to_dict()
        )
        instructions = corporate_actions.require_complete_instructions()
        preparation_payload = corporate_actions.to_dict()
        preparation_binding = {
            "report_hash": preparation_payload["report_hash"],
            "schedule_hash": preparation_payload["schedule_hash"],
            "evidence_file_sha256": hashlib.sha256(
                (args.output_root / "corporate-action-preflight.json").read_bytes()
            ).hexdigest(),
        }
        costs = CostConfig(**plan["cost_config"])
        context = BacktestContext(
            pool=pool,
            start=plan["train_start"],
            end=plan["valid_end"],
            warmup_days=plan["warmup_calendar_days"],
            cost_cfg=costs,
            data_session=session,
            point_in_time_universe=pit,
            train_end=plan["train_end"],
            valid_end=plan["valid_end"],
            signal_price="adjusted",
            corporate_actions="strict",
            unknown_st_policy="block",
            max_stale_mark_sessions=plan["max_stale_mark_sessions"],
            init_cash=plan["initial_cash"],
        )
        benchmark = load_sealed_benchmark_series(session, plan["benchmark_index"])
        artifacts = []
        generation = []
        frozen_inputs = plan.get("frozen_failed_screen")
        authored_inputs = plan.get("authored_artifacts")
        if authored_inputs is not None:
            from src.strategy_factory.authored import authored_catalogue

            artifacts = list(authored_catalogue(plan))
            generation = [
                {
                    "status": "PREDECLARED_AUTHORED_ARTIFACT",
                    "artifact_hash": item.artifact_hash,
                    "new_llm_requests": 0,
                    "validation_previously_observed": True,
                }
                for item in artifacts
            ]
            _safe_json(args.output_root / "authored-catalogue.json", generation)
            for index, artifact in enumerate(artifacts):
                _safe_json(
                    args.output_root / f"generation-{index}-artifact.json", artifact.to_dict()
                )
        if frozen_inputs:
            prior = Path(frozen_inputs).resolve(strict=True)
            previous = optimization_result_from_dict(
                json.loads((prior / "optimization.json").read_text())
            ).to_dict()
            original_plan = json.loads((prior / "plan.json").read_text())
            if original_plan != previous["run_contract"]["strategy_family"]["plan"]:
                raise RuntimeError("original plan differs from the authenticated failed result")
            if previous["result_hash"] != plan.get("original_optimization_result_hash") or previous[
                "family_id"
            ] != plan.get("original_optimization_family_id"):
                raise RuntimeError("fixed repair replay differs from the pinned original result")
            if any(plan.get(key) != value for key, value in original_plan.items()):
                raise RuntimeError("fixed repair replay must retain every original plan value")
            artifacts = [
                strategy_artifact_from_dict(json.loads(path.read_text()))
                for path in sorted(prior.glob("generation-*-artifact.json"))
            ]
            rebuilt = build_artifact_candidates(artifacts)
            if len(rebuilt) != plan["budget"]["max_candidates"] or {
                item.candidate.candidate_id for item in rebuilt
            } != {
                item["candidate_id"] for item in previous["outcomes"] if item["status"] == "error"
            }:
                raise RuntimeError("fixed repair replay must use the exact failed catalogue")
            generation = [
                {
                    "status": "FROZEN_ORIGINAL_ARTIFACT_REPLAY",
                    "artifact_hash": item.artifact_hash,
                    "original_family_id": previous["family_id"],
                    "original_result_hash": previous["result_hash"],
                    "new_llm_requests": 0,
                }
                for item in artifacts
            ]
            _safe_json(args.output_root / "frozen-catalogue.json", generation)
        for index, prompt in enumerate(
            () if frozen_inputs or authored_inputs else plan["generation_prompts"]
        ):
            _safe_json(args.output_root / f"generation-{index}-started.json", {"prompt": prompt})
            real_client = create_client("minimax")
            endpoint = urlparse(real_client.base_url)
            if endpoint.scheme != "https" or endpoint.hostname not in {
                "api.minimaxi.com",
                "api.minimax.cn",
            }:
                raise RuntimeError("MiniMax endpoint is outside the official HTTPS hosts")
            client = _OneRequestClient(real_client)
            try:
                produced = generate_strategy(
                    prompt, form="expr", backend="minimax", top_n=10, client=client
                )
                if produced.artifact is None or not produced.validation.ok:
                    raise RuntimeError(produced.error or "artifact validation failed")
                artifact = produced.artifact
                _safe_json(
                    args.output_root / f"generation-{index}-artifact.json", artifact.to_dict()
                )
                save_strategy_artifact(produced, args.output_root / "artifacts")
                artifacts.append(artifact)
                item = {
                    "status": "VALIDATED",
                    "artifact_hash": artifact.artifact_hash,
                    **client.response_summary,
                }
            except Exception as exc:  # noqa: BLE001
                # Retain every provider failure after credential redaction.
                item = {
                    "status": "FAILED",
                    "reason": redact_secrets(exc),
                    **client.response_summary,
                }
            generation.append(item)
            _safe_json(args.output_root / f"generation-{index}-terminal.json", item)
        definitions = build_artifact_candidates(artifacts)
        if not definitions:
            raise RuntimeError("no valid generated candidates")
        contract = OptimizationRunContract(
            train_window=DateWindow(plan["train_start"], plan["train_end"]),
            validation_window=DateWindow(plan["valid_start"], plan["valid_end"]),
            cost_config=asdict(costs),
            benchmark=benchmark.optimization_identity(),
            strategy_family={
                "name": "predeclared_delegated_dev_screen",
                "plan": plan,
                "generation": generation,
                "universe": pit.diagnostics(),
                "corporate_action_preparation": preparation_binding,
                "code_inventory_sha256": code_inventory_hash,
            },
            seed=0,
        )
        by_candidate = {
            entry.candidate.candidate_id: artifact
            for entry, artifact in zip(definitions, artifacts, strict=True)
        }
        runtime = StrictRuntimePolicy(**plan["runtime_policy"])

        def evaluate(request):
            reports = {}
            for stage, window in (
                ("train", contract.train_window),
                ("validation", contract.validation_window),
            ):
                artifact = by_candidate[request.candidate.candidate_id]
                strategy = instantiate_strategy_artifact(
                    artifact, strict_runtime_policy=runtime, state_contract="STATELESS_VERIFIED"
                )
                runner = DailyBacktestRunner(
                    exchange=context.exchange,
                    strategy=strategy,
                    init_cash=context.init_cash,
                    cost_cfg=costs,
                    start_date=window.start.isoformat(),
                    end_date=window.end.isoformat(),
                    use_adjusted_signal_prices=True,
                    corporate_action_mode="explicit",
                    explicit_corporate_actions=instructions,
                    dev_factor_revisions=corporate_actions.revisions,
                    dev_suspended_action_references=corporate_actions.suspended_references,
                    explicit_account_initialization=FreshAccountCorporateActionInitialization(
                        account_start=window.start,
                        initial_cash=context.init_cash,
                        corporate_action_schedule_hash=corporate_actions.to_dict()["schedule_hash"],
                    ),
                    max_stale_mark_sessions=context.max_stale_mark_sessions,
                    point_in_time_universe=pit,
                )
                prefix = f"{request.candidate.candidate_id}-{stage}"
                try:
                    result = runner.run()
                except BaseException as exc:
                    _record_stage_failure(
                        exc,
                        output=args.output_root / f"{prefix}-failure.json",
                        candidate_id=request.candidate.candidate_id,
                        stage=stage,
                    )
                    raise
                _safe_json(args.output_root / f"{prefix}-ledger.json", result.ledger_payload)
                summary = summarize_strategy_ledger(
                    result.ledger_payload,
                    expected_ledger_hash=result.ledger_hash,
                    strategy_name=artifact.code,
                    blockers=blockers,
                )
                _safe_json(args.output_root / f"{prefix}-brief.json", summary)
                (args.output_root / f"{prefix}-brief.md").write_text(render_strategy_brief(summary))
                reports[stage] = {
                    key: summary[key]
                    for key in (
                        "net_total_return",
                        "daily_win_rate",
                        "max_drawdown",
                        "filled_orders",
                    )
                }
            return CandidateEvaluation(reports["train"], reports["validation"])

        outcome = run_bounded_optimization(
            candidates=[entry.candidate for entry in definitions],
            evaluator=evaluate,
            data_session=session,
            run_contract=contract,
            objective=MetricObjective("net_total_return", "maximize"),
            constraints=tuple(MetricConstraint(**item) for item in plan["constraints"]),
            parameter_relations=(),
            budget=OptimizationBudget(**plan["budget"]),
            experiment_registry=ExperimentRegistry(ROOT / "data/experiments/registry.sqlite3"),
        )
        _safe_json(args.output_root / "optimization.json", outcome.to_dict())
        report = {
            "status": outcome.status.value,
            "recommended_development_candidate": outcome.recommended_candidate_id,
            "family_id": outcome.family_id,
            "research_ready": False,
            "promotion_allowed": False,
            "blockers": list(blockers),
            "generation": generation,
            "attempts": [item.to_dict() for item in outcome.outcomes],
        }
        _safe_json(args.output_root / "result.json", report)
        (args.output_root / "result.md").write_text(
            "本次有限策略比较已结束。\n\n"
            + (
                "有开发候选通过预定筛选，仍未取得正式研究资格。"
                if outcome.recommended_candidate_id
                else "没有候选完整通过本次预定筛选；保留全部失败记录，不降低门槛重试。"
            )
            + "\n\n"
            + "\n".join(f"- {reason}" for reason in blockers)
            + "\n"
        )
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "attempts": len(outcome.outcomes),
                    "research_ready": False,
                },
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        # Operator boundary records all failures without credential text.
        report = {
            "status": "BLOCKED",
            "reason": redact_secrets(exc),
            "research_ready": False,
            "promotion_allowed": False,
            "blockers": list(blockers),
        }
        _safe_json(args.output_root / "result.json", report)
        (args.output_root / "result.md").write_text(
            "本次运行阻断，未产出可交付策略。\n\n" + report["reason"] + "\n"
        )
        print(json.dumps(report, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
