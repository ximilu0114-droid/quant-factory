"""Replay existing failed DEV inputs for diagnosis; no generation, selection or promotion."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loguru import logger

from scripts.live_api_audit import _safe_json
from src.backtest.costs import CostConfig
from src.backtest.runner import DailyBacktestRunner
from src.data_access import open_runtime_dev_session
from src.data_layer.index_universe import load_point_in_time_index_universe
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.optimization.m6 import build_artifact_candidates
from src.optimization.param_opt import BacktestContext
from src.research_protocol.runtime import authorize_run
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.artifact import strategy_artifact_from_dict
from src.strategy_factory.strict_runtime import StrictRuntimePolicy
from src.utils.redaction import redact_secrets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-screen", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    prior = args.prior_screen.resolve(strict=True)
    plan = json.loads((prior / "plan.json").read_text())
    outcome = json.loads((prior / "optimization.json").read_text())
    candidates = [
        strategy_artifact_from_dict(json.loads(path.read_text()))
        for path in sorted(prior.glob("generation-*-artifact.json"))
    ]
    definitions = build_artifact_candidates(candidates)
    if (
        not candidates
        or len(candidates) > 2
        or {item.candidate.candidate_id for item in definitions}
        != {item["candidate_id"] for item in outcome["outcomes"] if item["status"] == "error"}
    ):
        raise ValueError("diagnosis requires exactly the original failed candidate identities")
    args.output_root.mkdir(parents=True, exist_ok=False)
    logger.remove()
    authorization = authorize_run(
        mode="demo", purpose="backtest", start=plan["train_start"], end=plan["train_end"]
    )
    session = open_runtime_dev_session(
        authorization,
        start=plan["history_start"],
        end=plan["train_end"],
        actor="fixed_failed_candidate_diagnosis",
        snapshot_id=plan["snapshot_id"],
        snapshot_store_dir=ROOT / "data/snapshots/dev",
        audit_path=ROOT / plan["data_audit_ledger"],
    )
    pit = load_point_in_time_index_universe(session, plan["benchmark_index"])
    # The original pool is recovered from the original definition only through
    # a sealed DEV session. Warmup/validation rows are never used for selection.
    pool = sorted(pit.members_between(plan["train_start"], plan["train_end"]))
    costs = CostConfig(**plan["cost_config"])
    context = BacktestContext(
        pool=pool,
        start=plan["train_start"],
        end=plan["train_end"],
        warmup_days=plan["warmup_calendar_days"],
        cost_cfg=costs,
        data_session=session,
        point_in_time_universe=pit,
        train_end=plan["train_end"],
        valid_end=plan["train_end"],
        signal_price="adjusted",
        corporate_actions="strict",
        unknown_st_policy="block",
        max_stale_mark_sessions=plan["max_stale_mark_sessions"],
        init_cash=plan["initial_cash"],
    )
    registry = ExperimentRegistry(ROOT / "data/experiments/registry.sqlite3")
    definition = {
        "schema_version": "quantfactory.fixed-failure-diagnosis.v1",
        "original_family_id": outcome["family_id"],
        "original_result_hash": outcome["result_hash"],
        "original_plan_hash": hashlib.sha256((prior / "plan.json").read_bytes()).hexdigest(),
        "artifacts": [item.to_dict() for item in candidates],
        "train_window": outcome["run_contract"]["train_window"],
        "maximum_diagnostic_executions": len(candidates),
        "research_ready": False,
        "performance_selection": False,
        "original_trial_budget_unchanged": True,
        "current_script_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "diagnostic_scope": "ORIGINAL_TRAIN_ONLY_NO_VALIDATION_OR_METRICS",
    }
    family = registry.register_family(
        context=session.context,
        experiment_type="fixed_failed_candidate_diagnosis",
        definition=definition,
    )
    _safe_json(args.output_root / "declared.json", {**definition, "family_id": family.family_id})
    records = []
    runtime = StrictRuntimePolicy(**plan["runtime_policy"])
    for index, (artifact, candidate) in enumerate(zip(candidates, definitions, strict=True)):
        claim = registry.claim_attempt(
            context=session.context,
            family_id=family.family_id,
            attempt_number=index,
            stage="failure_diagnosis",
            payload={"candidate_id": candidate.candidate.candidate_id},
            max_family_size=len(candidates),
        )
        record = {
            "candidate_id": candidate.candidate.candidate_id,
            "artifact_hash": artifact.artifact_hash,
            "claim_event_hash": claim.event_hash,
            "stage": "train",
            "performance_available": False,
            "research_ready": False,
        }
        try:
            strategy = instantiate_strategy_artifact(
                artifact, strict_runtime_policy=runtime, state_contract="STATELESS_VERIFIED"
            )
            runner = DailyBacktestRunner(
                exchange=context.exchange,
                strategy=strategy,
                init_cash=context.init_cash,
                cost_cfg=costs,
                start_date=plan["train_start"],
                end_date=plan["train_end"],
                use_adjusted_signal_prices=True,
                corporate_action_mode="strict",
                max_stale_mark_sessions=context.max_stale_mark_sessions,
                point_in_time_universe=pit,
            )
            runner.run()
        except Exception as exc:  # noqa: BLE001
            record.update(
                status="FAILURE_REPRODUCED",
                error_type=type(exc).__name__,
                reason=redact_secrets(exc),
                traceback=redact_secrets(traceback.format_exc()),
            )
            status = ExperimentStatus.ERROR
        else:
            record.update(status="FAILURE_NOT_REPRODUCED")
            status = ExperimentStatus.SUCCESS
        _safe_json(args.output_root / f"candidate-{index}.json", record)
        terminal = registry.record_attempt(
            context=session.context,
            family_id=family.family_id,
            attempt_number=index,
            stage="failure_diagnosis",
            status=status,
            payload=record,
        )
        record["terminal_event_hash"] = terminal.event_hash
        records.append(record)
        print(json.dumps({k: v for k, v in record.items() if k != "traceback"}, ensure_ascii=False))
    _safe_json(args.output_root / "result.json", {"diagnoses": records, **definition})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
