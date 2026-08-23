"""Execute a self-contained M4 registry/nested-OOS/isolation engineering smoke."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_access import AuditDecision, AuditLedger, RunDataContext
from src.experiments import (
    ExperimentRegistry,
    TemporalStrategyContract,
    build_nested_walk_forward_schedule,
    build_prefreeze_isolation_proof,
    evaluate_m4_engineering_gate,
    evaluate_nested_walk_forward,
)


def run_smoke() -> dict[str, object]:
    protocol_hash = "a" * 64
    snapshot_id = "m4-engineering-smoke-snapshot"
    context = RunDataContext(
        run_id="m4-engineering-smoke",
        actor="local-smoke",
        protocol_hash=protocol_hash,
        snapshot_id=snapshot_id,
        plane="dev",
        purpose="optimize",
    )
    with tempfile.TemporaryDirectory(prefix="quantfactory-m4-") as raw:
        root = Path(raw)
        registry = ExperimentRegistry(root / "experiments.sqlite3")
        audit = AuditLedger(root / "data-access.sqlite3")
        schedule = build_nested_walk_forward_schedule(
            pd.bdate_range("2024-01-02", periods=31),
            contract=TemporalStrategyContract(
                max_signal_lookback_sessions=2,
                label_span_sessions=1,
                max_holding_sessions=2,
                execution_delay_sessions=1,
            ),
            train_sessions=6,
            validation_sessions=3,
            oos_sessions=2,
            expanding_train=False,
        )
        family = registry.register_family(
            context=context,
            experiment_type="nested_walk_forward",
            definition={
                "schedule": schedule.to_dict(),
                "candidates": {
                    "candidate-a": {"lookback": 5},
                    "candidate-b": {"lookback": 10},
                },
            },
        )
        nested = evaluate_nested_walk_forward(
            schedule,
            candidate_ids=("candidate-a", "candidate-b"),
            score_candidate=lambda candidate, _sessions, stage: (
                2.0 if candidate == "candidate-a" and stage == "validation" else 1.0
            ),
            run_oos=lambda _candidate, sessions: pd.Series(0.001, index=sessions),
            experiment_registry=registry,
            experiment_context=context,
            family_id=family.family_id,
        )
        audit.append(
            context=context,
            action="authorize_read",
            decision=AuditDecision.ALLOW,
            reason="M4 smoke DEV read",
            details={"root_id": "qlib"},
        )
        proof = build_prefreeze_isolation_proof(
            experiment_registry=registry,
            data_audit=audit,
            family_id=family.family_id,
            protocol_hash=protocol_hash,
            snapshot_id=snapshot_id,
        )
        report = evaluate_m4_engineering_gate(
            experiment_registry=registry,
            family_id=family.family_id,
            nested_walk_forward=nested,
            isolation_proof=proof,
        )
        return report.to_dict()


def main() -> None:
    print(json.dumps(run_smoke(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
