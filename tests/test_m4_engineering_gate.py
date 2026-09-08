from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from src.data_access import AuditDecision, AuditLedger, RunDataContext
from src.experiments import (
    ExperimentRegistry,
    M4GateError,
    TemporalStrategyContract,
    build_nested_walk_forward_schedule,
    build_prefreeze_isolation_proof,
    evaluate_m4_engineering_gate,
    evaluate_nested_walk_forward,
)

_PROTOCOL_HASH = "a" * 64
_SNAPSHOT_ID = "sealed-dev-snapshot"


def _context() -> RunDataContext:
    return RunDataContext(
        run_id="m4-run",
        actor="pytest",
        protocol_hash=_PROTOCOL_HASH,
        snapshot_id=_SNAPSHOT_ID,
        plane="dev",
        purpose="optimize",
    )


def _evidence(tmp_path: Path):
    context = _context()
    registry = ExperimentRegistry(tmp_path / "experiments.sqlite3")
    audit = AuditLedger(tmp_path / "audit.sqlite3")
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
        reason="M4 DEV read",
        details={"root_id": "qlib"},
    )
    proof = build_prefreeze_isolation_proof(
        experiment_registry=registry,
        data_audit=audit,
        family_id=family.family_id,
        protocol_hash=_PROTOCOL_HASH,
        snapshot_id=_SNAPSHOT_ID,
    )
    return registry, family.family_id, nested, proof


def test_complete_identity_bound_evidence_passes_only_engineering_gate(tmp_path: Path) -> None:
    registry, family_id, nested, proof = _evidence(tmp_path)

    first = evaluate_m4_engineering_gate(
        experiment_registry=registry,
        family_id=family_id,
        nested_walk_forward=nested,
        isolation_proof=proof,
    )
    second = evaluate_m4_engineering_gate(
        experiment_registry=registry,
        family_id=family_id,
        nested_walk_forward=nested,
        isolation_proof=proof,
    )

    assert first.status == "ENGINEERING_VALID"
    assert first.research_ready is False
    assert first.blockers == (
        "external_evaluator_physical_isolation_not_proven",
        "campaign_locked_evaluator_not_provisioned",
        "formal_owner_sealed_campaign_not_completed",
    )
    assert first.report_hash == second.report_hash
    assert first.schedule_hash == nested.schedule.schedule_hash
    assert first.nested_result_hash == nested.result_hash
    assert first.isolation_proof_hash == proof.proof_hash


def test_registry_change_after_proof_fails_closed(tmp_path: Path) -> None:
    registry, family_id, nested, proof = _evidence(tmp_path)
    registry.record_attempt(
        context=_context(),
        family_id=family_id,
        attempt_number=99,
        stage="candidate",
        status="rejected",
        payload={"reason": "after-proof"},
    )

    with pytest.raises(M4GateError, match="尝试数不一致|registry 已变化"):
        evaluate_m4_engineering_gate(
            experiment_registry=registry,
            family_id=family_id,
            nested_walk_forward=nested,
            isolation_proof=proof,
        )


def test_posthoc_only_execution_ledger_cannot_pass_engineering_gate(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ExperimentRegistry, "claim_attempt", lambda _self, **_kwargs: None)
    registry, family_id, nested, proof = _evidence(tmp_path)

    with pytest.raises(M4GateError, match="执行前原子记账"):
        evaluate_m4_engineering_gate(
            experiment_registry=registry,
            family_id=family_id,
            nested_walk_forward=nested,
            isolation_proof=proof,
        )


def test_family_and_logical_isolation_identity_mismatch_fail_closed(tmp_path: Path) -> None:
    registry, family_id, nested, proof = _evidence(tmp_path)

    with pytest.raises(M4GateError, match="family 不一致"):
        evaluate_m4_engineering_gate(
            experiment_registry=registry,
            family_id="f" * 64,
            nested_walk_forward=nested,
            isolation_proof=proof,
        )
    bad_proof = replace(proof, locked_attempt_count=1)
    with pytest.raises(M4GateError, match="零 LOCKED"):
        evaluate_m4_engineering_gate(
            experiment_registry=registry,
            family_id=family_id,
            nested_walk_forward=nested,
            isolation_proof=bad_proof,
        )


def test_stitched_oos_must_still_equal_exact_schedule_mask(tmp_path: Path) -> None:
    registry, family_id, nested, proof = _evidence(tmp_path)
    shifted = nested.stitched_oos_returns.copy()
    shifted.index = shifted.index + pd.Timedelta(days=1)
    bad_nested = replace(nested, stitched_oos_returns=shifted)

    with pytest.raises(M4GateError, match="schedule mask"):
        evaluate_m4_engineering_gate(
            experiment_registry=registry,
            family_id=family_id,
            nested_walk_forward=bad_nested,
            isolation_proof=proof,
        )
