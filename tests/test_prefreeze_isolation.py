from __future__ import annotations

from pathlib import Path

import pytest

from src.data_access import (
    AccessPurpose,
    AuditDecision,
    AuditLedger,
    DataPlane,
    RunDataContext,
)
from src.experiments import (
    ExperimentRegistry,
    ExperimentStatus,
    IsolationProofError,
    build_prefreeze_isolation_proof,
)

_PROTOCOL_HASH = "a" * 64
_SNAPSHOT_ID = "sealed-dev-snapshot"


def _context(
    run_id: str,
    *,
    protocol_hash: str = _PROTOCOL_HASH,
    snapshot_id: str = _SNAPSHOT_ID,
    plane: DataPlane = DataPlane.DEV,
    purpose: AccessPurpose = AccessPurpose.OPTIMIZE,
) -> RunDataContext:
    return RunDataContext(
        run_id=run_id,
        actor="pytest",
        protocol_hash=protocol_hash,
        snapshot_id=snapshot_id,
        plane=plane,
        purpose=purpose,
    )


def _family_with_attempts(
    tmp_path: Path,
    *,
    attempt_context: RunDataContext | None = None,
    attempt_status: ExperimentStatus = ExperimentStatus.SUCCESS,
) -> tuple[ExperimentRegistry, AuditLedger, str]:
    registry = ExperimentRegistry(tmp_path / "experiments.sqlite3")
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    registration_context = _context("run-family")
    family = registry.register_family(
        context=registration_context,
        experiment_type="parameter_optimization",
        definition={"strategy_hash": "b" * 64, "seed": 7},
    )
    selected_context = attempt_context or registration_context
    registry.record_attempt(
        context=selected_context,
        family_id=family.family_id,
        attempt_number=0,
        stage="candidate",
        status=attempt_status,
        payload={"score": 0.1},
    )
    audit.append(
        context=registration_context,
        action="authorize_read",
        decision=AuditDecision.ALLOW,
        reason="test dev read",
        details={"root_id": "qlib"},
    )
    if selected_context.run_id != registration_context.run_id:
        audit.append(
            context=selected_context,
            action="authorize_read",
            decision=AuditDecision.ALLOW,
            reason="test attempt read",
            details={"root_id": "qlib"},
        )
    return registry, audit, family.family_id


def test_prefreeze_proof_is_deterministic_and_reports_zero_locked_attempts(
    tmp_path: Path,
) -> None:
    registry, audit, family_id = _family_with_attempts(tmp_path)

    first = build_prefreeze_isolation_proof(
        experiment_registry=registry,
        data_audit=audit,
        family_id=family_id,
        protocol_hash=_PROTOCOL_HASH,
        snapshot_id=_SNAPSHOT_ID,
    )
    second = build_prefreeze_isolation_proof(
        experiment_registry=registry,
        data_audit=audit,
        family_id=family_id,
        protocol_hash=_PROTOCOL_HASH,
        snapshot_id=_SNAPSHOT_ID,
    )

    assert first == second
    assert first.logical_isolation_passed is True
    assert first.locked_attempt_count == 0
    assert first.locked_allow_count == 0
    assert first.family_attempt_event_count == 1
    assert first.family_candidate_count == 1
    assert first.run_ids == ("run-family",)
    assert len(first.proof_hash) == 64
    assert first.research_ready is False
    assert "external_evaluator_physical_isolation_not_proven" in first.research_blockers


@pytest.mark.parametrize("decision", [AuditDecision.ALLOW, AuditDecision.DENY])
def test_any_locked_attempt_for_family_run_rejects_proof(
    tmp_path: Path,
    decision: AuditDecision,
) -> None:
    registry, audit, family_id = _family_with_attempts(tmp_path)
    audit.append(
        context=_context(
            "run-family",
            plane=DataPlane.LOCKED,
            purpose=AccessPurpose.LOCKED_EVAL,
        ),
        action="authorize_read",
        decision=decision,
        reason="test locked attempt",
    )

    with pytest.raises(IsolationProofError, match="locked OOS 访问尝试"):
        build_prefreeze_isolation_proof(
            experiment_registry=registry,
            data_audit=audit,
            family_id=family_id,
            protocol_hash=_PROTOCOL_HASH,
            snapshot_id=_SNAPSHOT_ID,
        )


@pytest.mark.parametrize(
    ("protocol_hash", "snapshot_id"),
    [("c" * 64, _SNAPSHOT_ID), (_PROTOCOL_HASH, "another-snapshot")],
)
def test_mismatched_attempt_lineage_rejects_proof(
    tmp_path: Path,
    protocol_hash: str,
    snapshot_id: str,
) -> None:
    mismatched = _context(
        "run-attempt",
        protocol_hash=protocol_hash,
        snapshot_id=snapshot_id,
    )
    registry, audit, family_id = _family_with_attempts(
        tmp_path,
        attempt_context=mismatched,
    )

    with pytest.raises(IsolationProofError, match="protocol/snapshot"):
        build_prefreeze_isolation_proof(
            experiment_registry=registry,
            data_audit=audit,
            family_id=family_id,
            protocol_hash=_PROTOCOL_HASH,
            snapshot_id=_SNAPSHOT_ID,
        )


def test_frozen_candidate_is_no_longer_a_prefreeze_family(tmp_path: Path) -> None:
    registry, audit, family_id = _family_with_attempts(
        tmp_path,
        attempt_status=ExperimentStatus.FROZEN,
    )

    with pytest.raises(IsolationProofError, match="候选冻结前"):
        build_prefreeze_isolation_proof(
            experiment_registry=registry,
            data_audit=audit,
            family_id=family_id,
            protocol_hash=_PROTOCOL_HASH,
            snapshot_id=_SNAPSHOT_ID,
        )


def test_unrelated_locked_event_does_not_contaminate_family_proof(tmp_path: Path) -> None:
    registry, audit, family_id = _family_with_attempts(tmp_path)
    audit.append(
        context=_context(
            "unrelated-run",
            plane=DataPlane.LOCKED,
            purpose=AccessPurpose.LOCKED_EVAL,
        ),
        action="authorize_read",
        decision=AuditDecision.DENY,
        reason="unrelated family",
    )

    proof = build_prefreeze_isolation_proof(
        experiment_registry=registry,
        data_audit=audit,
        family_id=family_id,
        protocol_hash=_PROTOCOL_HASH,
        snapshot_id=_SNAPSHOT_ID,
    )

    assert proof.logical_isolation_passed is True
    assert proof.data_audit_event_count == 2
    assert len(proof.relevant_data_event_hashes) == 1
