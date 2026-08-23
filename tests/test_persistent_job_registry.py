from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from src.web.job_registry import (
    PersistentJobError,
    PersistentJobRegistry,
    PersistentJobStatus,
)

REQUEST_A = "a" * 64
REQUEST_B = "b" * 64


def _submit(registry: PersistentJobRegistry, *, request_hash: str = REQUEST_A):
    return registry.submit(
        name="backtest",
        idempotency_key="private-client-retry-key",
        request_hash=request_hash,
        actor="local-owner",
    )


def test_submit_retry_is_deterministic_persistent_and_hides_plaintext_key(
    tmp_path: Path,
) -> None:
    path = tmp_path / "jobs.sqlite3"
    first_registry = PersistentJobRegistry(path)
    first = _submit(first_registry)
    second = _submit(PersistentJobRegistry(path))

    assert first == second
    assert first.status is PersistentJobStatus.PENDING
    assert first.transition_count == 1
    assert first.idempotency_hash != "private-client-retry-key"
    assert "private-client-retry-key" not in path.read_bytes().decode("utf-8", errors="ignore")
    assert os.stat(path, follow_symlinks=False).st_mode & 0o777 == 0o600
    assert first_registry.verify() == 1


def test_same_idempotency_key_cannot_change_job_or_request(tmp_path: Path) -> None:
    registry = PersistentJobRegistry(tmp_path / "jobs.sqlite3")
    _submit(registry)

    with pytest.raises(PersistentJobError, match="已绑定不同"):
        _submit(registry, request_hash=REQUEST_B)
    with pytest.raises(PersistentJobError, match="已绑定不同"):
        registry.submit(
            name="optimize.param",
            idempotency_key="private-client-retry-key",
            request_hash=REQUEST_A,
            actor="local-owner",
        )

    assert registry.verify() == 1


def test_valid_lifecycle_survives_restart_and_terminal_is_immutable(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite3"
    registry = PersistentJobRegistry(path)
    submitted = _submit(registry)
    running = registry.transition(
        job_id=submitted.job_id,
        status="running",
        actor="worker-1",
        reason="worker acquired task",
    )
    done = registry.transition(
        job_id=submitted.job_id,
        status="done",
        actor="worker-1",
        reason="result durably committed",
        result={"evidence_hash": "c" * 64, "metrics": {"orders": 2}},
    )

    reloaded = PersistentJobRegistry(path).get(submitted.job_id)
    assert running.started_at is not None
    assert done.status is PersistentJobStatus.DONE
    assert reloaded == done
    assert reloaded is not None
    assert reloaded.result == {"evidence_hash": "c" * 64, "metrics": {"orders": 2}}
    with pytest.raises(PersistentJobError, match="terminal"):
        registry.transition(
            job_id=submitted.job_id,
            status="error",
            actor="worker-1",
            reason="must not rewrite outcome",
            error="late failure",
        )
    assert registry.verify() == 3


def test_cancel_request_is_not_cancelled_until_adapter_confirms_termination(
    tmp_path: Path,
) -> None:
    registry = PersistentJobRegistry(tmp_path / "jobs.sqlite3")
    submitted = _submit(registry)
    registry.transition(
        job_id=submitted.job_id,
        status="running",
        actor="worker-1",
        reason="worker acquired task",
    )
    requested = registry.transition(
        job_id=submitted.job_id,
        status="cancel_requested",
        actor="local-owner",
        reason="owner requested cancellation",
    )

    assert requested.status is PersistentJobStatus.CANCEL_REQUESTED
    assert requested.finished_at is None
    # A cooperative task can still finish before it reaches a cancellation point.
    completed = registry.transition(
        job_id=submitted.job_id,
        status="done",
        actor="worker-1",
        reason="work committed before cancellation became effective",
        result={"result_hash": "d" * 64},
    )
    assert completed.status is PersistentJobStatus.DONE

    second = registry.submit(
        name="backtest",
        idempotency_key="second-key",
        request_hash=REQUEST_B,
        actor="local-owner",
    )
    registry.transition(
        job_id=second.job_id,
        status="cancel_requested",
        actor="local-owner",
        reason="cancel before worker start",
    )
    cancelled = registry.transition(
        job_id=second.job_id,
        status="cancelled",
        actor="supervisor",
        reason="terminable adapter confirmed process exit",
    )
    assert cancelled.status is PersistentJobStatus.CANCELLED


def test_invalid_transition_and_payload_semantics_fail_closed(tmp_path: Path) -> None:
    registry = PersistentJobRegistry(tmp_path / "jobs.sqlite3")
    submitted = _submit(registry)

    with pytest.raises(PersistentJobError, match="非法 job transition"):
        registry.transition(
            job_id=submitted.job_id,
            status="done",
            actor="worker-1",
            reason="cannot skip running",
        )
    with pytest.raises(PersistentJobError, match="脱敏 error"):
        registry.transition(
            job_id=submitted.job_id,
            status="error",
            actor="worker-1",
            reason="missing error",
        )
    with pytest.raises(PersistentJobError, match="NaN/Infinity"):
        registry.transition(
            job_id=submitted.job_id,
            status="running",
            actor="worker-1",
            reason="bad payload",
            result={"x": float("nan")},
        )
    assert registry.verify() == 1


def test_restart_recovery_marks_only_nonterminal_jobs_interrupted(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite3"
    registry = PersistentJobRegistry(path)
    pending = _submit(registry)
    running = registry.submit(
        name="generate",
        idempotency_key="running-key",
        request_hash=REQUEST_B,
        actor="local-owner",
    )
    registry.transition(
        job_id=running.job_id,
        status="running",
        actor="worker-1",
        reason="started",
    )
    done = registry.submit(
        name="optimize.param",
        idempotency_key="done-key",
        request_hash="c" * 64,
        actor="local-owner",
    )
    registry.transition(
        job_id=done.job_id,
        status="running",
        actor="worker-2",
        reason="started",
    )
    registry.transition(
        job_id=done.job_id,
        status="done",
        actor="worker-2",
        reason="committed",
        result={"run_hash": "d" * 64},
    )

    restarted = PersistentJobRegistry(path)
    recovered = restarted.recover_interrupted(
        actor="startup-supervisor",
        reason="process restart recovery",
    )
    assert {item.job_id for item in recovered} == {pending.job_id, running.job_id}
    assert all(item.status is PersistentJobStatus.INTERRUPTED for item in recovered)
    assert restarted.get(done.job_id).status is PersistentJobStatus.DONE  # type: ignore[union-attr]
    assert _submit(restarted).status is PersistentJobStatus.INTERRUPTED
    assert (
        restarted.recover_interrupted(
            actor="startup-supervisor",
            reason="idempotent second recovery",
        )
        == ()
    )


def test_database_events_are_append_only_and_tampering_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite3"
    registry = PersistentJobRegistry(path)
    submitted = _submit(registry)
    connection = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE persistent_job_events SET reason = 'rewrite' WHERE sequence = 1"
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM persistent_job_events WHERE sequence = 1")
        connection.execute("DROP TRIGGER persistent_job_events_no_update")
        connection.execute(
            "UPDATE persistent_job_events SET reason = 'out-of-band' WHERE sequence = 1"
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(PersistentJobError, match="event_hash"):
        registry.get(submitted.job_id)
    with pytest.raises(PersistentJobError, match="event_hash"):
        registry.transition(
            job_id=submitted.job_id,
            status="running",
            actor="worker-1",
            reason="must verify before write",
        )


def test_registry_rejects_symlink_database(tmp_path: Path) -> None:
    outside = tmp_path / "outside.sqlite3"
    outside.write_bytes(b"not a database")
    linked = tmp_path / "linked.sqlite3"
    linked.symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        PersistentJobRegistry(linked)


def test_registry_never_recreates_a_deleted_database(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite3"
    registry = PersistentJobRegistry(path)
    path.unlink()

    with pytest.raises(PersistentJobError, match="数据库缺失"):
        registry.jobs()
    assert not path.exists()
