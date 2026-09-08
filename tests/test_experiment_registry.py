from __future__ import annotations

import math
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import src.experiments.registry as registry_module
from src.experiments import (
    ExperimentBudgetExhaustedError,
    ExperimentIntegrityError,
    ExperimentRegistry,
    ExperimentStatus,
)


def _context(run_id: str = "run-1") -> dict[str, object]:
    return {
        "run_id": run_id,
        "actor": "pytest",
        "protocol_hash": "a" * 64,
        "snapshot_id": "snapshot-1",
        "purpose": "optimize",
    }


def _definition() -> dict[str, object]:
    return {
        "strategy": {"name": "double_ma", "source_hash": "b" * 64},
        "data_snapshot": {"snapshot_id": "snapshot-1", "manifest_hash": "c" * 64},
        "window": {"start": "2024-01-02", "end": "2024-12-31"},
        "search_space": {"short_window": {"type": "int", "low": 3, "high": 10}},
        "objective": "sharpe",
        "budget": {"n_trials": 2},
        "seed": 42,
    }


def test_concurrent_execution_claim_has_exactly_one_winner(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    family = registry.register_family(
        context=_context(), experiment_type="parameter_optimization", definition=_definition()
    )

    def claim():
        try:
            registry.claim_attempt(
                context=_context(),
                family_id=family.family_id,
                attempt_number=0,
                stage="candidate",
                payload={"candidate_id": "candidate-a"},
            )
        except ExperimentIntegrityError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as executor:
        winners = list(executor.map(lambda _: claim(), range(8)))

    assert winners.count(True) == 1
    assert registry.candidate_count(family.family_id) == 1
    assert registry.attempts(family.family_id)[0].status is ExperimentStatus.STARTED


def test_legacy_terminal_outcome_also_prevents_execution_claim(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    family = registry.register_family(
        context=_context(), experiment_type="parameter_optimization", definition=_definition()
    )
    registry.record_attempt(
        context=_context(),
        family_id=family.family_id,
        attempt_number=0,
        stage="candidate",
        status=ExperimentStatus.ERROR,
    )
    with pytest.raises(ExperimentIntegrityError, match="禁止重试"):
        registry.claim_attempt(
            context=_context(), family_id=family.family_id, attempt_number=0, stage="candidate"
        )


def test_concurrent_new_runs_cannot_exceed_family_execution_budget(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    family = registry.register_family(
        context=_context(), experiment_type="parameter_optimization", definition=_definition()
    )

    def claim(index):
        try:
            registry.claim_attempt(
                context=_context(f"run-{index}"),
                family_id=family.family_id,
                attempt_number=0,
                stage="candidate",
                payload={"candidate_id": "candidate-a"},
                max_family_size=3,
            )
        except ExperimentBudgetExhaustedError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as executor:
        winners = list(executor.map(claim, range(8)))

    assert winners.count(True) == 3
    assert registry.candidate_count(family.family_id) == 3
    assert len(registry.attempts(family.family_id)) == 3


def test_family_identity_is_deterministic_and_registration_is_idempotent(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")

    first = registry.register_family(
        context=_context("run-a"),
        experiment_type="parameter_optimization",
        definition=_definition(),
    )
    second = registry.register_family(
        context=_context("run-b"),
        experiment_type="parameter_optimization",
        definition=dict(reversed(list(_definition().items()))),
    )

    assert first == second
    assert len(first.family_id) == 64
    assert registry.verify() == 1
    assert registry.families() == (first,)


def test_every_success_and_failure_attempt_is_counted(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    family = registry.register_family(
        context=_context(),
        experiment_type="code_iteration",
        definition=_definition(),
    )

    registry.record_attempt(
        context=_context(),
        family_id=family.family_id,
        attempt_number=0,
        stage="baseline",
        status=ExperimentStatus.SUCCESS,
        payload={"metrics": {"sharpe": 0.2}, "code_hash": "d" * 64},
    )
    registry.record_attempt(
        context=_context(),
        family_id=family.family_id,
        attempt_number=1,
        stage="candidate",
        status=ExperimentStatus.VALIDATION_ERROR,
        payload={"reason_code": "unsafe_import", "response_hash": "e" * 64},
    )

    attempts = registry.attempts(family.family_id)
    assert registry.attempt_count(family.family_id) == 2
    assert registry.candidate_count(family.family_id) == 2
    assert [event.status for event in attempts] == [
        ExperimentStatus.SUCCESS,
        ExperimentStatus.VALIDATION_ERROR,
    ]
    assert registry.verify() == 3


def test_same_candidate_stage_cannot_be_overwritten_or_counted_twice(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    family = registry.register_family(
        context=_context(),
        experiment_type="parameter_optimization",
        definition=_definition(),
    )
    registry.record_attempt(
        context=_context(),
        family_id=family.family_id,
        attempt_number=0,
        stage="train",
        status="success",
        payload={"score": 1.0},
    )

    with pytest.raises(ExperimentIntegrityError, match="只能记录一次"):
        registry.record_attempt(
            context=_context(),
            family_id=family.family_id,
            attempt_number=0,
            stage="train",
            status="rejected",
            payload={"score": 0.0},
        )

    assert registry.attempt_count(family.family_id) == 1


def test_same_family_can_be_replayed_under_a_new_run_and_both_attempts_count(
    tmp_path: Path,
) -> None:
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    family = registry.register_family(
        context=_context("run-a"),
        experiment_type="parameter_optimization",
        definition=_definition(),
    )
    for run_id in ("run-a", "run-b"):
        registry.record_attempt(
            context=_context(run_id),
            family_id=family.family_id,
            attempt_number=0,
            stage="train",
            status="success",
            payload={"params": {"short_window": 5}, "score": 1.0},
        )

    attempts = registry.attempts(family.family_id)
    assert [event.context["run_id"] for event in attempts] == ["run-a", "run-b"]
    assert registry.attempt_count(family.family_id) == 2


def test_unknown_family_and_nonfinite_payload_fail_closed(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")

    with pytest.raises(ExperimentIntegrityError, match="尚未注册"):
        registry.record_attempt(
            context=_context(),
            family_id="f" * 64,
            attempt_number=0,
            stage="train",
            status="success",
        )

    family = registry.register_family(
        context=_context(),
        experiment_type="parameter_optimization",
        definition=_definition(),
    )
    with pytest.raises(ValueError, match="NaN/Infinity"):
        registry.record_attempt(
            context=_context(),
            family_id=family.family_id,
            attempt_number=0,
            stage="train",
            status="success",
            payload={"score": math.nan},
        )


def test_sql_triggers_block_updates_and_deletes(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    registry = ExperimentRegistry(path)
    registry.register_family(
        context=_context(),
        experiment_type="parameter_optimization",
        definition=_definition(),
    )

    connection = sqlite3.connect(path)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        connection.execute("UPDATE experiment_events SET stage = 'changed' WHERE sequence = 1")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        connection.execute("DELETE FROM experiment_families")
    connection.close()


def test_hash_chain_detects_out_of_band_payload_tamper(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    registry = ExperimentRegistry(path)
    registry.register_family(
        context=_context(),
        experiment_type="parameter_optimization",
        definition=_definition(),
    )

    connection = sqlite3.connect(path)
    connection.execute("DROP TRIGGER experiment_events_no_update")
    connection.execute(
        "UPDATE experiment_events SET payload_json = '{\"changed\":true}' WHERE sequence = 1"
    )
    connection.commit()
    connection.close()

    with pytest.raises(ExperimentIntegrityError, match="event_hash"):
        registry.verify()


def test_registry_database_is_private_and_symlink_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    ExperimentRegistry(path)
    assert stat_mode(path) == 0o600

    target = tmp_path / "target.sqlite3"
    target.write_bytes(b"")
    link = tmp_path / "link.sqlite3"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="符号链接"):
        ExperimentRegistry(link)


def test_read_only_snapshot_is_authenticated_and_transaction_consistent(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    writer = ExperimentRegistry(path)
    family = writer.register_family(
        context=_context(),
        experiment_type="parameter_optimization",
        definition=_definition(),
    )
    attempt = writer.record_attempt(
        context=_context(),
        family_id=family.family_id,
        attempt_number=0,
        stage="train",
        status="success",
        payload={"score": 1.0},
    )
    before = path.stat()

    reader = ExperimentRegistry(path, read_only=True)
    snapshot = reader.verified_snapshot()

    after = path.stat()
    assert reader.read_only is True
    assert snapshot.families == (family,)
    assert snapshot.events[-1] == attempt
    assert snapshot.event_count == len(snapshot.events) == 2
    assert snapshot.head_hash == snapshot.events[-1].event_hash
    assert after.st_mode == before.st_mode
    assert after.st_mtime_ns == before.st_mtime_ns


def test_read_only_registry_uses_mode_ro_query_only_and_deferred_begin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "registry.sqlite3"
    ExperimentRegistry(path)
    real_connect = sqlite3.connect
    calls: list[tuple[object, dict[str, object], list[str]]] = []

    def traced_connect(database: object, *args: object, **kwargs: object) -> sqlite3.Connection:
        connection = real_connect(database, *args, **kwargs)
        statements: list[str] = []
        connection.set_trace_callback(statements.append)
        calls.append((database, kwargs, statements))
        return connection

    monkeypatch.setattr(registry_module.sqlite3, "connect", traced_connect)

    reader = ExperimentRegistry(path, read_only=True)
    with reader._transaction() as connection:
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("CREATE TABLE forbidden (value INTEGER)")

    assert calls
    assert all(str(database).endswith("?mode=ro") for database, _, _ in calls)
    assert all(kwargs.get("uri") is True for _, kwargs, _ in calls)
    transaction_sql = [
        statement.strip().upper()
        for _, _, statements in calls
        for statement in statements
        if statement.strip().upper().startswith("BEGIN")
    ]
    assert transaction_sql
    assert set(transaction_sql) == {"BEGIN"}


def test_read_only_registry_rejects_all_public_mutations(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    writer = ExperimentRegistry(path)
    family = writer.register_family(
        context=_context(),
        experiment_type="parameter_optimization",
        definition=_definition(),
    )
    reader = ExperimentRegistry(path, read_only=True)

    with pytest.raises(ExperimentIntegrityError, match="read-only.*禁止写入"):
        reader.register_family(
            context=_context("read-only-family"),
            experiment_type="parameter_optimization",
            definition=_definition(),
        )
    with pytest.raises(ExperimentIntegrityError, match="read-only.*禁止写入"):
        reader.record_attempt(
            context=_context(),
            family_id=family.family_id,
            attempt_number=0,
            stage="train",
            status="success",
        )

    assert writer.verify() == 1


def test_read_only_registry_rejects_missing_without_creating_it(tmp_path: Path) -> None:
    path = tmp_path / "missing.sqlite3"
    parent_before = tmp_path.stat()

    with pytest.raises(ExperimentIntegrityError, match="数据库缺失"):
        ExperimentRegistry(path, read_only=True)

    parent_after = tmp_path.stat()
    assert not path.exists()
    assert parent_after.st_mtime_ns == parent_before.st_mtime_ns


def test_read_only_registry_rejects_symlink_without_touching_target(tmp_path: Path) -> None:
    target = tmp_path / "target.sqlite3"
    ExperimentRegistry(target)
    target_before = target.stat()
    link = tmp_path / "link.sqlite3"
    link.symlink_to(target)

    with pytest.raises(ValueError, match="符号链接"):
        ExperimentRegistry(link, read_only=True)

    target_after = target.stat()
    assert link.is_symlink()
    assert target_after.st_mode == target_before.st_mode
    assert target_after.st_mtime_ns == target_before.st_mtime_ns


def test_read_only_registry_rejects_nonregular_and_nonprivate_paths_without_chmod(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "directory.sqlite3"
    directory.mkdir()
    directory_before = directory.stat()
    with pytest.raises(ExperimentIntegrityError, match="唯一私有文件"):
        ExperimentRegistry(directory, read_only=True)
    directory_after = directory.stat()
    assert directory_after.st_mode == directory_before.st_mode
    assert directory_after.st_mtime_ns == directory_before.st_mtime_ns

    unsafe = tmp_path / "unsafe.sqlite3"
    ExperimentRegistry(unsafe)
    unsafe.chmod(0o622)
    unsafe_before = unsafe.stat()
    with pytest.raises(ExperimentIntegrityError, match="唯一私有文件"):
        ExperimentRegistry(unsafe, read_only=True)
    unsafe_after = unsafe.stat()
    assert stat_mode(unsafe) == 0o622
    assert unsafe_after.st_mtime_ns == unsafe_before.st_mtime_ns


def stat_mode(path: Path) -> int:
    return os.stat(path, follow_symlinks=False).st_mode & 0o777
