"""Persistent, append-only identities and lifecycle events for local Web jobs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)

_GENESIS_HASH = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_JOB_NAME_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")


class PersistentJobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLED = "cancelled"
    DONE = "done"
    ERROR = "error"
    INTERRUPTED = "interrupted"


_TERMINAL_STATUSES = frozenset(
    {
        PersistentJobStatus.CANCELLED,
        PersistentJobStatus.DONE,
        PersistentJobStatus.ERROR,
        PersistentJobStatus.INTERRUPTED,
    }
)
_ALLOWED_TRANSITIONS: Mapping[PersistentJobStatus, frozenset[PersistentJobStatus]] = {
    PersistentJobStatus.PENDING: frozenset(
        {
            PersistentJobStatus.RUNNING,
            PersistentJobStatus.CANCEL_REQUESTED,
            PersistentJobStatus.CANCELLED,
            PersistentJobStatus.ERROR,
            PersistentJobStatus.INTERRUPTED,
        }
    ),
    PersistentJobStatus.RUNNING: frozenset(
        {
            PersistentJobStatus.CANCEL_REQUESTED,
            PersistentJobStatus.CANCELLED,
            PersistentJobStatus.DONE,
            PersistentJobStatus.ERROR,
            PersistentJobStatus.INTERRUPTED,
        }
    ),
    PersistentJobStatus.CANCEL_REQUESTED: frozenset(
        {
            PersistentJobStatus.CANCELLED,
            PersistentJobStatus.DONE,
            PersistentJobStatus.ERROR,
            PersistentJobStatus.INTERRUPTED,
        }
    ),
}


class PersistentJobError(RuntimeError):
    """A persisted job identity, transition, or hash chain is invalid."""


@dataclass(frozen=True, slots=True)
class PersistentJob:
    job_id: str
    name: str
    idempotency_hash: str
    request_hash: str
    status: PersistentJobStatus
    submitted_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result: Mapping[str, object]
    error: str
    transition_count: int
    latest_event_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.persistent-job.v1",
            "job_id": self.job_id,
            "name": self.name,
            "idempotency_hash": self.idempotency_hash,
            "request_hash": self.request_hash,
            "status": self.status.value,
            "submitted_at": self.submitted_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "result": _thaw_json(self.result),
            "error": self.error,
            "transition_count": self.transition_count,
            "latest_event_hash": self.latest_event_hash,
        }


@dataclass(frozen=True, slots=True)
class PersistentJobEvent:
    sequence: int
    event_id: str
    created_at: datetime
    job_id: str
    name: str
    idempotency_hash: str
    request_hash: str
    previous_status: PersistentJobStatus | None
    status: PersistentJobStatus
    actor: str
    reason: str
    result: Mapping[str, object]
    error: str
    previous_hash: str
    event_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.persistent-job-event.v1",
            "sequence": self.sequence,
            "event_id": self.event_id,
            "created_at": self.created_at.isoformat(),
            "job_id": self.job_id,
            "name": self.name,
            "idempotency_hash": self.idempotency_hash,
            "request_hash": self.request_hash,
            "previous_status": self.previous_status.value if self.previous_status else None,
            "status": self.status.value,
            "actor": self.actor,
            "reason": self.reason,
            "result": _thaw_json(self.result),
            "error": self.error,
            "previous_hash": self.previous_hash,
            "event_hash": self.event_hash,
        }


class PersistentJobRegistry:
    """Append-only lifecycle state with deterministic retry identity."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._prepare_path()
        with self._transaction() as connection:
            self._create_schema(connection)
            self._verify_connection(connection)
        os.chmod(self.path, 0o600)

    def submit(
        self,
        *,
        name: str,
        idempotency_key: str,
        request_hash: str,
        actor: str,
    ) -> PersistentJob:
        normalized_name = _job_name(name)
        normalized_request_hash = _sha(request_hash, "request_hash")
        normalized_actor = _text(actor, "actor")
        normalized_key = _text(idempotency_key, "idempotency_key")
        idempotency_hash = hashlib.sha256(normalized_key.encode("utf-8")).hexdigest()
        job_id = hashlib.sha256(
            _canonical_json(
                {
                    "schema_version": "quantfactory.job-identity.v1",
                    "name": normalized_name,
                    "idempotency_hash": idempotency_hash,
                }
            ).encode("utf-8")
        ).hexdigest()
        with self._transaction() as connection:
            self._verify_connection(connection)
            existing = self._job_by_idempotency(connection, idempotency_hash)
            if existing is not None:
                if (
                    existing.name != normalized_name
                    or existing.request_hash != normalized_request_hash
                ):
                    raise PersistentJobError("idempotency_key 已绑定不同 job name/request_hash")
                return existing
            self._append_event(
                connection,
                job_id=job_id,
                name=normalized_name,
                idempotency_hash=idempotency_hash,
                request_hash=normalized_request_hash,
                previous_status=None,
                status=PersistentJobStatus.PENDING,
                actor=normalized_actor,
                reason="job submitted",
                result={},
                error="",
            )
            return self._job(connection, job_id)

    def transition(
        self,
        *,
        job_id: str,
        status: PersistentJobStatus | str,
        actor: str,
        reason: str,
        result: Mapping[str, object] | None = None,
        error: str = "",
    ) -> PersistentJob:
        normalized_job_id = _sha(job_id, "job_id")
        normalized_status = _enum(PersistentJobStatus, status, "status")
        normalized_actor = _text(actor, "actor")
        normalized_reason = _text(reason, "reason")
        normalized_result = _mapping(result or {}, "result")
        normalized_error = _optional_text(error, "error")
        if normalized_status is PersistentJobStatus.DONE and normalized_error:
            raise PersistentJobError("done job 不得携带 error")
        if normalized_status is PersistentJobStatus.ERROR and not normalized_error:
            raise PersistentJobError("error job 必须携带脱敏 error")
        if normalized_status not in _TERMINAL_STATUSES and normalized_error:
            raise PersistentJobError("非终态 job 不得携带 error")
        with self._transaction() as connection:
            self._verify_connection(connection)
            current = self._job(connection, normalized_job_id)
            if current.status in _TERMINAL_STATUSES:
                raise PersistentJobError("terminal job 不得继续 transition")
            allowed = _ALLOWED_TRANSITIONS.get(current.status, frozenset())
            if normalized_status not in allowed:
                raise PersistentJobError(
                    f"非法 job transition: {current.status.value} -> {normalized_status.value}"
                )
            if normalized_status is not PersistentJobStatus.DONE and normalized_result:
                raise PersistentJobError("只有 done transition 可持久化 result")
            self._append_event(
                connection,
                job_id=current.job_id,
                name=current.name,
                idempotency_hash=current.idempotency_hash,
                request_hash=current.request_hash,
                previous_status=current.status,
                status=normalized_status,
                actor=normalized_actor,
                reason=normalized_reason,
                result=normalized_result,
                error=normalized_error,
            )
            return self._job(connection, normalized_job_id)

    def recover_interrupted(self, *, actor: str, reason: str) -> tuple[PersistentJob, ...]:
        normalized_actor = _text(actor, "actor")
        normalized_reason = _text(reason, "reason")
        recovered: list[PersistentJob] = []
        with self._transaction() as connection:
            self._verify_connection(connection)
            jobs = self._jobs(connection)
            for job in jobs:
                if job.status in {
                    PersistentJobStatus.PENDING,
                    PersistentJobStatus.RUNNING,
                    PersistentJobStatus.CANCEL_REQUESTED,
                }:
                    self._append_event(
                        connection,
                        job_id=job.job_id,
                        name=job.name,
                        idempotency_hash=job.idempotency_hash,
                        request_hash=job.request_hash,
                        previous_status=job.status,
                        status=PersistentJobStatus.INTERRUPTED,
                        actor=normalized_actor,
                        reason=normalized_reason,
                        result={},
                        error="process stopped before a terminal outcome was persisted",
                    )
                    recovered.append(self._job(connection, job.job_id))
        return tuple(recovered)

    def get(self, job_id: str) -> PersistentJob | None:
        normalized_job_id = _sha(job_id, "job_id")
        with self._transaction() as connection:
            self._verify_connection(connection)
            return self._job_or_none(connection, normalized_job_id)

    def jobs(self) -> tuple[PersistentJob, ...]:
        with self._transaction() as connection:
            self._verify_connection(connection)
            return self._jobs(connection)

    def events(self, job_id: str | None = None) -> tuple[PersistentJobEvent, ...]:
        if job_id is not None:
            normalized_job_id = _sha(job_id, "job_id")
        else:
            normalized_job_id = None
        with self._transaction() as connection:
            self._verify_connection(connection)
            if normalized_job_id is None:
                rows = connection.execute(
                    "SELECT * FROM persistent_job_events ORDER BY sequence"
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM persistent_job_events
                    WHERE job_id = ? ORDER BY sequence
                    """,
                    (normalized_job_id,),
                ).fetchall()
            return tuple(_event_from_row(row) for row in rows)

    def verify(self) -> int:
        with self._transaction() as connection:
            return self._verify_connection(connection)

    def head_identity(self) -> tuple[int, str]:
        with self._transaction() as connection:
            self._verify_connection(connection)
            state = connection.execute(
                "SELECT event_count, head_hash FROM persistent_job_state WHERE singleton = 1"
            ).fetchone()
            if state is None:
                raise PersistentJobError("persistent job state 缺失")
            return int(state["event_count"]), str(state["head_hash"])

    def _job_by_idempotency(
        self,
        connection: sqlite3.Connection,
        idempotency_hash: str,
    ) -> PersistentJob | None:
        row = connection.execute(
            """
            SELECT job_id FROM persistent_job_events
            WHERE idempotency_hash = ? ORDER BY sequence LIMIT 1
            """,
            (idempotency_hash,),
        ).fetchone()
        return self._job(connection, str(row["job_id"])) if row is not None else None

    def _job(self, connection: sqlite3.Connection, job_id: str) -> PersistentJob:
        rows = connection.execute(
            "SELECT * FROM persistent_job_events WHERE job_id = ? ORDER BY sequence",
            (job_id,),
        ).fetchall()
        if not rows:
            raise PersistentJobError("job 不存在")
        events = tuple(_event_from_row(row) for row in rows)
        return _job_from_events(events)

    def _job_or_none(
        self,
        connection: sqlite3.Connection,
        job_id: str,
    ) -> PersistentJob | None:
        rows = connection.execute(
            "SELECT * FROM persistent_job_events WHERE job_id = ? ORDER BY sequence",
            (job_id,),
        ).fetchall()
        if not rows:
            return None
        return _job_from_events(tuple(_event_from_row(row) for row in rows))

    def _jobs(self, connection: sqlite3.Connection) -> tuple[PersistentJob, ...]:
        rows = connection.execute(
            "SELECT DISTINCT job_id FROM persistent_job_events ORDER BY job_id"
        ).fetchall()
        return tuple(self._job(connection, str(row["job_id"])) for row in rows)

    def _append_event(
        self,
        connection: sqlite3.Connection,
        *,
        job_id: str,
        name: str,
        idempotency_hash: str,
        request_hash: str,
        previous_status: PersistentJobStatus | None,
        status: PersistentJobStatus,
        actor: str,
        reason: str,
        result: Mapping[str, object],
        error: str,
    ) -> PersistentJobEvent:
        state = connection.execute(
            "SELECT event_count, head_hash FROM persistent_job_state WHERE singleton = 1"
        ).fetchone()
        if state is None:
            raise PersistentJobError("persistent job state 缺失")
        sequence = int(state["event_count"]) + 1
        previous_hash = str(state["head_hash"])
        event_id = uuid4().hex
        created_at = datetime.now(UTC)
        payload = _event_payload(
            sequence=sequence,
            event_id=event_id,
            created_at=created_at,
            job_id=job_id,
            name=name,
            idempotency_hash=idempotency_hash,
            request_hash=request_hash,
            previous_status=previous_status,
            status=status,
            actor=actor,
            reason=reason,
            result=result,
            error=error,
            previous_hash=previous_hash,
        )
        event_hash = _hash(payload)
        try:
            connection.execute(
                """
                INSERT INTO persistent_job_events (
                    sequence, event_id, created_at, job_id, name,
                    idempotency_hash, request_hash, previous_status, status,
                    actor, reason, result_json, error, previous_hash, event_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sequence,
                    event_id,
                    created_at.isoformat(),
                    job_id,
                    name,
                    idempotency_hash,
                    request_hash,
                    previous_status.value if previous_status else None,
                    status.value,
                    actor,
                    reason,
                    _canonical_json(result),
                    error,
                    previous_hash,
                    event_hash,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise PersistentJobError("persistent job event 与现有身份冲突") from exc
        connection.execute(
            """
            UPDATE persistent_job_state
            SET event_count = ?, head_hash = ? WHERE singleton = 1
            """,
            (sequence, event_hash),
        )
        return PersistentJobEvent(
            sequence=sequence,
            event_id=event_id,
            created_at=created_at,
            job_id=job_id,
            name=name,
            idempotency_hash=idempotency_hash,
            request_hash=request_hash,
            previous_status=previous_status,
            status=status,
            actor=actor,
            reason=reason,
            result=_freeze_json(result),
            error=error,
            previous_hash=previous_hash,
            event_hash=event_hash,
        )

    def _verify_connection(self, connection: sqlite3.Connection) -> int:
        rows = connection.execute(
            "SELECT * FROM persistent_job_events ORDER BY sequence"
        ).fetchall()
        previous_hash = _GENESIS_HASH
        events_by_job: dict[str, list[PersistentJobEvent]] = {}
        idempotency_jobs: dict[str, str] = {}
        for expected_sequence, row in enumerate(rows, start=1):
            event = _event_from_row(row)
            if event.sequence != expected_sequence or event.previous_hash != previous_hash:
                raise PersistentJobError("persistent job hash chain/sequence 断裂")
            expected_hash = _hash(
                _event_payload(
                    sequence=event.sequence,
                    event_id=event.event_id,
                    created_at=event.created_at,
                    job_id=event.job_id,
                    name=event.name,
                    idempotency_hash=event.idempotency_hash,
                    request_hash=event.request_hash,
                    previous_status=event.previous_status,
                    status=event.status,
                    actor=event.actor,
                    reason=event.reason,
                    result=event.result,
                    error=event.error,
                    previous_hash=event.previous_hash,
                )
            )
            if event.event_hash != expected_hash:
                raise PersistentJobError("persistent job event_hash 校验失败")
            known_job = idempotency_jobs.setdefault(event.idempotency_hash, event.job_id)
            if known_job != event.job_id:
                raise PersistentJobError("idempotency_hash 绑定多个 job")
            events_by_job.setdefault(event.job_id, []).append(event)
            previous_hash = event.event_hash
        for events in events_by_job.values():
            _job_from_events(tuple(events))
        state = connection.execute(
            "SELECT event_count, head_hash FROM persistent_job_state WHERE singleton = 1"
        ).fetchone()
        if (
            state is None
            or int(state["event_count"]) != len(rows)
            or str(state["head_hash"]) != previous_hash
        ):
            raise PersistentJobError("persistent job state 与事件链不一致")
        return len(rows)

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS persistent_job_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                event_count INTEGER NOT NULL CHECK (event_count >= 0),
                head_hash TEXT NOT NULL
            )
            """,
            f"""
            INSERT OR IGNORE INTO persistent_job_state (singleton, event_count, head_hash)
            VALUES (1, 0, '{_GENESIS_HASH}')
            """,
            """
            CREATE TABLE IF NOT EXISTS persistent_job_events (
                sequence INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                job_id TEXT NOT NULL,
                name TEXT NOT NULL,
                idempotency_hash TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                previous_status TEXT,
                status TEXT NOT NULL,
                actor TEXT NOT NULL,
                reason TEXT NOT NULL,
                result_json TEXT NOT NULL,
                error TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL UNIQUE
            )
            """,
            """
            CREATE UNIQUE INDEX IF NOT EXISTS persistent_job_submit_identity
            ON persistent_job_events(idempotency_hash)
            WHERE previous_status IS NULL
            """,
            """
            CREATE TRIGGER IF NOT EXISTS persistent_job_events_no_update
            BEFORE UPDATE ON persistent_job_events
            BEGIN SELECT RAISE(ABORT, 'persistent job events are append-only'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS persistent_job_events_no_delete
            BEFORE DELETE ON persistent_job_events
            BEGIN SELECT RAISE(ABORT, 'persistent job events are append-only'); END
            """,
        )
        for statement in statements:
            connection.execute(statement)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._verify_database_path(allow_missing=False)
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA synchronous = FULL")
        connection.execute("PRAGMA trusted_schema = OFF")
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()
        self._verify_database_path(allow_missing=False)

    def _prepare_path(self) -> None:
        requested = self.path.expanduser().absolute()
        try:
            assert_trusted_creation_boundary(
                requested.parent,
                label="persistent job registry creation boundary",
            )
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        if requested.is_symlink():
            raise ValueError("persistent job registry 不得是 symlink")
        requested.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = requested.parent.resolve(strict=True) / requested.name
        try:
            assert_trusted_directory_ancestors(
                self.path.parent,
                label="persistent job registry",
            )
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        self._create_private_database_file()
        self._verify_database_path(allow_missing=False)

    def _create_private_database_file(self) -> None:
        if os.path.lexists(self.path):
            return
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(self.path, flags, 0o600)
        except FileExistsError:
            return
        except OSError as exc:
            raise ValueError("persistent job registry 私有数据库创建失败") from exc
        else:
            os.close(descriptor)

    def _verify_database_path(self, *, allow_missing: bool) -> None:
        if not os.path.lexists(self.path):
            if allow_missing:
                return
            raise PersistentJobError("persistent job registry 数据库缺失")
        item_stat = self.path.lstat()
        if (
            not stat.S_ISREG(item_stat.st_mode)
            or item_stat.st_uid != os.geteuid()
            or item_stat.st_nlink != 1
            or item_stat.st_mode & 0o077
        ):
            raise PersistentJobError("persistent job registry 必须是当前用户的唯一私有文件")


def _job_from_events(events: tuple[PersistentJobEvent, ...]) -> PersistentJob:
    if not events:
        raise PersistentJobError("job events 不得为空")
    first = events[0]
    if first.previous_status is not None or first.status is not PersistentJobStatus.PENDING:
        raise PersistentJobError("job 首事件必须是 pending submission")
    if first.result or first.error:
        raise PersistentJobError("job submission 不得携带 result/error")
    current = first.status
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: Mapping[str, object] = {}
    error = ""
    for index, event in enumerate(events):
        if (
            event.job_id != first.job_id
            or event.name != first.name
            or event.idempotency_hash != first.idempotency_hash
            or event.request_hash != first.request_hash
        ):
            raise PersistentJobError("同一 job 的固定身份发生变化")
        if index == 0:
            continue
        if event.previous_status is not current:
            raise PersistentJobError("job previous_status 与事件顺序不一致")
        if event.status not in _ALLOWED_TRANSITIONS.get(current, frozenset()):
            raise PersistentJobError("job 状态转换非法")
        if event.status is PersistentJobStatus.DONE and event.error:
            raise PersistentJobError("done job 不得携带 error")
        if event.status is PersistentJobStatus.ERROR and not event.error:
            raise PersistentJobError("error job 必须携带 error")
        if event.status is not PersistentJobStatus.DONE and event.result:
            raise PersistentJobError("只有 done job 可携带 result")
        if event.status not in _TERMINAL_STATUSES and event.error:
            raise PersistentJobError("非终态 job 不得携带 error")
        current = event.status
        if current is PersistentJobStatus.RUNNING and started_at is None:
            started_at = event.created_at
        if current in _TERMINAL_STATUSES:
            finished_at = event.created_at
            result = event.result
            error = event.error
    if current not in _TERMINAL_STATUSES and (result or error):
        raise PersistentJobError("非终态 job 不得有 result/error")
    return PersistentJob(
        job_id=first.job_id,
        name=first.name,
        idempotency_hash=first.idempotency_hash,
        request_hash=first.request_hash,
        status=current,
        submitted_at=first.created_at,
        started_at=started_at,
        finished_at=finished_at,
        result=result,
        error=error,
        transition_count=len(events),
        latest_event_hash=events[-1].event_hash,
    )


def _event_payload(
    *,
    sequence: int,
    event_id: str,
    created_at: datetime,
    job_id: str,
    name: str,
    idempotency_hash: str,
    request_hash: str,
    previous_status: PersistentJobStatus | None,
    status: PersistentJobStatus,
    actor: str,
    reason: str,
    result: Mapping[str, object],
    error: str,
    previous_hash: str,
) -> dict[str, object]:
    return {
        "sequence": sequence,
        "event_id": event_id,
        "created_at": created_at.isoformat(),
        "job_id": job_id,
        "name": name,
        "idempotency_hash": idempotency_hash,
        "request_hash": request_hash,
        "previous_status": previous_status.value if previous_status else None,
        "status": status.value,
        "actor": actor,
        "reason": reason,
        "result": _thaw_json(result),
        "error": error,
        "previous_hash": previous_hash,
    }


def _event_from_row(row: sqlite3.Row) -> PersistentJobEvent:
    try:
        previous_status = (
            PersistentJobStatus(row["previous_status"])
            if row["previous_status"] is not None
            else None
        )
        result = _strict_json(str(row["result_json"]))
        if not isinstance(result, Mapping):
            raise PersistentJobError("persistent job result 必须是 object")
        return PersistentJobEvent(
            sequence=int(row["sequence"]),
            event_id=_text(row["event_id"], "event_id"),
            created_at=_timestamp(row["created_at"], "created_at"),
            job_id=_sha(row["job_id"], "job_id"),
            name=_job_name(row["name"]),
            idempotency_hash=_sha(row["idempotency_hash"], "idempotency_hash"),
            request_hash=_sha(row["request_hash"], "request_hash"),
            previous_status=previous_status,
            status=PersistentJobStatus(row["status"]),
            actor=_text(row["actor"], "actor"),
            reason=_text(row["reason"], "reason"),
            result=_freeze_json(_mapping(result, "result")),
            error=_optional_text(row["error"], "error"),
            previous_hash=_sha(row["previous_hash"], "previous_hash"),
            event_hash=_sha(row["event_hash"], "event_hash"),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise PersistentJobError("persistent job event 无法解析") from exc


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PersistentJobError(f"{field} 必须是 mapping")
    normalized = _normalize_json(dict(value), field)
    if not isinstance(normalized, dict):
        raise PersistentJobError(f"{field} 必须是 object")
    return normalized


def _normalize_json(value: object, field: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PersistentJobError(f"{field} 禁止 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise PersistentJobError(f"{field} key 必须是非空字符串")
            normalized[key] = _normalize_json(item, f"{field}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item, f"{field}[]") for item in value]
    raise PersistentJobError(f"{field} 含不可 JSON 序列化类型")


def _freeze_json(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    return value


def _strict_json(payload: str) -> object:
    def object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise PersistentJobError(f"persistent job JSON 含重复 key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise PersistentJobError(f"persistent job JSON 禁止非有限数: {value}")

    return json.loads(
        payload,
        object_pairs_hook=object_pairs,
        parse_constant=reject_constant,
    )


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise PersistentJobError("persistent job payload 无法稳定 JSON 序列化") from exc


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise PersistentJobError(f"{field} 必须是小写 SHA-256")
    return value


def _job_name(value: object) -> str:
    normalized = _text(value, "name")
    if _JOB_NAME_RE.fullmatch(normalized) is None:
        raise PersistentJobError("job name 非规范")
    return normalized


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PersistentJobError(f"{field} 不得为空")
    normalized = value.strip()
    if any(ord(character) < 32 for character in normalized):
        raise PersistentJobError(f"{field} 不得包含控制字符")
    return normalized


def _optional_text(value: object, field: str) -> str:
    if value == "":
        return ""
    return _text(value, field)


def _timestamp(value: object, field: str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise PersistentJobError(f"{field} timestamp 无效") from exc
    else:
        raise PersistentJobError(f"{field} 必须是 timestamp")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise PersistentJobError(f"{field} 必须带时区")
    return parsed.astimezone(UTC)


def _enum(enum_type, value: object, field: str):
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise PersistentJobError(f"{field} 枚举值无效") from exc


__all__ = [
    "PersistentJob",
    "PersistentJobError",
    "PersistentJobEvent",
    "PersistentJobRegistry",
    "PersistentJobStatus",
]
