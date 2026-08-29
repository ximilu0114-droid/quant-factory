"""Transactional append-only SQLite audit ledger with a SHA-256 hash chain."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from .fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)
from .types import RunDataContext

_GENESIS_HASH = "0" * 64


class AuditDecision(str, Enum):
    """Outcome recorded for an attempted access."""

    ALLOW = "allow"
    DENY = "deny"


class AuditIntegrityError(RuntimeError):
    """Raised when the ledger no longer matches its hash chain or head state."""


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """One immutable authorization event."""

    sequence: int
    event_id: str
    created_at: str
    context: RunDataContext
    action: str
    decision: AuditDecision
    reason: str
    details: dict[str, Any]
    previous_hash: str
    event_hash: str


class AuditLedger:
    """Append authorization decisions atomically and verify their full chain."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._prepare_path()
        with self._transaction() as connection:
            self._create_schema(connection)
            self._verify_connection(connection)

    def append(
        self,
        *,
        context: RunDataContext,
        action: str,
        decision: AuditDecision | str,
        reason: str,
        details: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        """Atomically append after verifying the authenticated current head.

        ``__init__`` authenticates the complete historical chain once.  Every
        later append runs in an ``IMMEDIATE`` transaction and checks the state,
        event count, tail link/hash, and append-only triggers.  Rehashing every
        historical event before every new event would make N authorized reads
        O(N²); callers can still request an independent complete rescan through
        :meth:`verify`.
        """
        with self._transaction() as connection:
            self._verify_append_head(connection)
            return self._append_in_transaction(
                connection,
                context=context,
                action=action,
                decision=decision,
                reason=reason,
                details=details,
            )

    def verify(self) -> int:
        """Verify every hash, sequence, and the stored head; return event count."""
        with self._transaction() as connection:
            return self._verify_connection(connection)

    def events(self) -> tuple[AuditEvent, ...]:
        """Return an authenticated snapshot of all audit events."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            rows = connection.execute(
                "SELECT * FROM data_access_audit_events ORDER BY sequence"
            ).fetchall()
            return tuple(_event_from_row(row) for row in rows)

    def has_event(self, event_hash: str) -> bool:
        """Return whether an event belongs to this authenticated live chain.

        The complete chain was verified when the ledger object was opened.
        Recheck the protected tail before using the unique event-hash index;
        doing another complete rescan for every permit verification would turn
        point-of-use access into O(events × resources).
        """
        with self._transaction() as connection:
            self._verify_append_head(connection)
            row = connection.execute(
                "SELECT 1 FROM data_access_audit_events WHERE event_hash = ?",
                (event_hash,),
            ).fetchone()
            return row is not None

    def published_snapshot_ids(self) -> frozenset[str]:
        """Return snapshot IDs committed by this authenticated ledger.

        ``__init__`` has already verified the complete hash chain.  This query
        rechecks the protected tail, then reads only successful snapshot commit
        events so a Web runtime can fail closed before offering a snapshot.
        """
        with self._transaction() as connection:
            self._verify_append_head(connection)
            rows = connection.execute("""
                SELECT details_json
                FROM data_access_audit_events
                WHERE action = 'dev.snapshot.publish.commit'
                  AND decision = 'allow'
                ORDER BY sequence
                """).fetchall()
            snapshot_ids: set[str] = set()
            for row in rows:
                try:
                    details = json.loads(row["details_json"])
                except (TypeError, json.JSONDecodeError) as exc:
                    raise AuditIntegrityError("snapshot publish audit details 无法解析") from exc
                snapshot_id = details.get("snapshot_id") if isinstance(details, dict) else None
                if not isinstance(snapshot_id, str) or not snapshot_id.strip():
                    raise AuditIntegrityError("snapshot publish audit 缺少 snapshot_id")
                snapshot_ids.add(snapshot_id)
            return frozenset(snapshot_ids)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            self.path,
            isolation_level=None,
            timeout=30.0,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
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

    def _append_in_transaction(
        self,
        connection: sqlite3.Connection,
        *,
        context: RunDataContext,
        action: str,
        decision: AuditDecision | str,
        reason: str,
        details: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        if not isinstance(context, RunDataContext):
            raise TypeError("context 必须是 RunDataContext")
        action = _required_text(action, "action")
        reason = _required_text(reason, "reason")
        try:
            normalized_decision = AuditDecision(decision)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"未知 audit decision: {decision!r}") from exc
        normalized_details = _canonical_details(details)

        state = connection.execute(
            "SELECT event_count, head_hash FROM data_access_audit_state WHERE singleton = 1"
        ).fetchone()
        if state is None:
            raise AuditIntegrityError("audit head state 缺失")
        sequence = int(state["event_count"]) + 1
        previous_hash = str(state["head_hash"])
        event_id = uuid4().hex
        created_at = datetime.now(UTC).isoformat(timespec="microseconds")
        payload = _event_payload(
            sequence=sequence,
            event_id=event_id,
            created_at=created_at,
            context=context,
            action=action,
            decision=normalized_decision,
            reason=reason,
            details=normalized_details,
            previous_hash=previous_hash,
        )
        event_hash = _hash_payload(payload)
        context_json = _canonical_json(context.to_dict())
        details_json = _canonical_json(normalized_details)

        connection.execute(
            """
            INSERT INTO data_access_audit_events (
                sequence, event_id, created_at, context_json, action, decision,
                reason, details_json, previous_hash, event_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sequence,
                event_id,
                created_at,
                context_json,
                action,
                normalized_decision.value,
                reason,
                details_json,
                previous_hash,
                event_hash,
            ),
        )
        connection.execute(
            """
            UPDATE data_access_audit_state
            SET event_count = ?, head_hash = ?
            WHERE singleton = 1
            """,
            (sequence, event_hash),
        )
        return AuditEvent(
            sequence=sequence,
            event_id=event_id,
            created_at=created_at,
            context=context,
            action=action,
            decision=normalized_decision,
            reason=reason,
            details=normalized_details,
            previous_hash=previous_hash,
            event_hash=event_hash,
        )

    def _verify_connection(self, connection: sqlite3.Connection) -> int:
        rows = connection.execute(
            "SELECT * FROM data_access_audit_events ORDER BY sequence"
        ).fetchall()
        previous_hash = _GENESIS_HASH
        for expected_sequence, row in enumerate(rows, start=1):
            if int(row["sequence"]) != expected_sequence:
                raise AuditIntegrityError("audit sequence 不连续")
            if row["previous_hash"] != previous_hash:
                raise AuditIntegrityError("audit previous_hash 链断裂")
            try:
                context = _context_from_json(row["context_json"])
                decision = AuditDecision(row["decision"])
                details = json.loads(row["details_json"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise AuditIntegrityError("audit payload 无法解析") from exc
            payload = _event_payload(
                sequence=expected_sequence,
                event_id=row["event_id"],
                created_at=row["created_at"],
                context=context,
                action=row["action"],
                decision=decision,
                reason=row["reason"],
                details=details,
                previous_hash=previous_hash,
            )
            expected_hash = _hash_payload(payload)
            if row["event_hash"] != expected_hash:
                raise AuditIntegrityError("audit event_hash 校验失败")
            previous_hash = expected_hash

        state = connection.execute(
            "SELECT event_count, head_hash FROM data_access_audit_state WHERE singleton = 1"
        ).fetchone()
        if state is None:
            raise AuditIntegrityError("audit head state 缺失")
        if int(state["event_count"]) != len(rows):
            raise AuditIntegrityError("audit event_count 与事件表不一致")
        if state["head_hash"] != previous_hash:
            raise AuditIntegrityError("audit head_hash 与事件链不一致")
        return len(rows)

    def _verify_append_head(self, connection: sqlite3.Connection) -> int:
        """Verify the transaction head without rescanning authenticated history."""
        trigger_names = {str(row["name"]) for row in connection.execute("""
                SELECT name FROM sqlite_master
                WHERE type = 'trigger'
                  AND name IN (
                    'data_access_audit_no_update',
                    'data_access_audit_no_delete'
                  )
                """).fetchall()}
        if trigger_names != {
            "data_access_audit_no_update",
            "data_access_audit_no_delete",
        }:
            raise AuditIntegrityError("audit append-only triggers 缺失")

        state = connection.execute(
            "SELECT event_count, head_hash FROM data_access_audit_state WHERE singleton = 1"
        ).fetchone()
        if state is None:
            raise AuditIntegrityError("audit head state 缺失")
        event_count = int(state["event_count"])
        head_hash = str(state["head_hash"])
        if event_count == 0:
            unexpected = connection.execute(
                "SELECT 1 FROM data_access_audit_events LIMIT 1"
            ).fetchone()
            if unexpected is not None or head_hash != _GENESIS_HASH:
                raise AuditIntegrityError("audit genesis state 无效")
            return 0

        row = connection.execute(
            "SELECT * FROM data_access_audit_events WHERE sequence = ?",
            (event_count,),
        ).fetchone()
        if row is None or row["event_hash"] != head_hash:
            raise AuditIntegrityError("audit head_hash 与末事件不一致")
        unexpected = connection.execute(
            "SELECT 1 FROM data_access_audit_events WHERE sequence > ? LIMIT 1",
            (event_count,),
        ).fetchone()
        if unexpected is not None:
            raise AuditIntegrityError("audit state 落后于事件表")
        expected_previous_hash = _GENESIS_HASH
        if event_count > 1:
            previous = connection.execute(
                "SELECT event_hash FROM data_access_audit_events WHERE sequence = ?",
                (event_count - 1,),
            ).fetchone()
            if previous is None:
                raise AuditIntegrityError("audit tail previous event 缺失")
            expected_previous_hash = str(previous["event_hash"])
        if row["previous_hash"] != expected_previous_hash:
            raise AuditIntegrityError("audit tail previous_hash 链断裂")
        try:
            context = _context_from_json(row["context_json"])
            decision = AuditDecision(row["decision"])
            details = json.loads(row["details_json"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise AuditIntegrityError("audit tail payload 无法解析") from exc
        payload = _event_payload(
            sequence=event_count,
            event_id=row["event_id"],
            created_at=row["created_at"],
            context=context,
            action=row["action"],
            decision=decision,
            reason=row["reason"],
            details=details,
            previous_hash=expected_previous_hash,
        )
        if _hash_payload(payload) != head_hash:
            raise AuditIntegrityError("audit tail event_hash 校验失败")
        return event_count

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS data_access_audit_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                event_count INTEGER NOT NULL CHECK (event_count >= 0),
                head_hash TEXT NOT NULL
            )
            """,
            f"""
            INSERT OR IGNORE INTO data_access_audit_state
                (singleton, event_count, head_hash)
            VALUES (1, 0, '{_GENESIS_HASH}')
            """,
            """
            CREATE TABLE IF NOT EXISTS data_access_audit_events (
                sequence INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                context_json TEXT NOT NULL,
                action TEXT NOT NULL,
                decision TEXT NOT NULL CHECK (decision IN ('allow', 'deny')),
                reason TEXT NOT NULL,
                details_json TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL UNIQUE
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS data_access_audit_no_update
            BEFORE UPDATE ON data_access_audit_events
            BEGIN
                SELECT RAISE(ABORT, 'data access audit is append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS data_access_audit_no_delete
            BEFORE DELETE ON data_access_audit_events
            BEGIN
                SELECT RAISE(ABORT, 'data access audit is append-only');
            END
            """,
        )
        for statement in statements:
            connection.execute(statement)

    def _prepare_path(self) -> None:
        requested = self.path.expanduser().absolute()
        try:
            assert_trusted_creation_boundary(
                requested.parent,
                label="audit database creation boundary",
            )
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        if requested.is_symlink():
            raise ValueError("audit database 不得是符号链接")
        requested.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if requested.parent.is_symlink():
            raise ValueError("audit database 的直接父目录不得是符号链接")
        self.path = requested.parent.resolve(strict=True) / requested.name
        try:
            assert_trusted_directory_ancestors(self.path.parent, label="audit database")
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        if self.path.exists():
            item_stat = self.path.stat(follow_symlinks=False)
            if not stat.S_ISREG(item_stat.st_mode):
                raise ValueError("audit database 路径不是普通文件")
            if item_stat.st_uid != os.geteuid() or item_stat.st_nlink != 1:
                raise ValueError("audit database 必须是当前用户唯一文件")
            if item_stat.st_mode & 0o022:
                raise ValueError("audit database 不得 group/world writable")


def _event_from_row(row: sqlite3.Row) -> AuditEvent:
    return AuditEvent(
        sequence=int(row["sequence"]),
        event_id=row["event_id"],
        created_at=row["created_at"],
        context=_context_from_json(row["context_json"]),
        action=row["action"],
        decision=AuditDecision(row["decision"]),
        reason=row["reason"],
        details=json.loads(row["details_json"]),
        previous_hash=row["previous_hash"],
        event_hash=row["event_hash"],
    )


def _event_payload(
    *,
    sequence: int,
    event_id: str,
    created_at: str,
    context: RunDataContext,
    action: str,
    decision: AuditDecision,
    reason: str,
    details: Mapping[str, Any],
    previous_hash: str,
) -> dict[str, Any]:
    return {
        "sequence": sequence,
        "event_id": event_id,
        "created_at": created_at,
        "context": context.to_dict(),
        "action": action,
        "decision": decision.value,
        "reason": reason,
        "details": dict(details),
        "previous_hash": previous_hash,
    }


def _context_from_json(payload: str) -> RunDataContext:
    raw = json.loads(payload)
    return RunDataContext(**raw)


def _canonical_details(details: Mapping[str, Any] | None) -> dict[str, Any]:
    if details is None:
        return {}
    if not isinstance(details, Mapping):
        raise TypeError("details 必须是 mapping")
    normalized = dict(details)
    # Round-trip both proves JSON safety and removes mutable/custom mapping values.
    return json.loads(_canonical_json(normalized))


def _canonical_json(payload: object) -> str:
    try:
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("audit payload 必须可稳定 JSON 序列化") from exc


def _hash_payload(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 不得为空")
    return value.strip()
