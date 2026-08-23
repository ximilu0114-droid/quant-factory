"""M0 locked-OOS reservation metadata; deliberately no data read/evaluate API."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from .audit import AuditDecision, AuditLedger
from .types import AccessPurpose, DataPlane, DateWindow, RunDataContext, is_sha256

_RESERVATION_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")


class LockedVaultError(RuntimeError):
    """Raised when locked-vault metadata administration is refused."""

    label = "BLOCKED"

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"[{self.label}] {reason}")


class LockedVaultState(str, Enum):
    """M0 reservation lifecycle; no evaluated state exists."""

    RESERVED = "reserved"
    SEALED = "sealed"


@dataclass(frozen=True, slots=True)
class LockedManifestEntry:
    """Path-free-from-root content metadata for one regular vault object."""

    relative_path: str
    content_hash: str
    size_bytes: int

    def __post_init__(self) -> None:
        normalized = _validate_manifest_relative_path(self.relative_path)
        object.__setattr__(self, "relative_path", normalized)
        if not is_sha256(self.content_hash):
            raise ValueError("manifest entry content_hash 必须是完整 SHA-256")
        if not isinstance(self.size_bytes, int) or isinstance(self.size_bytes, bool):
            raise TypeError("manifest entry size_bytes 必须是整数")
        if self.size_bytes < 0:
            raise ValueError("manifest entry size_bytes 不得为负数")

    def to_dict(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "content_hash": self.content_hash,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class LockedManifest:
    """Sealable metadata only; it contains no vault root or access capability."""

    snapshot_id: str
    protocol_hash: str
    window: DateWindow
    entries: tuple[LockedManifestEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot_id, str) or not self.snapshot_id.strip():
            raise ValueError("manifest snapshot_id 不得为空")
        if not is_sha256(self.protocol_hash):
            raise ValueError("manifest protocol_hash 必须是完整 SHA-256")
        if not isinstance(self.window, DateWindow):
            raise TypeError("manifest window 必须是 DateWindow")
        entries = tuple(self.entries)
        if not entries:
            raise ValueError("locked manifest 至少需要一个 entry")
        if any(not isinstance(entry, LockedManifestEntry) for entry in entries):
            raise TypeError("manifest entries 必须是 LockedManifestEntry")
        paths = [entry.relative_path for entry in entries]
        if len(paths) != len(set(paths)):
            raise ValueError("manifest relative_path 不得重复")
        object.__setattr__(self, "entries", entries)

    @property
    def manifest_hash(self) -> str:
        """Return the canonical full SHA-256 of metadata and object digests."""
        return hashlib.sha256(
            json.dumps(
                self.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    @property
    def total_bytes(self) -> int:
        return sum(entry.size_bytes for entry in self.entries)

    def to_dict(self) -> dict[str, object]:
        return {
            "snapshot_id": self.snapshot_id,
            "protocol_hash": self.protocol_hash,
            "window": self.window.to_dict(),
            "entries": [entry.to_dict() for entry in self.entries],
        }


@dataclass(frozen=True, slots=True)
class LockedVaultStatus:
    """Redacted reservation status with no filesystem location or object names."""

    reservation_id: str
    state: LockedVaultState
    window: DateWindow
    snapshot_id: str
    protocol_hash: str
    manifest_hash: str | None
    file_count: int
    total_bytes: int
    eval_access_count: int
    created_at: str
    sealed_at: str | None


class LockedVaultAdmin:
    """Reserve, seal, and inspect locked metadata without opening locked data."""

    def __init__(self, audit: AuditLedger) -> None:
        if not isinstance(audit, AuditLedger):
            raise TypeError("audit 必须是 AuditLedger")
        self._audit = audit
        with self._audit._transaction() as connection:
            self._create_schema(connection)

    def reserve(
        self,
        *,
        context: RunDataContext,
        reservation_id: str,
        window: DateWindow,
    ) -> LockedVaultStatus:
        """Create a metadata-only reservation; no vault path is accepted or opened."""
        self._validate_admin_request(context, reservation_id, "locked.reserve")
        if not isinstance(window, DateWindow):
            self._deny(context, "locked.reserve", "window 必须是完整 DateWindow", reservation_id)
        created_at = datetime.now(UTC).isoformat(timespec="microseconds")
        denied: LockedVaultError | None = None
        status: LockedVaultStatus | None = None
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            existing = connection.execute(
                "SELECT 1 FROM locked_vault_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if existing is not None:
                denied = LockedVaultError("reservation_id 已存在")
                self._audit._append_in_transaction(
                    connection,
                    context=context,
                    action="locked.reserve",
                    decision=AuditDecision.DENY,
                    reason=denied.reason,
                    details={"reservation_id": reservation_id},
                )
            else:
                connection.execute(
                    """
                    INSERT INTO locked_vault_reservations (
                        reservation_id, state, window_start, window_end, snapshot_id,
                        protocol_hash, manifest_hash, file_count, total_bytes,
                        eval_access_count, created_at, sealed_at
                    ) VALUES (?, 'reserved', ?, ?, ?, ?, NULL, 0, 0, 0, ?, NULL)
                    """,
                    (
                        reservation_id,
                        window.start.isoformat(),
                        window.end.isoformat(),
                        context.snapshot_id,
                        context.protocol_hash,
                        created_at,
                    ),
                )
                self._audit._append_in_transaction(
                    connection,
                    context=context,
                    action="locked.reserve",
                    decision=AuditDecision.ALLOW,
                    reason="locked OOS metadata reserved",
                    details={
                        "reservation_id": reservation_id,
                        "window": window.to_dict(),
                    },
                )
                row = connection.execute(
                    "SELECT * FROM locked_vault_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                status = _status_from_row(row)
        if denied is not None:
            raise denied
        assert status is not None
        return status

    def seal(
        self,
        *,
        context: RunDataContext,
        reservation_id: str,
        manifest: LockedManifest,
    ) -> LockedVaultStatus:
        """Seal caller-supplied metadata after exact reservation identity checks."""
        self._validate_admin_request(context, reservation_id, "locked.seal")
        if not isinstance(manifest, LockedManifest):
            self._deny(context, "locked.seal", "manifest 类型无效", reservation_id)
        sealed_at = datetime.now(UTC).isoformat(timespec="microseconds")
        denied: LockedVaultError | None = None
        status: LockedVaultStatus | None = None
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            row = connection.execute(
                "SELECT * FROM locked_vault_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            reason = self._seal_denial_reason(row, context, manifest)
            if reason is not None:
                denied = LockedVaultError(reason)
                self._audit._append_in_transaction(
                    connection,
                    context=context,
                    action="locked.seal",
                    decision=AuditDecision.DENY,
                    reason=reason,
                    details={"reservation_id": reservation_id},
                )
            else:
                connection.execute(
                    """
                    UPDATE locked_vault_reservations
                    SET state = 'sealed', manifest_hash = ?, file_count = ?,
                        total_bytes = ?, sealed_at = ?
                    WHERE reservation_id = ?
                    """,
                    (
                        manifest.manifest_hash,
                        len(manifest.entries),
                        manifest.total_bytes,
                        sealed_at,
                        reservation_id,
                    ),
                )
                self._audit._append_in_transaction(
                    connection,
                    context=context,
                    action="locked.seal",
                    decision=AuditDecision.ALLOW,
                    reason="locked OOS metadata sealed",
                    details={
                        "reservation_id": reservation_id,
                        "manifest_hash": manifest.manifest_hash,
                        "file_count": len(manifest.entries),
                        "total_bytes": manifest.total_bytes,
                    },
                )
                row = connection.execute(
                    "SELECT * FROM locked_vault_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                status = _status_from_row(row)
        if denied is not None:
            raise denied
        assert status is not None
        return status

    def status(
        self,
        *,
        context: RunDataContext,
        reservation_id: str,
    ) -> LockedVaultStatus:
        """Return redacted metadata and audit the status lookup."""
        self._validate_admin_request(context, reservation_id, "locked.status")
        denied: LockedVaultError | None = None
        status: LockedVaultStatus | None = None
        with self._audit._transaction() as connection:
            self._audit._verify_connection(connection)
            row = connection.execute(
                "SELECT * FROM locked_vault_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if row is None:
                denied = LockedVaultError("reservation_id 不存在")
                self._audit._append_in_transaction(
                    connection,
                    context=context,
                    action="locked.status",
                    decision=AuditDecision.DENY,
                    reason=denied.reason,
                    details={"reservation_id": reservation_id},
                )
            else:
                self._audit._append_in_transaction(
                    connection,
                    context=context,
                    action="locked.status",
                    decision=AuditDecision.ALLOW,
                    reason="locked OOS metadata status returned",
                    details={
                        "reservation_id": reservation_id,
                        "state": row["state"],
                        "eval_access_count": row["eval_access_count"],
                    },
                )
                status = _status_from_row(row)
        if denied is not None:
            raise denied
        assert status is not None
        return status

    def _validate_admin_request(
        self,
        context: RunDataContext,
        reservation_id: str,
        action: str,
    ) -> None:
        if not isinstance(context, RunDataContext):
            raise TypeError("context 必须是 RunDataContext")
        if context.plane is not DataPlane.LOCKED:
            self._deny(context, action, "locked admin 必须使用 LOCKED data plane", reservation_id)
        if context.purpose is not AccessPurpose.LOCKED_ADMIN:
            self._deny(context, action, "locked admin context purpose 无效", reservation_id)
        if (
            not isinstance(reservation_id, str)
            or _RESERVATION_ID_RE.fullmatch(reservation_id) is None
        ):
            self._deny(context, action, "reservation_id 格式非法", "<invalid>")

    def _deny(
        self,
        context: RunDataContext,
        action: str,
        reason: str,
        reservation_id: str,
    ) -> None:
        self._audit.append(
            context=context,
            action=action,
            decision=AuditDecision.DENY,
            reason=reason,
            details={"reservation_id": reservation_id},
        )
        raise LockedVaultError(reason)

    @staticmethod
    def _seal_denial_reason(
        row: sqlite3.Row | None,
        context: RunDataContext,
        manifest: LockedManifest,
    ) -> str | None:
        if row is None:
            return "reservation_id 不存在"
        if row["state"] != LockedVaultState.RESERVED.value:
            return "reservation 已封存，禁止再次 seal"
        if row["snapshot_id"] != context.snapshot_id:
            return "context snapshot_id 与 reservation 不一致"
        if row["protocol_hash"] != context.protocol_hash:
            return "context protocol_hash 与 reservation 不一致"
        if manifest.snapshot_id != row["snapshot_id"]:
            return "manifest snapshot_id 与 reservation 不一致"
        if manifest.protocol_hash != row["protocol_hash"]:
            return "manifest protocol_hash 与 reservation 不一致"
        if manifest.window != DateWindow(row["window_start"], row["window_end"]):
            return "manifest window 与 reservation 不一致"
        return None

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS locked_vault_reservations (
                reservation_id TEXT PRIMARY KEY,
                state TEXT NOT NULL CHECK (state IN ('reserved', 'sealed')),
                window_start TEXT NOT NULL,
                window_end TEXT NOT NULL,
                snapshot_id TEXT NOT NULL,
                protocol_hash TEXT NOT NULL,
                manifest_hash TEXT,
                file_count INTEGER NOT NULL CHECK (file_count >= 0),
                total_bytes INTEGER NOT NULL CHECK (total_bytes >= 0),
                eval_access_count INTEGER NOT NULL CHECK (eval_access_count = 0),
                created_at TEXT NOT NULL,
                sealed_at TEXT
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS locked_vault_no_delete
            BEFORE DELETE ON locked_vault_reservations
            BEGIN
                SELECT RAISE(ABORT, 'locked reservation cannot be deleted');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS locked_vault_guard_update
            BEFORE UPDATE ON locked_vault_reservations
            WHEN NOT (
                OLD.state = 'reserved' AND NEW.state = 'sealed'
                AND NEW.reservation_id = OLD.reservation_id
                AND NEW.window_start = OLD.window_start
                AND NEW.window_end = OLD.window_end
                AND NEW.snapshot_id = OLD.snapshot_id
                AND NEW.protocol_hash = OLD.protocol_hash
                AND OLD.manifest_hash IS NULL AND NEW.manifest_hash IS NOT NULL
                AND OLD.file_count = 0 AND NEW.file_count > 0
                AND OLD.total_bytes = 0 AND NEW.total_bytes >= 0
                AND OLD.eval_access_count = 0 AND NEW.eval_access_count = 0
                AND NEW.created_at = OLD.created_at
                AND OLD.sealed_at IS NULL AND NEW.sealed_at IS NOT NULL
            )
            BEGIN
                SELECT RAISE(ABORT, 'invalid locked reservation transition');
            END
            """,
        )
        for statement in statements:
            connection.execute(statement)


def _status_from_row(row: sqlite3.Row | None) -> LockedVaultStatus:
    if row is None:
        raise LockedVaultError("reservation metadata 缺失")
    return LockedVaultStatus(
        reservation_id=row["reservation_id"],
        state=LockedVaultState(row["state"]),
        window=DateWindow(row["window_start"], row["window_end"]),
        snapshot_id=row["snapshot_id"],
        protocol_hash=row["protocol_hash"],
        manifest_hash=row["manifest_hash"],
        file_count=int(row["file_count"]),
        total_bytes=int(row["total_bytes"]),
        eval_access_count=int(row["eval_access_count"]),
        created_at=row["created_at"],
        sealed_at=row["sealed_at"],
    )


def _validate_manifest_relative_path(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("manifest relative_path 不得为空")
    path = Path(value)
    if path.is_absolute() or not path.parts or path == Path("."):
        raise ValueError("manifest relative_path 必须是非空相对路径")
    if ".." in path.parts:
        raise ValueError("manifest relative_path 禁止路径穿越")
    normalized = path.as_posix()
    if normalized != value:
        raise ValueError("manifest relative_path 必须使用规范 POSIX 相对路径")
    return normalized
