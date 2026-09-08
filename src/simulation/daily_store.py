"""Append-only local history and process exclusion for daily paper decisions."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import stat
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from src.data_access.fs_safety import (
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)


def canonical(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class DailySimulationError(ValueError):
    """A daily plan cannot be produced or trusted."""


class DailyStore:
    """Keep configuration, failures, decisions and replay proofs in one hash chain."""

    def __init__(self, path: Path):
        self.path = Path(path).absolute()
        assert_trusted_creation_boundary(self.path.parent, label="daily store")
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        assert_trusted_directory_ancestors(self.path.parent, label="daily store")
        for candidate in (self.path, Path(f"{self.path}.lock")):
            if candidate.is_symlink() or (candidate.exists() and not candidate.is_file()):
                raise DailySimulationError("每日模拟盘存储路径不安全")
            if candidate.exists() and candidate.stat().st_nlink != 1:
                raise DailySimulationError("每日模拟盘存储不得是硬链接")
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, tracking_id TEXT NOT NULL,
                    session TEXT NOT NULL, created_at TEXT NOT NULL, payload TEXT NOT NULL,
                    previous_hash TEXT NOT NULL, event_hash TEXT NOT NULL UNIQUE
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_daily_proof
                ON events(kind, tracking_id, session) WHERE kind IN ('PLAN', 'REPLAY', 'CALENDAR');
                CREATE TRIGGER IF NOT EXISTS immutable_update BEFORE UPDATE ON events
                BEGIN SELECT RAISE(ABORT, 'daily history is append-only'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_delete BEFORE DELETE ON events
                BEGIN SELECT RAISE(ABORT, 'daily history is append-only'); END;
            """)
        self.path.chmod(0o600)

    @contextmanager
    def connection(self):
        if self.path.is_symlink():
            raise DailySimulationError("每日模拟盘存储路径不安全")
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        try:
            with db:
                yield db
        finally:
            db.close()

    @contextmanager
    def exclusive(self):
        """Exclude concurrent runs/configuration changes across Web processes."""
        fd = os.open(f"{self.path}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise DailySimulationError("每日模拟盘运行锁不安全")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise DailySimulationError("每日模拟盘正在运行，请等待当前任务完成") from None
            yield
        finally:
            os.close(fd)

    @staticmethod
    def _verified(rows):
        events = []
        previous = "0" * 64
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item["payload"])
            body = {key: item[key] for key in item if key != "event_hash"}
            if item["previous_hash"] != previous or digest(body) != item["event_hash"]:
                raise DailySimulationError("每日模拟盘历史校验失败")
            if item["seq"] != len(events) + 1:
                raise DailySimulationError("每日模拟盘历史不连续")
            previous = item["event_hash"]
            events.append(item)
        return events

    def events(self) -> list[dict]:
        with self.connection() as db:
            return self._verified(db.execute("SELECT * FROM events ORDER BY seq").fetchall())

    def append(self, kind: str, tracking_id: str, session: str, payload: dict) -> dict:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = self._verified(db.execute("SELECT * FROM events ORDER BY seq").fetchall())
            if kind in {"PLAN", "REPLAY", "CALENDAR"}:
                existing = next(
                    (
                        e
                        for e in previous
                        if e["kind"] == kind
                        and e["tracking_id"] == tracking_id
                        and e["session"] == session
                    ),
                    None,
                )
                if existing:
                    if existing["payload"] != payload:
                        raise DailySimulationError("同一交易日已有冻结记录，禁止改写")
                    return existing
            body = {
                "seq": len(previous) + 1,
                "kind": kind,
                "tracking_id": tracking_id,
                "session": session,
                "created_at": datetime.now(UTC).isoformat(),
                "payload": payload,
                "previous_hash": previous[-1]["event_hash"] if previous else "0" * 64,
            }
            event = {**body, "event_hash": digest(body)}
            db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event["seq"],
                    kind,
                    tracking_id,
                    session,
                    event["created_at"],
                    canonical(payload),
                    event["previous_hash"],
                    event["event_hash"],
                ),
            )
            return event

    def busy(self) -> bool:
        """Check the OS lock, so an interrupted process cannot remain RUNNING forever."""
        try:
            with self.exclusive():
                return False
        except DailySimulationError as exc:
            if "正在运行" in str(exc):
                return True
            raise

    def configuration(self) -> dict | None:
        for event in reversed(self.events()):
            if event["kind"] == "CONFIGURED":
                return event["payload"]
        return None
