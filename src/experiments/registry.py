"""Append-only registry for experiment families and every attempted candidate."""

from __future__ import annotations

import hashlib
import json
import math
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

from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)

from .campaign import (
    CampaignError,
    CampaignLedgerEngine,
    CampaignRevision,
    CampaignSnapshot,
    LockedExposureReceipt,
    SignedCampaignDocument,
)

_GENESIS_HASH = "0" * 64
_FAMILY_EVENT_ATTEMPT = -1


class ExperimentStatus(str, Enum):
    """Status of one family definition, execution claim, or candidate stage."""

    REGISTERED = "registered"
    STARTED = "started"
    SUCCESS = "success"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    PRUNED = "pruned"
    LLM_ERROR = "llm_error"
    VALIDATION_ERROR = "validation_error"
    BACKTEST_ERROR = "backtest_error"
    ERROR = "error"
    PAUSED = "paused"
    FROZEN = "frozen"


class ExperimentIntegrityError(RuntimeError):
    """The experiment registry is malformed or its hash chain has changed."""


class ExperimentBudgetExhaustedError(ExperimentIntegrityError):
    """The immutable family has consumed its caller-declared execution budget."""


@dataclass(frozen=True, slots=True)
class ExperimentFamily:
    """A deterministic experiment definition shared by all of its attempts."""

    family_id: str
    experiment_type: str
    definition: dict[str, Any]
    created_event_hash: str


@dataclass(frozen=True, slots=True)
class ExperimentEvent:
    """One immutable event in the global experiment hash chain."""

    sequence: int
    event_id: str
    created_at: str
    context: dict[str, Any]
    family_id: str
    event_type: str
    attempt_number: int
    stage: str
    status: ExperimentStatus
    payload: dict[str, Any]
    previous_hash: str
    event_hash: str


@dataclass(frozen=True, slots=True)
class ExperimentRegistrySnapshot:
    """One authenticated, transaction-consistent view of the registry."""

    families: tuple[ExperimentFamily, ...]
    events: tuple[ExperimentEvent, ...]
    event_count: int
    head_hash: str


class ExperimentRegistry:
    """Register immutable families and count successful and failed attempts alike."""

    def __init__(
        self,
        path: str | Path,
        *,
        read_only: bool = False,
        campaign_authority: SignedCampaignDocument | None = None,
        campaign_trust_policy=None,
    ) -> None:
        if not isinstance(read_only, bool):
            raise TypeError("read_only 必须是 bool")
        self.read_only = read_only
        self.path = Path(path).expanduser()
        if self.read_only:
            self._prepare_read_only_path()
        else:
            self._prepare_path()
        self._campaign = CampaignLedgerEngine(self, campaign_authority, campaign_trust_policy)
        if self.read_only:
            self.verified_snapshot()
        else:
            with self._transaction() as connection:
                self._create_schema(connection)
                self._campaign.initialize(connection)
                self._verify_connection(connection)
            os.chmod(self.path, 0o600)

    def register_family(
        self,
        *,
        context: Mapping[str, Any] | object,
        experiment_type: str,
        definition: Mapping[str, Any],
        campaign_revision_hash: str | None = None,
    ) -> ExperimentFamily:
        """Create a deterministic family once; exact retries are idempotent."""
        self._require_writable()
        normalized_context = _canonical_mapping(_context_dict(context), "context")
        normalized_type = _required_text(experiment_type, "experiment_type")
        normalized_definition = _canonical_mapping(definition, "definition")
        if "campaign_binding" in normalized_definition:
            raise CampaignError("caller cannot self-construct or copy campaign_binding")
        legacy_family_id = _hash_payload(
            {
                "schema_version": "quantfactory.experiment-family.v1",
                "experiment_type": normalized_type,
                "definition": normalized_definition,
            }
        )
        revision = None
        if self._campaign.authority is not None and campaign_revision_hash is None:
            raise CampaignError(
                "global campaign authority requires explicit campaign_revision_hash"
            )
        if campaign_revision_hash is not None:
            revision = self.campaign_revision(campaign_revision_hash)
            self._campaign.validate_context(normalized_context, revision)
            normalized_definition["campaign_binding"] = self._campaign.binding(revision)
        family_id = _hash_payload(
            {
                "schema_version": "quantfactory.experiment-family.v1",
                "experiment_type": normalized_type,
                "definition": normalized_definition,
            }
        )
        with self._transaction() as connection:
            self._verify_connection(connection)
            if (
                revision is not None
                and connection.execute(
                    "SELECT 1 FROM experiment_families WHERE family_id = ?", (legacy_family_id,)
                ).fetchone()
                is not None
            ):
                raise CampaignError("historical unbound family cannot be retroactively certified")
            existing = connection.execute(
                "SELECT * FROM experiment_families WHERE family_id = ?",
                (family_id,),
            ).fetchone()
            if existing is not None:
                family = _family_from_row(existing)
                if (
                    family.experiment_type != normalized_type
                    or family.definition != normalized_definition
                ):
                    raise ExperimentIntegrityError("family_id 对应了不同实验定义")
                return family

            event = self._append_event(
                connection,
                context=normalized_context,
                family_id=family_id,
                event_type="family",
                attempt_number=_FAMILY_EVENT_ATTEMPT,
                stage="definition",
                status=ExperimentStatus.REGISTERED,
                payload={
                    "experiment_type": normalized_type,
                    "definition": normalized_definition,
                },
            )
            connection.execute(
                """
                INSERT INTO experiment_families (
                    family_id, experiment_type, definition_json, created_event_hash
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    family_id,
                    normalized_type,
                    _canonical_json(normalized_definition),
                    event.event_hash,
                ),
            )
            family = ExperimentFamily(
                family_id=family_id,
                experiment_type=normalized_type,
                definition=normalized_definition,
                created_event_hash=event.event_hash,
            )
            if revision is not None:
                self._campaign.family_bound(connection, family, revision)
            return family

    def record_attempt(
        self,
        *,
        context: Mapping[str, Any] | object,
        family_id: str,
        attempt_number: int,
        stage: str,
        status: ExperimentStatus | str,
        payload: Mapping[str, Any] | None = None,
    ) -> ExperimentEvent:
        """Append exactly one terminal outcome for a candidate stage."""
        self._require_writable()
        normalized_context = _canonical_mapping(_context_dict(context), "context")
        normalized_family_id = _sha256_text(family_id, "family_id")
        if isinstance(attempt_number, bool) or not isinstance(attempt_number, int):
            raise TypeError("attempt_number 必须是 int")
        if attempt_number < 0:
            raise ValueError("attempt_number 不得为负数")
        normalized_stage = _required_text(stage, "stage")
        try:
            normalized_status = ExperimentStatus(status)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"未知 experiment status: {status!r}") from exc
        if normalized_status is ExperimentStatus.REGISTERED:
            raise ValueError("attempt 不得使用 registered 状态")
        normalized_payload = _canonical_mapping(payload or {}, "payload")

        with self._transaction() as connection:
            self._verify_connection(connection)
            family = connection.execute(
                "SELECT * FROM experiment_families WHERE family_id = ?",
                (normalized_family_id,),
            ).fetchone()
            if family is None:
                raise ExperimentIntegrityError("实验 family 尚未注册")
            bound_family = _family_from_row(family)
            binding = bound_family.definition.get("campaign_binding")
            if binding is not None:
                revision = self._campaign.revision(connection, binding["campaign_revision_hash"])
                self._campaign.validate_context(normalized_context, revision)
                prior = connection.execute(
                    "SELECT 1 FROM experiment_events WHERE family_id=? AND run_id=? AND attempt_number=? AND status='started'",
                    (normalized_family_id, normalized_context.get("run_id"), attempt_number),
                ).fetchone()
                if prior is None or normalized_status is ExperimentStatus.STARTED:
                    raise CampaignError("campaign outcomes require a prior atomic execution claim")
            try:
                return self._append_event(
                    connection,
                    context=normalized_context,
                    family_id=normalized_family_id,
                    event_type="attempt",
                    attempt_number=attempt_number,
                    stage=normalized_stage,
                    status=normalized_status,
                    payload=normalized_payload,
                )
            except sqlite3.IntegrityError as exc:
                raise ExperimentIntegrityError(
                    "同一 family/run/attempt/stage 只能记录一次终态结果"
                ) from exc

    def claim_attempt(
        self,
        *,
        context: Mapping[str, Any] | object,
        family_id: str,
        attempt_number: int,
        stage: str,
        payload: Mapping[str, Any] | None = None,
        max_family_size: int | None = None,
        expected_campaign_head_hash: str | None = None,
        expected_campaign_history_hash: str | None = None,
    ) -> ExperimentEvent:
        """Atomically count and consume a stage before executing its callback.

        An interrupted callback leaves a permanent STARTED event. A retry cannot
        reopen the same data before discovering a duplicate terminal outcome.
        """
        self._require_writable()
        normalized_context = _canonical_mapping(_context_dict(context), "context")
        normalized_family_id = _sha256_text(family_id, "family_id")
        if isinstance(attempt_number, bool) or not isinstance(attempt_number, int):
            raise TypeError("attempt_number 必须是 int")
        if attempt_number < 0:
            raise ValueError("attempt_number 不得为负数")
        normalized_stage = _required_text(stage, "stage")
        normalized_payload = _canonical_mapping(payload or {}, "payload")
        if expected_campaign_head_hash is not None:
            _sha256_text(expected_campaign_head_hash, "expected_campaign_head_hash")
        if expected_campaign_history_hash is not None:
            _sha256_text(expected_campaign_history_hash, "expected_campaign_history_hash")
            if expected_campaign_head_hash is None:
                raise CampaignError("history-bound execution claim also requires the global head")
        if max_family_size is not None and (
            isinstance(max_family_size, bool)
            or not isinstance(max_family_size, int)
            or max_family_size < 1
        ):
            raise ValueError("max_family_size 必须是正整数")
        run_id = _required_text(normalized_context.get("run_id"), "context.run_id")
        claim_stage = f"{normalized_stage}.started"
        with self._transaction() as connection:
            self._verify_connection(connection)
            if expected_campaign_head_hash is not None:
                self._campaign.require()
                events = self._campaign._events(connection)
                head = events[-1].event_hash if events else _GENESIS_HASH
                if head != expected_campaign_head_hash:
                    raise CampaignError("execution approval global ledger head changed")
            family_row = connection.execute(
                "SELECT * FROM experiment_families WHERE family_id = ?",
                (normalized_family_id,),
            ).fetchone()
            if family_row is None:
                raise ExperimentIntegrityError("实验 family 尚未注册")
            if expected_campaign_history_hash is not None:
                binding = _family_from_row(family_row).definition.get("campaign_binding")
                if binding is None:
                    raise CampaignError("history-bound execution claim requires a campaign family")
                revision = self._campaign.revision(connection, binding["campaign_revision_hash"])
                families = tuple(
                    _family_from_row(row)
                    for row in connection.execute("SELECT * FROM experiment_families")
                )
                experiment_events = tuple(
                    _event_from_row(row)
                    for row in connection.execute(
                        "SELECT * FROM experiment_events ORDER BY sequence"
                    )
                )
                snapshot = self._campaign.snapshot(
                    connection, revision.campaign.campaign_id, families, experiment_events
                )
                if snapshot.history_hash != expected_campaign_history_hash:
                    raise CampaignError("execution approval complete campaign history changed")
            existing = connection.execute(
                """
                SELECT 1 FROM experiment_events
                WHERE family_id = ? AND run_id = ? AND attempt_number = ?
                    AND stage IN (?, ?)
                """,
                (normalized_family_id, run_id, attempt_number, normalized_stage, claim_stage),
            ).fetchone()
            if existing is not None:
                raise ExperimentIntegrityError(
                    "同一 family/run/attempt/stage 已开始或完成，禁止重试"
                )
            if max_family_size is not None:
                executions = connection.execute(
                    """
                    SELECT DISTINCT run_id, attempt_number FROM experiment_events
                    WHERE family_id = ? AND event_type = 'attempt'
                    """,
                    (normalized_family_id,),
                ).fetchall()
                keys = {(row["run_id"], row["attempt_number"]) for row in executions}
                if (run_id, attempt_number) not in keys and len(keys) >= max_family_size:
                    raise ExperimentBudgetExhaustedError("实验 family 已达到显式 max_family_size")
            started = self._append_event(
                connection,
                context=normalized_context,
                family_id=normalized_family_id,
                event_type="attempt",
                attempt_number=attempt_number,
                stage=claim_stage,
                status=ExperimentStatus.STARTED,
                payload=normalized_payload,
            )
            self._campaign.claim(
                connection,
                _family_from_row(family_row),
                normalized_context,
                attempt_number,
                normalized_stage,
                started,
            )
            return started

    def register_campaign(self, signed: SignedCampaignDocument) -> CampaignRevision:
        """Append an owner-signed root/revision; existing historical trials remain intact."""
        self._require_writable()
        with self._transaction() as connection:
            self._verify_connection(connection)
            families = tuple(
                _family_from_row(row)
                for row in connection.execute("SELECT * FROM experiment_families")
            )
            return self._campaign.register(connection, signed, families)

    def campaign_revision(self, revision_hash: str) -> CampaignRevision:
        """Read one verified revision from this authority's ledger."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            return self._campaign.revision(connection, revision_hash)

    @property
    def campaign_authority(self):
        """Return the independently verified global ledger identity, never an inferred one."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            self._campaign.require()
            return self._campaign.authority

    def assert_family_campaign(self, family_id: str, revision_hash: str | None):
        """Reject removed, changed, or retroactively invented family campaign binding."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            row = connection.execute(
                "SELECT * FROM experiment_families WHERE family_id=?", (family_id,)
            ).fetchone()
            if row is None:
                raise CampaignError("family not registered")
            binding = _family_from_row(row).definition.get("campaign_binding")
            if binding is None and revision_hash is None:
                return None
            if binding is None or binding["campaign_revision_hash"] != revision_hash:
                raise CampaignError("family campaign binding cannot be omitted or changed")
            return self._campaign.revision(connection, revision_hash)

    def campaign_snapshot(self, campaign_id: str):
        """Read every campaign family, claim and outcome in one consistent transaction."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            families = tuple(
                _family_from_row(row)
                for row in connection.execute(
                    "SELECT * FROM experiment_families ORDER BY family_id"
                )
            )
            events = tuple(
                _event_from_row(row)
                for row in connection.execute("SELECT * FROM experiment_events ORDER BY sequence")
            )
            return self._campaign.snapshot(connection, campaign_id, families, events)

    def campaign_ledger_events(self):
        """Return the authenticated global campaign chain, including seen Locked intervals."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            self._campaign.require()
            return self._campaign._events(connection)

    def campaign_snapshot_before_locked_exposure(
        self,
        receipt: LockedExposureReceipt,
        *,
        expected_history_hash: str,
    ) -> CampaignSnapshot:
        """Reconcile sealed M7 history with exactly one final authenticated exposure.

        The current full ledger is verified first. No later global event or
        changed campaign outcome may be hidden through historical truncation.
        This read-only reconstruction never releases the permanent exposure.
        """
        with self._transaction() as connection:
            self._verify_connection(connection)
            families = tuple(
                _family_from_row(row)
                for row in connection.execute(
                    "SELECT * FROM experiment_families ORDER BY family_id"
                )
            )
            events = tuple(
                _event_from_row(row)
                for row in connection.execute("SELECT * FROM experiment_events ORDER BY sequence")
            )
            return self._campaign.snapshot_before_locked(
                connection, receipt, expected_history_hash, families, events
            )

    def claim_locked_exposure(self, signed: SignedCampaignDocument):
        """Permanently reserve signed unseen dates before an independent evaluator reads."""
        self._require_writable()
        with self._transaction() as connection:
            self._verify_connection(connection)
            families = tuple(
                _family_from_row(row)
                for row in connection.execute("SELECT * FROM experiment_families")
            )
            return self._campaign.claim_locked(connection, signed, families)

    def verify_locked_exposure_receipt(self, receipt):
        """Authenticate a persistent signed reservation without returning any market data."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            self._campaign.require()
            if receipt.ledger_id != self._campaign.authority.ledger_id:
                raise CampaignError("Locked receipt belongs to another global ledger")
            match = next(
                (
                    event
                    for event in self._campaign._events(connection)
                    if event.event_hash == receipt.event_hash and event.sequence == receipt.sequence
                ),
                None,
            )
            if (
                match is None
                or match.kind != "locked_exposure"
                or match.payload != receipt.signed_request.to_dict()
            ):
                raise CampaignError("Locked exposure receipt is absent or altered")
            return receipt.signed_request.document

    def verify(self) -> int:
        """Verify the global event chain and family-definition bindings."""
        with self._transaction() as connection:
            return self._verify_connection(connection)

    def families(self) -> tuple[ExperimentFamily, ...]:
        with self._transaction() as connection:
            self._verify_connection(connection)
            rows = connection.execute(
                "SELECT * FROM experiment_families ORDER BY family_id"
            ).fetchall()
            return tuple(_family_from_row(row) for row in rows)

    def attempts(self, family_id: str) -> tuple[ExperimentEvent, ...]:
        normalized_family_id = _sha256_text(family_id, "family_id")
        with self._transaction() as connection:
            self._verify_connection(connection)
            rows = connection.execute(
                """
                SELECT * FROM experiment_events
                WHERE family_id = ? AND event_type = 'attempt'
                ORDER BY sequence
                """,
                (normalized_family_id,),
            ).fetchall()
            return tuple(_event_from_row(row) for row in rows)

    def events(self) -> tuple[ExperimentEvent, ...]:
        """Return an authenticated snapshot of the global append-only chain."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            rows = connection.execute(
                "SELECT * FROM experiment_events ORDER BY sequence"
            ).fetchall()
            return tuple(_event_from_row(row) for row in rows)

    def head_identity(self) -> tuple[int, str]:
        """Return the verified event count and current chain head hash."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            row = connection.execute(
                "SELECT event_count, head_hash FROM experiment_state WHERE singleton = 1"
            ).fetchone()
            if row is None:
                raise ExperimentIntegrityError("experiment head state 缺失")
            return int(row["event_count"]), str(row["head_hash"])

    def verified_snapshot(self) -> ExperimentRegistrySnapshot:
        """Return families, events, and head from one verified read transaction."""
        with self._transaction() as connection:
            self._verify_connection(connection)
            family_rows = connection.execute(
                "SELECT * FROM experiment_families ORDER BY family_id"
            ).fetchall()
            event_rows = connection.execute(
                "SELECT * FROM experiment_events ORDER BY sequence"
            ).fetchall()
            state = connection.execute(
                "SELECT event_count, head_hash FROM experiment_state WHERE singleton = 1"
            ).fetchone()
            if state is None:
                raise ExperimentIntegrityError("experiment head state 缺失")
            return ExperimentRegistrySnapshot(
                families=tuple(_family_from_row(row) for row in family_rows),
                events=tuple(_event_from_row(row) for row in event_rows),
                event_count=int(state["event_count"]),
                head_hash=str(state["head_hash"]),
            )

    def attempt_count(self, family_id: str) -> int:
        """Return all execution claims and outcomes, including failures."""
        return len(self.attempts(family_id))

    def candidate_count(self, family_id: str) -> int:
        """Count claimed executions once, including interrupted callbacks."""
        attempts = self.attempts(family_id)
        return len({(event.context["run_id"], event.attempt_number) for event in attempts})

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._verify_database_path(allow_missing=not self.read_only)
        if self.read_only:
            connection = sqlite3.connect(
                f"{self.path.as_uri()}?mode=ro",
                isolation_level=None,
                timeout=30.0,
                uri=True,
            )
        else:
            connection = sqlite3.connect(self.path, isolation_level=None, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        if self.read_only:
            connection.execute("PRAGMA query_only = ON")
        try:
            connection.execute("BEGIN" if self.read_only else "BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()
        self._verify_database_path(allow_missing=False)

    def _require_writable(self) -> None:
        if self.read_only:
            raise ExperimentIntegrityError("read-only experiment registry 禁止写入")

    def _append_event(
        self,
        connection: sqlite3.Connection,
        *,
        context: dict[str, Any],
        family_id: str,
        event_type: str,
        attempt_number: int,
        stage: str,
        status: ExperimentStatus,
        payload: dict[str, Any],
    ) -> ExperimentEvent:
        state = connection.execute(
            "SELECT event_count, head_hash FROM experiment_state WHERE singleton = 1"
        ).fetchone()
        if state is None:
            raise ExperimentIntegrityError("experiment head state 缺失")
        sequence = int(state["event_count"]) + 1
        previous_hash = str(state["head_hash"])
        event_id = uuid4().hex
        created_at = datetime.now(UTC).isoformat(timespec="microseconds")
        event_type = _required_text(event_type, "event_type")
        event_payload = _event_payload(
            sequence=sequence,
            event_id=event_id,
            created_at=created_at,
            context=context,
            family_id=family_id,
            event_type=event_type,
            attempt_number=attempt_number,
            stage=stage,
            status=status,
            payload=payload,
            previous_hash=previous_hash,
        )
        event_hash = _hash_payload(event_payload)
        connection.execute(
            """
            INSERT INTO experiment_events (
                sequence, event_id, created_at, context_json, run_id, family_id,
                event_type, attempt_number, stage, status, payload_json,
                previous_hash, event_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sequence,
                event_id,
                created_at,
                _canonical_json(context),
                _required_text(context.get("run_id"), "context.run_id"),
                family_id,
                event_type,
                attempt_number,
                stage,
                status.value,
                _canonical_json(payload),
                previous_hash,
                event_hash,
            ),
        )
        connection.execute(
            "UPDATE experiment_state SET event_count = ?, head_hash = ? WHERE singleton = 1",
            (sequence, event_hash),
        )
        return ExperimentEvent(
            sequence=sequence,
            event_id=event_id,
            created_at=created_at,
            context=context,
            family_id=family_id,
            event_type=event_type,
            attempt_number=attempt_number,
            stage=stage,
            status=status,
            payload=payload,
            previous_hash=previous_hash,
            event_hash=event_hash,
        )

    def _verify_connection(self, connection: sqlite3.Connection) -> int:
        rows = connection.execute("SELECT * FROM experiment_events ORDER BY sequence").fetchall()
        previous_hash = _GENESIS_HASH
        events_by_hash: dict[str, ExperimentEvent] = {}
        for expected_sequence, row in enumerate(rows, start=1):
            if int(row["sequence"]) != expected_sequence:
                raise ExperimentIntegrityError("experiment sequence 不连续")
            if row["previous_hash"] != previous_hash:
                raise ExperimentIntegrityError("experiment previous_hash 链断裂")
            event = _event_from_row(row)
            if row["run_id"] != event.context.get("run_id"):
                raise ExperimentIntegrityError("experiment run_id 与 context 不一致")
            expected_hash = _hash_payload(
                _event_payload(
                    sequence=event.sequence,
                    event_id=event.event_id,
                    created_at=event.created_at,
                    context=event.context,
                    family_id=event.family_id,
                    event_type=event.event_type,
                    attempt_number=event.attempt_number,
                    stage=event.stage,
                    status=event.status,
                    payload=event.payload,
                    previous_hash=event.previous_hash,
                )
            )
            if event.event_hash != expected_hash:
                raise ExperimentIntegrityError("experiment event_hash 校验失败")
            events_by_hash[event.event_hash] = event
            previous_hash = expected_hash

        state = connection.execute(
            "SELECT event_count, head_hash FROM experiment_state WHERE singleton = 1"
        ).fetchone()
        if state is None:
            raise ExperimentIntegrityError("experiment head state 缺失")
        if int(state["event_count"]) != len(rows) or state["head_hash"] != previous_hash:
            raise ExperimentIntegrityError("experiment head state 与事件链不一致")

        families = connection.execute("SELECT * FROM experiment_families").fetchall()
        known_family_ids = {row["family_id"] for row in families}
        for row in families:
            family = _family_from_row(row)
            event = events_by_hash.get(family.created_event_hash)
            if (
                event is None
                or event.event_type != "family"
                or event.family_id != family.family_id
                or event.status is not ExperimentStatus.REGISTERED
                or event.payload
                != {
                    "experiment_type": family.experiment_type,
                    "definition": family.definition,
                }
            ):
                raise ExperimentIntegrityError("experiment family 与注册事件不匹配")
            expected_family_id = _hash_payload(
                {
                    "schema_version": "quantfactory.experiment-family.v1",
                    "experiment_type": family.experiment_type,
                    "definition": family.definition,
                }
            )
            if family.family_id != expected_family_id:
                raise ExperimentIntegrityError("experiment family_id 校验失败")
        if any(event.family_id not in known_family_ids for event in events_by_hash.values()):
            raise ExperimentIntegrityError("experiment event 引用了未注册 family")
        self._campaign.verify(
            connection,
            tuple(events_by_hash.values()),
            tuple(_family_from_row(row) for row in families),
        )
        return len(rows)

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS experiment_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                event_count INTEGER NOT NULL CHECK (event_count >= 0),
                head_hash TEXT NOT NULL
            )
            """,
            f"""
            INSERT OR IGNORE INTO experiment_state (singleton, event_count, head_hash)
            VALUES (1, 0, '{_GENESIS_HASH}')
            """,
            """
            CREATE TABLE IF NOT EXISTS experiment_families (
                family_id TEXT PRIMARY KEY,
                experiment_type TEXT NOT NULL,
                definition_json TEXT NOT NULL,
                created_event_hash TEXT NOT NULL UNIQUE
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS experiment_events (
                sequence INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                context_json TEXT NOT NULL,
                run_id TEXT NOT NULL,
                family_id TEXT NOT NULL,
                event_type TEXT NOT NULL CHECK (event_type IN ('family', 'attempt')),
                attempt_number INTEGER NOT NULL CHECK (attempt_number >= -1),
                stage TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL UNIQUE,
                UNIQUE (family_id, run_id, attempt_number, stage)
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS experiment_events_no_update
            BEFORE UPDATE ON experiment_events
            BEGIN SELECT RAISE(ABORT, 'experiment events are append-only'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS experiment_events_no_delete
            BEFORE DELETE ON experiment_events
            BEGIN SELECT RAISE(ABORT, 'experiment events are append-only'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS experiment_families_no_update
            BEFORE UPDATE ON experiment_families
            BEGIN SELECT RAISE(ABORT, 'experiment families are append-only'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS experiment_families_no_delete
            BEFORE DELETE ON experiment_families
            BEGIN SELECT RAISE(ABORT, 'experiment families are append-only'); END
            """,
        )
        for statement in statements:
            connection.execute(statement)

    def _prepare_path(self) -> None:
        requested = self.path.expanduser().absolute()
        try:
            assert_trusted_creation_boundary(
                requested.parent,
                label="experiment registry creation boundary",
            )
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        if requested.is_symlink():
            raise ValueError("experiment registry 不得是符号链接")
        requested.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if requested.parent.is_symlink():
            raise ValueError("experiment registry 直接父目录不得是符号链接")
        self.path = requested.parent.resolve(strict=True) / requested.name
        try:
            assert_trusted_directory_ancestors(
                self.path.parent,
                label="experiment registry",
            )
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        self._verify_database_path(allow_missing=True)

    def _prepare_read_only_path(self) -> None:
        requested = self.path.expanduser().absolute()
        try:
            assert_trusted_creation_boundary(
                requested.parent,
                label="read-only experiment registry boundary",
            )
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        if requested.is_symlink():
            raise ValueError("experiment registry 不得是符号链接")
        if not requested.exists():
            raise ExperimentIntegrityError("experiment registry 数据库缺失")
        try:
            resolved_parent = requested.parent.resolve(strict=True)
            assert_trusted_directory_ancestors(
                resolved_parent,
                label="read-only experiment registry",
            )
        except (OSError, UnsafeFilesystemBoundary) as exc:
            raise ValueError(str(exc)) from exc
        self.path = resolved_parent / requested.name
        self._verify_database_path(allow_missing=False)

    def _verify_database_path(self, *, allow_missing: bool) -> None:
        if self.path.is_symlink():
            raise ExperimentIntegrityError("experiment registry 不得是符号链接")
        if not self.path.exists():
            if allow_missing:
                return
            raise ExperimentIntegrityError("experiment registry 数据库缺失")
        item_stat = self.path.stat(follow_symlinks=False)
        if (
            not stat.S_ISREG(item_stat.st_mode)
            or item_stat.st_uid != os.geteuid()
            or item_stat.st_nlink != 1
            or item_stat.st_mode & 0o022
        ):
            raise ExperimentIntegrityError("experiment registry 必须是当前用户的唯一私有文件")


def _event_payload(
    *,
    sequence: int,
    event_id: str,
    created_at: str,
    context: Mapping[str, Any],
    family_id: str,
    event_type: str,
    attempt_number: int,
    stage: str,
    status: ExperimentStatus,
    payload: Mapping[str, Any],
    previous_hash: str,
) -> dict[str, Any]:
    return {
        "sequence": sequence,
        "event_id": event_id,
        "created_at": created_at,
        "context": dict(context),
        "family_id": family_id,
        "event_type": event_type,
        "attempt_number": attempt_number,
        "stage": stage,
        "status": status.value,
        "payload": dict(payload),
        "previous_hash": previous_hash,
    }


def _event_from_row(row: sqlite3.Row) -> ExperimentEvent:
    try:
        context = _strict_json_loads(row["context_json"])
        payload = _strict_json_loads(row["payload_json"])
        status = ExperimentStatus(row["status"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ExperimentIntegrityError("experiment event payload 无法解析") from exc
    if not isinstance(context, dict) or not isinstance(payload, dict):
        raise ExperimentIntegrityError("experiment event context/payload 必须是 object")
    return ExperimentEvent(
        sequence=int(row["sequence"]),
        event_id=row["event_id"],
        created_at=row["created_at"],
        context=context,
        family_id=row["family_id"],
        event_type=row["event_type"],
        attempt_number=int(row["attempt_number"]),
        stage=row["stage"],
        status=status,
        payload=payload,
        previous_hash=row["previous_hash"],
        event_hash=row["event_hash"],
    )


def _family_from_row(row: sqlite3.Row) -> ExperimentFamily:
    try:
        definition = _strict_json_loads(row["definition_json"])
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ExperimentIntegrityError("experiment family definition 无法解析") from exc
    if not isinstance(definition, dict):
        raise ExperimentIntegrityError("experiment family definition 必须是 object")
    return ExperimentFamily(
        family_id=row["family_id"],
        experiment_type=row["experiment_type"],
        definition=definition,
        created_event_hash=row["created_event_hash"],
    )


def _context_dict(context: Mapping[str, Any] | object) -> Mapping[str, Any]:
    if isinstance(context, Mapping):
        return context
    to_dict = getattr(context, "to_dict", None)
    if not callable(to_dict):
        raise TypeError("context 必须是 mapping 或实现 to_dict()")
    raw = to_dict()
    if not isinstance(raw, Mapping):
        raise TypeError("context.to_dict() 必须返回 mapping")
    return raw


def _canonical_mapping(value: Mapping[str, Any], field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} 必须是 mapping")
    normalized = _normalize_json(dict(value), field=field)
    if not isinstance(normalized, dict):
        raise TypeError(f"{field} 必须是 object")
    return normalized


def _normalize_json(value: object, *, field: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field} 禁止 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"{field} 的键必须是非空字符串")
            normalized[key] = _normalize_json(item, field=f"{field}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [
            _normalize_json(item, field=f"{field}[{index}]") for index, item in enumerate(value)
        ]
    raise TypeError(f"{field} 包含不可序列化类型: {type(value).__name__}")


def _strict_json_loads(payload: str) -> object:
    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ExperimentIntegrityError(f"experiment JSON 存在重复键: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ExperimentIntegrityError(f"experiment JSON 禁止非有限常量: {value}")

    return json.loads(
        payload,
        object_pairs_hook=reject_duplicates,
        parse_constant=reject_constant,
    )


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
        raise ValueError("experiment payload 必须可稳定 JSON 序列化") from exc


def _hash_payload(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 不得为空")
    if any(ord(character) < 32 for character in value):
        raise ValueError(f"{field} 不得包含控制字符")
    return value.strip()


def _sha256_text(value: object, field: str) -> str:
    normalized = _required_text(value, field)
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise ValueError(f"{field} 必须是小写 SHA-256")
    return normalized
