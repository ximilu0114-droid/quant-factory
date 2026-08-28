"""Persistent local Web job supervision and in-process event streaming.

The HTTP mutation gate remains closed.  This adapter defines the contract that must
be used when it is eventually opened: callers provide a stable idempotency key and a
request hash, lifecycle state is append-only, and cancellation is not reported as
complete until a terminable adapter confirms that the underlying work stopped.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from src.utils.paths import WEB_JOB_REGISTRY_PATH
from src.utils.redaction import redact_secrets
from src.web.job_registry import (
    PersistentJob,
    PersistentJobError,
    PersistentJobRegistry,
    PersistentJobStatus,
)

EventType = Literal["log", "progress", "metric", "artifact", "error", "done", "stream"]
JobStatus = Literal[
    "pending",
    "running",
    "cancel_requested",
    "cancelled",
    "done",
    "error",
    "interrupted",
]
CancellationAdapter = Callable[[], Awaitable[bool]]

_TERMINAL_STATUS_VALUES = frozenset({"cancelled", "done", "error", "interrupted"})


class JobCancellationConfirmed(RuntimeError):
    """Raised only after cooperative work has actually stopped at a safe point."""


class JobResultFailure(RuntimeError):
    """Raised when a worker returns an explicit failure instead of throwing it."""


@dataclass
class JobEvent:
    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, object]:
        return {"type": self.type, "payload": self.payload, "ts": self.ts}


@dataclass
class Job:
    job_id: str
    name: str
    status: JobStatus = "pending"
    submitted_at: str = ""
    started_at: str = ""
    finished_at: str = ""
    request_hash: str = ""
    queue: asyncio.Queue[JobEvent] = field(default_factory=asyncio.Queue)
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    cancellation_adapter: CancellationAdapter | None = field(default=None, repr=False)
    _task: asyncio.Task[None] | None = field(default=None, repr=False)

    def is_cancelled(self) -> bool:
        """Return whether cancellation was requested, not whether it has completed."""
        return self.cancel_event.is_set()

    @property
    def terminal(self) -> bool:
        return self.status in _TERMINAL_STATUS_VALUES

    async def send(self, event: JobEvent) -> None:
        await self.queue.put(event)

    async def send_log(self, message: str, level: str = "info") -> None:
        await self.send(JobEvent(type="log", payload={"message": message, "level": level}))

    async def send_progress(self, current: int, total: int, label: str = "") -> None:
        await self.send(
            JobEvent(
                type="progress",
                payload={"current": current, "total": total, "label": label},
            )
        )

    async def send_metric(self, metrics: dict[str, Any]) -> None:
        await self.send(JobEvent(type="metric", payload=metrics))

    async def send_artifact(self, kind: str, path: str, **extra: Any) -> None:
        await self.send(JobEvent(type="artifact", payload={"kind": kind, "path": path, **extra}))

    async def send_error(self, message: str) -> None:
        await self.send(JobEvent(type="error", payload={"message": message}))

    async def send_stream(self, text: str) -> None:
        await self.send(JobEvent(type="stream", payload={"text": text}))

    async def send_terminal_event(self) -> None:
        await self.send(
            JobEvent(
                type="done",
                payload={
                    "status": self.status,
                    "result": self.result,
                    "error": self.error,
                },
            )
        )


_JOBS: dict[str, Job] = {}
_STATE_LOCK = threading.RLock()
_REGISTRY: PersistentJobRegistry | None = None


def canonical_job_request_hash(name: str, payload: Mapping[str, object]) -> str:
    """Hash a Web request without persisting its potentially sensitive body."""
    if not isinstance(name, str) or not name.strip():
        raise PersistentJobError("job name 不得为空")
    normalized = _normalize_json(dict(payload), "payload")
    body = {
        "schema_version": "quantfactory.web-job-request.v1",
        "name": name.strip(),
        "payload": normalized,
    }
    encoded = json.dumps(
        body,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def configure_job_registry(
    path: str | Path = WEB_JOB_REGISTRY_PATH,
    *,
    recover: bool = True,
) -> tuple[PersistentJob, ...]:
    """Select a durable registry and optionally close stale nonterminal states.

    Recovery never retries work.  A missing worker lease after process restart is
    represented as ``interrupted``; the owner must submit a new explicit idempotency
    key to run the research task again.
    """
    global _REGISTRY
    registry = PersistentJobRegistry(path)
    recovered = (
        registry.recover_interrupted(
            actor="web-supervisor",
            reason="process initialized without a surviving worker lease",
        )
        if recover
        else ()
    )
    with _STATE_LOCK:
        _REGISTRY = registry
        _JOBS.clear()
        for persisted in registry.jobs():
            _JOBS[persisted.job_id] = _job_from_persistent(persisted)
    return recovered


def _registry() -> PersistentJobRegistry:
    with _STATE_LOCK:
        if _REGISTRY is None:
            configure_job_registry()
        if _REGISTRY is None:  # pragma: no cover - defensive narrowing
            raise PersistentJobError("persistent job registry 初始化失败")
        return _REGISTRY


async def create_job(
    name: str,
    *,
    idempotency_key: str,
    request_hash: str,
    actor: str = "local-owner",
    cancellation_adapter: CancellationAdapter | None = None,
) -> tuple[Job, bool]:
    """Create or recover one exact job identity.

    The boolean is true only for a new pending submission.  Exact retries return the
    same object and cannot start a second worker.
    """
    registry = _registry()
    with _STATE_LOCK:
        persisted = registry.submit(
            name=name,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            actor=actor,
        )
        existing = _JOBS.get(persisted.job_id)
        if existing is not None:
            if cancellation_adapter is not None and existing.cancellation_adapter is None:
                existing.cancellation_adapter = cancellation_adapter
            return existing, False
        job = _job_from_persistent(persisted)
        job.cancellation_adapter = cancellation_adapter
        _JOBS[job.job_id] = job
        return job, persisted.status is PersistentJobStatus.PENDING


async def get_job(job_id: str) -> Job | None:
    with _STATE_LOCK:
        existing = _JOBS.get(job_id)
        if existing is not None:
            return existing
    persisted = _registry().get(job_id)
    if persisted is None:
        return None
    with _STATE_LOCK:
        return _JOBS.setdefault(job_id, _job_from_persistent(persisted))


def list_jobs() -> list[dict[str, object]]:
    registry = _registry()
    persisted_jobs = registry.jobs()
    with _STATE_LOCK:
        for persisted in persisted_jobs:
            cached = _JOBS.get(persisted.job_id)
            if cached is None:
                _JOBS[persisted.job_id] = _job_from_persistent(persisted)
            else:
                _apply_persistent(cached, persisted)
        return [_job_summary(_JOBS[item.job_id]) for item in persisted_jobs]


def get_job_history(job_id: str) -> dict[str, object] | None:
    """Return one verified persistent job and its append-only transition chain."""
    registry = _registry()
    persisted = registry.get(job_id)
    if persisted is None:
        return None
    events = registry.events(job_id)
    event_count, chain_head_hash = registry.head_identity()
    return {
        "job": persisted.to_dict(),
        "events": [event.to_dict() for event in events],
        "registry": {
            "event_count": event_count,
            "chain_head_hash": chain_head_hash,
        },
    }


async def cancel_job(job_id: str) -> bool:
    """Request cancellation; only a confirmed adapter may mark it cancelled."""
    job = await get_job(job_id)
    if job is None or job.terminal:
        return False
    registry = _registry()
    job.cancel_event.set()
    if job.status == "pending":
        persisted = registry.transition(
            job_id=job.job_id,
            status=PersistentJobStatus.CANCELLED,
            actor="local-owner",
            reason="cancelled before a worker started",
        )
        _apply_persistent(job, persisted)
        await job.send_terminal_event()
        return True
    if job.status == "running":
        persisted = registry.transition(
            job_id=job.job_id,
            status=PersistentJobStatus.CANCEL_REQUESTED,
            actor="local-owner",
            reason="owner requested cancellation; worker termination not yet confirmed",
        )
        _apply_persistent(job, persisted)
    if job.cancellation_adapter is None:
        await job.send_log(
            "已记录取消请求；当前底层工作不支持可证明强制终止，状态保持 cancel_requested。",
            level="warning",
        )
        return True
    try:
        confirmed = await job.cancellation_adapter()
    except Exception as exc:  # noqa: BLE001
        safe_error = redact_secrets(exc)
        logger.error(f"job {job.job_id} cancellation adapter failed: {safe_error}")
        await job.send_error(safe_error)
        return True
    if not confirmed:
        await job.send_log("取消适配器未确认底层工作已终止。", level="warning")
        return True
    persisted = registry.get(job.job_id)
    if persisted is None:
        raise PersistentJobError("cancelled job 在 persistent registry 中不存在")
    if persisted.status not in {
        PersistentJobStatus.CANCELLED,
        PersistentJobStatus.DONE,
        PersistentJobStatus.ERROR,
        PersistentJobStatus.INTERRUPTED,
    }:
        persisted = registry.transition(
            job_id=job.job_id,
            status=PersistentJobStatus.CANCELLED,
            actor="web-supervisor",
            reason="terminable adapter confirmed underlying worker exit",
        )
    was_terminal = job.terminal
    _apply_persistent(job, persisted)
    if not was_terminal:
        await job.send_terminal_event()
    return True


async def run_coro_as_job(
    name: str,
    coro_factory: Callable[[Job], Awaitable[dict[str, Any] | None]],
    *,
    idempotency_key: str,
    request_hash: str,
    actor: str = "local-owner",
    cancellation_adapter: CancellationAdapter | None = None,
) -> Job:
    """Persist identity before starting exactly one in-process coroutine."""
    job, newly_submitted = await create_job(
        name,
        idempotency_key=idempotency_key,
        request_hash=request_hash,
        actor=actor,
        cancellation_adapter=cancellation_adapter,
    )
    if not newly_submitted:
        return job
    registry = _registry()
    persisted = registry.transition(
        job_id=job.job_id,
        status=PersistentJobStatus.RUNNING,
        actor="web-supervisor",
        reason="in-process worker started",
    )
    _apply_persistent(job, persisted)

    async def _wrapper() -> None:
        try:
            result = await coro_factory(job)
            safe_result = _safe_job_result(result or {})
            failure_reason = _returned_failure_reason(safe_result)
            if failure_reason:
                raise JobResultFailure(failure_reason)
            persisted_result = _transition_unless_terminal(
                registry,
                job_id=job.job_id,
                status=PersistentJobStatus.DONE,
                actor="web-supervisor",
                reason="worker returned and result was durably committed",
                result=safe_result,
            )
        except JobCancellationConfirmed:
            persisted_result = _transition_unless_terminal(
                registry,
                job_id=job.job_id,
                status=PersistentJobStatus.CANCELLED,
                actor="web-supervisor",
                reason="cooperative worker confirmed safe termination",
            )
        except asyncio.CancelledError:
            persisted_result = _transition_unless_terminal(
                registry,
                job_id=job.job_id,
                status=PersistentJobStatus.INTERRUPTED,
                actor="web-supervisor",
                reason="supervisor task ended without proof that underlying work terminated",
                error="supervisor task interrupted",
            )
        except Exception as exc:  # noqa: BLE001
            safe_error = redact_secrets(exc)
            logger.error(f"job {job.job_id} failed: {safe_error}")
            await job.send_error(safe_error)
            persisted_result = _transition_unless_terminal(
                registry,
                job_id=job.job_id,
                status=PersistentJobStatus.ERROR,
                actor="web-supervisor",
                reason="worker raised a redacted error",
                error=safe_error,
            )
        was_terminal = job.terminal
        _apply_persistent(job, persisted_result)
        if not was_terminal:
            await job.send_terminal_event()

    job._task = asyncio.create_task(_wrapper())
    logger.info(f"job created: {job.job_id} ({name})")
    return job


def _job_from_persistent(persisted: PersistentJob) -> Job:
    job = Job(job_id=persisted.job_id, name=persisted.name)
    _apply_persistent(job, persisted)
    if persisted.status is PersistentJobStatus.CANCEL_REQUESTED:
        job.cancel_event.set()
    return job


def _transition_unless_terminal(
    registry: PersistentJobRegistry,
    *,
    job_id: str,
    status: PersistentJobStatus,
    actor: str,
    reason: str,
    result: Mapping[str, object] | None = None,
    error: str = "",
) -> PersistentJob:
    """Make worker completion race safely with a confirmed cancellation adapter."""
    current = registry.get(job_id)
    if current is None:
        raise PersistentJobError("worker job 在 persistent registry 中不存在")
    if current.status in {
        PersistentJobStatus.CANCELLED,
        PersistentJobStatus.DONE,
        PersistentJobStatus.ERROR,
        PersistentJobStatus.INTERRUPTED,
    }:
        return current
    try:
        return registry.transition(
            job_id=job_id,
            status=status,
            actor=actor,
            reason=reason,
            result=result,
            error=error,
        )
    except PersistentJobError:
        # Another local process may have committed a terminal outcome between
        # ``get`` and ``transition``.  Preserve that outcome; never overwrite it.
        latest = registry.get(job_id)
        if latest is not None and latest.status in {
            PersistentJobStatus.CANCELLED,
            PersistentJobStatus.DONE,
            PersistentJobStatus.ERROR,
            PersistentJobStatus.INTERRUPTED,
        }:
            return latest
        raise


def _apply_persistent(job: Job, persisted: PersistentJob) -> None:
    job.status = persisted.status.value  # type: ignore[assignment]
    job.submitted_at = persisted.submitted_at.isoformat()
    job.started_at = persisted.started_at.isoformat() if persisted.started_at else ""
    job.finished_at = persisted.finished_at.isoformat() if persisted.finished_at else ""
    job.request_hash = persisted.request_hash
    job.result = _mutable_json_object(persisted.result)
    job.error = persisted.error


def _job_summary(job: Job) -> dict[str, object]:
    return {
        "job_id": job.job_id,
        "name": job.name,
        "status": job.status,
        "submitted_at": job.submitted_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "request_hash": job.request_hash,
    }


def _normalize_json(value: object, field: str) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PersistentJobError(f"{field} 禁止 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise PersistentJobError(f"{field} key 必须是非空字符串")
            normalized[key] = _normalize_json(item, f"{field}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item, f"{field}[]") for item in value]
    raise PersistentJobError(f"{field} 含不可 JSON 序列化类型")


def _safe_job_result(value: object) -> dict[str, object]:
    normalized = _normalize_json(value, "result")
    if not isinstance(normalized, dict):
        raise PersistentJobError("job result 必须是 JSON object")
    redacted = _redact_json(normalized)
    if not isinstance(redacted, dict):  # pragma: no cover - normalized contract
        raise PersistentJobError("job result 脱敏后结构非法")
    return redacted


def _returned_failure_reason(result: Mapping[str, object]) -> str:
    """Convert explicit service failure payloads into truthful job lifecycle errors."""
    if result.get("validation_ok") is False:
        detail = result.get("validation_error") or result.get("error")
        return str(detail or "任务结果未通过校验")
    detail = result.get("error")
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return ""


def _redact_json(value: object) -> object:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {key: _redact_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_json(item) for item in value]
    return value


def _mutable_json_object(value: Mapping[str, object]) -> dict[str, Any]:
    thawed = _mutable_json(value)
    if not isinstance(thawed, dict):  # pragma: no cover - registry contract
        raise PersistentJobError("persistent job result 必须是 object")
    return thawed


def _mutable_json(value: object) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _mutable_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mutable_json(item) for item in value]
    return value


__all__ = [
    "Job",
    "JobCancellationConfirmed",
    "JobEvent",
    "cancel_job",
    "canonical_job_request_hash",
    "configure_job_registry",
    "create_job",
    "get_job",
    "get_job_history",
    "list_jobs",
    "run_coro_as_job",
]
