"""Terminable subprocess adapter for durable local Web jobs.

The current Web services still use in-process threads and therefore cannot claim
that cancellation stopped the underlying computation.  This module provides the
process boundary those services can migrate to without opening the M0 mutation gate.
Commands are executed directly (never through a shell), and only hashes of the
command/cwd contract are persisted in the job identity.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import signal
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from src.utils.redaction import redact_secrets
from src.web.jobs import Job, JobCancellationConfirmed, run_coro_as_job

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class TerminableProcessError(RuntimeError):
    """A subprocess specification, launch, output, or exit contract failed."""


@dataclass(frozen=True, slots=True)
class TerminableProcessSpec:
    """Explicit execution and cancellation limits for one process job."""

    argv: tuple[str, ...] = field(repr=False)
    cwd: Path
    termination_grace_seconds: float
    max_output_bytes: int
    environment: Mapping[str, str] = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.argv, tuple) or not self.argv:
            raise TerminableProcessError("argv 必须是非空 tuple")
        if any(not isinstance(item, str) or not item or "\x00" in item for item in self.argv):
            raise TerminableProcessError("argv 只能包含非空、无 NUL 的字符串")
        executable = Path(self.argv[0]).expanduser()
        if not executable.is_absolute():
            raise TerminableProcessError("可终止作业的 executable 必须是绝对路径")
        try:
            executable = executable.resolve(strict=True)
            executable_stat = executable.stat()
        except OSError as exc:
            raise TerminableProcessError("可终止作业的 executable 不存在") from exc
        if not stat.S_ISREG(executable_stat.st_mode) or not os.access(executable, os.X_OK):
            raise TerminableProcessError("可终止作业的 executable 必须是可执行普通文件")

        requested_cwd = Path(self.cwd).expanduser()
        if not requested_cwd.is_absolute() or requested_cwd.is_symlink():
            raise TerminableProcessError("可终止作业的 cwd 必须是绝对、非 symlink 目录")
        try:
            resolved_cwd = requested_cwd.resolve(strict=True)
        except OSError as exc:
            raise TerminableProcessError("可终止作业的 cwd 不存在") from exc
        if not resolved_cwd.is_dir():
            raise TerminableProcessError("可终止作业的 cwd 必须是目录")
        if (
            isinstance(self.termination_grace_seconds, bool)
            or not isinstance(self.termination_grace_seconds, (int, float))
            or not math.isfinite(float(self.termination_grace_seconds))
            or self.termination_grace_seconds <= 0
        ):
            raise TerminableProcessError("termination_grace_seconds 必须显式为有限正数")
        if (
            isinstance(self.max_output_bytes, bool)
            or not isinstance(self.max_output_bytes, int)
            or self.max_output_bytes <= 0
        ):
            raise TerminableProcessError("max_output_bytes 必须显式为正整数")
        if not isinstance(self.environment, Mapping):
            raise TerminableProcessError("environment 必须是显式字符串映射")
        environment: dict[str, str] = {}
        for key, value in self.environment.items():
            if (
                not isinstance(key, str)
                or not key
                or "=" in key
                or "\x00" in key
                or not isinstance(value, str)
                or "\x00" in value
            ):
                raise TerminableProcessError("environment key/value 必须是合法无 NUL 字符串")
            environment[key] = value

        object.__setattr__(self, "argv", (str(executable), *self.argv[1:]))
        object.__setattr__(self, "cwd", resolved_cwd)
        object.__setattr__(
            self,
            "termination_grace_seconds",
            float(self.termination_grace_seconds),
        )
        object.__setattr__(self, "environment", MappingProxyType(environment))

    @property
    def environment_contract_hash(self) -> str:
        return _sha256_json(sorted(self.environment.items()))

    @property
    def spec_hash(self) -> str:
        payload = {
            "schema_version": "quantfactory.terminable-process-spec.v1",
            "argv_hash": _sha256_json(list(self.argv)),
            "cwd_hash": hashlib.sha256(str(self.cwd).encode("utf-8")).hexdigest(),
            "termination_grace_seconds": self.termination_grace_seconds,
            "max_output_bytes": self.max_output_bytes,
            "environment_contract_hash": self.environment_contract_hash,
        }
        return _sha256_json(payload)


class _ProcessController:
    def __init__(self, spec: TerminableProcessSpec) -> None:
        self.spec = spec
        self.process: asyncio.subprocess.Process | None = None
        self._start_resolved = asyncio.Event()
        self._cancel_requested = False
        self._termination_requested = False
        self._termination_lock = asyncio.Lock()
        self._output_limit = asyncio.Event()
        self._captured_bytes = 0

    async def run(self, job: Job) -> dict[str, object]:
        if self._cancel_requested:
            self._start_resolved.set()
            raise JobCancellationConfirmed
        try:
            self.process = await asyncio.create_subprocess_exec(
                *self.spec.argv,
                cwd=str(self.spec.cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=os.name == "posix",
                env=dict(self.spec.environment),
            )
        except Exception as exc:  # noqa: BLE001
            self._start_resolved.set()
            raise TerminableProcessError(f"可终止子进程启动失败: {type(exc).__name__}") from None
        self._start_resolved.set()
        await job.send_log("可终止子进程已启动")

        stdout_task = asyncio.create_task(self._read_stream(self.process.stdout))
        stderr_task = asyncio.create_task(self._read_stream(self.process.stderr))
        wait_task = asyncio.create_task(self.process.wait())
        limit_task = asyncio.create_task(self._output_limit.wait())
        try:
            done, _ = await asyncio.wait(
                {wait_task, limit_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if limit_task in done and not wait_task.done():
                await self._terminate_process()
            return_code = await wait_task
            stdout_bytes, stderr_bytes = await asyncio.gather(stdout_task, stderr_task)
        finally:
            for task in (stdout_task, stderr_task, wait_task, limit_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                stdout_task,
                stderr_task,
                wait_task,
                limit_task,
                return_exceptions=True,
            )

        if self._captured_bytes > self.spec.max_output_bytes:
            raise TerminableProcessError("子进程输出超过显式 max_output_bytes，已终止")
        if self._termination_requested:
            raise JobCancellationConfirmed
        environment_values = self.spec.environment.values()
        stdout = redact_secrets(
            stdout_bytes.decode("utf-8", errors="replace"),
            additional_secrets=environment_values,
        )
        stderr = redact_secrets(
            stderr_bytes.decode("utf-8", errors="replace"),
            additional_secrets=environment_values,
        )
        if return_code != 0:
            detail = (stderr or stdout or "无输出").strip()
            raise TerminableProcessError(f"子进程退出码 {return_code}: {detail}")
        await job.send_log("可终止子进程已正常退出")
        return {
            "schema_version": "quantfactory.terminable-process-result.v1",
            "process_spec_hash": self.spec.spec_hash,
            "returncode": return_code,
            "stdout": stdout,
            "stderr": stderr,
        }

    async def terminate(self) -> bool:
        """Request termination and confirm only after the process is reaped."""
        self._cancel_requested = True
        await self._start_resolved.wait()
        if self.process is not None and self.process.returncode is not None:
            return False
        self._termination_requested = self.process is not None
        return await self._terminate_process()

    async def _terminate_process(self) -> bool:
        async with self._termination_lock:
            process = self.process
            if process is None or process.returncode is not None:
                return True
            _signal_process_group(process, signal.SIGTERM)
            try:
                await asyncio.wait_for(
                    asyncio.shield(process.wait()),
                    timeout=self.spec.termination_grace_seconds,
                )
            except TimeoutError:
                _signal_process_group(process, signal.SIGKILL)
                await process.wait()
            return process.returncode is not None

    async def _read_stream(
        self,
        stream: asyncio.StreamReader | None,
    ) -> bytes:
        if stream is None:  # pragma: no cover - PIPE contract
            return b""
        captured = bytearray()
        while True:
            chunk = await stream.read(64 * 1024)
            if not chunk:
                return bytes(captured)
            previous_total = self._captured_bytes
            self._captured_bytes += len(chunk)
            remaining = max(self.spec.max_output_bytes - previous_total, 0)
            if remaining:
                captured.extend(chunk[:remaining])
            if self._captured_bytes > self.spec.max_output_bytes:
                self._output_limit.set()


async def run_subprocess_as_job(
    name: str,
    spec: TerminableProcessSpec,
    *,
    idempotency_key: str,
    request_hash: str,
    actor: str = "local-owner",
) -> Job:
    """Run one direct-exec child under the persistent job lifecycle."""
    if _SHA256_RE.fullmatch(request_hash) is None:
        raise TerminableProcessError("request_hash 必须是 SHA-256")
    bound_request_hash = _sha256_json(
        {
            "schema_version": "quantfactory.terminable-process-request.v1",
            "caller_request_hash": request_hash,
            "process_spec_hash": spec.spec_hash,
        }
    )
    controller = _ProcessController(spec)
    return await run_coro_as_job(
        name,
        controller.run,
        idempotency_key=idempotency_key,
        request_hash=bound_request_hash,
        actor=actor,
        cancellation_adapter=controller.terminate,
    )


def _signal_process_group(process: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, sig)
        elif sig is signal.SIGTERM:  # pragma: no cover - Windows fallback
            process.terminate()
        else:  # pragma: no cover - Windows fallback
            process.kill()
    except ProcessLookupError:
        return


def _sha256_json(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "TerminableProcessError",
    "TerminableProcessSpec",
    "run_subprocess_as_job",
]
