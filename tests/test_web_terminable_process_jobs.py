from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

from src.web import jobs
from src.web.job_registry import PersistentJobError
from src.web.process_jobs import TerminableProcessSpec, run_subprocess_as_job


@pytest.fixture(autouse=True)
def isolated_registry(tmp_path: Path):
    jobs.configure_job_registry(tmp_path / "jobs.sqlite3", recover=False)
    yield


def _spec(
    tmp_path: Path,
    script: str,
    *,
    max_output_bytes: int = 4096,
    environment: dict[str, str] | None = None,
):
    return TerminableProcessSpec(
        argv=(sys.executable, "-c", script),
        cwd=tmp_path,
        termination_grace_seconds=0.25,
        max_output_bytes=max_output_bytes,
        environment=environment or {},
    )


def test_process_job_binds_spec_and_redacts_output(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        job = await run_subprocess_as_job(
            "generate",
            _spec(
                tmp_path,
                "import os; print(os.environ['MINIMAX_API_KEY'])",
                environment={"MINIMAX_API_KEY": "secret-value-12345"},
            ),
            idempotency_key="process-success",
            request_hash="b" * 64,
        )
        assert job._task is not None
        await job._task

        assert job.status == "done"
        assert job.request_hash != "b" * 64
        assert job.result["process_spec_hash"]
        assert job.result["stdout"].strip() == "<redacted>"
        assert "secret-value-12345" not in str(job.result)

    asyncio.run(scenario())


def test_process_job_cancel_confirms_child_exit(tmp_path: Path) -> None:
    pid_path = tmp_path / "worker.pid"
    script = (
        "import os,time,pathlib; "
        f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid())); "
        "time.sleep(30)"
    )

    async def scenario() -> None:
        job = await run_subprocess_as_job(
            "backtest",
            _spec(tmp_path, script),
            idempotency_key="process-cancel",
            request_hash="c" * 64,
        )
        for _ in range(200):
            if pid_path.exists():
                break
            await asyncio.sleep(0.01)
        assert pid_path.exists()
        child_pid = int(pid_path.read_text(encoding="utf-8"))

        assert await jobs.cancel_job(job.job_id) is True
        assert job.status == "cancelled"
        assert job._task is not None
        await job._task
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

    asyncio.run(scenario())


def test_process_job_output_limit_fails_closed(tmp_path: Path) -> None:
    async def scenario() -> None:
        job = await run_subprocess_as_job(
            "optimize.param",
            _spec(tmp_path, "print('x' * 1000000)", max_output_bytes=1024),
            idempotency_key="process-output-limit",
            request_hash="d" * 64,
        )
        assert job._task is not None
        await job._task

        assert job.status == "error"
        assert "max_output_bytes" in job.error
        assert len(job.error) < 500

    asyncio.run(scenario())


def test_same_idempotency_key_rejects_changed_process_spec(tmp_path: Path) -> None:
    async def scenario() -> None:
        first = await run_subprocess_as_job(
            "backtest",
            _spec(tmp_path, "print('first')"),
            idempotency_key="process-binding",
            request_hash="e" * 64,
        )
        assert first._task is not None
        await first._task

        with pytest.raises(PersistentJobError, match="不同 job name/request_hash"):
            await run_subprocess_as_job(
                "backtest",
                _spec(tmp_path, "print('second')"),
                idempotency_key="process-binding",
                request_hash="e" * 64,
            )

    asyncio.run(scenario())
