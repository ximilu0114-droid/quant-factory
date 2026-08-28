from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.web import jobs
from src.web.job_registry import PersistentJobError, PersistentJobStatus


@pytest.fixture(autouse=True)
def isolated_registry(tmp_path: Path):
    jobs.configure_job_registry(tmp_path / "jobs.sqlite3", recover=False)
    yield


def test_request_hash_is_canonical_and_rejects_nonfinite() -> None:
    first = jobs.canonical_job_request_hash(
        "backtest",
        {"codes": ["000001.SZ"], "params": {"slow": 20, "fast": 5}},
    )
    second = jobs.canonical_job_request_hash(
        "backtest",
        {"params": {"fast": 5, "slow": 20}, "codes": ["000001.SZ"]},
    )

    assert first == second
    with pytest.raises(PersistentJobError, match="NaN/Infinity"):
        jobs.canonical_job_request_hash("backtest", {"value": float("nan")})


def test_exact_retry_starts_only_one_worker_and_survives_reload() -> None:
    calls: list[str] = []
    release = asyncio.Event()

    async def work(_job: jobs.Job):
        calls.append("start")
        await release.wait()
        return {"evidence_hash": "a" * 64}

    async def scenario() -> None:
        request_hash = jobs.canonical_job_request_hash("backtest", {"run": 1})
        first = await jobs.run_coro_as_job(
            "backtest",
            work,
            idempotency_key="retry-1",
            request_hash=request_hash,
        )
        retry = await jobs.run_coro_as_job(
            "backtest",
            work,
            idempotency_key="retry-1",
            request_hash=request_hash,
        )
        assert retry is first
        await asyncio.sleep(0)
        assert calls == ["start"]
        release.set()
        assert first._task is not None
        await first._task
        assert first.status == "done"
        persisted = jobs._registry().get(first.job_id)
        assert persisted is not None
        assert persisted.status is PersistentJobStatus.DONE

    asyncio.run(scenario())


def test_running_to_thread_style_job_stays_cancel_requested_without_terminator() -> None:
    release = asyncio.Event()

    async def work(_job: jobs.Job):
        await release.wait()
        return {"completed": True}

    async def scenario() -> None:
        job = await jobs.run_coro_as_job(
            "backtest",
            work,
            idempotency_key="cancel-1",
            request_hash="b" * 64,
        )
        await asyncio.sleep(0)
        assert await jobs.cancel_job(job.job_id) is True
        assert job.status == "cancel_requested"
        assert job.finished_at == ""
        assert not job.terminal
        release.set()
        assert job._task is not None
        await job._task
        assert job.status == "done"

    asyncio.run(scenario())


def test_confirmed_terminator_is_required_for_cancelled_state() -> None:
    release = asyncio.Event()
    adapter_calls: list[str] = []

    async def work(_job: jobs.Job):
        await release.wait()
        raise jobs.JobCancellationConfirmed

    async def terminate() -> bool:
        adapter_calls.append("terminate")
        release.set()
        return True

    async def scenario() -> None:
        job = await jobs.run_coro_as_job(
            "generate",
            work,
            idempotency_key="cancel-2",
            request_hash="c" * 64,
            cancellation_adapter=terminate,
        )
        await asyncio.sleep(0)
        assert await jobs.cancel_job(job.job_id) is True
        assert job.status == "cancelled"
        assert adapter_calls == ["terminate"]
        assert job._task is not None
        await job._task
        assert job.status == "cancelled"

    asyncio.run(scenario())


def test_restart_never_resubmits_stale_work(tmp_path: Path) -> None:
    path = tmp_path / "restart.sqlite3"
    jobs.configure_job_registry(path, recover=False)

    async def scenario() -> str:
        job, created = await jobs.create_job(
            "optimize.param",
            idempotency_key="lost-worker",
            request_hash="d" * 64,
        )
        assert created is True
        jobs._registry().transition(
            job_id=job.job_id,
            status="running",
            actor="test-worker",
            reason="simulate process loss",
        )
        return job.job_id

    job_id = asyncio.run(scenario())
    recovered = jobs.configure_job_registry(path, recover=True)

    assert [item.job_id for item in recovered] == [job_id]
    listed = jobs.list_jobs()
    assert listed[0]["status"] == "interrupted"


def test_job_errors_are_redacted_before_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", "secret-value-12345")

    async def work(_job: jobs.Job):
        raise RuntimeError("token=secret-value-12345")

    async def scenario() -> None:
        job = await jobs.run_coro_as_job(
            "generate",
            work,
            idempotency_key="error-redaction",
            request_hash="e" * 64,
        )
        assert job._task is not None
        await job._task
        assert job.status == "error"
        assert "secret-value-12345" not in job.error
        persisted = jobs._registry().get(job.job_id)
        assert persisted is not None
        assert "secret-value-12345" not in persisted.error

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "result",
    [
        {"error": "回测结果为空"},
        {"validation_ok": False, "validation_error": "模型响应格式错误"},
    ],
)
def test_explicit_failure_result_cannot_be_persisted_as_done(result: dict) -> None:
    async def work(_job: jobs.Job):
        return result

    async def scenario() -> None:
        job = await jobs.run_coro_as_job(
            "generate",
            work,
            idempotency_key=f"failure-result-{len(str(result))}",
            request_hash=jobs.canonical_job_request_hash("generate", result),
        )
        assert job._task is not None
        await job._task

        assert job.status == "error"
        assert job.error in {"回测结果为空", "模型响应格式错误"}
        assert job.result == {}
        persisted = jobs._registry().get(job.job_id)
        assert persisted is not None
        assert persisted.status is PersistentJobStatus.ERROR

    asyncio.run(scenario())


def test_job_results_and_history_are_redacted_and_hash_chained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TUSHARE_TOKEN", "secret-result-value")

    async def work(_job: jobs.Job):
        return {"nested": {"provider_message": "token=secret-result-value"}}

    async def scenario() -> None:
        job = await jobs.run_coro_as_job(
            "backtest",
            work,
            idempotency_key="result-redaction",
            request_hash="f" * 64,
        )
        assert job._task is not None
        await job._task
        history = jobs.get_job_history(job.job_id)

        assert history is not None
        assert history["job"]["result"] == {"nested": {"provider_message": "token=<redacted>"}}
        assert [event["status"] for event in history["events"]] == ["pending", "running", "done"]
        assert history["events"][-1]["event_hash"] == history["job"]["latest_event_hash"]
        assert "secret-result-value" not in repr(history)

    asyncio.run(scenario())
