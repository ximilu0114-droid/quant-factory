"""Per-task process boundary with cooperative stop and confirmed process-tree kill."""

from __future__ import annotations

import asyncio
import json
import sys

import psutil

from src.utils.paths import DATA_DIR, PROJECT_ROOT
from src.web import jobs
from src.web.services import studio_activity

WORKER_DIR = DATA_DIR / "web" / "studio-workers"
_CONTROLLERS: dict[str, Controller] = {}


async def kill_tree(process: asyncio.subprocess.Process) -> bool:
    """Freeze the owned worker before enumerating even detached strategy subprocesses."""
    if process.returncode is not None:
        return False
    targets = []
    try:
        parent = psutil.Process(process.pid)
        parent.suspend()
        targets = parent.children(recursive=True)
        for child in targets:
            try:
                child.suspend()
            except psutil.NoSuchProcess:
                pass
        for child in reversed(targets):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        parent.kill()
    except psutil.NoSuchProcess:
        pass
    await process.wait()
    _, alive = await asyncio.to_thread(psutil.wait_procs, targets, timeout=3)
    return not any(p.is_running() and p.status() != psutil.STATUS_ZOMBIE for p in alive)


class Controller:
    def __init__(self, plan: dict):
        self.plan = plan
        self.process = None
        self.directory = None
        self.ready = asyncio.Event()
        self.mode = "finish_step"
        self.killed = False
        self.lock = asyncio.Lock()

    async def cancel(self) -> bool:
        await self.ready.wait()
        async with self.lock:
            if self.process is None or self.process.returncode is not None:
                return False
            if self.mode == "kill":
                self.killed = True
                return await kill_tree(self.process)
            (self.directory / "stop").touch()
            return False

    async def run(self, job: jobs.Job) -> dict:
        _CONTROLLERS[job.job_id] = self
        self.directory = WORKER_DIR / job.job_id
        self.directory.mkdir(parents=True, exist_ok=True)
        result_path = self.directory / "result.json"
        try:
            if job.is_cancelled():
                raise jobs.JobCancellationConfirmed
            # No credentials or strategy text in command arguments or process listings.
            self.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-B",
                "-m",
                "cli.studio_worker",
                job.job_id,
                str(self.directory),
                cwd=str(PROJECT_ROOT),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
            self.ready.set()
            await self.process.communicate(json.dumps(self.plan, ensure_ascii=False).encode())
            if self.killed:
                raise jobs.JobCancellationConfirmed
            if not result_path.is_file():
                raise RuntimeError(
                    f"策略任务进程退出，未生成完整结果（退出码 {self.process.returncode}）"
                )
            payload = json.loads(result_path.read_text())
            if payload.get("cancelled"):
                raise jobs.JobCancellationConfirmed
            if payload.get("error"):
                raise RuntimeError(payload["error"])
            if self.process.returncode != 0:
                raise RuntimeError("任务进程异常退出，结果未采用")
            return payload["result"]
        except asyncio.CancelledError:
            if self.process is not None:
                await asyncio.shield(kill_tree(self.process))
            raise
        except (BrokenPipeError, ConnectionResetError):
            if self.killed:
                raise jobs.JobCancellationConfirmed from None
            raise
        finally:
            self.ready.set()
            _CONTROLLERS.pop(job.job_id, None)
            # Results are committed by the parent job registry; input is never stored here.
            result_path.unlink(missing_ok=True)
            (self.directory / "stop").unlink(missing_ok=True)


async def submit(plan: dict, idempotency_key: str) -> jobs.Job:
    controller = Controller(plan)
    job = await jobs.run_coro_as_job(
        "studio",
        controller.run,
        idempotency_key=idempotency_key,
        request_hash=jobs.canonical_job_request_hash("studio", plan),
        cancellation_adapter=controller.cancel,
    )
    if job._task is not None:

        def prune(_):
            from loguru import logger

            from src.web.services.studio_library import prune_details

            try:
                prune_details()
            except (OSError, ValueError):
                logger.warning("旧报告页面清理未完成，审计账本仍保留")

        job._task.add_done_callback(prune)
    return job


async def stop(job_id: str, mode: str) -> bool:
    job = await jobs.get_job(job_id)
    if job is None or job.name != "studio" or job.terminal:
        return False
    controller = _CONTROLLERS.get(job_id)
    if mode == "kill" and controller is None:
        raise ValueError("这个旧任务没有独立进程，只能在当前步骤结束后停止。")
    if controller:
        controller.mode = mode
    history = studio_activity.read(job_id)
    last = history[-1] if history else {"current": 0, "total": 1}
    await studio_activity.emit(
        job,
        last["current"],
        last["total"],
        "已请求立即终止" if mode == "kill" else "已请求完成当前步骤后停止",
    )
    return await jobs.cancel_job(job_id)
