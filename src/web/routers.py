"""Web 业务路由注册。

按业务模块拆成多个函数，但都在同一个文件里——单人本地用不需要过度模块化。

每个路由处理同步 API 即可；长任务（拉数/回测/AI）通过 ``jobs.run_coro_as_job``
调度，客户端用 ``/ws/{job_id}`` 收实时进度。
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import date, timedelta
from pathlib import Path

from fastapi import (
    Body,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


from src.data_access import DataAccessDenied, DevDataSession, open_runtime_dev_session
from src.research_protocol import RunAuthorization, RunBlockedError, RunPurpose, authorize_run
from src.utils.paths import (
    BACKTEST_REPORTS_DIR,
    REPORTS_DIR,
)
from src.web import jobs
from src.web.contracts import DemoBacktestRequest, DemoGenerateRequest
from src.web.job_registry import PersistentJobError
from src.web.services import (
    anti_overfit as anti_overfit_svc,
)
from src.web.services import (
    backtest as backtest_svc,
)
from src.web.services import (
    dashboard as dashboard_svc,
)
from src.web.services import (
    data as data_svc,
)
from src.web.services import (
    generate as generate_svc,
)
from src.web.services import (
    optimize as optimize_svc,
)
from src.web.services import (
    reports as reports_svc,
)
from src.web.services import (
    settings as settings_svc,
)
from src.web.services import (
    strategies as strategies_svc,
)
from src.web.services import (
    universe as universe_svc,
)
from src.web.services import (
    workflow as workflow_svc,
)
from src.web.services._paths import (
    UnsafeWebPath,
    resolve_descendant,
)


def register_routers(app: FastAPI) -> None:
    """注册全部业务路由到 app。"""

    # ============= Dashboard =============

    @app.get("/api/dashboard")
    async def api_dashboard() -> dict:
        return await dashboard_svc.summary()

    @app.get("/api/dashboard/nav-history")
    async def api_dashboard_nav_history(
        run_id: str | None = Query(default=None),
    ) -> dict:
        return await dashboard_svc.nav_history(run_id)

    @app.get("/api/workflow")
    async def api_workflow() -> dict:
        """Return the fail-closed seven-stage workbench projection."""
        return await workflow_svc.summary()

    # ============= 数据 =============

    @app.get("/api/data/status")
    async def api_data_status() -> dict:
        try:
            return await data_svc.status()
        except DataAccessDenied as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None

    @app.post("/api/data/pull")
    async def api_data_pull(
        payload: dict = Body(default={}),  # noqa: B008
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        """触发 Tushare 拉数。返回 job_id，前端订阅 /ws/{job_id}。"""
        job = await _run_persistent_job(
            "data.pull",
            payload,
            idempotency_key,
            lambda j: data_svc.pull(j, **payload),
        )
        return {"job_id": job.job_id, "name": job.name}

    @app.post("/api/data/convert")
    async def api_data_convert(
        payload: dict = Body(default={}),  # noqa: B008
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        job = await _run_persistent_job(
            "data.convert",
            payload,
            idempotency_key,
            lambda j: data_svc.convert(j, **payload),
        )
        return {"job_id": job.job_id, "name": job.name}

    # ============= 股票池 =============

    @app.get("/api/universe")
    async def api_universe_list() -> dict:
        return await universe_svc.list_all()

    @app.get("/api/universe/{name}")
    async def api_universe_get(name: str) -> dict:
        return await universe_svc.get_one(name)

    @app.post("/api/universe/upload")
    async def api_universe_upload(file: UploadFile = File(...)) -> dict:  # noqa: B008
        """上传自定义股票池 CSV。"""
        contents = await file.read()
        return await universe_svc.upload_csv(contents, file.filename or "stock_pool.csv")

    @app.put("/api/universe")
    async def api_universe_set(payload: dict = Body(...)) -> dict:  # noqa: B008
        return await universe_svc.set_active(payload)

    # ============= 策略库 =============

    @app.get("/api/strategies")
    async def api_strategies_list() -> dict:
        return await strategies_svc.list_all()

    @app.get("/api/strategies/{name}")
    async def api_strategies_get(name: str) -> dict:
        result = await strategies_svc.get(name)
        if not result:
            raise HTTPException(404, f"策略不存在: {name}")
        return result

    # ============= AI 工厂 =============

    @app.post("/api/generate")
    async def api_generate(
        payload: DemoGenerateRequest,
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        normalized = payload.model_dump(mode="json")
        authorization = _authorize_demo_request(normalized, RunPurpose.GENERATE)
        job = await _run_persistent_job(
            "generate",
            normalized,
            idempotency_key,
            lambda j: _run_demo_generate(j, normalized, authorization),
        )
        return {"job_id": job.job_id, "name": job.name}

    # ============= 回测 =============

    @app.post("/api/backtest")
    async def api_backtest(
        payload: DemoBacktestRequest,
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        normalized = payload.model_dump(mode="json")
        authorization = _authorize_demo_request(normalized, RunPurpose.BACKTEST)
        job = await _run_persistent_job(
            "backtest",
            normalized,
            idempotency_key,
            lambda j: _run_demo_backtest(j, normalized, authorization),
        )
        return {"job_id": job.job_id, "name": job.name}

    # ============= 优化 =============

    @app.post("/api/optimize/param")
    async def api_optimize_param(
        payload: dict = Body(...),  # noqa: B008
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        job = await _run_persistent_job(
            "optimize.param",
            payload,
            idempotency_key,
            lambda j: optimize_svc.param(j, **payload),
        )
        return {"job_id": job.job_id, "name": job.name}

    @app.post("/api/optimize/code-iter")
    async def api_optimize_code_iter(
        payload: dict = Body(...),  # noqa: B008
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        job = await _run_persistent_job(
            "optimize.code_iter",
            payload,
            idempotency_key,
            lambda j: optimize_svc.code_iter(j, **payload),
        )
        return {"job_id": job.job_id, "name": job.name}

    # ============= P5 反过拟合 =============

    @app.post("/api/anti-overfit/run")
    async def api_anti_overfit_run(
        payload: dict = Body(...),  # noqa: B008
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        job = await _run_persistent_job(
            "anti_overfit.run",
            payload,
            idempotency_key,
            lambda j: anti_overfit_svc.run(j, **payload),
        )
        return {"job_id": job.job_id, "name": job.name}

    @app.get("/api/anti-overfit/list")
    async def api_anti_overfit_list() -> dict:
        """列出已保存的反过拟合报告（按策略分组）。"""
        base = BACKTEST_REPORTS_DIR / "anti_overfit"
        if not base.exists():
            return {"groups": []}
        groups = []
        for strat_dir in sorted(base.iterdir()):
            if not strat_dir.is_dir():
                continue
            files = []
            for f in sorted(strat_dir.glob("*.json"), reverse=True):
                files.append({"name": f.stem, "path": str(f.relative_to(REPORTS_DIR))})
            if files:
                groups.append({"strategy": strat_dir.name, "files": files})
        return {"groups": groups}

    @app.get("/api/anti-overfit/{strategy}/{run_id}")
    async def api_anti_overfit_get(strategy: str, run_id: str) -> dict:
        try:
            f = resolve_descendant(
                BACKTEST_REPORTS_DIR / "anti_overfit",
                Path(strategy) / f"{run_id}.json",
            )
        except UnsafeWebPath:
            raise HTTPException(404, "报告不存在") from None
        if not f.exists():
            raise HTTPException(404, f"报告不存在: {f}")
        return json.loads(f.read_text(encoding="utf-8"))

    # ============= 报告中心 =============

    @app.get("/api/reports")
    async def api_reports_list() -> dict:
        return await reports_svc.list_all()

    @app.get("/api/reports/{run_id:path}/html")
    async def api_reports_get_html(run_id: str) -> dict:
        """返回报告 HTML 的相对 URL，前端用 iframe 嵌入。"""
        path = await reports_svc.find_html(run_id)
        if not path:
            raise HTTPException(404, f"报告不存在: {run_id}")
        rel = str(Path(path).relative_to(REPORTS_DIR))
        return {"url": f"/reports/{rel}"}

    @app.get("/api/reports/{run_id:path}/summary")
    async def api_reports_get_summary(run_id: str) -> dict:
        return await reports_svc.get_summary(run_id) or {}

    @app.delete("/api/reports/{run_id:path}")
    async def api_reports_delete(run_id: str) -> dict:
        return await reports_svc.delete(run_id)

    # ============= 设置 =============

    @app.get("/api/settings")
    async def api_settings_get() -> dict:
        return await settings_svc.get()

    @app.put("/api/settings")
    async def api_settings_set(payload: dict = Body(...)) -> dict:  # noqa: B008
        return await settings_svc.set(payload)

    # ============= Jobs 状态查询 =============

    @app.get("/api/jobs")
    async def api_jobs_list() -> dict:
        return {"jobs": jobs.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    async def api_jobs_get(job_id: str) -> dict:
        try:
            history = jobs.get_job_history(job_id)
        except PersistentJobError:
            history = None
        if history is None:
            raise HTTPException(404, "job 不存在")
        return history

    @app.post("/api/jobs/{job_id}/cancel")
    async def api_jobs_cancel(job_id: str) -> dict:
        ok = await jobs.cancel_job(job_id)
        return {"ok": ok, "job_id": job_id}


async def _run_persistent_job(name: str, payload: dict, idempotency_key: str, factory):
    """Bind the exact request to one durable Web job identity."""
    request_hash = jobs.canonical_job_request_hash(name, payload)
    try:
        return await jobs.run_coro_as_job(
            name,
            factory,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
        )
    except PersistentJobError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


def _authorize_demo_request(payload: dict, purpose: RunPurpose) -> RunAuthorization:
    """Authorize the exact visible scenario before a durable job is registered."""
    try:
        return authorize_run(
            mode=payload["run_mode"],
            purpose=purpose,
            research_capable=False,
            start=payload["start"],
            end=payload["end"],
        )
    except (KeyError, RunBlockedError, TypeError, ValueError) as exc:
        detail = str(exc)
        if not detail.startswith("[BLOCKED]"):
            detail = f"[BLOCKED] DEMO 运行授权失败：{detail}"
        raise HTTPException(status_code=422, detail=detail) from None


async def _open_demo_session(
    job: jobs.Job,
    payload: dict,
    authorization: RunAuthorization,
    *,
    actor: str,
) -> DevDataSession:
    """Open one manifest-verified snapshot session with a bounded warm-up window."""
    start = date.fromisoformat(payload["start"])
    history_start = (start - timedelta(days=365)).isoformat()
    snapshot_id = payload["data_snapshot"]
    await job.send_log(
        f"DEMO 数据会话：snapshot={snapshot_id} 授权区间={history_start}~{payload['end']}"
    )
    return await asyncio.to_thread(
        open_runtime_dev_session,
        authorization,
        start=history_start,
        end=payload["end"],
        actor=actor,
        snapshot_id=snapshot_id,
    )


async def _run_demo_generate(
    job: jobs.Job,
    payload: dict,
    authorization: RunAuthorization,
) -> dict:
    session = await _open_demo_session(
        job,
        payload,
        authorization,
        actor="web.demo.generate",
    )
    service_payload = dict(payload)
    service_payload.pop("run_mode", None)
    service_payload.pop("data_snapshot", None)
    return await generate_svc.generate(job, data_session=session, **service_payload)


async def _run_demo_backtest(
    job: jobs.Job,
    payload: dict,
    authorization: RunAuthorization,
) -> dict:
    session = await _open_demo_session(
        job,
        payload,
        authorization,
        actor="web.demo.backtest",
    )
    service_payload = dict(payload)
    service_payload.pop("run_mode", None)
    service_payload.pop("data_snapshot", None)
    return await backtest_svc.run(job, data_session=session, **service_payload)
