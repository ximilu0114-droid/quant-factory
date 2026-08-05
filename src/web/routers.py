"""Web 业务路由注册。

按业务模块拆成多个函数，但都在同一个文件里——单人本地用不需要过度模块化。

每个路由处理同步 API 即可；长任务（拉数/回测/AI）通过 ``jobs.run_coro_as_job``
调度，客户端用 ``/ws/{job_id}`` 收实时进度。
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import (
    Body,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger  # noqa: E402

from src.utils.paths import (  # noqa: E402
    BACKTEST_REPORTS_DIR,
    DATA_DIR,
    QLIB_DIR,
    RAW_DIR,
    REPORTS_DIR,
    UNIVERSE_DIR,
    ensure_dirs,
)
from src.web import jobs  # noqa: E402
from src.web.services import (  # noqa: E402
    dashboard as dashboard_svc,
    data as data_svc,
    universe as universe_svc,
    strategies as strategies_svc,
    generate as generate_svc,
    backtest as backtest_svc,
    optimize as optimize_svc,
    reports as reports_svc,
    settings as settings_svc,
    anti_overfit as anti_overfit_svc,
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

    # ============= 数据 =============

    @app.get("/api/data/status")
    async def api_data_status() -> dict:
        return await data_svc.status()

    @app.post("/api/data/pull")
    async def api_data_pull(payload: dict = Body(default={})) -> dict:
        """触发 Tushare 拉数。返回 job_id，前端订阅 /ws/{job_id}。"""
        job = await jobs.run_coro_as_job("data.pull", lambda j: data_svc.pull(j, **payload))
        return {"job_id": job.job_id, "name": job.name}

    @app.post("/api/data/convert")
    async def api_data_convert(payload: dict = Body(default={})) -> dict:
        job = await jobs.run_coro_as_job("data.convert", lambda j: data_svc.convert(j, **payload))
        return {"job_id": job.job_id, "name": job.name}

    @app.post("/api/data/pull-st-status")
    async def api_data_pull_st(payload: dict = Body(default={})) -> dict:
        job = await jobs.run_coro_as_job("data.pull_st", lambda j: data_svc.pull_st_status(j, **payload))
        return {"job_id": job.job_id, "name": job.name}

    # ============= 股票池 =============

    @app.get("/api/universe")
    async def api_universe_list() -> dict:
        return await universe_svc.list_all()

    @app.get("/api/universe/{name}")
    async def api_universe_get(name: str) -> dict:
        return await universe_svc.get_one(name)

    @app.post("/api/universe/upload")
    async def api_universe_upload(file: UploadFile = File(...)) -> dict:
        """上传自定义股票池 CSV。"""
        contents = await file.read()
        return await universe_svc.upload_csv(contents, file.filename or "stock_pool.csv")

    @app.put("/api/universe")
    async def api_universe_set(payload: dict = Body(...)) -> dict:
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
    async def api_generate(payload: dict = Body(...)) -> dict:
        job = await jobs.run_coro_as_job("generate", lambda j: generate_svc.generate(j, **payload))
        return {"job_id": job.job_id, "name": job.name}

    # ============= 回测 =============

    @app.post("/api/backtest")
    async def api_backtest(payload: dict = Body(...)) -> dict:
        job = await jobs.run_coro_as_job("backtest", lambda j: backtest_svc.run(j, **payload))
        return {"job_id": job.job_id, "name": job.name}

    # ============= 优化 =============

    @app.post("/api/optimize/param")
    async def api_optimize_param(payload: dict = Body(...)) -> dict:
        job = await jobs.run_coro_as_job("optimize.param", lambda j: optimize_svc.param(j, **payload))
        return {"job_id": job.job_id, "name": job.name}

    @app.post("/api/optimize/code-iter")
    async def api_optimize_code_iter(payload: dict = Body(...)) -> dict:
        job = await jobs.run_coro_as_job("optimize.code_iter", lambda j: optimize_svc.code_iter(j, **payload))
        return {"job_id": job.job_id, "name": job.name}

    # ============= P5 反过拟合 =============

    @app.post("/api/anti-overfit/run")
    async def api_anti_overfit_run(payload: dict = Body(...)) -> dict:
        job = await jobs.run_coro_as_job("anti_overfit.run", lambda j: anti_overfit_svc.run(j, **payload))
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
        f = BACKTEST_REPORTS_DIR / "anti_overfit" / strategy / f"{run_id}.json"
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
    async def api_settings_set(payload: dict = Body(...)) -> dict:
        return await settings_svc.set(payload)

    # ============= Jobs 状态查询 =============

    @app.get("/api/jobs")
    async def api_jobs_list() -> dict:
        return {"jobs": jobs.list_jobs()}

    @app.post("/api/jobs/{job_id}/cancel")
    async def api_jobs_cancel(job_id: str) -> dict:
        ok = await jobs.cancel_job(job_id)
        return {"ok": ok, "job_id": job_id}
