"""QuantFactory Web 后端。

单一 FastAPI 本机应用。研究写操作按精确路由开放，所有结果仍由各自
协议、数据、签名和隔离门禁判定，Web 入口本身不会绕过晋级条件。

前端是单 HTML + Vanilla JS（见 ``src/web/static/``），所有数据通过
``/api/*`` 拉取，长任务通过 ``/ws/{job_id}`` 收实时进度。

启动：``python -m cli.web serve``。
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import (
    FastAPI,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger

from src.utils.paths import (
    BACKTEST_REPORTS_DIR,
    DATA_DIR,
    QLIB_DIR,
    RAW_DIR,
    REPORTS_DIR,
    UNIVERSE_DIR,
    WEB_JOB_REGISTRY_PATH,
    ensure_dirs,
)
from src.web import jobs
from src.web.routers import register_routers

_SAFE_WEB_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_LOCAL_MUTATION_ROUTES = frozenset(
    {
        ("POST", "/api/generate"),
        ("POST", "/api/studio/run"),
        ("POST", "/api/studio/retry-validation"),
        ("POST", "/api/studio/data/check"),
        ("POST", "/api/studio/data/refresh"),
        ("POST", "/api/studio/strategies/rename"),
        ("POST", "/api/backtest"),
        ("POST", "/api/optimize/artifact-family"),
        ("POST", "/api/anti-overfit/m7"),
        ("POST", "/api/universe/upload"),
        ("POST", "/api/data/snapshots/plan"),
        ("POST", "/api/data/snapshots/publish"),
        ("POST", "/api/protocols/validate"),
        ("POST", "/api/governance/freeze"),
        ("POST", "/api/governance/trust-policy"),
        ("POST", "/api/governance/transitions/request"),
        ("POST", "/api/governance/transitions/import"),
        ("POST", "/api/locked-oos/requests/validate"),
        ("POST", "/api/locked-oos/chains/import"),
        ("PUT", "/api/settings"),
        ("PUT", "/api/daily/configuration"),
        ("POST", "/api/daily/run"),
    }
)
_PROTOCOL_MUTATION_PATH_RE = re.compile(
    r"^/api/protocols/[a-z0-9][a-z0-9_-]{0,63}/(?:draft|seal|revise)$"
)
_EXPORT_APPROVAL_PATH_RE = re.compile(r"^/api/exports/[0-9a-f]{64}/approval-request$")
_JOB_CANCEL_PATH_RE = re.compile(r"^/api/jobs/[0-9a-f]{64}/cancel$")
_STUDIO_STOP_PATH_RE = re.compile(r"^/api/studio/jobs/[0-9a-f]{64}/stop$")
_REPORT_TRASH_PATH_RE = re.compile(r"^/api/reports/.+$")
_LOCAL_WEB_ORIGINS = frozenset({"http://127.0.0.1:8000", "http://localhost:8000"})
_WEB_MUTATION_BLOCKED_REASON = (
    "该写操作不在本机 Web 的精确许可清单内；密钥、任意路径和旧式可变数据写入始终禁止"
)
_REMOTE_CLIENT_BLOCKED_REASON = "Web 仅允许本机回环访问"


def _is_loopback_client(host: str | None) -> bool:
    """Accept real loopback addresses plus Starlette's in-process test client."""
    if host == "testclient":
        return True
    if not host:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_allowed_demo_mutation(method: str, path: str) -> bool:
    """Allow only explicitly registered local workflow mutations."""
    normalized_method = str(method).upper()
    if (normalized_method, path) in _LOCAL_MUTATION_ROUTES:
        return True
    if normalized_method in {"POST", "PUT"} and _PROTOCOL_MUTATION_PATH_RE.fullmatch(path):
        expected = "PUT" if path.endswith("/draft") else "POST"
        return normalized_method == expected
    if normalized_method == "POST" and _EXPORT_APPROVAL_PATH_RE.fullmatch(path):
        return True
    if normalized_method == "POST":
        return (
            _JOB_CANCEL_PATH_RE.fullmatch(path) is not None
            or _STUDIO_STOP_PATH_RE.fullmatch(path) is not None
        )
    return normalized_method == "DELETE" and _REPORT_TRASH_PATH_RE.fullmatch(path) is not None


# ============= 生命周期 =============


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_dirs()
    recovered = jobs.configure_job_registry(WEB_JOB_REGISTRY_PATH, recover=True)
    if recovered:
        logger.warning(f"Web 启动恢复了 {len(recovered)} 个失联作业为 interrupted")
    logger.info("QuantFactory Web 启动")
    from src.web.services import daily, studio_library

    await asyncio.to_thread(studio_library.prune_details)

    daily_task = asyncio.create_task(daily.scheduler())
    try:
        yield
    finally:
        await daily.stop_scheduler(daily_task)
        logger.info("QuantFactory Web 关闭")


# ============= App 工厂 =============


def create_app() -> FastAPI:
    app = FastAPI(
        title="QuantFactory",
        description="AI-first 量化策略工厂 — 本地 Web UI",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS：本地单用户可不开；如果以后想从同网段访问再放开
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def local_demo_gate(request: Request, call_next):
        """Keep every mutation loopback-only and confined to an exact route."""
        client_host = request.client.host if request.client else None
        if not _is_loopback_client(client_host):
            return JSONResponse(
                status_code=403,
                content={
                    "detail": f"[BLOCKED] {_REMOTE_CLIENT_BLOCKED_REASON}",
                    "credibility": "BLOCKED",
                    "blocked_reasons": [_REMOTE_CLIENT_BLOCKED_REASON],
                },
            )
        if request.method in _SAFE_WEB_METHODS:
            return await call_next(request)
        if _is_allowed_demo_mutation(request.method, request.url.path):
            origin = request.headers.get("origin")
            if origin and origin not in _LOCAL_WEB_ORIGINS:
                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": "[BLOCKED] Web 写操作只接受本机 UI 来源",
                        "credibility": "BLOCKED",
                        "blocked_reasons": ["Web 写操作只接受本机 UI 来源"],
                    },
                )
            return await call_next(request)
        if request.method not in _SAFE_WEB_METHODS:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": f"[BLOCKED] {_WEB_MUTATION_BLOCKED_REASON}",
                    "credibility": "BLOCKED",
                    "blocked_reasons": [_WEB_MUTATION_BLOCKED_REASON],
                },
            )
        return await call_next(request)

    # 健康检查
    @app.get("/api/health")
    async def health() -> dict:
        return {"status": "ok", "ts": datetime.now(UTC).isoformat()}

    # 路径常量供前端查
    @app.get("/api/paths")
    async def paths() -> dict:
        return {
            "raw_dir": str(RAW_DIR),
            "qlib_dir": str(QLIB_DIR),
            "data_dir": str(DATA_DIR),
            "universe_dir": str(UNIVERSE_DIR),
            "reports_dir": str(REPORTS_DIR),
            "backtest_reports_dir": str(BACKTEST_REPORTS_DIR),
        }

    # 业务路由
    register_routers(app)

    # WebSocket：订阅某个 job 的实时事件流
    @app.websocket("/ws/{job_id}")
    async def ws_job(websocket: WebSocket, job_id: str) -> None:
        client_host = websocket.client.host if websocket.client else None
        if not _is_loopback_client(client_host):
            await websocket.close(code=1008, reason=_REMOTE_CLIENT_BLOCKED_REASON)
            return
        await websocket.accept()
        job = await jobs.get_job(job_id)
        if job is None:
            await websocket.send_json(
                {"type": "error", "payload": {"message": f"job 不存在: {job_id}"}}
            )
            await websocket.close()
            return
        await websocket.send_json(
            {
                "type": "info",
                "payload": {"job_id": job_id, "name": job.name, "status": job.status},
            }
        )
        try:
            while True:
                try:
                    event = await asyncio.wait_for(job.queue.get(), timeout=30.0)
                except TimeoutError:
                    # 心跳：保持连接活着
                    await websocket.send_json({"type": "heartbeat", "payload": {}})
                    continue
                await websocket.send_json(event.to_dict())
                if event.type == "done":
                    break
        except WebSocketDisconnect:
            logger.info(f"ws {job_id} 客户端断开")
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"ws {job_id} 异常: {exc}")
            try:
                await websocket.close()
            except Exception as close_exc:  # noqa: BLE001
                logger.debug(f"ws {job_id} close ignored: {close_exc}")

    # 报告静态文件（HTML 嵌入）— 让前端 <iframe src="/reports/.../report.html"> 直接读
    app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR), check_dir=False), name="reports")

    # 整个 src/web/static 作为根静态文件
    STATIC_DIR = Path(__file__).parent / "static"
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")

        @app.get("/")
        async def root() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

        @app.get("/favicon.ico")
        async def favicon() -> Response:
            fav = STATIC_DIR / "favicon.ico"
            if fav.exists():
                return FileResponse(fav)
            return Response(status_code=204)

    return app


app = create_app()
