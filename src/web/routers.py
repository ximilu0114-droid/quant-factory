"""Web 业务路由注册。

按业务模块拆成多个函数，但都在同一个文件里——单人本地用不需要过度模块化。

每个路由处理同步 API 即可；长任务（拉数/回测/AI）通过 ``jobs.run_coro_as_job``
调度，客户端用 ``/ws/{job_id}`` 收实时进度。
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
import zipfile
from datetime import date, timedelta
from pathlib import Path

from fastapi import (
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import StreamingResponse

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


from src.data_access import DataAccessDenied, DevDataSession, open_runtime_dev_session
from src.research_protocol import RunAuthorization, RunBlockedError, RunPurpose, authorize_run
from src.simulation.daily_store import DailySimulationError
from src.utils.paths import (
    BACKTEST_REPORTS_DIR,
    REPORTS_DIR,
)
from src.web import jobs
from src.web.contracts import (
    CandidateFreezeRequest,
    DailyTrackingRequest,
    DataSnapshotRequest,
    DemoArtifactOptimizeRequest,
    DemoBacktestRequest,
    DemoGenerateRequest,
    DemoM7ArtifactRequest,
    ExportApprovalRequest,
    LifecycleRequestBuildRequest,
    LifecycleTrustPolicyRequest,
    LockedChainImportRequest,
    LockedRequestValidateRequest,
    ProtocolDraftSaveRequest,
    ProtocolRevisionRequest,
    ProtocolSealRequest,
    RuntimeSettingsUpdateRequest,
    SignedLifecycleImportRequest,
    StudioPeriodRequest,
    StudioRenameRequest,
    StudioRequest,
    StudioStopRequest,
    StudioValidationRetryRequest,
)
from src.web.job_registry import PersistentJobError
from src.web.runtime_config import data_audit_ledger_path
from src.web.services import (
    backtest as backtest_svc,
)
from src.web.services import daily as daily_svc
from src.web.services import (
    dashboard as dashboard_svc,
)
from src.web.services import (
    data as data_svc,
)
from src.web.services import data_admin as data_admin_svc
from src.web.services import (
    generate as generate_svc,
)
from src.web.services import governance as governance_svc
from src.web.services import m7 as m7_svc
from src.web.services import (
    optimize as optimize_svc,
)
from src.web.services import protocols as protocols_svc
from src.web.services import (
    reports as reports_svc,
)
from src.web.services import (
    settings as settings_svc,
)
from src.web.services import (
    strategies as strategies_svc,
)
from src.web.services import studio as studio_svc
from src.web.services import studio_library, studio_process, studio_reports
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

    @app.get("/api/studio/strategies")
    async def api_studio_strategies() -> dict:
        return {"strategies": await asyncio.to_thread(studio_library.public_groups)}

    @app.get("/api/studio/code/{job_id}")
    async def api_studio_code(job_id: str, artifact_hash: str | None = None) -> dict:
        try:
            return await asyncio.to_thread(studio_library.strategy_code, job_id, artifact_hash)
        except (ValueError, OSError, TypeError) as exc:
            raise HTTPException(404, "策略代码不存在、校验失败或版本不属于此记录") from exc

    @app.post("/api/studio/strategies/rename")
    async def api_studio_rename(payload: StudioRenameRequest) -> dict:
        try:
            await asyncio.to_thread(studio_library.rename, payload.strategy_id, payload.name)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return {"ok": True}

    @app.get("/api/studio/reports/{strategy_id}/{report_id}")
    async def api_studio_report(strategy_id: str, report_id: str) -> dict:
        try:
            return await asyncio.to_thread(studio_reports.detail, strategy_id, report_id)
        except (ValueError, OSError) as exc:
            raise HTTPException(404, "报告不可用或不在最近三次记录内") from exc

    @app.post("/api/studio/jobs/{job_id}/stop")
    async def api_studio_stop(job_id: str, payload: StudioStopRequest) -> dict:
        try:
            return {"ok": await studio_process.stop(job_id, payload.mode)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/api/studio/options")
    async def api_studio_options() -> dict:
        return await studio_svc.options()

    @app.get("/api/studio/activity/{job_id}")
    async def api_studio_activity(job_id: str) -> dict:
        from src.web.services import studio_activity

        if not re.fullmatch(r"[0-9a-f]{64}", job_id):
            raise HTTPException(404, "任务不存在")
        history = jobs.get_job_history(job_id)
        if not history or history["job"]["name"] != "studio":
            raise HTTPException(404, "任务不存在")
        return {"activity": await asyncio.to_thread(studio_activity.read, job_id)}

    @app.post("/api/studio/data/check")
    async def api_studio_data_check(idempotency_key: str = Header(alias="Idempotency-Key")) -> dict:
        job = await _run_persistent_job(
            "studio.data_check", {}, idempotency_key, studio_svc.check_data
        )
        return {"job_id": job.job_id, "name": job.name}

    @app.post("/api/studio/retry-validation")
    async def api_studio_retry_validation(
        payload: StudioValidationRetryRequest,
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        try:
            plan = studio_svc.prepare_validation_retry(payload.source_job_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        job = await studio_process.submit(plan, idempotency_key)
        return {"job_id": job.job_id, "name": job.name}

    @app.post("/api/studio/data/refresh")
    async def api_studio_data_refresh(
        idempotency_key: str = Header(alias="Idempotency-Key"),
        payload: StudioPeriodRequest | None = None,
    ) -> dict:
        try:
            job = await data_admin_svc.refresh(
                idempotency_key=idempotency_key,
                start=(payload.start if payload else None) or "2024-01-01",
                end=(payload.end if payload else None) or "2026-01-31",
            )
            return {"job_id": job.job_id, "name": job.name}
        except (ValueError, RuntimeError) as exc:
            from src.utils.redaction import redact_secrets

            raise HTTPException(422, redact_secrets(exc)) from None

    @app.get("/api/studio/data/status")
    async def api_studio_data_status() -> dict:
        from src.data_layer.market_ingest import latest_status

        status = await asyncio.to_thread(latest_status)
        records = [item for item in jobs.list_jobs() if item["name"] == "studio.data_refresh"]
        latest = max(records, key=lambda item: item["submitted_at"]) if records else None
        return {"data": status, "job": latest}

    @app.post("/api/studio/run")
    async def api_studio_run(
        payload: StudioRequest,
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        try:
            plan = await asyncio.to_thread(studio_svc.prepare, **payload.model_dump())
        except (ValueError, RuntimeError, DataAccessDenied) as exc:
            from src.utils.redaction import redact_secrets

            raise HTTPException(422, redact_secrets(exc)) from None
        job = await studio_process.submit(plan, idempotency_key)
        return {"job_id": job.job_id, "name": job.name}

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

    @app.get("/api/daily")
    async def api_daily() -> dict:
        try:
            return await daily_svc.summary()
        except (DailySimulationError, DataAccessDenied) as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/api/daily/options")
    async def api_daily_options() -> dict:
        return await daily_svc.options()

    @app.put("/api/daily/configuration")
    async def api_daily_configure(payload: DailyTrackingRequest) -> dict:
        try:
            return await daily_svc.configure(**payload.model_dump())
        except (OSError, ValueError, DataAccessDenied) as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post("/api/daily/run")
    async def api_daily_run(idempotency_key: str = Header(alias="Idempotency-Key")) -> dict:
        try:
            job = await daily_svc.run(idempotency_key=idempotency_key)
            return {"job_id": job.job_id, "name": job.name}
        except DailySimulationError as exc:
            raise HTTPException(422, str(exc)) from None
        except PersistentJobError as exc:
            raise HTTPException(409, str(exc)) from None

    # ============= 数据 =============

    @app.get("/api/data/status")
    async def api_data_status() -> dict:
        try:
            return await data_svc.status()
        except DataAccessDenied as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None

    @app.get("/api/data/snapshots/options")
    async def api_data_snapshot_options() -> dict:
        return await data_admin_svc.options()

    @app.post("/api/data/snapshots/plan")
    async def api_data_snapshot_plan(payload: DataSnapshotRequest) -> dict:
        try:
            return await data_admin_svc.plan(payload.model_dump(mode="json"))
        except data_admin_svc.DataAdminError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/data/snapshots/publish")
    async def api_data_snapshot_publish(
        payload: DataSnapshotRequest,
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        try:
            job = await data_admin_svc.publish(
                payload.model_dump(mode="json"),
                idempotency_key=idempotency_key,
            )
        except data_admin_svc.DataAdminError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except PersistentJobError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return {"job_id": job.job_id, "name": job.name}

    # ============= 研究协议 =============

    @app.get("/api/protocols")
    async def api_protocols_list() -> dict:
        try:
            return await protocols_svc.list_all()
        except protocols_svc.ProtocolServiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.get("/api/protocols/{name}/draft")
    async def api_protocol_draft(name: str) -> dict:
        try:
            return await protocols_svc.get_draft(name)
        except (protocols_svc.ProtocolServiceError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.post("/api/protocols/validate")
    async def api_protocol_validate(payload: ProtocolDraftSaveRequest) -> dict:
        try:
            return await protocols_svc.validate_payload(payload.name, payload.protocol)
        except protocols_svc.ProtocolServiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.put("/api/protocols/{name}/draft")
    async def api_protocol_save(name: str, payload: ProtocolDraftSaveRequest) -> dict:
        if name != payload.name:
            raise HTTPException(status_code=422, detail="路径名称与请求名称不一致")
        try:
            return await protocols_svc.save_draft(
                name,
                payload.protocol,
                expected_revision=payload.expected_revision,
            )
        except protocols_svc.ProtocolServiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/protocols/{name}/seal")
    async def api_protocol_seal(name: str, payload: ProtocolSealRequest) -> dict:
        if name != payload.name:
            raise HTTPException(status_code=422, detail="路径名称与请求名称不一致")
        try:
            return await protocols_svc.seal(
                name,
                author=payload.author,
                expected_revision=payload.expected_revision,
            )
        except protocols_svc.ProtocolServiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/protocols/{name}/revise")
    async def api_protocol_revise(name: str, payload: ProtocolRevisionRequest) -> dict:
        if name != payload.name:
            raise HTTPException(status_code=422, detail="路径名称与请求名称不一致")
        try:
            return await protocols_svc.revise(
                name,
                base_content_hash=payload.base_content_hash,
                patch=payload.patch,
                author=payload.author,
                bump=payload.bump,
            )
        except protocols_svc.ProtocolServiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    # ============= 候选冻结、签名晋级、Locked OOS 与导出审批 =============

    @app.get("/api/governance")
    async def api_governance_summary() -> dict:
        try:
            return await governance_svc.summary()
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/governance/freeze")
    async def api_governance_freeze(payload: CandidateFreezeRequest) -> dict:
        try:
            return await governance_svc.freeze_candidate(**payload.model_dump())
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/governance/trust-policy")
    async def api_governance_trust_policy(payload: LifecycleTrustPolicyRequest) -> dict:
        try:
            return await governance_svc.initialize_trust_policy(
                [item.model_dump(mode="json") for item in payload.keys]
            )
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/governance/transitions/request")
    async def api_governance_build_request(payload: LifecycleRequestBuildRequest) -> dict:
        try:
            return await governance_svc.build_transition_request(**payload.model_dump())
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/governance/transitions/import")
    async def api_governance_import_transition(payload: SignedLifecycleImportRequest) -> dict:
        try:
            return await governance_svc.import_signed_transition(payload.signed_transition)
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/locked-oos/chains/import")
    async def api_locked_oos_import_chain(payload: LockedChainImportRequest) -> dict:
        try:
            return await governance_svc.import_locked_chain(**payload.model_dump())
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/locked-oos/requests/validate")
    async def api_locked_oos_validate_request(payload: LockedRequestValidateRequest) -> dict:
        try:
            return await governance_svc.validate_locked_request(payload.request)
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/exports/{package_id}/approval-request")
    async def api_export_approval_request(
        package_id: str,
        payload: ExportApprovalRequest,
    ) -> dict:
        try:
            return await governance_svc.build_export_approval_request(
                package_id,
                **payload.model_dump(),
            )
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.get("/api/exports/{package_id}/approval-receipt")
    async def api_export_approval_receipt(package_id: str) -> dict:
        try:
            return await governance_svc.export_approval_receipt(package_id)
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.get("/api/exports/{package_id}/download")
    async def api_export_download(package_id: str):
        try:
            root = governance_svc.export_package_root(package_id)
        except governance_svc.GovernanceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

        def archive_chunks():
            with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024) as stream:
                with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for path in sorted(root.rglob("*")):
                        if path.is_file() and not path.is_symlink():
                            archive.write(
                                path, arcname=str(Path(package_id) / path.relative_to(root))
                            )
                stream.seek(0)
                while chunk := stream.read(1024 * 1024):
                    yield chunk

        return StreamingResponse(
            archive_chunks(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{package_id}.zip"'},
        )

    # ============= 股票池 =============

    @app.get("/api/universe")
    async def api_universe_list() -> dict:
        return await universe_svc.list_all()

    @app.get("/api/universe/{name}")
    async def api_universe_get(name: str) -> dict:
        return await universe_svc.get_one(name)

    @app.post("/api/universe/upload")
    async def api_universe_upload(
        pool_name: str = Form(...),
        description: str = Form(default=""),
        file: UploadFile = File(...),  # noqa: B008
    ) -> dict:
        """上传自定义股票池 CSV。"""
        contents = await file.read()
        try:
            return await universe_svc.upload_csv(
                contents,
                file.filename or "stock_pool.csv",
                pool_name=pool_name,
                description=description,
            )
        except universe_svc.UniverseUploadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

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

    @app.get("/api/optimize/artifacts")
    async def api_optimize_artifacts() -> dict:
        return await optimize_svc.list_artifacts()

    @app.post("/api/optimize/artifact-family")
    async def api_optimize_artifact_family(
        payload: DemoArtifactOptimizeRequest,
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        normalized = payload.model_dump(mode="json")
        authorization = _authorize_demo_request(normalized, RunPurpose.OPTIMIZE)
        job = await _run_persistent_job(
            "optimize.artifact_family",
            normalized,
            idempotency_key,
            lambda j: _run_demo_artifact_optimize(j, normalized, authorization),
        )
        return {"job_id": job.job_id, "name": job.name}

    # ============= M7 反过拟合 =============

    @app.get("/api/anti-overfit/m7/handoff/{run_id}")
    async def api_m7_handoff(run_id: str) -> dict:
        try:
            return await m7_svc.inspect_handoff(run_id)
        except m7_svc.M7HandoffError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/anti-overfit/m7")
    async def api_m7_run(
        payload: DemoM7ArtifactRequest,
        idempotency_key: str = Header(alias="Idempotency-Key"),
    ) -> dict:
        normalized = payload.model_dump(mode="json")
        try:
            handoff = await asyncio.to_thread(m7_svc.load_m6_handoff, payload.m6_run_id)
        except m7_svc.M7HandoffError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        authorization = _authorize_demo_request(handoff.scenario, RunPurpose.ANTI_OVERFIT)
        job = await _run_persistent_job(
            "anti_overfit.m7_artifact_family",
            normalized,
            idempotency_key,
            lambda j: _run_demo_m7(j, normalized, handoff, authorization),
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
        result = await reports_svc.delete(run_id)
        if not result.get("ok"):
            raise HTTPException(status_code=422, detail=result.get("error", "报告无法回收"))
        return result

    # ============= 设置 =============

    @app.get("/api/settings")
    async def api_settings_get() -> dict:
        return await settings_svc.get()

    @app.put("/api/settings")
    async def api_settings_set(payload: RuntimeSettingsUpdateRequest) -> dict:
        try:
            normalized = payload.model_dump(
                mode="python",
                exclude={"secret_updates"},
            )
            normalized["secret_updates"] = {
                key: None if value is None else value.get_secret_value()
                for key, value in payload.secret_updates.items()
            }
            return await settings_svc.set(
                normalized,
                fields_set=set(payload.model_fields_set),
            )
        except DataAccessDenied as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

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
    audit_path = data_audit_ledger_path()
    await job.send_log(
        f"DEMO 数据会话：snapshot={snapshot_id} 授权区间={history_start}~{payload['end']} "
        f"audit={audit_path.name}"
    )
    return await asyncio.to_thread(
        open_runtime_dev_session,
        authorization,
        start=history_start,
        end=payload["end"],
        actor=actor,
        snapshot_id=snapshot_id,
        audit_path=audit_path,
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


async def _run_demo_artifact_optimize(
    job: jobs.Job,
    payload: dict,
    authorization: RunAuthorization,
) -> dict:
    session = await _open_demo_session(
        job,
        payload,
        authorization,
        actor="web.demo.optimize.artifact_family",
    )
    service_payload = dict(payload)
    service_payload.pop("run_mode", None)
    service_payload.pop("data_snapshot", None)
    return await optimize_svc.artifact_family(
        job,
        data_session=session,
        authorization=authorization,
        **service_payload,
    )


async def _run_demo_m7(
    job: jobs.Job,
    payload: dict,
    handoff: m7_svc.M6Handoff,
    authorization: RunAuthorization,
) -> dict:
    session = await _open_demo_session(
        job,
        handoff.scenario,
        authorization,
        actor="web.demo.anti_overfit.m7_artifact_family",
    )
    settings = dict(payload)
    settings.pop("m6_run_id", None)
    return await m7_svc.run(
        job,
        handoff=handoff,
        settings=settings,
        data_session=session,
        authorization=authorization,
    )
