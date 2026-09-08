"""Truthful projection for the local seven-stage research workbench.

The projection deliberately reports persisted facts and blockers.  It never
infers research promotion from the existence of a DEMO artifact; operator
workflows may be available while a concrete candidate remains gated.
"""

from __future__ import annotations

import json
import stat
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.evaluation.evidence import (
    read_verified_evidence_artifact,
    verify_evidence_bundle,
)
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.research_protocol import (
    compute_content_hash,
    default_protocol_path,
    find_undecided,
    from_yaml,
)
from src.research_protocol.validation import validate_protocol
from src.utils.paths import (
    CANDIDATE_LIFECYCLE_PATH,
    DEV_SNAPSHOTS_DIR,
    EXPERIMENT_REGISTRY_PATH,
    EXPORT_CANDIDATES_DIR,
    REPORTS_DIR,
)
from src.web import jobs
from src.web.runtime_config import data_audit_ledger_name, data_audit_snapshot_ids
from src.web.services import dashboard as dashboard_svc
from src.web.services import reports as reports_svc
from src.web.services import strategies as strategies_svc
from src.web.services._paths import UnsafeWebPath, resolve_descendant

_RESEARCH_MUTATION_BLOCKED_REASON = (
    "研究入口已开放；每个正式晋级仍必须满足封存协议、签名角色、独立 Locked evaluator "
    "与导出证据合同，缺少条件时会明确失败关闭"
)
_M7_ROOT = Path("anti_overfit") / "m7_snapshot_replay"
_MAX_JSON_BYTES = 16 * 1024 * 1024


async def summary() -> dict[str, Any]:
    """Return one truthful projection for the workflow home."""
    protocol = _protocol_projection(default_protocol_path())
    ledger_error = ""
    try:
        compatible_snapshot_ids = data_audit_snapshot_ids()
    except Exception as exc:  # noqa: BLE001 - projection must fail closed
        compatible_snapshot_ids = frozenset()
        ledger_error = f"当前 Web data audit ledger 校验失败: {exc}"
    snapshots = _snapshot_projection(
        DEV_SNAPSHOTS_DIR,
        runtime_snapshot_ids=compatible_snapshot_ids,
        ledger_name=data_audit_ledger_name(),
        ledger_error=ledger_error,
    )
    dashboard = await dashboard_svc.summary()
    reports = await reports_svc.list_all()
    strategies = await strategies_svc.list_all()
    m6 = _m6_projection(EXPERIMENT_REGISTRY_PATH)
    m7 = _m7_projection(REPORTS_DIR / _M7_ROOT)
    exports = _export_projection(EXPORT_CANDIDATES_DIR)
    persisted_jobs = _job_projection()

    stages = _stage_projection(
        protocol=protocol,
        snapshots=snapshots,
        dashboard=dashboard,
        reports=reports,
        strategies=strategies,
        m6=m6,
        m7=m7,
        exports=exports,
    )
    return {
        "schema_version": "quantfactory.web-workflow.v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "capabilities": {
            "deployment": "LOCAL_LOOPBACK_ONLY",
            "mode": "DEMO_INTERACTIVE",
            "allowed_http_methods": ["GET", "HEAD", "OPTIONS", "POST", "DELETE"],
            "mutations_enabled": True,
            "demo_mutations_enabled": True,
            "writable_panels": [
                "protocol",
                "data",
                "generate",
                "backtest",
                "optimize",
                "anti-overfit",
                "governance",
                "locked-oos",
                "universe",
                "reports",
                "workbench",
                "daily",
                "settings",
            ],
            "allowed_mutations": [
                "PUT /api/daily/configuration",
                "POST /api/daily/run",
                "POST /api/generate",
                "POST /api/backtest",
                "POST /api/optimize/artifact-family",
                "POST /api/anti-overfit/m7",
                "POST /api/universe/upload",
                "POST /api/data/snapshots/plan",
                "POST /api/data/snapshots/publish",
                "PUT /api/protocols/{name}/draft",
                "POST /api/protocols/{name}/seal",
                "POST /api/protocols/{name}/revise",
                "POST /api/governance/freeze",
                "POST /api/governance/trust-policy",
                "POST /api/governance/transitions/request",
                "POST /api/governance/transitions/import",
                "POST /api/locked-oos/requests/validate",
                "POST /api/locked-oos/chains/import",
                "POST /api/exports/{package_id}/approval-request",
                "PUT /api/settings",
                "DELETE /api/reports/{run_id}",
                "POST /api/jobs/{job_id}/cancel",
            ],
            "research_mutations_enabled": True,
            "blocked_reason": _RESEARCH_MUTATION_BLOCKED_REASON,
        },
        "campaign": {
            "id": protocol["name"],
            "label": f"{protocol['name']} · {protocol['credibility']}",
            "version": protocol["version"],
            "sealed": protocol["sealed"],
            "research_ready": protocol["research_ready"],
            "provenance_hash": protocol["provenance_hash"],
        },
        "active_stage": "protocol",
        "stages": stages,
        "checks": _check_projection(protocol=protocol, snapshots=snapshots, m7=m7),
        "events": _event_projection(
            protocol=protocol,
            snapshots=snapshots,
            reports=reports,
            m6=m6,
            m7=m7,
            exports=exports,
            persisted_jobs=persisted_jobs,
        ),
        "sources": {
            "protocol": protocol,
            "snapshots": snapshots,
            "dashboard": dashboard,
            "data_access": dashboard.get("data_status", {}),
            "reports": {
                "count": reports.get("n", 0),
                "inventory": reports.get("inventory", {}),
            },
            "strategies": {"count": strategies.get("n", 0)},
            "m6": m6,
            "m7": m7,
            "exports": exports,
            "jobs": {"count": len(persisted_jobs)},
            "lifecycle_registry_present": CANDIDATE_LIFECYCLE_PATH.is_file()
            and not CANDIDATE_LIFECYCLE_PATH.is_symlink(),
        },
    }


def _protocol_projection(path: Path) -> dict[str, Any]:
    try:
        protocol = from_yaml(path)
        structural_issues = validate_protocol(protocol)
        research_issues = validate_protocol(
            protocol,
            require_decided=True,
            require_sealed=True,
            require_author=True,
        )
        undecided = find_undecided(protocol)
        provenance_hash = protocol.content_hash or compute_content_hash(protocol)
        modified_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
        return {
            "name": protocol.name,
            "version": protocol.version,
            "sealed": bool(protocol.content_hash),
            "research_ready": not research_issues,
            "structurally_valid": not structural_issues,
            "credibility": "RESEARCH" if not research_issues else "DEMO 草案",
            "content_hash": protocol.content_hash,
            "provenance_hash": provenance_hash,
            "author": protocol.author,
            "modified_at": modified_at,
            "tbd_count": len(undecided),
            "tbd_fields": undecided,
            "blockers": [str(issue) for issue in research_issues],
        }
    except Exception as exc:  # noqa: BLE001 - projection must fail closed
        return {
            "name": "unavailable",
            "version": "",
            "sealed": False,
            "research_ready": False,
            "structurally_valid": False,
            "credibility": "BLOCKED",
            "content_hash": "",
            "provenance_hash": "",
            "author": "",
            "modified_at": "",
            "tbd_count": 0,
            "tbd_fields": [],
            "blockers": [f"协议读取或校验失败: {exc}"],
        }


def _snapshot_projection(
    root: Path,
    *,
    runtime_snapshot_ids: frozenset[str] = frozenset(),
    ledger_name: str = "",
    ledger_error: str = "",
) -> dict[str, Any]:
    manifests: list[dict[str, Any]] = []
    if root.exists() and not root.is_symlink():
        for directory in root.iterdir():
            if directory.is_symlink() or not directory.is_dir():
                continue
            manifest_path = directory / "manifest.json"
            item: dict[str, Any] = {
                "directory_id": directory.name,
                "snapshot_id": directory.name,
                "manifest_hash": "",
                "created_at": "",
                "max_event_date": "",
                "coverage": None,
                "file_count": None,
                "manifest_size_bytes": None,
                "discovered_at": "",
                "projection_status": "BLOCKED",
                "runtime_compatible": directory.name in runtime_snapshot_ids,
                "selectable": directory.name in runtime_snapshot_ids,
                "blockers": [],
            }
            try:
                manifest_stat = manifest_path.lstat()
                item["manifest_size_bytes"] = manifest_stat.st_size
                item["discovered_at"] = datetime.fromtimestamp(
                    manifest_stat.st_mtime, UTC
                ).isoformat()
            except OSError as exc:
                item["blockers"] = [f"manifest 无法读取: {exc}"]
                manifests.append(item)
                continue
            if stat.S_ISLNK(manifest_stat.st_mode) or not stat.S_ISREG(manifest_stat.st_mode):
                item["blockers"] = ["manifest 必须是普通文件且不得为符号链接"]
                manifests.append(item)
                continue
            if manifest_stat.st_nlink != 1:
                item["blockers"] = ["manifest 必须是唯一文件，拒绝硬链接"]
                manifests.append(item)
                continue
            if manifest_stat.st_size > _MAX_JSON_BYTES:
                item["projection_status"] = "BLOCKED_OVERSIZED"
                item["blockers"] = [
                    "manifest 超过 Web 只读投影上限；已保留发现记录，但未在页面进程内解析或验证"
                ]
                manifests.append(item)
                continue
            payload = _read_json(manifest_path)
            if not payload:
                item["blockers"] = ["manifest 不是可读取的 JSON object"]
                manifests.append(item)
                continue
            snapshot_id = payload.get("snapshot_id")
            manifest_hash = payload.get("manifest_hash")
            if not isinstance(snapshot_id, str) or snapshot_id != directory.name:
                item["blockers"] = ["manifest snapshot_id 与目录身份不一致"]
                manifests.append(item)
                continue
            if not _is_sha256(manifest_hash):
                item["blockers"] = ["manifest_hash 不是小写 SHA-256"]
                manifests.append(item)
                continue
            created_at = str(payload.get("created_at") or "")
            entries = payload.get("entries")
            coverage = payload.get("coverage")
            item.update(
                {
                    "snapshot_id": snapshot_id,
                    "manifest_hash": manifest_hash,
                    "created_at": created_at,
                    "max_event_date": str(payload.get("max_event_date") or ""),
                    "coverage": coverage if isinstance(coverage, dict) else None,
                    "file_count": len(entries) if isinstance(entries, list) else None,
                    "projection_status": "JSON_PARSED_UNVERIFIED",
                }
            )
            manifests.append(item)
    manifests.sort(key=lambda item: item["discovered_at"], reverse=True)
    projected = [
        item for item in manifests if item["projection_status"] == "JSON_PARSED_UNVERIFIED"
    ]
    projected.sort(key=lambda item: item["created_at"], reverse=True)
    blocked_count = len(manifests) - len(projected)
    blockers = [
        "列表仅证明 manifest 发现与审计账本兼容；每次计算提交后仍会完整打开并验证 DevDataSession",
        "现有 DEV snapshot 不等于正式 campaign-bound 数据封存",
    ]
    if ledger_error:
        blockers.insert(0, ledger_error)
    if blocked_count:
        blockers.append(
            f"{blocked_count} 个已发现 manifest 未在 Web 有界解析范围内完成解析；不得静默计为已验证"
        )
    return {
        "count": len(manifests),
        "discovered_count": len(manifests),
        "projected_count": len(projected),
        "blocked_count": blocked_count,
        "fully_verified_count": 0,
        "runtime_compatible_count": sum(bool(item["runtime_compatible"]) for item in manifests),
        "runtime_ledger": ledger_name,
        "latest": projected[0] if projected else None,
        "newest_discovered": manifests[0] if manifests else None,
        "items": manifests,
        "research_ready": False,
        "credibility": "DEMO / UNVERIFIED" if manifests else "BLOCKED",
        "blockers": blockers,
    }


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _m7_projection(root: Path) -> dict[str, Any]:
    candidates: list[tuple[Path, dict[str, Any], str, str]] = []
    invalid_evidence: list[str] = []
    if root.exists() and not root.is_symlink():
        for directory in root.iterdir():
            if directory.is_symlink() or not directory.is_dir():
                continue
            result_path = directory / "m7_result.json"
            if not result_path.is_file() or result_path.is_symlink():
                continue
            try:
                bundle = verify_evidence_bundle(directory)
                payload = json.loads(read_verified_evidence_artifact(bundle, "m7_result.json"))
            except Exception as exc:  # noqa: BLE001 - projection must fail closed
                invalid_evidence.append(f"{directory.name}: {type(exc).__name__}")
                continue
            if isinstance(payload, dict):
                candidates.append((result_path, payload, "VERIFIED", bundle.manifest_hash))
        # Keep old development files visible but label them as legacy/unverified.
        for path in root.glob("*.json"):
            payload = _read_json(path)
            if payload:
                candidates.append((path, payload, "LEGACY_UNVERIFIED", ""))
    candidates.sort(key=lambda item: item[0].stat().st_mtime, reverse=True)
    if not candidates:
        return {
            "available": False,
            "status": "NOT_RUN",
            "research_ready": False,
            "credibility": "BLOCKED",
            "invalid_evidence_count": len(invalid_evidence),
            "blockers": [
                "没有可验证的 M7 开发门禁报告",
                *(
                    [f"{len(invalid_evidence)} 个 M7 evidence bundle 完整性校验失败"]
                    if invalid_evidence
                    else []
                ),
            ],
        }
    path, payload, integrity, evidence_manifest_hash = candidates[0]
    gate = payload.get("m7_gate") if isinstance(payload.get("m7_gate"), dict) else {}
    return {
        "available": True,
        "status": str(gate.get("status") or "INDETERMINATE"),
        "research_ready": bool(gate.get("research_ready", False)),
        "credibility": str(payload.get("credibility") or "EXPERIMENTAL"),
        "run_id": str(payload.get("run_id") or ""),
        "candidate_id": str(gate.get("candidate_id") or ""),
        "report_hash": str(gate.get("report_hash") or ""),
        "replay_hash": str(payload.get("replay_hash") or ""),
        "integrity": integrity,
        "evidence_manifest_hash": evidence_manifest_hash,
        "invalid_evidence_count": len(invalid_evidence),
        "inventory_warnings": invalid_evidence,
        "snapshot_id": str((payload.get("data_session") or {}).get("snapshot_id") or ""),
        "modified_at": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
        "blockers": [str(item) for item in gate.get("blockers", [])],
    }


def _m6_projection(path: Path) -> dict[str, Any]:
    """Project only authenticated, non-sensitive M6 registry aggregates."""
    blocked = {
        "available": False,
        "integrity": "BLOCKED",
        "credibility": "BLOCKED",
        "research_ready": False,
        "promotion_allowed": False,
        "event_count": 0,
        "head_hash": "",
        "family_count": 0,
        "attempt_stage_count": 0,
        "candidate_execution_count": 0,
        "run_count": 0,
        "recommendation_event_count": 0,
        "frozen_event_count": 0,
        "candidate_status_counts": {},
        "selection_status_counts": {},
        "plane_counts": {},
        "purpose_counts": {},
        "snapshot_ids": [],
        "families": [],
        "recent_events": [],
        "modified_at": "",
        "blockers": ["experiment_registry_unavailable_or_integrity_failed"],
    }
    if path.is_symlink() or not path.is_file():
        return blocked
    try:
        snapshot = ExperimentRegistry(path, read_only=True).verified_snapshot()
        modified_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    except Exception:  # noqa: BLE001 - never return partial counts after a failed chain check
        return blocked

    attempt_events = [event for event in snapshot.events if event.event_type == "attempt"]
    candidate_keys = {
        (event.family_id, str(event.context.get("run_id") or ""), event.attempt_number)
        for event in attempt_events
    }
    run_ids = {
        str(event.context.get("run_id") or "")
        for event in attempt_events
        if event.context.get("run_id")
    }
    candidate_events = [event for event in attempt_events if event.stage == "candidate"]
    selection_events = [event for event in attempt_events if event.stage == "selection"]
    frozen_events = [event for event in attempt_events if event.status is ExperimentStatus.FROZEN]
    recommendation_events = [
        event for event in selection_events if event.status is ExperimentStatus.ACCEPTED
    ]

    def context_counts(key: str) -> dict[str, int]:
        return dict(
            sorted(
                Counter(
                    str(event.context.get(key))
                    for event in attempt_events
                    if event.context.get(key)
                ).items()
            )
        )

    family_summaries: list[dict[str, Any]] = []
    for family in snapshot.families:
        family_events = [event for event in attempt_events if event.family_id == family.family_id]
        family_candidates = [event for event in family_events if event.stage == "candidate"]
        family_selections = [event for event in family_events if event.stage == "selection"]
        family_event_keys = {
            (str(event.context.get("run_id") or ""), event.attempt_number)
            for event in family_events
        }
        family_runs = {
            str(event.context.get("run_id") or "")
            for event in family_events
            if event.context.get("run_id")
        }
        family_summaries.append(
            {
                "family_id": family.family_id,
                "experiment_type": family.experiment_type,
                "candidate_execution_count": len(family_event_keys),
                "attempt_stage_count": len(family_events),
                "run_count": len(family_runs),
                "candidate_status_counts": dict(
                    sorted(Counter(event.status.value for event in family_candidates).items())
                ),
                "selection_status_counts": dict(
                    sorted(Counter(event.status.value for event in family_selections).items())
                ),
                "recommendation_event_count": sum(
                    event.status is ExperimentStatus.ACCEPTED for event in family_selections
                ),
                "frozen_event_count": sum(
                    event.status is ExperimentStatus.FROZEN for event in family_events
                ),
                "first_event_at": family_events[0].created_at if family_events else "",
                "last_event_at": family_events[-1].created_at if family_events else "",
            }
        )

    purpose_counts = context_counts("purpose")
    plane_counts = context_counts("plane")
    blockers = ["experiment_history_is_not_lifecycle_promotion"]
    if purpose_counts.get("demo") or plane_counts.get("dev"):
        blockers.insert(0, "demo_context_only")
    if not frozen_events:
        blockers.insert(1, "human_freeze_event_missing")
    recent_events = [
        {
            "sequence": event.sequence,
            "created_at": event.created_at,
            "family_id": event.family_id,
            "event_type": event.event_type,
            "attempt_number": event.attempt_number,
            "stage": event.stage,
            "status": event.status.value,
            "event_hash": event.event_hash,
        }
        for event in reversed(snapshot.events[-5:])
    ]
    return {
        "available": True,
        "integrity": "VERIFIED",
        "credibility": "DEMO" if "demo_context_only" in blockers else "UNVERIFIED",
        "research_ready": False,
        "promotion_allowed": False,
        "event_count": snapshot.event_count,
        "head_hash": snapshot.head_hash,
        "family_count": len(snapshot.families),
        "attempt_stage_count": len(attempt_events),
        "candidate_execution_count": len(candidate_keys),
        "run_count": len(run_ids),
        "recommendation_event_count": len(recommendation_events),
        "frozen_event_count": len(frozen_events),
        "candidate_status_counts": dict(
            sorted(Counter(event.status.value for event in candidate_events).items())
        ),
        "selection_status_counts": dict(
            sorted(Counter(event.status.value for event in selection_events).items())
        ),
        "plane_counts": plane_counts,
        "purpose_counts": purpose_counts,
        "snapshot_ids": sorted(
            {
                str(event.context.get("snapshot_id"))
                for event in attempt_events
                if event.context.get("snapshot_id")
            }
        ),
        "families": family_summaries,
        "recent_events": recent_events,
        "modified_at": modified_at,
        "blockers": blockers,
    }


def _export_projection(root: Path) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    if root.exists() and not root.is_symlink():
        for directory in root.iterdir():
            if directory.is_symlink() or not directory.is_dir():
                continue
            manifest = _read_json(directory / "export_manifest.json")
            if not manifest:
                continue
            items.append(
                {
                    "package_id": str(manifest.get("package_id") or directory.name),
                    "status": str(manifest.get("status") or "EXPORT_CANDIDATE"),
                    "manifest_hash": str(manifest.get("manifest_hash") or ""),
                    "export_approved": bool(manifest.get("export_approved", False)),
                    "modified_at": datetime.fromtimestamp(
                        (directory / "export_manifest.json").stat().st_mtime, UTC
                    ).isoformat(),
                }
            )
    items.sort(key=lambda item: item["modified_at"], reverse=True)
    return {
        "count": len(items),
        "items": items,
        "approved_count": sum(1 for item in items if item["export_approved"]),
        "blockers": [] if items else ["没有已封存的 export candidate"],
    }


def _job_projection() -> list[dict[str, Any]]:
    try:
        value = jobs.list_jobs()
    except Exception:  # noqa: BLE001 - a corrupt/missing chain must not break the home page
        return []
    return value if isinstance(value, list) else []


def _stage_projection(
    *,
    protocol: dict[str, Any],
    snapshots: dict[str, Any],
    dashboard: dict[str, Any],
    reports: dict[str, Any],
    strategies: dict[str, Any],
    m6: dict[str, Any],
    m7: dict[str, Any],
    exports: dict[str, Any],
) -> list[dict[str, Any]]:
    recent_runs = dashboard.get("recent_runs") or []
    latest_run = recent_runs[0] if recent_runs else None
    stage_specs = [
        {
            "id": "protocol",
            "label": "研究协议",
            "state": "active" if not protocol["research_ready"] else "complete",
            "status": "BLOCKED" if not protocol["research_ready"] else "SEALED",
            "summary": (
                f"未封存草案，{protocol['tbd_count']} 项待确认"
                if not protocol["research_ready"]
                else f"v{protocol['version']} 已封存"
            ),
            "timestamp": protocol["modified_at"],
            "panel": "protocol",
            "endpoint": "/api/workflow",
        },
        {
            "id": "data",
            "label": "数据封存",
            "state": "future",
            "status": "BLOCKED",
            "summary": (
                f"发现 {snapshots['discovered_count']} 个 DEV snapshot；"
                f"有界解析 {snapshots['projected_count']}，阻断 {snapshots['blocked_count']}"
            ),
            "timestamp": (snapshots.get("latest") or {}).get("created_at", ""),
            "panel": "data",
            "endpoint": "/api/data/status",
        },
        {
            "id": "generate",
            "label": "策略生成",
            "state": "future",
            "status": "READ ONLY",
            "summary": (
                f"{strategies.get('n', 0)} 个已注册 baseline · {m6['family_count']} 个 M6 家族 · "
                f"{m6['candidate_execution_count']} 次候选执行 · "
                f"{m6['recommendation_event_count']} 次运行内推荐 · {m6['frozen_event_count']} 次人工冻结"
            ),
            "timestamp": m6.get("modified_at", ""),
            "panel": "generate",
            "endpoint": "/api/workflow · sources.m6",
        },
        {
            "id": "backtest",
            "label": "日频回测",
            "state": "future",
            "status": "DEMO",
            "summary": (
                f"{reports.get('n', 0)} 份历史回测；最新 {latest_run.get('name', '')}"
                if latest_run
                else "暂无回测报告"
            ),
            "timestamp": "",
            "panel": "backtest",
            "endpoint": "/api/reports",
        },
        {
            "id": "anti-overfit",
            "label": "反过拟合",
            "state": "future",
            "status": m7.get("status", "NOT_RUN"),
            "summary": (
                f"M7 {m7.get('credibility', 'BLOCKED')} · {len(m7.get('blockers', []))} 个 blocker"
            ),
            "timestamp": m7.get("modified_at", ""),
            "panel": "anti-overfit",
            "endpoint": "/api/workflow",
        },
        {
            "id": "locked-oos",
            "label": "Locked OOS",
            "state": "future",
            "status": "NOT EVALUATED",
            "summary": "等待封存协议、候选冻结与独立 evaluator 准入",
            "timestamp": "",
            "panel": "locked-oos",
            "endpoint": "/api/workflow",
        },
        {
            "id": "export",
            "label": "证据导出",
            "state": "future",
            "status": "BLOCKED" if not exports["count"] else "CANDIDATE",
            "summary": f"{exports['count']} 个 export candidate；需 EXPORT_OWNER 签名",
            "timestamp": (exports.get("items") or [{}])[0].get("modified_at", ""),
            "panel": "reports",
            "endpoint": "/api/workflow",
        },
    ]
    return stage_specs


def _check_projection(
    *, protocol: dict[str, Any], snapshots: dict[str, Any], m7: dict[str, Any]
) -> list[dict[str, str]]:
    return [
        {
            "title": "协议字段已确认",
            "state": "passed" if protocol["tbd_count"] == 0 else "blocked",
            "detail": (
                "全部研究决策项已确认"
                if protocol["tbd_count"] == 0
                else f"仍有 {protocol['tbd_count']} 项 TBD-USER"
            ),
            "source": "ResearchProtocol",
        },
        {
            "title": "协议已封存",
            "state": "passed" if protocol["sealed"] else "blocked",
            "detail": "内容 hash 与版本已固定" if protocol["sealed"] else "当前为 0.0.0 草案",
            "source": "ResearchProtocol",
        },
        {
            "title": "DEV snapshot 可追溯",
            "state": "passed" if snapshots["count"] else "blocked",
            "detail": (
                f"发现 {snapshots['discovered_count']} 个 manifest；"
                f"Web 有界解析 {snapshots['projected_count']}，阻断 {snapshots['blocked_count']}"
            ),
            "source": "Snapshot manifest",
        },
        {
            "title": "研究数据已认证",
            "state": "blocked",
            "detail": "现有 snapshot 均不能替代正式 campaign 数据认证",
            "source": "DevDataSession gate",
        },
        {
            "title": "M7 严格门禁",
            "state": "passed" if m7.get("research_ready") else "blocked",
            "detail": f"状态：{m7.get('status', 'NOT_RUN')}",
            "source": "M7 aggregate gate",
        },
    ]


def _event_projection(
    *,
    protocol: dict[str, Any],
    snapshots: dict[str, Any],
    reports: dict[str, Any],
    m6: dict[str, Any],
    m7: dict[str, Any],
    exports: dict[str, Any],
    persisted_jobs: list[dict[str, Any]],
) -> list[dict[str, str]]:
    events: list[dict[str, str]] = []

    def add(timestamp: str, event: str, source: str, detail: str, status: str) -> None:
        if timestamp:
            events.append(
                {
                    "timestamp": timestamp,
                    "event": event,
                    "source": source,
                    "detail": detail,
                    "status": status,
                }
            )

    add(
        protocol.get("modified_at", ""),
        "研究协议已读取",
        "protocol",
        f"{protocol['name']} v{protocol['version']} · TBD {protocol['tbd_count']}",
        "BLOCKED" if not protocol["research_ready"] else "VERIFIED",
    )
    latest_snapshot = snapshots.get("latest") or {}
    add(
        latest_snapshot.get("created_at", ""),
        "DEV snapshot manifest 已发现",
        "snapshot",
        str(latest_snapshot.get("snapshot_id") or ""),
        "UNVERIFIED",
    )
    latest_m6_event = (m6.get("recent_events") or [{}])[0]
    add(
        str(latest_m6_event.get("created_at") or m6.get("modified_at") or ""),
        "M6 实验注册表已复验",
        "experiment-registry",
        str(m6.get("head_hash") or ""),
        str(m6.get("integrity") or "BLOCKED"),
    )
    add(
        m7.get("modified_at", ""),
        "M7 开发门禁报告已读取",
        "m7",
        str(m7.get("report_hash") or ""),
        str(m7.get("status") or "NOT_RUN"),
    )
    for run in (reports.get("runs") or [])[:4]:
        add(
            str(run.get("mtime_iso") or ""),
            "回测报告已发现",
            "reports",
            str(run.get("run_id") or run.get("name") or ""),
            "DEMO",
        )
    for package in (exports.get("items") or [])[:2]:
        add(
            package.get("modified_at", ""),
            "导出候选已发现",
            "export",
            package.get("package_id", ""),
            package.get("status", "CANDIDATE"),
        )
    for job in persisted_jobs[:4]:
        add(
            str(job.get("submitted_at") or ""),
            str(job.get("name") or "持久作业"),
            "job-registry",
            str(job.get("job_id") or ""),
            str(job.get("status") or "UNKNOWN").upper(),
        )
    events.sort(key=lambda item: item["timestamp"], reverse=True)
    return events[:12]


def _read_json(path: Path) -> dict[str, Any] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        if path.stat().st_size > _MAX_JSON_BYTES:
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def read_report_json(relative: str | Path) -> dict[str, Any] | None:
    """Read one fixed-root report JSON without granting a generic path capability."""
    try:
        path = resolve_descendant(REPORTS_DIR, relative)
    except UnsafeWebPath:
        return None
    return _read_json(path)


__all__ = ["read_report_json", "summary"]
