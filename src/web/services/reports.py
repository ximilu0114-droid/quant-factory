"""报告中心服务。"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from src.evaluation.evidence import (
    EvidenceIntegrityError,
    read_verified_evidence_artifact,
    verify_evidence_bundle,
)
from src.utils.paths import BACKTEST_REPORTS_DIR, REPORTS_DIR, WEB_REPORT_TRASH_DIR
from src.web.services._paths import UnsafeWebPath, resolve_descendant

_M7_REQUIRED_M6_ARTIFACTS = frozenset(
    {
        "optimization_result.json",
        "candidate_manifest.json",
        "candidate_traces.json",
        "run_manifest.json",
        "report.html",
    }
)


def _m6_evidence_compatibility(run_dir: Path) -> tuple[bool, str]:
    """Project whether a sealed M6 bundle contains the current M7 handoff surface."""
    try:
        bundle = verify_evidence_bundle(run_dir)
    except EvidenceIntegrityError:
        return False, "旧版或未通过证据完整性校验"
    artifact_names = {item.relative_path for item in bundle.artifacts}
    missing = sorted(_M7_REQUIRED_M6_ARTIFACTS - artifact_names)
    if missing:
        return False, "缺少新版 M7 交接证据: " + ", ".join(missing)
    # File presence alone does not account for prior or interrupted family trials.
    from src.web.services.m7 import M7HandoffError, load_m6_handoff

    try:
        load_m6_handoff(run_dir.name)
    except M7HandoffError as exc:
        return False, str(exc)
    return True, "已核验完整候选家族、执行前记账和封存曲线"


def _report_file(run_id: str, filename: str) -> Path | None:
    try:
        return resolve_descendant(REPORTS_DIR, Path(run_id) / filename)
    except UnsafeWebPath:
        return None


def _list_runs() -> list[dict]:
    """List readable backtests plus canonical M6/M7 evidence runs."""
    out: list[dict] = []
    if BACKTEST_REPORTS_DIR.exists():
        for p in sorted(BACKTEST_REPORTS_DIR.rglob("summary.json"), reverse=True):
            try:
                safe_summary = resolve_descendant(REPORTS_DIR, p.relative_to(REPORTS_DIR))
            except (UnsafeWebPath, ValueError):
                continue
            if safe_summary != p.resolve(strict=False):
                continue
            run_dir = p.parent
            try:
                rel = str(run_dir.relative_to(REPORTS_DIR))
            except ValueError:
                continue
            relative_parts = run_dir.relative_to(BACKTEST_REPORTS_DIR).parts
            if len(relative_parts) == 3:
                layout = "canonical"
            elif len(relative_parts) == 2:
                layout = "legacy"
            else:
                layout = "other"
            try:
                mtime = run_dir.stat().st_mtime
            except OSError:
                continue
            out.append(
                {
                    "run_id": rel,
                    "name": run_dir.name,
                    "mtime": mtime,
                    "mtime_iso": datetime.fromtimestamp(mtime, UTC).isoformat(),
                    "has_html": (run_dir / "report.html").is_file(),
                    "summary_path": str(Path(rel) / "summary.json"),
                    "layout": layout,
                }
            )

    m6_root = REPORTS_DIR / "optimize" / "m6_orchestrated"
    if m6_root.is_dir() and not m6_root.is_symlink():
        for p in sorted(m6_root.glob("*/optimization_result.json"), reverse=True):
            if p.is_symlink() or p.parent.is_symlink():
                continue
            try:
                safe_result = resolve_descendant(REPORTS_DIR, p.relative_to(REPORTS_DIR))
                rel = str(p.parent.relative_to(REPORTS_DIR))
                mtime = p.parent.stat().st_mtime
            except (OSError, UnsafeWebPath, ValueError):
                continue
            if safe_result != p.resolve(strict=False):
                continue
            m7_evidence_complete, m7_evidence_reason = _m6_evidence_compatibility(p.parent)
            out.append(
                {
                    "run_id": rel,
                    "name": p.parent.name,
                    "mtime": mtime,
                    "mtime_iso": datetime.fromtimestamp(mtime, UTC).isoformat(),
                    "has_html": (p.parent / "report.html").is_file(),
                    "summary_path": str(Path(rel) / "optimization_result.json"),
                    "layout": "m6",
                    "m7_evidence_complete": m7_evidence_complete,
                    "m7_evidence_reason": m7_evidence_reason,
                }
            )

    m7_root = BACKTEST_REPORTS_DIR / "anti_overfit" / "m7_snapshot_replay"
    if m7_root.is_dir() and not m7_root.is_symlink():
        for p in sorted(m7_root.glob("*/m7_result.json"), reverse=True):
            if p.is_symlink() or p.parent.is_symlink():
                continue
            try:
                safe_result = resolve_descendant(REPORTS_DIR, p.relative_to(REPORTS_DIR))
                rel = str(p.parent.relative_to(REPORTS_DIR))
                mtime = p.parent.stat().st_mtime
            except (OSError, UnsafeWebPath, ValueError):
                continue
            if safe_result != p.resolve(strict=False):
                continue
            if _read_verified_m7_result(p.parent) is None:
                continue
            out.append(
                {
                    "run_id": rel,
                    "name": p.parent.name,
                    "mtime": mtime,
                    "mtime_iso": datetime.fromtimestamp(mtime, UTC).isoformat(),
                    "has_html": (p.parent / "report.html").is_file(),
                    "summary_path": str(Path(rel) / "m7_result.json"),
                    "layout": "m7",
                }
            )
    out.sort(key=lambda item: item["mtime"], reverse=True)
    return out


def _strategy_identity(summary: dict, run_id: str) -> str:
    """Resolve the report identity without treating it as a registered strategy."""
    strategy = summary.get("strategy")
    if isinstance(strategy, str) and strategy.strip():
        return strategy.strip()
    run_config = summary.get("run_config")
    if isinstance(run_config, dict):
        configured = run_config.get("strategy")
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
        if isinstance(configured, dict):
            for key in ("name", "artifact_id", "strategy_id"):
                value = configured.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    parts = Path(run_id).parts
    return parts[1] if len(parts) > 1 and parts[0] == "backtest" else ""


def _read_summary(run_id: str) -> dict | None:
    p = _report_file(run_id, "summary.json")
    if p is None or not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _read_opt_result(run_id: str) -> dict | None:
    p = _report_file(run_id, "opt_result.json")
    if p is None or not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _read_m6_result(run_id: str) -> dict | None:
    p = _report_file(run_id, "optimization_result.json")
    if p is None or not p.exists():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return payload if isinstance(payload, dict) else None


def _read_verified_m7_result(run_dir: Path) -> dict | None:
    """Read M7 only when the whole evidence bundle still verifies."""
    try:
        bundle = verify_evidence_bundle(run_dir)
        payload = json.loads(read_verified_evidence_artifact(bundle, "m7_result.json"))
    except (EvidenceIntegrityError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_m7_result(run_id: str) -> dict | None:
    p = _report_file(run_id, "m7_result.json")
    if p is None or not p.exists():
        return None
    return _read_verified_m7_result(p.parent)


def _m6_summary_projection(payload: dict) -> dict:
    recommended_id = payload.get("recommended_candidate_id")
    outcomes = payload.get("outcomes") if isinstance(payload.get("outcomes"), list) else []
    recommended = next(
        (
            item
            for item in outcomes
            if isinstance(item, dict) and item.get("candidate_id") == recommended_id
        ),
        {},
    )
    validation = (
        recommended.get("validation_metrics")
        if isinstance(recommended.get("validation_metrics"), dict)
        else {}
    )
    contract = payload.get("run_contract") if isinstance(payload.get("run_contract"), dict) else {}
    train = contract.get("train_window") if isinstance(contract.get("train_window"), dict) else {}
    valid = (
        contract.get("validation_window")
        if isinstance(contract.get("validation_window"), dict)
        else {}
    )
    return {
        **payload,
        **validation,
        "report_kind": "m6",
        "strategy": "M6 artifact family",
        "display_name": f"M6 · {str(recommended_id or 'no candidate')[:12]}",
        "start_date": train.get("start", ""),
        "end_date": valid.get("end", ""),
    }


def _m7_summary_projection(payload: dict) -> dict:
    gate = payload.get("m7_gate") if isinstance(payload.get("m7_gate"), dict) else {}
    run_config = payload.get("run_config") if isinstance(payload.get("run_config"), dict) else {}
    return {
        **payload,
        "report_kind": "m7",
        "strategy": "M7 anti-overfit evidence",
        "display_name": f"M7 · {gate.get('status') or 'unknown'!s}",
        "start_date": run_config.get("start", ""),
        "end_date": run_config.get("end", ""),
    }


def _read_iter_result(run_id: str) -> dict | None:
    p = _report_file(run_id, "code_iter_result.json")
    if p is None or not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


async def list_all() -> dict:
    runs = _list_runs()
    out: list[dict] = []
    for r in runs:
        kind = "backtest"
        if r["layout"] == "m6":
            kind = "m6"
        elif r["layout"] == "m7":
            kind = "m7"
        elif "optimize/param_" in r["run_id"]:
            kind = "param_opt"
        elif "optimize/code_iter_" in r["run_id"]:
            kind = "code_iter"
        r["kind"] = kind
        # 加上 summary 关键指标
        if kind == "m6":
            s = _read_m6_result(r["run_id"])
        elif kind == "m7":
            s = _read_m7_result(r["run_id"])
        else:
            s = _read_summary(r["run_id"])
        if s:
            if kind == "m6":
                recommended_id = s.get("recommended_candidate_id")
                outcomes = s.get("outcomes") if isinstance(s.get("outcomes"), list) else []
                recommended = next(
                    (
                        item
                        for item in outcomes
                        if isinstance(item, dict) and item.get("candidate_id") == recommended_id
                    ),
                    {},
                )
                validation = (
                    recommended.get("validation_metrics")
                    if isinstance(recommended.get("validation_metrics"), dict)
                    else {}
                )
                contract = s.get("run_contract") if isinstance(s.get("run_contract"), dict) else {}
                train_window = (
                    contract.get("train_window")
                    if isinstance(contract.get("train_window"), dict)
                    else {}
                )
                validation_window = (
                    contract.get("validation_window")
                    if isinstance(contract.get("validation_window"), dict)
                    else {}
                )
                r.update(
                    {
                        "strategy": "M6 artifact family",
                        "display_name": f"M6 · {str(recommended_id or 'no candidate')[:12]}",
                        "total_return": validation.get("total_return", 0.0),
                        "annual_return": validation.get("annual_return", 0.0),
                        "sharpe": validation.get("sharpe", 0.0),
                        "max_drawdown": validation.get("max_drawdown", 0.0),
                        "n_trades": validation.get("n_trades", 0),
                        "start_date": train_window.get("start", ""),
                        "end_date": validation_window.get("end", ""),
                    }
                )
                out.append(r)
                continue
            if kind == "m7":
                gate = s.get("m7_gate") if isinstance(s.get("m7_gate"), dict) else {}
                observed = gate.get("observed") if isinstance(gate.get("observed"), dict) else {}
                run_config = s.get("run_config") if isinstance(s.get("run_config"), dict) else {}
                r.update(
                    {
                        "strategy": "M7 anti-overfit evidence",
                        "display_name": f"M7 · {gate.get('status') or 'unknown'!s}",
                        "total_return": None,
                        "sharpe": observed.get("deflated_sharpe_probability"),
                        "max_drawdown": None,
                        "n_trades": 0,
                        "start_date": run_config.get("start", ""),
                        "end_date": run_config.get("end", ""),
                    }
                )
                out.append(r)
                continue
            strategy_identity = _strategy_identity(s, r["run_id"])
            r.update(
                {
                    "strategy": strategy_identity,
                    "display_name": s.get("display_name") or strategy_identity,
                    "total_return": s.get("total_return", 0.0),
                    "annual_return": s.get("annual_return", 0.0),
                    "sharpe": s.get("sharpe", 0.0),
                    "max_drawdown": s.get("max_drawdown", 0.0),
                    "n_trades": s.get("n_trades", 0),
                    "start_date": s.get("start_date", ""),
                    "end_date": s.get("end_date", ""),
                }
            )
        out.append(r)
    canonical_count = sum(run["layout"] == "canonical" for run in out)
    legacy_count = sum(run["layout"] == "legacy" for run in out)
    other_count = len(out) - canonical_count - legacy_count
    m6_count = sum(run["layout"] == "m6" for run in out)
    other_count -= m6_count
    m7_count = sum(run["layout"] == "m7" for run in out)
    other_count -= m7_count
    return {
        "runs": out,
        "n": len(out),
        "inventory": {
            "total_readable_reports": len(out),
            "canonical_runs": canonical_count,
            "legacy_reports": legacy_count,
            "m6_runs": m6_count,
            "m7_runs": m7_count,
            "other_reports": other_count,
        },
    }


async def find_html(run_id: str) -> str | None:
    p = _report_file(run_id, "report.html")
    if p is not None and p.exists():
        return str(p)
    return None


async def get_summary(run_id: str) -> dict | None:
    s = _read_summary(run_id)
    if s:
        return s
    o = _read_opt_result(run_id)
    if o:
        return o
    m6 = _read_m6_result(run_id)
    if m6:
        return _m6_summary_projection(m6)
    m7 = _read_m7_result(run_id)
    if m7:
        return _m7_summary_projection(m7)
    i = _read_iter_result(run_id)
    if i:
        return i
    return None


async def delete(run_id: str) -> dict:
    """Move one canonical report directory into a local recoverable trash."""
    try:
        p = resolve_descendant(REPORTS_DIR, run_id)
    except UnsafeWebPath:
        return {"ok": False, "error": "拒绝访问 REPORTS_DIR 之外"}
    if not p.exists():
        return {"ok": False, "error": f"报告不存在: {run_id}"}
    info = p.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        return {"ok": False, "error": f"不是目录: {run_id}"}
    identities = (
        p / "summary.json",
        p / "optimization_result.json",
        p / "m7_result.json",
    )
    identity_file = next((item for item in identities if item.exists()), None)
    if identity_file is None:
        return {"ok": False, "error": "只允许回收含报告身份文件的目录"}
    identity_info = identity_file.lstat()
    if stat.S_ISLNK(identity_info.st_mode) or not stat.S_ISREG(identity_info.st_mode):
        return {"ok": False, "error": "报告身份文件必须是普通文件且不得为符号链接"}
    if WEB_REPORT_TRASH_DIR.is_symlink():
        return {"ok": False, "error": "报告回收站不得为符号链接"}
    WEB_REPORT_TRASH_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    identity = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:12]
    trash_id = f"{timestamp}_{identity}_{uuid4().hex[:8]}"
    target = WEB_REPORT_TRASH_DIR / trash_id
    try:
        os.rename(p, target)
    except OSError as exc:
        return {"ok": False, "error": f"报告无法移入回收站: {exc}"}
    tombstone = WEB_REPORT_TRASH_DIR / f"{trash_id}.json"
    tombstone.write_text(
        json.dumps(
            {
                "schema_version": "quantfactory.web-report-trash.v1",
                "trash_id": trash_id,
                "original_run_id": run_id,
                "trashed_at": datetime.now(UTC).isoformat(),
                "recoverable_path": str(target),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "ok": True,
        "trashed": run_id,
        "trash_id": trash_id,
        "recoverable": True,
    }
