"""报告中心服务。"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from src.utils.paths import BACKTEST_REPORTS_DIR, REPORTS_DIR
from src.web.services._data_access import block_m0_data_write
from src.web.services._paths import UnsafeWebPath, resolve_descendant


def _report_file(run_id: str, filename: str) -> Path | None:
    try:
        return resolve_descendant(REPORTS_DIR, Path(run_id) / filename)
    except UnsafeWebPath:
        return None


def _list_runs() -> list[dict]:
    """递归 reports/backtest/** 下的 run 目录。"""
    if not BACKTEST_REPORTS_DIR.exists():
        return []
    out: list[dict] = []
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
                "has_html": (run_dir / "report.html").exists(),
                "summary_path": str(Path(rel) / "summary.json"),
                "layout": layout,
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
        if "optimize/param_" in r["run_id"]:
            kind = "param_opt"
        elif "optimize/code_iter_" in r["run_id"]:
            kind = "code_iter"
        r["kind"] = kind
        # 加上 summary 关键指标
        s = _read_summary(r["run_id"])
        if s:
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
    return {
        "runs": out,
        "n": len(out),
        "inventory": {
            "total_readable_reports": len(out),
            "canonical_runs": canonical_count,
            "legacy_reports": legacy_count,
            "other_reports": other_count,
        },
    }


async def find_html(run_id: str) -> str | None:
    p = _report_file(run_id, "report.html")
    if p is not None and p.exists():
        return str(p)
    # optimize 报告没有单独的 HTML，但可以生成一个简单的
    return None


async def get_summary(run_id: str) -> dict | None:
    s = _read_summary(run_id)
    if s:
        return s
    o = _read_opt_result(run_id)
    if o:
        return o
    i = _read_iter_result(run_id)
    if i:
        return i
    return None


async def delete(run_id: str) -> dict:
    block_m0_data_write(operation="reports.delete")
    try:
        p = resolve_descendant(REPORTS_DIR, run_id)
    except UnsafeWebPath:
        return {"ok": False, "error": "拒绝访问 REPORTS_DIR 之外"}
    if not p.exists():
        return {"ok": False, "error": f"报告不存在: {run_id}"}
    if not p.is_dir():
        return {"ok": False, "error": f"不是目录: {run_id}"}
    shutil.rmtree(p)
    return {"ok": True, "deleted": run_id}
