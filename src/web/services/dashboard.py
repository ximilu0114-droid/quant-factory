"""Dashboard 数据聚合。

把"最近回测 / 策略数 / 数据完整性 / 告警"这些信息汇总成一次接口。
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.data_access import DataAccessDenied, DevDataSession
from src.utils.paths import REPORTS_DIR
from src.web.services import reports as reports_service
from src.web.services import strategies as strategies_service
from src.web.services._paths import UnsafeWebPath, resolve_descendant


async def summary(*, data_session: DevDataSession | None = None) -> dict:
    """Dashboard 总览数据。

    Returns:
        {
          "n_runs": int, "n_strategies": int,
          "run_inventory": {total_readable_reports, canonical_runs, legacy_reports},
          "recent_strategy_identity_count": int,
          "recent_runs": [list of {strategy, run_id, total_return, sharpe, ...}],
          "alerts": [list of warning strings],
          "data_status": {raw_exists, qlib_exists, ...},
        }
    """
    report_payload = await reports_service.list_all()
    strategy_payload = await strategies_service.list_all()
    recent = [dict(run) for run in (report_payload.get("runs") or [])[:8]]
    recent_identities = {run["strategy"] for run in recent if run.get("strategy")}

    # 数据状态
    from src.web.services.data import status as data_status

    try:
        ds = await data_status(data_session=data_session)
    except DataAccessDenied as exc:
        # The dashboard remains useful for report metadata, but must not turn
        # an absent session into an unaudited RAW/Qlib filesystem scan.
        ds = {
            "access": "BLOCKED",
            "reason": exc.reason,
            "raw_daily": {"exists": None},
            "qlib_data": {"exists": None},
        }

    # 告警
    alerts: list[dict] = []
    if ds.get("raw_daily", {}).get("exists") is False:
        alerts.append({"level": "warn", "message": "未拉取 Tushare daily 数据"})
    if ds.get("qlib_data", {}).get("exists") is False:
        alerts.append({"level": "warn", "message": "未生成 Qlib bin 数据"})
    for r in recent[:3]:
        if r.get("max_drawdown", 0) < -0.20:
            alerts.append(
                {
                    "level": "warn",
                    "message": f"{r['strategy']} ({r['start_date']} ~ {r['end_date']}) 最大回撤 {r['max_drawdown']:.1%}",
                }
            )
        if r.get("total_return", 0) < -0.20:
            alerts.append(
                {
                    "level": "warn",
                    "message": f"{r['strategy']} ({r['start_date']} ~ {r['end_date']}) 总收益 {r['total_return']:.1%}",
                }
            )

    return {
        "n_runs": int(report_payload.get("n", 0)),
        "n_strategies": int(strategy_payload.get("n", 0)),
        "run_inventory": report_payload.get("inventory", {}),
        "recent_strategy_identity_count": len(recent_identities),
        "recent_runs": recent,
        "alerts": alerts,
        "data_status": ds,
        "ts": datetime.now(UTC).isoformat(),
    }


async def nav_history(run_id: str | None) -> dict:
    """返回单次回测的净值曲线。"""
    if not run_id:
        return {"nav": [], "dates": []}
    try:
        p = resolve_descendant(REPORTS_DIR, Path(run_id) / "daily.parquet")
    except UnsafeWebPath:
        return {"nav": [], "dates": []}
    if not p.exists():
        return {"nav": [], "dates": []}
    try:
        df = pd.read_parquet(p)
    except Exception:  # noqa: BLE001
        return {"nav": [], "dates": []}
    if "nav" not in df.columns or df.empty:
        return {"nav": [], "dates": []}
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in df.index],
        "nav": [float(x) for x in df["nav"].to_list()],
        "start_value": float(df["nav"].iloc[0]),
        "end_value": float(df["nav"].iloc[-1]),
    }
