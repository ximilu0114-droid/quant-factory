"""In-page historical reports with exact-date benchmark comparisons."""

from __future__ import annotations

import json
import math
from functools import lru_cache

import pandas as pd

from src.data_access import open_runtime_dev_session
from src.data_layer.benchmark import load_sealed_benchmark_series
from src.evaluation.metrics import DEFAULT_RF_RATE, TRADING_DAYS, compute_metrics
from src.research_protocol import RunPurpose, authorize_run
from src.utils.paths import REPORTS_DIR
from src.web.services import studio_library
from src.web.services._paths import resolve_descendant


def curves(nav: pd.Series, benchmark: pd.Series | None) -> dict:
    """Normalize at the same first close; never silently intersect or fill benchmark gaps."""
    if nav.index.has_duplicates or not nav.index.is_monotonic_increasing:
        raise ValueError("净值日期重复或未排序")
    if len(nav) < 2 or not all(math.isfinite(float(v)) and v > 0 for v in nav):
        raise ValueError("净值数据无效")
    strategy = nav / nav.iloc[0] - 1
    result = {
        "dates": nav.index.strftime("%Y-%m-%d").tolist(),
        "strategy": strategy.tolist(),
        "nav": nav.tolist(),
        "drawdown": (nav / nav.cummax() - 1).tolist(),
        "daily_return": nav.pct_change(fill_method=None).fillna(0).tolist(),
        "benchmark": None,
        "excess": None,
    }
    if benchmark is not None:
        aligned = benchmark.reindex(nav.index)
        if (
            benchmark.index.has_duplicates
            or aligned.isna().any()
            or not all(math.isfinite(float(v)) and v > 0 for v in aligned)
        ):
            raise ValueError("基准缺少同日点位；不能填补或删掉策略交易日")
        bench_return = aligned / aligned.iloc[0] - 1
        result["benchmark"] = bench_return.tolist()
        # Arithmetic cumulative excess is shown in percentage points, not CAPM alpha.
        result["excess"] = (strategy - bench_return).tolist()
    return result


@lru_cache(maxsize=8)
def _benchmark(snapshot_id: str, manifest_hash: str, audit_path: str, start: str, end: str):
    """Reuse verified display data across same-window reports, never in strategy execution."""
    auth = authorize_run(
        mode="demo", purpose=RunPurpose.BACKTEST, research_capable=False, start=start, end=end
    )
    session = open_runtime_dev_session(
        auth,
        start=start,
        end=end,
        actor="web.studio.report",
        snapshot_id=snapshot_id,
        audit_path=audit_path,
    )
    if session.to_manifest_dict()["manifest_hash"] != manifest_hash:
        raise ValueError("报告数据版本不匹配")
    return load_sealed_benchmark_series(session, "000300.SH").close_series()


@lru_cache(maxsize=12)
def _load(report_json: str, file_identity: tuple) -> dict:
    report = json.loads(report_json)
    directory = resolve_descendant(REPORTS_DIR, report["report_dir"])
    daily = pd.read_parquet(resolve_descendant(directory, "daily.parquet"))
    daily.index = pd.DatetimeIndex(daily.index)
    nav = daily["nav"].astype(float)
    benchmark = None
    benchmark_error = None
    scenario = report["scenario"]
    try:
        start, end = nav.index[0].strftime("%Y-%m-%d"), nav.index[-1].strftime("%Y-%m-%d")
        benchmark = _benchmark(
            scenario["data_snapshot"], scenario["manifest_hash"], scenario["audit_path"], start, end
        ).copy()
        curves(nav, benchmark)
    except Exception:  # noqa: BLE001 - no fabricated benchmark when source validation fails
        benchmark = None
        benchmark_error = "基准数据暂不可用，超额收益及相关指标不作估算。"
    chart = curves(nav, benchmark)
    calculated = compute_metrics(nav=nav, benchmark=benchmark).to_dict()
    # Turnover is already computed from the original fills by the shared replay kernel.
    calculated["turnover"] = report["metrics"].get("turnover")
    metrics = {
        **report["metrics"],
        **calculated,
        "benchmark_return": chart["benchmark"][-1] if benchmark is not None else None,
        "excess_return": chart["excess"][-1] if benchmark is not None else None,
    }
    metrics = {
        k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in metrics.items()
    }
    trades_path = resolve_descendant(directory, "trades.csv")
    trades = pd.read_csv(trades_path).tail(100) if trades_path.exists() else pd.DataFrame()
    return {
        "report_id": report["report_id"],
        "label": report["label"],
        "metrics": metrics,
        "curves": chart,
        "benchmark_name": "沪深300（000300.SH）指数点位",
        "benchmark_error": benchmark_error,
        "trades": json.loads(trades.to_json(orient="records", date_format="iso")),
        "daily": json.loads(daily.reset_index().to_json(orient="records", date_format="iso")),
        "conventions": f"收益从首个回测日收盘净值起算；超额收益=策略累计收益－基准累计收益（百分点），不等于 Alpha。夏普沿用年化无风险利率 {DEFAULT_RF_RATE:.0%}、每年 {TRADING_DAYS} 个交易日。基准为指数点位变化，无交易费用，不是可投资的含红利组合。",
    }


def detail(strategy_id: str, report_id: str) -> dict:
    for group in studio_library.groups():
        if group["strategy_id"] != strategy_id:
            continue
        for report in group["reports"]:
            if report["report_id"] == report_id:
                path = resolve_descendant(REPORTS_DIR, report["report_dir"] + "/daily.parquet")
                stat = path.stat()
                return _load(
                    json.dumps(report, sort_keys=True),
                    (stat.st_ino, stat.st_mtime_ns, stat.st_size),
                )
    raise ValueError("报告不在该策略最近三次回测中")
