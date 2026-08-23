"""P5 反过拟合 Web 服务。

包装 ``run_full_anti_overfit`` 编排器为异步 Job，通过 WebSocket 推送进度。
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

from loguru import logger

from src.data_access import DevDataSession
from src.utils.paths import BACKTEST_REPORTS_DIR, REPORTS_DIR
from src.web import jobs
from src.web.services._data_access import require_dev_data_session
from src.web.services.backtest import resolve_effective_pool

_STRATEGY_REGISTRY: dict[str, tuple[type, dict]] = {
    # name: (class, default_params)
}


def _ensure_strategies():
    """惰性注册已知策略。"""
    if _STRATEGY_REGISTRY:
        return
    try:
        from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy

        _STRATEGY_REGISTRY["double_ma"] = (DoubleMAStrategy, {"short_window": 5, "long_window": 20})
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"策略注册失败: {exc}")


async def run(
    job: jobs.Job,
    *,
    strategy: str = "double_ma",
    pool: list[str] | None = None,
    pool_name: str | None = None,
    pool_csv: str | None = None,
    start: str = "2024-01-02",
    end: str = "2024-12-31",
    base_params: dict[str, Any] | None = None,
    quick: bool = False,
    full: bool = False,
    n_windows: int = 3,
    n_cpcv_blocks: int = 5,
    n_cpcv_k: int = 2,
    n_plateau_samples: int = 30,
    daily_turnover: float = 0.1,
    annual_volatility: float = 0.2,
    specs: list[dict] | None = None,
    pool_liquidity: list[dict] | None = None,
    cost_overrides: dict | None = None,
    data_session: DevDataSession | None = None,
    **_: dict,
) -> dict:
    """跑 P5 反过拟合评估。

    Args:
        job: 任务对象（用于推送进度）
        strategy: 策略名
        pool, pool_name, pool_csv: 多股票池解析
        start, end: 回测区间
        base_params: 基础参数（覆盖默认）
        quick: 只跑 P5.1 + P5.2
        full: 跑全部 6 道防线
        n_windows: P5.2 窗口数
        n_cpcv_blocks, n_cpcv_k: P5.3 参数
        n_plateau_samples: P5.6 样本数
        daily_turnover, annual_volatility: P5.5 用的指标
        specs: P5.6 参数扰动规格 [{"name":..., "base":..., "low":..., "high":..., "is_int":...}, ...]
        pool_liquidity: P5.5 用的 pool 流动性 [{"code":..., "avg_daily_amount":...}, ...]
    """
    session = require_dev_data_session(data_session, operation="anti-overfit")
    _ensure_strategies()
    if strategy not in _STRATEGY_REGISTRY:
        await job.send_error(f"未知策略: {strategy}, 可选: {list(_STRATEGY_REGISTRY.keys())}")
        return {"error": f"未知策略: {strategy}"}
    cls, default_params = _STRATEGY_REGISTRY[strategy]
    if base_params:
        default_params = {**default_params, **base_params}

    # 股票池解析
    codes, source = resolve_effective_pool(
        pool=pool,
        pool_name=pool_name,
        pool_csv=pool_csv,
    )
    if not codes:
        await job.send_error("无法运行：股票池为空")
        return {"error": "股票池为空"}
    await job.send_log(f"股票池: {len(codes)} 只 (source={source})")
    await job.send_log(f"策略: {strategy}, 参数: {default_params}")
    await job.send_log(f"区间: {start} ~ {end}")

    # 转换 specs
    from src.anti_overfit.robustness import ParamSpec

    spec_objs = []
    if specs:
        for s in specs:
            try:
                spec_objs.append(
                    ParamSpec(
                        name=s["name"],
                        base_value=float(s["base"]),
                        low_pct=float(s["low"]),
                        high_pct=float(s["high"]),
                        is_int=bool(s.get("is_int", False)),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                await job.send_error(f"spec 解析失败: {s} ({exc})")
                return {"error": str(exc)}

    # 转换 pool_liquidity
    from src.anti_overfit.capacity import PoolLiquidity

    liq_objs = None
    if pool_liquidity:
        liq_objs = [
            PoolLiquidity(code=item["code"], avg_daily_amount=float(item["avg_daily_amount"]))
            for item in pool_liquidity
        ]

    # 决定哪些防线跑
    skip_p53 = quick
    skip_p55 = (liq_objs is None) or quick
    skip_p56 = (not spec_objs) or quick
    if full:
        skip_p53 = False
        skip_p55 = liq_objs is None
        skip_p56 = not spec_objs
    await job.send_log(
        f"模式: {'full' if full else ('quick' if quick else 'default')}, "
        f"P5.3={not skip_p53}, P5.5={not skip_p55}, P5.6={not skip_p56}"
    )

    # 成本配置
    from src.backtest.costs import CostConfig

    cost_kwargs = {"slippage_rate": 0.001, "trade_unit": 100, "volume_participation": 0.10}
    if cost_overrides:
        cost_kwargs.update(cost_overrides)
    cost_cfg = CostConfig(**cost_kwargs)

    # 进度回调桥接
    from src.anti_overfit.orchestrator import run_full_anti_overfit

    phases_total = 6
    phases_done = {"p51": 0, "p52": 0, "p53": 0, "p54": 0, "p55": 0, "p56": 0, "done": 0}

    def on_progress(phase: str, info: dict) -> None:
        status = info.get("status", "?")
        if status == "running":
            logger.info(f"[{phase}] running")
            asyncio.create_task(job.send_log(f"[{phase}] 开始..."))
        elif status == "done":
            extra = ", ".join(f"{k}={v}" for k, v in info.items() if k != "status")
            asyncio.create_task(job.send_log(f"[{phase}] 完成 ({extra})"))
            phases_done[phase] = 1
            done_count = sum(phases_done.values())
            asyncio.create_task(job.send_progress(done_count, phases_total, label=f"完成 {phase}"))
        elif status == "error":
            asyncio.create_task(job.send_log(f"[{phase}] 错误: {info.get('error')}"))
        elif phase == "done":
            asyncio.create_task(job.send_progress(phases_total, phases_total, label="完成"))

    # 异步执行
    def _run():
        # asyncio.run 不能在已有 loop 的线程里跑，所以用 run_until_complete 模式
        # 但 job 已经是 async context，用 asyncio.run_coroutine_threadsafe 也行
        # 最简单：在主 loop 里 await run_full_anti_overfit
        return run_full_anti_overfit(
            strategy_factory=cls,
            strategy_name=strategy,
            base_params=default_params,
            pool=codes,
            start=start,
            end=end,
            pool_liquidity=liq_objs,
            daily_turnover=daily_turnover,
            annual_volatility=annual_volatility,
            specs=spec_objs if not skip_p56 else None,
            cost_cfg=cost_cfg,
            skip_p53=skip_p53,
            skip_p55=skip_p55,
            skip_p56=skip_p56,
            n_windows=n_windows,
            n_cpcv_blocks=n_cpcv_blocks,
            n_cpcv_k=n_cpcv_k,
            n_plateau_samples=n_plateau_samples,
            on_progress=on_progress,
            data_session=session,
        )

    try:
        report = await _run()
    except Exception as exc:  # noqa: BLE001
        await job.send_error(f"反过拟合失败: {exc}")
        return {"error": str(exc)}

    # 保存 JSON
    out_dir = BACKTEST_REPORTS_DIR / "anti_overfit" / strategy
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out_file = out_dir / f"{ts}_{start}_{end}.json"
    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False, default=str)
    await asyncio.to_thread(out_file.write_text, payload, encoding="utf-8")
    rel = str(out_file.relative_to(REPORTS_DIR))
    await job.send_log(f"📄 报告已保存: {rel}")
    await job.send_artifact("anti_overfit_file", str(out_file), run_id=out_file.stem)

    return {
        "run_id": out_file.stem,
        "report_file": rel,
        "risk_score": report.risk_score,
        "risk_level": report.risk_level,
        "p51_test_sharpe": report.p51_test_sharpe,
        "p52_robustness": report.p52_robustness,
        "p53_cpcv_mean": report.p53_cpcv_mean,
        "p53_cpcv_ci_low": report.p53_cpcv_ci_low,
        "p54_holm_p_adjusted": report.p54_holm_p_adjusted,
        "p55_recommended_aum": report.p55_recommended_aum,
        "p55_risk_level": report.p55_risk_level,
        "p56_plateau_ratio": report.p56_plateau_ratio,
        "p56_rating": report.p56_rating,
        "risk_notes": list(report.risk_notes),
        # PLAN §10 P1：P5 当前为 EXPERIMENTAL，禁止晋级
        "credibility": report.credibility,
        "promotion_allowed": report.promotion_allowed,
    }
