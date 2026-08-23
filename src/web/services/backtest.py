"""回测服务。"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.backtest.core_contract import CORE_EXECUTION_CONTRACT
from src.data_access import DevDataSession
from src.utils.paths import BACKTEST_REPORTS_DIR, REPORTS_DIR
from src.web import jobs
from src.web.services._data_access import require_dev_data_session

# ============= Pool 解析 =============


def resolve_effective_pool(
    *,
    pool: list[str] | None,
    pool_name: str | None,
    pool_csv: str | None,
) -> tuple[list[str] | None, str]:
    """把前端的多种 pool 输入统一解析为实际 codes + 描述。

    解析顺序（后者覆盖前者）：
    1. ``pool``（直接 codes 列表）
    2. ``pool_csv``（CSV 路径）
    3. ``pool_name``（pools.json 注册的命名池）
    4. 都没传 → 返回 ``(None, "default")``，表示"未指定"

    Returns:
        ``(codes, source)``。``codes`` 可能为 ``None``（未指定），
        ``source`` 是描述性字符串（用于日志/回传给前端）。
    """
    from src.data_layer.universe import (
        get_pool,
        load_universe_from_csv,
        resolve_universe_csv_path,
    )

    if pool is not None:
        return list(pool), "user_provided"
    if pool_csv:
        csv_path = resolve_universe_csv_path(pool_csv, allow_absolute=True)
        codes = load_universe_from_csv(csv_path)
        return codes, f"csv:{csv_path.stem}"
    if pool_name:
        codes = get_pool(pool_name)
        return codes, f"named:{pool_name}"
    return None, "unspecified"


# ============= 内部工具 =============


async def _run_strategy_backtest(
    strategy,
    pool: list[str],
    start: str,
    end: str,
    init_cash: float,
    slippage: float,
    *,
    data_session: DevDataSession | None = None,
    cost_overrides: dict | None = None,
    signal_price: str = CORE_EXECUTION_CONTRACT.signal_price,
    corporate_actions: str = CORE_EXECUTION_CONTRACT.corporate_action_mode,
    unknown_st_policy: str = CORE_EXECUTION_CONTRACT.unknown_st_policy,
) -> dict:
    """跑一次回测，返回指标 dict + 输出目录。"""
    session = require_dev_data_session(data_session, operation="strategy backtest")
    from src.backtest.costs import CostConfig
    from src.backtest.file_exchange import FileFeatureExchange
    from src.backtest.runner import DailyBacktestRunner

    cost_kwargs = {
        "slippage_rate": slippage,
        "trade_unit": CORE_EXECUTION_CONTRACT.trade_unit,
        "volume_participation": CORE_EXECUTION_CONTRACT.volume_participation,
    }
    if cost_overrides:
        cost_kwargs.update(cost_overrides)
    cost_cfg = CostConfig(**cost_kwargs)

    if not pool:
        # 兜底：传空 list 时仍用默认 universe 而不是真的空跑
        from src.data_layer.universe import get_default_universe

        pool = get_default_universe()

    history_start = (
        __import__("pandas").Timestamp(start) - __import__("pandas").Timedelta(days=120)
    ).strftime("%Y-%m-%d")
    ex = FileFeatureExchange(
        codes=list(pool),
        start_time=start,
        end_time=end,
        data_session=session,
        history_start_time=history_start,
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
        unknown_st_policy=unknown_st_policy,
    )
    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strategy,
        init_cash=init_cash,
        cost_cfg=cost_cfg,
        start_date=start,
        end_date=end,
        use_adjusted_signal_prices=signal_price == "adjusted",
        corporate_action_mode=corporate_actions,  # type: ignore[arg-type]
    )
    result = await asyncio.to_thread(runner.run)

    # 计算指标 + 保存
    from src.evaluation.metrics import compute_metrics

    if result.daily.empty or len(result.daily) < 2:
        return {"error": "回测结果为空"}
    metrics = compute_metrics(nav=result.daily["nav"], trades=result.trades)
    return {
        "start_date": str(result.start_date),
        "end_date": str(result.end_date),
        "n_days": int(result.n_days),
        "total_return": float(metrics.total_return),
        "annual_return": float(metrics.annual_return),
        "max_drawdown": float(metrics.max_drawdown),
        "sharpe": float(metrics.sharpe),
        "calmar": float(metrics.calmar),
        "n_trades": int(result.n_trades),
        "n_buy": int(result.n_buy),
        "n_sell": int(result.n_sell),
        "total_commission": float(result.total_commission),
        "total_stamp_tax": float(result.total_stamp_tax),
        "total_transfer_fee": float(result.total_transfer_fee),
        "volatility": float(metrics.volatility),
        "win_rate": float(metrics.win_rate),
        "turnover": float(metrics.turnover),
    }


def _save_run(
    *,
    strategy: str,
    params: dict,
    pool: list[str],
    start: str,
    end: str,
    init_cash: float,
    metrics: dict,
    trades: list,
    orders: list,
    corporate_actions: list,
    daily_df,
    cost_cfg,
    signal_price: str,
    corporate_actions_mode: str,
    unknown_st_policy: str,
) -> Path:
    """把回测结果完整保存到 reports/backtest/<strategy>/<range>/<run_id>/。"""
    pool_hash = hashlib.sha256("\n".join(pool).encode("utf-8")).hexdigest()[:12]
    run_config = {
        "strategy": strategy,
        "params": params,
        "codes": pool,
        "pool_hash": pool_hash,
        "start": start,
        "end": end,
        "cash": init_cash,
        "signal_price": signal_price,
        "corporate_actions": corporate_actions_mode,
        "unknown_st_policy": unknown_st_policy,
        "cost_config": asdict(cost_cfg),
    }
    config_hash = hashlib.sha256(
        json.dumps(run_config, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()[:12]
    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}_{config_hash}"
    out_dir = BACKTEST_REPORTS_DIR / strategy / f"{start}_{end}" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    daily_df.to_parquet(out_dir / "daily.parquet")
    if trades:
        pd_trades = __import__("pandas").DataFrame([t.__dict__ for t in trades])
        pd_trades.to_csv(out_dir / "trades.csv", index=False)
    if orders:
        pd_orders = __import__("pandas").DataFrame([o.__dict__ for o in orders])
        pd_orders.to_csv(out_dir / "orders.csv", index=False)
    if corporate_actions:
        pd_actions = __import__("pandas").DataFrame([a.__dict__ for a in corporate_actions])
        pd_actions.to_csv(out_dir / "corporate_actions.csv", index=False)

    summary = {
        "strategy": strategy,
        "params": params,
        "init_cash": init_cash,
        "final_value": metrics.get("end_value", 0.0),
        "total_return": metrics.get("total_return", 0.0),
        "annual_return": metrics.get("annual_return", 0.0),
        "max_drawdown": metrics.get("max_drawdown", 0.0),
        "sharpe": metrics.get("sharpe", 0.0),
        "calmar": metrics.get("calmar", 0.0),
        "n_trades": metrics.get("n_trades", 0),
        "n_buy": metrics.get("n_buy", 0),
        "n_sell": metrics.get("n_sell", 0),
        "n_days": metrics.get("n_days", 0),
        "start_date": metrics.get("start_date", ""),
        "end_date": metrics.get("end_date", ""),
        "run_id": run_id,
        "config_hash": config_hash,
        "run_config": run_config,
        "signal_price": signal_price,
        "corporate_action_mode": corporate_actions_mode,
        "unknown_st_policy": unknown_st_policy,
        "transfer_fee_mode": cost_cfg.transfer_fee_mode,
        "stamp_tax_mode": cost_cfg.stamp_tax_mode,
        "volume_reference": cost_cfg.volume_reference,
        "volume_participation": cost_cfg.volume_participation,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return out_dir


# ============= 主入口 =============


async def run(
    job: jobs.Job,
    *,
    strategy: str,
    params: dict[str, Any] | None = None,
    pool: list[str] | None = None,
    pool_name: str | None = None,
    pool_csv: str | None = None,
    start: str = "2024-01-02",
    end: str = "2024-12-31",
    init_cash: float = 1_000_000.0,
    slippage: float = CORE_EXECUTION_CONTRACT.slippage_rate,
    signal_price: str = CORE_EXECUTION_CONTRACT.signal_price,
    corporate_actions: str = CORE_EXECUTION_CONTRACT.corporate_action_mode,
    unknown_st_policy: str = CORE_EXECUTION_CONTRACT.unknown_st_policy,
    cost_overrides: dict | None = None,
    data_session: DevDataSession | None = None,
    **_: dict,
) -> dict:
    session = require_dev_data_session(data_session, operation="backtest")
    params = params or {}
    # 多股票池解析：pool / pool_csv / pool_name / 都不传
    codes, source = resolve_effective_pool(
        pool=pool,
        pool_name=pool_name,
        pool_csv=pool_csv,
    )
    if codes is None:
        # 都没传：尝试用默认 universe，让策略自选
        from src.data_layer.universe import get_default_universe

        codes = get_default_universe()
        source = "default(unspecified)"
    if not codes:
        raise ValueError(
            "无法运行：未指定股票池且默认 universe 为空。"
            "请配置 data/universe/default.csv 或显式传 pool_name / pool_csv / pool"
        )
    await job.send_log(f"回测 {strategy} params={params} pool={len(codes)} 只 (来源: {source})")
    await job.send_progress(0, 5, label="构造策略")

    # 构造策略
    if strategy == "double_ma":
        from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy

        strat_obj = DoubleMAStrategy(**params)
    else:
        raise ValueError(f"未知策略: {strategy}")

    await job.send_progress(1, 5, label="构造行情")
    from src.backtest.costs import CostConfig

    cost_kwargs = {"slippage_rate": slippage, "trade_unit": 100, "volume_participation": 0.10}
    if cost_overrides:
        cost_kwargs.update(cost_overrides)
    cost_cfg = CostConfig(**cost_kwargs)

    history_start = (
        __import__("pandas").Timestamp(start) - __import__("pandas").Timedelta(days=120)
    ).strftime("%Y-%m-%d")
    from src.backtest.file_exchange import FileFeatureExchange
    from src.backtest.runner import DailyBacktestRunner

    ex = FileFeatureExchange(
        codes=list(codes),
        start_time=start,
        end_time=end,
        data_session=session,
        history_start_time=history_start,
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
        unknown_st_policy=unknown_st_policy,
    )
    await job.send_progress(2, 5, label="回测运行")
    await job.send_log(f"开始回测 {start} ~ {end}")

    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strat_obj,
        init_cash=init_cash,
        cost_cfg=cost_cfg,
        start_date=start,
        end_date=end,
        use_adjusted_signal_prices=signal_price == "adjusted",
        corporate_action_mode=corporate_actions,  # type: ignore[arg-type]
    )
    result = await asyncio.to_thread(runner.run)
    if result.daily.empty or len(result.daily) < 2:
        await job.send_error("回测结果为空")
        return {"error": "回测结果为空"}

    await job.send_progress(4, 5, label="保存报告")
    from src.evaluation.metrics import compute_metrics

    metrics = compute_metrics(nav=result.daily["nav"], trades=result.trades)
    metrics_dict = {
        "start_date": str(result.start_date),
        "end_date": str(result.end_date),
        "n_days": int(result.n_days),
        "total_return": float(metrics.total_return),
        "annual_return": float(metrics.annual_return),
        "max_drawdown": float(metrics.max_drawdown),
        "sharpe": float(metrics.sharpe),
        "calmar": float(metrics.calmar),
        "volatility": float(metrics.volatility),
        "win_rate": float(metrics.win_rate),
        "turnover": float(metrics.turnover),
        "n_trades": int(result.n_trades),
        "n_buy": int(result.n_buy),
        "n_sell": int(result.n_sell),
        "total_commission": float(result.total_commission),
        "total_stamp_tax": float(result.total_stamp_tax),
        "total_transfer_fee": float(result.total_transfer_fee),
        "end_value": float(result.final_value),
    }
    out_dir = _save_run(
        strategy=strategy,
        params=params,
        pool=codes,
        start=start,
        end=end,
        init_cash=init_cash,
        metrics=metrics_dict,
        trades=result.trades,
        orders=result.orders,
        corporate_actions=result.corporate_actions,
        daily_df=result.daily,
        cost_cfg=cost_cfg,
        signal_price=signal_price,
        corporate_actions_mode=corporate_actions,
        unknown_st_policy=unknown_st_policy,
    )
    await job.send_artifact("report_dir", str(out_dir), run_id=out_dir.name)
    await job.send_metric(metrics_dict)
    await job.send_progress(5, 5, label="完成")
    await job.send_log(
        f"✅ 完成: total_return={metrics_dict['total_return']:.2%}, "
        f"sharpe={metrics_dict['sharpe']:.2f}"
    )

    rel = str(out_dir.relative_to(REPORTS_DIR))
    return {
        "run_id": out_dir.name,
        "report_dir": rel,
        "report_url": f"/reports/{rel}",
        "pool_source": source,
        "n_stocks": len(codes),
        "metrics": metrics_dict,
    }
