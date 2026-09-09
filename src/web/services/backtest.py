"""回测服务。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.backtest.core_contract import CORE_EXECUTION_CONTRACT
from src.data_access import DevDataSession
from src.data_layer.index_universe import (
    PointInTimeIndexUniverse,
    load_point_in_time_index_universe,
)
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


def resolve_run_universe(
    *,
    data_session: DevDataSession,
    start: str,
    end: str,
    pool: list[str] | None = None,
    pool_name: str | None = None,
    pool_csv: str | None = None,
    index_universe: str | None = None,
    all_market: bool = False,
) -> tuple[list[str], str, PointInTimeIndexUniverse | None]:
    """Resolve either a static pool or a point-in-time index membership schedule."""
    if all_market:
        from src.data_layer.market_universe import load_point_in_time_market_universe

        if any(value is not None for value in (pool, pool_name, pool_csv, index_universe)):
            raise ValueError("全市场不能与外部股票池同时设置")
        schedule = load_point_in_time_market_universe(data_session)
        codes = sorted(schedule.members_between(start, end))
        if not codes:
            raise ValueError("所选时段没有上市股票")
        return codes, "point_in_time_all_a_share", schedule
    if index_universe and any(value is not None for value in (pool, pool_name, pool_csv)):
        raise ValueError("index_universe 不能与静态股票池同时设置")
    if index_universe:
        schedule = load_point_in_time_index_universe(data_session, index_universe)
        codes = sorted(schedule.members_between(start, end))
        if not codes:
            raise ValueError(f"{index_universe} 在所选区间没有可用历史成分")
        return codes, f"point_in_time_index:{index_universe}", schedule

    codes, source = resolve_effective_pool(
        pool=pool,
        pool_name=pool_name,
        pool_csv=pool_csv,
    )
    if codes is None:
        from src.data_layer.universe import get_default_universe

        codes = get_default_universe()
        source = "default_static"
    if not codes:
        raise ValueError("无法运行：所选股票池为空")
    return list(codes), source, None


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
    max_stale_mark_sessions: int = CORE_EXECUTION_CONTRACT.max_stale_mark_sessions,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
    strategy_name: str = "generated",
    strategy_display_name: str | None = None,
    strategy_params: dict[str, Any] | None = None,
    strategy_artifact_hash: str | None = None,
    prepared_corporate_actions=None,
    history_start_time: str | None = None,
) -> dict:
    """Run and persist one generated strategy through the shared daily kernel."""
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

    history_start = history_start_time or (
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
    action_kwargs = {}
    if prepared_corporate_actions is not None:
        from src.backtest.corporate_action_events import FreshAccountCorporateActionInitialization

        dates = __import__("pandas").DatetimeIndex(ex.quote_df.index.get_level_values("datetime"))
        sessions = dates[
            (dates >= __import__("pandas").Timestamp(start))
            & (dates <= __import__("pandas").Timestamp(end))
        ]
        if sessions.empty:
            raise ValueError("所选时段没有可执行交易日")
        start = sessions.min().strftime("%Y-%m-%d")
        corporate_actions = "explicit"
        action_kwargs = {
            "explicit_corporate_actions": prepared_corporate_actions.require_complete_instructions(),
            "dev_factor_revisions": prepared_corporate_actions.revisions,
            "dev_suspended_action_references": prepared_corporate_actions.suspended_references,
            "explicit_account_initialization": FreshAccountCorporateActionInitialization(
                account_start=sessions.min(),
                initial_cash=init_cash,
                corporate_action_schedule_hash=prepared_corporate_actions.to_dict()[
                    "schedule_hash"
                ],
            ),
        }
    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strategy,
        init_cash=init_cash,
        cost_cfg=cost_cfg,
        start_date=start,
        end_date=end,
        use_adjusted_signal_prices=signal_price == "adjusted",
        corporate_action_mode=corporate_actions,  # type: ignore[arg-type]
        max_stale_mark_sessions=max_stale_mark_sessions,
        point_in_time_universe=point_in_time_universe,
        **action_kwargs,
    )
    result = await asyncio.to_thread(runner.run)

    from src.evaluation.metrics import compute_metrics

    if result.daily.empty or len(result.daily) < 2:
        return {"error": "回测结果为空"}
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
        "n_trades": int(result.n_trades),
        "n_buy": int(result.n_buy),
        "n_sell": int(result.n_sell),
        "total_commission": float(result.total_commission),
        "total_stamp_tax": float(result.total_stamp_tax),
        "total_transfer_fee": float(result.total_transfer_fee),
        "volatility": float(metrics.volatility),
        "win_rate": float(metrics.win_rate),
        "turnover": float(metrics.turnover),
        "end_value": float(result.final_value),
    }
    out_dir = _save_run(
        strategy=strategy_name,
        params=strategy_params or {},
        pool=pool,
        start=start,
        end=end,
        init_cash=init_cash,
        metrics=metrics_dict,
        trades=result.trades,
        orders=result.orders,
        corporate_actions=result.corporate_actions,
        holdings=result.holdings,
        daily_df=result.daily,
        cost_cfg=cost_cfg,
        signal_price=signal_price,
        corporate_actions_mode=corporate_actions,
        unknown_st_policy=unknown_st_policy,
        max_stale_mark_sessions=max_stale_mark_sessions,
        data_session=session,
        point_in_time_universe=point_in_time_universe,
        strategy_artifact_hash=strategy_artifact_hash,
        strategy_display_name=strategy_display_name,
        corporate_action_preparation=(
            prepared_corporate_actions.to_dict() if prepared_corporate_actions is not None else None
        ),
    )
    rel = str(out_dir.relative_to(REPORTS_DIR))
    from src.optimization.studio_analysis import training_diagnostics

    return {
        "run_id": out_dir.name,
        "report_dir": rel,
        "report_url": f"/reports/{rel}",
        "metrics": metrics_dict,
        "display_name": strategy_display_name or strategy_name,
        "diagnostics": training_diagnostics(result.daily, metrics_dict),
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
    holdings: list[dict],
    daily_df,
    cost_cfg,
    signal_price: str,
    corporate_actions_mode: str,
    unknown_st_policy: str,
    max_stale_mark_sessions: int,
    data_session: DevDataSession,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
    strategy_artifact_hash: str | None = None,
    strategy_display_name: str | None = None,
    corporate_action_preparation: dict | None = None,
) -> Path:
    """把回测结果完整保存到 reports/backtest/<strategy>/<range>/<run_id>/。"""
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", strategy) is None:
        raise ValueError("strategy 不能用作安全的报告目录名")
    pool_hash = hashlib.sha256("\n".join(pool).encode("utf-8")).hexdigest()[:12]
    data_identity = data_session.to_manifest_dict()
    universe_identity = (
        {
            "mode": "point_in_time_index",
            "index_code": point_in_time_universe.index_code,
            "schedule_hash": point_in_time_universe.schedule_hash,
        }
        if point_in_time_universe is not None
        else {"mode": "static_pool", "pool_hash": pool_hash}
    )
    run_config = {
        "strategy": strategy,
        "strategy_artifact_hash": strategy_artifact_hash,
        "params": params,
        "codes": pool,
        "pool_hash": pool_hash,
        "universe": universe_identity,
        "start": start,
        "end": end,
        "cash": init_cash,
        "signal_price": signal_price,
        "corporate_actions": corporate_actions_mode,
        "unknown_st_policy": unknown_st_policy,
        "max_stale_mark_sessions": max_stale_mark_sessions,
        "cost_config": asdict(cost_cfg),
        "data_snapshot": data_identity,
    }
    if corporate_action_preparation is not None:
        run_config["corporate_action_preparation"] = corporate_action_preparation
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
        "display_name": strategy_display_name or strategy,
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
        "credibility": "DEMO",
        "research_ready": False,
        "blocked_reasons": [
            "Web 交互式运行仅为 DEMO，未经封存正式研究协议和硬门禁",
            "结果不得解读为实盘或未来表现证明",
        ],
        "data_snapshot": data_identity,
        "universe": universe_identity,
        "strategy_artifact_hash": strategy_artifact_hash,
        "signal_price": signal_price,
        "corporate_action_mode": corporate_actions_mode,
        "unknown_st_policy": unknown_st_policy,
        "transfer_fee_mode": cost_cfg.transfer_fee_mode,
        "stamp_tax_mode": cost_cfg.stamp_tax_mode,
        "volume_reference": cost_cfg.volume_reference,
        "volume_participation": cost_cfg.volume_participation,
    }
    if corporate_action_preparation is not None:
        summary["blocked_reasons"].append("分红按提供商现金字段情景记账，未计个人账户递延红利税")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    run_manifest = {
        "schema_version": "quantfactory.web-demo-run.v1",
        "credibility": "DEMO",
        "research_ready": False,
        "run_context": data_session.context.to_dict(),
        "authorized_data": data_identity,
        "config_hash": config_hash,
        "strategy_artifact_hash": strategy_artifact_hash,
        "display_name": strategy_display_name or strategy,
        "blocked_reasons": summary["blocked_reasons"],
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )

    from src.evaluation.metrics import compute_metrics
    from src.evaluation.reports import render_html_report, save_report

    html = render_html_report(
        nav=daily_df["nav"],
        trades=trades,
        holdings=holdings,
        metrics=compute_metrics(nav=daily_df["nav"], trades=trades),
        strategy_name=strategy_display_name or strategy,
        start_date=start,
        end_date=end,
        orders=orders,
        corporate_actions=corporate_actions,
        assumptions={
            "运行可信度": "DEMO / UNVERIFIED",
            "数据快照": data_identity["snapshot_id"],
            "数据 manifest": data_identity["manifest_hash"],
            "股票池口径": universe_identity["mode"],
            "信号/成交时序": "当日收盘信号，下一交易日开盘成交",
            "信号价格": signal_price,
            "公司行动": corporate_actions_mode,
            "历史 ST 缺失策略": unknown_st_policy,
            "佣金率": cost_cfg.commission_rate,
            "单笔最低佣金": cost_cfg.commission_min,
            "印花税模式": cost_cfg.stamp_tax_mode,
            "过户费模式": cost_cfg.transfer_fee_mode,
            "滑点": cost_cfg.slippage_rate,
            "成交量参与率": cost_cfg.volume_participation,
            "配置哈希": config_hash,
            "策略内部 ID": strategy,
        },
    )
    save_report(html, out_dir / "report.html")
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
    index_universe: str | None = None,
    start: str = "2024-01-02",
    end: str = "2024-12-31",
    init_cash: float = 1_000_000.0,
    cash: float | None = None,
    slippage: float = CORE_EXECUTION_CONTRACT.slippage_rate,
    signal_price: str = CORE_EXECUTION_CONTRACT.signal_price,
    corporate_actions: str = CORE_EXECUTION_CONTRACT.corporate_action_mode,
    unknown_st_policy: str = CORE_EXECUTION_CONTRACT.unknown_st_policy,
    max_stale_mark_sessions: int = CORE_EXECUTION_CONTRACT.max_stale_mark_sessions,
    costs: dict[str, Any] | None = None,
    cost_overrides: dict | None = None,
    data_session: DevDataSession | None = None,
    **_: dict,
) -> dict:
    session = require_dev_data_session(data_session, operation="backtest")
    if cash is not None:
        init_cash = cash
    params = params or {}
    codes, source, point_in_time_universe = resolve_run_universe(
        data_session=session,
        start=start,
        end=end,
        pool=pool,
        pool_name=pool_name,
        pool_csv=pool_csv,
        index_universe=index_universe,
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

    cost_kwargs = {
        "slippage_rate": slippage,
        "trade_unit": CORE_EXECUTION_CONTRACT.trade_unit,
        "volume_participation": CORE_EXECUTION_CONTRACT.volume_participation,
    }
    if costs:
        cost_kwargs.update(costs)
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
        max_stale_mark_sessions=max_stale_mark_sessions,
        point_in_time_universe=point_in_time_universe,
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
        holdings=result.holdings,
        daily_df=result.daily,
        cost_cfg=cost_cfg,
        signal_price=signal_price,
        corporate_actions_mode=corporate_actions,
        unknown_st_policy=unknown_st_policy,
        max_stale_mark_sessions=max_stale_mark_sessions,
        data_session=session,
        point_in_time_universe=point_in_time_universe,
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
