"""回测 CLI。

用法:
    python -m cli.backtest run --strategy double_ma [--pool ...] [--start ...] [--end ...] [--cash 1000000]
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.paths import BACKTEST_REPORTS_DIR, QLIB_DIR, ensure_dirs  # noqa: E402
from src.data_layer.universe import load_universe_from_csv, get_default_universe  # noqa: E402
from src.backtest.file_exchange import FileFeatureExchange  # noqa: E402
from src.backtest.runner import DailyBacktestRunner  # noqa: E402
from src.backtest.costs import CostConfig  # noqa: E402
from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy  # noqa: E402


_STRATEGY_REGISTRY = {
    "double_ma": DoubleMAStrategy,
}


def _setup_logger():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | {level} | {message}")


def _resolve_pool(args) -> list[str]:
    if args.pool:
        return load_universe_from_csv(args.pool)
    return get_default_universe()


def cmd_run(args):
    """跑回测。"""
    _setup_logger()
    ensure_dirs()
    if not math.isfinite(args.cash) or args.cash <= 0:
        raise SystemExit("--cash 必须是有限正数")
    if args.warmup_days < 0:
        raise SystemExit("--warmup-days 不能为负数")
    if pd.Timestamp(args.start) > pd.Timestamp(args.end):
        raise SystemExit("--start 不能晚于 --end")

    codes = _resolve_pool(args)
    universe_mode = (
        "fixed_user_csv" if args.pool else "packaged_fixed_current_selection"
    )
    logger.info(f"股票池: {codes}")
    logger.info(f"策略: {args.strategy}, 参数: {args.params}")
    logger.warning(
        "佣金按固定账户假设计算，不代表历史时期统一费率；"
        f"当前为 {args.commission_rate:.6f}、最低 {args.commission_min:.2f} 元"
    )
    if not args.pool:
        logger.warning(
            "默认股票池是当前静态龙头名单，历史回测存在存活者/事后选择偏差；"
            "正式研究应使用逐日可得的 point-in-time 成分股"
        )

    if args.strategy not in _STRATEGY_REGISTRY:
        raise SystemExit(f"未知策略: {args.strategy}, 可选: {list(_STRATEGY_REGISTRY.keys())}")

    # 构造策略
    params = {}
    if args.params:
        for kv in args.params.split(","):
            k, v = kv.split("=")
            try:
                params[k] = int(v)
            except ValueError:
                try:
                    params[k] = float(v)
                except ValueError:
                    params[k] = v
    strategy_cls = _STRATEGY_REGISTRY[args.strategy]
    strategy = strategy_cls(**params)

    # 1. Exchange
    history_start = (
        pd.Timestamp(args.start) - pd.Timedelta(days=args.warmup_days)
    ).strftime("%Y-%m-%d")
    ex = FileFeatureExchange(
        codes=codes,
        start_time=args.start,
        end_time=args.end,
        history_start_time=history_start,
        provider_uri=QLIB_DIR,
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
        unknown_st_policy=args.unknown_st_policy,
    )
    logger.info(f"Exchange OK, quote_df shape: {ex.quote_df.shape}")
    factor_diagnostics = ex.factor_diagnostics
    if (
        args.signal_price == "adjusted" or args.corporate_actions != "none"
    ) and factor_diagnostics["missing_factor_rows"] > 0:
        missing_codes = ", ".join(factor_diagnostics["missing_factor_codes"][:5])
        raise SystemExit(
            f"{factor_diagnostics['missing_factor_rows']} 个有效行情行缺少复权因子"
            f"（{missing_codes}）；当前模式需要 adj_factor。请先拉取并转换因子，"
            "或显式使用 --signal-price raw --corporate-actions none"
        )
    if (
        args.volume_reference == "open_auction"
        and (
            "$open_volume" not in ex.quote_df.columns
            or not pd.to_numeric(
                ex.quote_df["$open_volume"],
                errors="coerce",
            ).gt(0).any()
        )
    ):
        raise SystemExit(
            "选择 open_auction 需要行情库提供正数 $open_volume；当前数据不可用"
        )
    diagnostics = ex.rule_diagnostics

    # 2. Runner
    cost_cfg = CostConfig(
        commission_rate=args.commission_rate,
        commission_min=args.commission_min,
        stamp_tax_rate=args.stamp_tax_rate,
        stamp_tax_mode=args.stamp_tax_mode,
        transfer_fee_rate=args.transfer_fee_rate,
        slippage_rate=args.slippage,
        impact_rate=args.impact_rate,
        trade_unit=100,
        volume_participation=args.volume_cap,
        volume_reference=args.volume_reference,
        transfer_fee_mode=args.transfer_fee_mode,
    )
    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strategy,
        init_cash=args.cash,
        cost_cfg=cost_cfg,
        start_date=args.start,
        end_date=args.end,
        use_adjusted_signal_prices=args.signal_price == "adjusted",
        corporate_action_mode=args.corporate_actions,
        max_stale_mark_sessions=args.max_stale_mark_sessions,
    )

    # 3. 跑
    result = runner.run()

    # 4. 打印 + 保存
    print("\n=== 回测结果 ===")
    print(f"区间: {result.start_date.strftime('%Y-%m-%d')} ~ {result.end_date.strftime('%Y-%m-%d')} ({result.n_days} 天)")
    print(f"初始资金: {result.init_cash:,.0f}")
    print(f"终值: {result.final_value:,.0f}")
    print(f"总收益: {result.total_return*100:.2f}%")
    print(f"年化: {result.annual_return*100:.2f}%")
    print(f"最大回撤: {result.max_drawdown*100:.2f}%")
    print(f"夏普: {result.sharpe:.2f}")
    print(f"交易: {result.n_trades} 笔 (买 {result.n_buy} / 卖 {result.n_sell})")
    print(f"  佣金: {result.total_commission:,.2f}")
    print(f"  印花税: {result.total_stamp_tax:,.2f}")
    print(f"  过户费: {result.total_transfer_fee:,.2f}")
    print(f"  冲击成本: {result.total_impact_cost:,.2f}")
    print(f"  公司行为可用现金调整: {result.total_corporate_action_cash:,.2f}")
    print(
        "  公司行为应收权益近似: "
        f"{result.total_corporate_action_receivable:,.2f}"
    )
    if result.corporate_actions:
        print(
            "  ⚠ 公司行动仅为不可交易的应收权益近似；"
            "不能还原送转、配股、派息日或红利税"
        )

    # HTML 报告依赖同目录下的日线、配置和审计明细，因此隐含完整保存。
    if args.save or args.html:
        pool_hash = hashlib.sha256("\n".join(codes).encode("utf-8")).hexdigest()[:12]
        run_config = {
            "strategy": args.strategy,
            "params": params,
            "codes": codes,
            "pool_hash": pool_hash,
            "universe_mode": universe_mode,
            "start": args.start,
            "end": args.end,
            "warmup_days": args.warmup_days,
            "cash": args.cash,
            "signal_price": args.signal_price,
            "corporate_actions": args.corporate_actions,
            "unknown_st_policy": args.unknown_st_policy,
            "max_stale_mark_sessions": args.max_stale_mark_sessions,
            "cost_config": asdict(cost_cfg),
            "commission_mode": "fixed_account_assumption",
        }
        config_hash = hashlib.sha256(
            json.dumps(
                run_config,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:12]
        run_id = f"{datetime.now().strftime('%Y%m%dT%H%M%S%f')}_{config_hash}"
        out_dir = (
            BACKTEST_REPORTS_DIR
            / args.strategy
            / f"{args.start}_{args.end}"
            / run_id
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        result.daily.to_parquet(out_dir / "daily.parquet")
        # 交易流水
        if result.trades:
            trades_df = pd.DataFrame([t.__dict__ for t in result.trades])
            trades_df.to_csv(out_dir / "trades.csv", index=False)
        if result.orders:
            orders_df = pd.DataFrame([o.__dict__ for o in result.orders])
            orders_df.to_csv(out_dir / "orders.csv", index=False)
        if result.corporate_actions:
            actions_df = pd.DataFrame([a.__dict__ for a in result.corporate_actions])
            actions_df.to_csv(out_dir / "corporate_actions.csv", index=False)
        # 持仓快照
        if result.holdings:
            holdings_df = pd.DataFrame(result.holdings)
            holdings_df.to_csv(out_dir / "holdings.csv", index=False)
        # 汇总
        summary = {
            "init_cash": result.init_cash,
            "final_value": result.final_value,
            "total_return": result.total_return,
            "annual_return": result.annual_return,
            "max_drawdown": result.max_drawdown,
            "sharpe": result.sharpe,
            "n_trades": result.n_trades,
            "n_buy": result.n_buy,
            "n_sell": result.n_sell,
            "total_commission": result.total_commission,
            "total_stamp_tax": result.total_stamp_tax,
            "total_transfer_fee": result.total_transfer_fee,
            "total_impact_cost": result.total_impact_cost,
            "total_corporate_action_cash": result.total_corporate_action_cash,
            "total_corporate_action_receivable": (
                result.total_corporate_action_receivable
            ),
            "corporate_action_is_approximation": bool(result.corporate_actions),
            "n_days": result.n_days,
            "start_date": str(result.start_date),
            "end_date": str(result.end_date),
            "history_start_date": history_start,
            "signal_price": args.signal_price,
            "corporate_action_mode": args.corporate_actions,
            "volume_reference": args.volume_reference,
            "volume_participation": args.volume_cap,
            "unknown_st_policy": args.unknown_st_policy,
            "transfer_fee_mode": args.transfer_fee_mode,
            "max_stale_mark_sessions": args.max_stale_mark_sessions,
            "rule_diagnostics": diagnostics,
            "factor_diagnostics": factor_diagnostics,
            "run_id": run_id,
            "config_hash": config_hash,
            "run_config": run_config,
        }
        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

        # 生成 HTML 报告
        if args.html:
            from src.evaluation.metrics import compute_metrics
            from src.evaluation.reports.html_report import render_html_report, save_report

            metrics = compute_metrics(
                nav=result.daily["nav"],
                trades=result.trades,
            )
            html = render_html_report(
                nav=result.daily["nav"],
                trades=result.trades,
                holdings=result.holdings,
                metrics=metrics,
                strategy_name=args.strategy,
                start_date=result.start_date,
                end_date=result.end_date,
                orders=result.orders,
                corporate_actions=result.corporate_actions,
                assumptions={
                    "信号价格": args.signal_price,
                    "信号/成交时序": "当日收盘信号，下一交易日开盘成交",
                    "公司行动": args.corporate_actions,
                    "成交量参考": args.volume_reference,
                    "成交量参与率": args.volume_cap,
                    "过户费模式": args.transfer_fee_mode,
                    "佣金口径": (
                        "固定账户假设 "
                        f"{args.commission_rate:.6f}，最低 "
                        f"{args.commission_min:.2f} 元"
                    ),
                    "印花税模式": args.stamp_tax_mode,
                    "历史 ST 缺失策略": args.unknown_st_policy,
                    "股票池口径": universe_mode,
                    "股票池哈希": pool_hash,
                    "运行配置哈希": config_hash,
                    "陈旧估值上限": f"{args.max_stale_mark_sessions} 个交易日",
                    "规则未知行": (
                        f"{diagnostics['limit_rule_unknown_rows']}/"
                        f"{diagnostics['rows']}"
                    ),
                },
            )
            html_path = save_report(html, out_dir / "report.html")
            print(f"📊 HTML 报告: {html_path}")

        print(f"\n📁 报告已保存到: {out_dir}")


def main():
    _setup_logger()
    parser = argparse.ArgumentParser(description="QuantFactory 回测 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="跑回测")
    p_run.add_argument("--strategy", default="double_ma", help="策略名")
    p_run.add_argument("--params", default="", help="策略参数，如 short_window=5,long_window=20,top_n=3")
    p_run.add_argument("--start", default="2024-01-02")
    p_run.add_argument("--end", default="2024-12-31")
    p_run.add_argument("--pool", default=None, help="股票池 CSV 路径")
    p_run.add_argument("--cash", type=float, default=1_000_000)
    p_run.add_argument("--commission-rate", type=float, default=0.00015,
                       help="固定账户佣金率（非历史统一费率）")
    p_run.add_argument("--commission-min", type=float, default=5.0,
                       help="单笔最低佣金")
    p_run.add_argument("--stamp-tax-mode", default="historical",
                       choices=["historical", "fixed"],
                       help="印花税使用历史分段或固定配置")
    p_run.add_argument("--stamp-tax-rate", type=float, default=0.001,
                       help="fixed 印花税率")
    p_run.add_argument("--transfer-fee-rate", type=float, default=0.00001,
                       help="fixed 过户费率")
    p_run.add_argument("--slippage", type=float, default=0.001, help="滑点（默认 0.1%%）")
    p_run.add_argument("--impact-rate", type=float, default=0.0,
                       help="100%% 参考成交量参与率下的冲击成本率")
    p_run.add_argument("--volume-cap", type=float, default=0.10, help="成交量参与率上限")
    p_run.add_argument("--volume-reference", default="previous_day",
                       choices=["previous_day", "open_auction", "none"],
                       help="开盘成交量参考；默认上一交易日，避免未来数据")
    p_run.add_argument("--transfer-fee-mode", default="historical",
                       choices=["historical", "fixed"],
                       help="过户费使用历史分段或固定配置")
    p_run.add_argument("--warmup-days", type=int, default=365,
                       help="回测开始日前加载的日历日数（仅用于指标预热）")
    p_run.add_argument("--signal-price", default="adjusted", choices=["adjusted", "raw"],
                       help="策略信号使用复权连续价或真实未复权价")
    p_run.add_argument("--corporate-actions", default="factor_receivable",
                       choices=["factor_receivable", "factor_cash", "strict", "none"],
                       help="公司行动：不可交易应收近似、旧别名、遇事件报错或忽略")
    p_run.add_argument("--unknown-st-policy", default="assume_non_st",
                       choices=["assume_non_st", "block", "raise"],
                       help="历史 ST 状态缺失时：假定非 ST（会警告）、禁成交或报错")
    p_run.add_argument("--max-stale-mark-sessions", type=int, default=20,
                       help="持仓连续缺少收盘价的最大容忍交易日，超出即停止回测")
    p_run.add_argument("--save", action="store_true", help="保存到 reports/")
    p_run.add_argument(
        "--html",
        action="store_true",
        help="生成 HTML 报告并保存全部结果（隐含 --save）",
    )
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
