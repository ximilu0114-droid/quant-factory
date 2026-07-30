"""回测 CLI。

用法:
    python -m cli.backtest run --strategy double_ma [--pool ...] [--start ...] [--end ...] [--cash 1000000]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pprint import pformat

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.paths import ensure_dirs  # noqa: E402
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

    codes = _resolve_pool(args)
    logger.info(f"股票池: {codes}")
    logger.info(f"策略: {args.strategy}, 参数: {args.params}")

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
    ex = FileFeatureExchange(
        codes=codes,
        start_time=args.start,
        end_time=args.end,
        provider_uri="data/qlib",
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
    )
    logger.info(f"Exchange OK, quote_df shape: {ex.quote_df.shape}")

    # 2. Runner
    cost_cfg = CostConfig(
        commission_rate=0.00015,
        commission_min=5.0,
        stamp_tax_rate=0.001,
        transfer_fee_rate=0.00001,
        slippage_rate=args.slippage,
        trade_unit=100,
        volume_participation=args.volume_cap,
    )
    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strategy,
        init_cash=args.cash,
        cost_cfg=cost_cfg,
        start_date=args.start,
        end_date=args.end,
    )

    # 3. 跑
    result = runner.run()

    # 4. 打印 + 保存
    print(f"\n=== 回测结果 ===")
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

    # 保存
    if args.save:
        out_dir = Path("reports/backtest") / args.strategy / f"{args.start}_{args.end}"
        out_dir.mkdir(parents=True, exist_ok=True)
        result.daily.to_parquet(out_dir / "daily.parquet")
        # 交易流水
        if result.trades:
            trades_df = pd.DataFrame([t.__dict__ for t in result.trades])
            trades_df.to_csv(out_dir / "trades.csv", index=False)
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
            "n_days": result.n_days,
            "start_date": str(result.start_date),
            "end_date": str(result.end_date),
        }
        import json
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
    p_run.add_argument("--slippage", type=float, default=0.001, help="滑点（默认 0.1%）")
    p_run.add_argument("--volume-cap", type=float, default=0.10, help="成交量参与率上限")
    p_run.add_argument("--save", action="store_true", help="保存到 reports/")
    p_run.add_argument("--html", action="store_true", help="生成 HTML 报告（聚宽风格）")
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
