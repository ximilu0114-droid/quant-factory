"""AI 策略生成 CLI。

用法:
    # 单个生成
    python -m cli.generate one --request "动量策略" --form func

    # 批量生成 + 回测
    python -m cli.generate batch --requests-json prompts.json --backend mock --top 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger  # noqa: E402

from src.strategy_factory.generator import generate_strategy, generate_batch  # noqa: E402
from src.backtest.file_exchange import FileFeatureExchange  # noqa: E402
from src.backtest.runner import DailyBacktestRunner  # noqa: E402
from src.backtest.costs import CostConfig  # noqa: E402
from src.utils.paths import QLIB_DIR, REPORTS_DIR  # noqa: E402


def _setup_logger():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | {level} | {message}")


def _backtest_strategy(strategy, pool, start, end, init_cash, slippage):
    """跑一次回测，返回 result。参数与 cli/backtest.py 的默认值保持一致。"""
    import pandas as pd

    history_start = (pd.Timestamp(start) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    ex = FileFeatureExchange(
        codes=pool, start_time=start, end_time=end, provider_uri=QLIB_DIR,
        history_start_time=history_start,
        deal_price=("$open", "$open"),
        # open_cost/close_cost 是 Qlib Exchange 遗留参数，实际成本由 CostConfig 计算。
        open_cost=0.0003, close_cost=0.0013,
        unknown_st_policy="assume_non_st",
    )
    cost_cfg = CostConfig(
        commission_rate=0.00015,
        commission_min=5.0,
        stamp_tax_mode="historical",
        stamp_tax_rate=0.001,
        transfer_fee_mode="historical",
        transfer_fee_rate=0.00001,
        slippage_rate=slippage,
        trade_unit=100,
        volume_participation=0.10,
    )
    runner = DailyBacktestRunner(
        exchange=ex, strategy=strategy,
        init_cash=init_cash, cost_cfg=cost_cfg,
        start_date=start, end_date=end,
        use_adjusted_signal_prices=True,
        corporate_action_mode="factor_receivable",
    )
    return runner.run()


def cmd_one(args):
    _setup_logger()
    r = generate_strategy(args.request, form=args.form, backend=args.backend, top_n=args.top_n)
    print(f"\n=== 生成的策略 ===")
    print(f"形态: {r.form}")
    print(f"Backend: {r.backend} / {r.model}")
    print(f"校验: {'✅ OK' if r.validation.ok else '❌ ' + r.error}")
    print(f"\n代码:\n{r.code[:1000]}{'...' if len(r.code) > 1000 else ''}")
    if r.strategy is None:
        return

    if args.backtest:
        from src.data_layer.universe import get_default_universe
        pool = get_default_universe()
        result = _backtest_strategy(
            r.strategy, pool, args.start, args.end, args.cash, args.slippage,
        )
        print(f"\n=== 回测结果 ===")
        print(f"区间: {result.start_date.strftime('%Y-%m-%d')} ~ {result.end_date.strftime('%Y-%m-%d')}")
        print(f"初始资金: {result.init_cash:,.0f}")
        print(f"终值: {result.final_value:,.0f}")
        print(f"总收益: {result.total_return*100:.2f}%")
        print(f"年化: {result.annual_return*100:.2f}%")
        print(f"最大回撤: {result.max_drawdown*100:.2f}%")
        print(f"夏普: {result.sharpe:.2f}")
        print(f"交易: {result.n_trades} 笔")


def cmd_batch(args):
    _setup_logger()
    # 加载请求
    if args.requests_json:
        data = json.loads(Path(args.requests_json).read_text(encoding="utf-8"))
        # 期望格式：list of {request, form}
        user_requests = [(item["request"], item.get("form", "func")) for item in data]
    else:
        user_requests = [
            (r, f) for r, f in zip(args.requests, args.forms or [])
        ]
        # 补全 form
        if not args.forms or len(args.forms) < len(args.requests):
            user_requests = [(r, "func") for r in args.requests]

    logger.info(f"批量生成 {len(user_requests)} 个策略")
    results = generate_batch(user_requests, backend=args.backend, top_n=args.top_n)

    print(f"\n=== 批量结果 ===")
    summary = []
    for i, r in enumerate(results):
        status = "✅" if r.strategy is not None else "❌"
        print(f"  [{i+1}] {status} [{r.form}] {r.user_request[:40]}")
        if r.error:
            print(f"      错误: {r.error[:100]}")
        summary.append({
            "idx": i,
            "form": r.form,
            "request": r.user_request,
            "ok": r.strategy is not None,
            "error": r.error,
            "code_preview": r.code[:200],
        })

    # 跑回测
    if args.backtest:
        from src.data_layer.universe import get_default_universe
        pool = get_default_universe()
        print(f"\n=== 批量回测 ===")
        for i, r in enumerate(results):
            if r.strategy is None:
                continue
            logger.info(f"回测 #{i+1}: {r.user_request[:40]}")
            try:
                result = _backtest_strategy(
                    r.strategy, pool, args.start, args.end, args.cash, args.slippage,
                )
                print(f"  [{i+1}] 总收益 {result.total_return*100:+.2f}%  "
                      f"回撤 {result.max_drawdown*100:.2f}%  "
                      f"夏普 {result.sharpe:.2f}  "
                      f"交易 {result.n_trades}")
                summary[i]["backtest"] = {
                    "total_return": result.total_return,
                    "max_drawdown": result.max_drawdown,
                    "sharpe": result.sharpe,
                    "n_trades": result.n_trades,
                }
            except Exception as e:
                print(f"  [{i+1}] 回测失败: {e}")

    # 保存 summary
    if args.save:
        filename = (
            f"generate_{Path(args.requests_json).stem if args.requests_json else 'batch'}.json"
        )
        out = REPORTS_DIR / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"\n📁 摘要: {out}")


def main():
    parser = argparse.ArgumentParser(description="AI 策略生成 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_one = sub.add_parser("one", help="生成单个策略")
    p_one.add_argument("--request", required=True, help="策略需求（中文）")
    p_one.add_argument("--form", default="func", choices=["expr", "func", "class"])
    p_one.add_argument("--backend", default="mock")
    p_one.add_argument("--top-n", type=int, default=5)
    p_one.add_argument("--backtest", action="store_true")
    p_one.add_argument("--start", default="2024-01-02")
    p_one.add_argument("--end", default="2024-12-31")
    p_one.add_argument("--cash", type=float, default=1_000_000)
    p_one.add_argument("--slippage", type=float, default=0.001)
    p_one.set_defaults(func=cmd_one)

    p_batch = sub.add_parser("batch", help="批量生成 + 回测")
    p_batch.add_argument("--requests-json", help="JSON 文件路径（list of {request, form}）")
    p_batch.add_argument("--requests", nargs="*", help="多个需求（--forms 对应）")
    p_batch.add_argument("--forms", nargs="*", choices=["expr", "func", "class"])
    p_batch.add_argument("--backend", default="mock")
    p_batch.add_argument("--top-n", type=int, default=5)
    p_batch.add_argument("--backtest", action="store_true")
    p_batch.add_argument("--start", default="2024-01-02")
    p_batch.add_argument("--end", default="2024-12-31")
    p_batch.add_argument("--cash", type=float, default=1_000_000)
    p_batch.add_argument("--slippage", type=float, default=0.001)
    p_batch.add_argument("--save", action="store_true")
    p_batch.set_defaults(func=cmd_batch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
