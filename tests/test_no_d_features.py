"""强制测试：monkeypatch qlib.data.D.features，让它一旦被调用就抛异常。

整个 baseline 回测仍必须成功，以证明已经彻底绕过 D.features。
"""
import sys
from pathlib import Path

# 把项目根加到 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from loguru import logger

# === 先 init qlib ===
import qlib
from qlib.config import C
C.joblib_backend = "threading"
C.joblib_parallel_calls = 1
qlib.init(provider_uri="data/qlib", region="cn")

# === 关键：monkeypatch ===
from qlib.data import D

_original_features = D.features


def _forbidden_features(*args, **kwargs):
    raise AssertionError(
        "❌ 致命：D.features 被调用了！这意味着回测没有完全绕开 Qlib 高级接口。\n"
        f"  args={args}\n  kwargs={kwargs}"
    )


D.features = _forbidden_features
logger.warning("✅ 已 monkeypatch D.features → 任何调用都抛 AssertionError")


# 重新导入（重要：D.features 已经被覆盖，FileFeatureExchange 不应该触发它）
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner
from src.backtest.costs import CostConfig
from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy


def main():
    codes = [
        "600519.SH",  # 贵州茅台
        "000858.SZ",  # 五粮液
        "600276.SH",  # 恒瑞医药
        "300750.SZ",  # 宁德时代
        "002415.SZ",  # 海康威视
    ]
    start = "2024-01-02"
    end = "2024-12-31"

    print(f"=== P1 baseline 回测 ===")
    print(f"股票池: {codes}")
    print(f"区间: {start} ~ {end}")

    # 1. 构造 Exchange
    print("\n1. 构造 FileFeatureExchange ...")
    ex = FileFeatureExchange(
        codes=codes,
        start_time=start,
        end_time=end,
        provider_uri="data/qlib",
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
    )
    print(f"   ✅ Exchange OK, quote_df shape: {ex.quote_df.shape}")

    # 2. 策略 + runner
    print("\n2. 构造策略 + runner ...")
    strategy = DoubleMAStrategy(short_window=5, long_window=20, top_n=3)
    cost_cfg = CostConfig(
        commission_rate=0.00015,
        commission_min=5.0,
        stamp_tax_rate=0.001,
        transfer_fee_rate=0.00001,
        slippage_rate=0.001,
        trade_unit=100,
        volume_participation=0.10,
    )
    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strategy,
        init_cash=1_000_000,
        cost_cfg=cost_cfg,
        start_date=start,
        end_date=end,
    )

    # 3. 跑回测
    print("\n3. 跑回测 ...")
    result = runner.run()
    print(f"   ✅ 回测完成")

    # 4. 输出
    print(f"\n=== 回测结果 ===")
    print(f"区间: {result.start_date} ~ {result.end_date} ({result.n_days} 天)")
    print(f"初始资金: {result.init_cash:,.0f}")
    print(f"终值: {result.final_value:,.0f}")
    print(f"总收益: {result.total_return*100:.2f}%")
    print(f"年化: {result.annual_return*100:.2f}%")
    print(f"最大回撤: {result.max_drawdown*100:.2f}%")
    print(f"夏普: {result.sharpe:.2f}")
    print(f"\n交易: {result.n_trades} 笔 (买 {result.n_buy} / 卖 {result.n_sell})")
    print(f"  佣金合计: {result.total_commission:,.2f}")
    print(f"  印花税合计: {result.total_stamp_tax:,.2f}")
    print(f"  过户费合计: {result.total_transfer_fee:,.2f}")

    # 5. 净值曲线前 5 / 后 5
    print(f"\n净值曲线前 5 天:")
    print(result.daily[["cash", "position_value", "nav"]].head().to_string())
    print(f"\n净值曲线后 5 天:")
    print(result.daily[["cash", "position_value", "nav"]].tail().to_string())

    # 6. 交易流水前 10
    print(f"\n交易流水 (前 10 笔):")
    for t in result.trades[:10]:
        print(f"  {t.date.strftime('%Y-%m-%d')} {t.side:4s} {t.code} "
              f"{t.shares:>6}股 @{t.price:>8.2f}  额={t.amount:>10.0f} "
              f"费={t.total_cost:>7.0f}  (佣{t.commission:.1f} 印{t.stamp_tax:.1f} 过{t.transfer_fee:.2f})")

    # 7. 持仓快照末 5 天
    print(f"\n末 5 天持仓:")
    if isinstance(result.holdings, list) and result.holdings:
        import json
        for h in result.holdings[-5:]:
            d = h.get("date")
            cash = h.get("cash", 0)
            nav = h.get("nav", 0)
            stocks = {k: v for k, v in h.items() if k.startswith("shares_") and v > 0}
            print(f"  {d}  cash={cash:>10.0f}  nav={nav:>10.0f}  持仓: {stocks}")

    # === 关键：测试 D.features 没有被调用 ===
    print(f"\n=== 强制测试通过 ===")
    print(f"✅ D.features 全程未被调用 → 已完全绕开 Qlib joblib 慢路径")
    return result


if __name__ == "__main__":
    result = main()
    print("\n🎉 P1 baseline 跑通！")
