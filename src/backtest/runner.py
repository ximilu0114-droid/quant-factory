"""自定义日频回测 Runner。

完全绕开 Qlib 的 DataHandlerLP / DatasetH / qrun。

设计：
- 给定一个 FileFeatureExchange + 初始资金
- 每日循环：调策略 → 生成目标持仓 → 调仓（处理 T+1）
- 处理 T+1 信号、T+1 卖出限制、涨跌停停牌、100 手、佣金印花税等
- 输出：交易流水、每日持仓、每日现金、净值曲线、未成交订单

策略接口：
    class Strategy:
        def generate_target(self, trade_date, current_holdings, history) -> dict[code, weight]:
            ...

        weights 之和 ≤ 1.0 (剩余为现金)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd
from loguru import logger

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from qlib.backtest.decision import Order, OrderDir

from src.backtest.costs import (
    CostConfig,
    get_stamp_tax,
    compute_buy_cost,
    compute_sell_cost,
    adjust_to_lot,
    max_buy_quantity,
    volume_capped_quantity,
)


# ============= 策略接口 =============

class Strategy:
    """策略基类。子类实现 generate_target。"""

    def generate_target(
        self,
        trade_date: pd.Timestamp,
        current_holdings: dict[str, float],  # {code: shares}
        history: pd.DataFrame,  # 历史 OHLCV, MultiIndex (datetime, instrument)
        cash: float,
    ) -> dict[str, float]:
        """生成目标权重 dict。返回 {code: weight}，weight 之和 ≤ 1.0。

        默认平均权重示例（空实现，子类应覆盖）。
        """
        raise NotImplementedError


# ============= 数据记录 =============

@dataclass
class TradeRecord:
    """单笔成交记录。"""
    date: pd.Timestamp
    code: str
    side: str  # "buy" / "sell"
    shares: int
    price: float
    amount: float
    commission: float
    stamp_tax: float
    transfer_fee: float
    total_cost: float
    reason: str = ""  # 备注


@dataclass
class OrderRecord:
    """单笔订单记录（含未成交）。"""
    date: pd.Timestamp
    code: str
    side: str
    desired_shares: int
    dealt_shares: int
    price: float
    status: str  # "filled" / "partial" / "rejected"
    reason: str = ""


@dataclass
class BacktestResult:
    """回测结果汇总。"""
    init_cash: float
    final_value: float
    total_return: float
    annual_return: float
    max_drawdown: float
    sharpe: float
    n_trades: int
    n_buy: int
    n_sell: int
    total_commission: float
    total_stamp_tax: float
    total_transfer_fee: float
    n_days: int
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    # 详细记录
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)  # 每日净值/现金/持仓
    holdings: list[dict] = field(default_factory=list)  # 每日持仓
    trades: list[TradeRecord] = field(default_factory=list)
    orders: list[OrderRecord] = field(default_factory=list)


# ============= Runner =============

class DailyBacktestRunner:
    """自定义日频回测 Runner。

    Args:
        exchange: FileFeatureExchange 实例
        strategy: Strategy 实例
        init_cash: 初始资金
        cost_cfg: 交易成本配置
        start_date: 回测开始（信号开始日期）
        end_date: 回测结束
    """

    def __init__(
        self,
        exchange,
        strategy: Strategy,
        init_cash: float = 1_000_000,
        cost_cfg: CostConfig | None = None,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
    ) -> None:
        self.exchange = exchange
        self.strategy = strategy
        self.init_cash = init_cash
        self.cost_cfg = cost_cfg or CostConfig()
        self.start_date = pd.Timestamp(start_date) if start_date else exchange.start_time
        self.end_date = pd.Timestamp(end_date) if end_date else exchange.end_time

        # 状态
        self.cash = init_cash
        self.holdings: dict[str, float] = {}  # {code: shares}
        self.cost_basis: dict[str, float] = {}  # {code: 持仓成本（含佣金）}，用于计算浮盈

        # 历史记录
        self.daily_records: list[dict] = []
        self.holdings_records: list[dict] = []
        self.trades: list[TradeRecord] = []
        self.orders: list[OrderRecord] = []

        # 历史行情缓存
        self._history: pd.DataFrame | None = None

    def _get_history(self) -> pd.DataFrame:
        """获取历史行情（用 exchange.quote_df 切片）。"""
        if self._history is None:
            self._history = self.exchange.quote_df.copy()
        return self._history

    def _get_trading_days(self) -> list[pd.Timestamp]:
        """交易日列表。"""
        qf = self._get_history()
        return sorted(qf.index.get_level_values("datetime").unique())

    def _get_quote_at(self, code: str, day: pd.Timestamp) -> dict:
        """读某只股票某日行情。"""
        qf = self._get_history()
        try:
            row = qf.loc[(day, code)]
            return row.to_dict()
        except KeyError:
            return {}

    def _nav(self) -> float:
        """当前净值 = 现金 + 持仓市值。"""
        total = self.cash
        for code, shares in self.holdings.items():
            if shares <= 0:
                continue
            # 用 $close 计算（实际上 T+1 成交是次日开盘，但净值估算可用 close）
            row = self._get_quote_at(code, self._current_day)
            close = row.get("$close", 0)
            if not close or np.isnan(close):
                close = 0
            total += shares * close
        return total

    def _submit_buy(self, code: str, day: pd.Timestamp, target_shares: int) -> tuple[int, dict]:
        """T+1 成交：以次日开盘价 + 滑点买入，扣成本。

        Returns:
            (实际成交股数, 成本明细 dict)
        """
        next_days = self._get_trading_days()
        try:
            idx = next_days.index(day)
        except ValueError:
            return 0, {}
        if idx + 1 >= len(next_days):
            return 0, {}  # 没有次日
        exec_day = next_days[idx + 1]

        quote = self._get_quote_at(code, exec_day)
        open_price = quote.get("$open", np.nan)
        if not open_price or np.isnan(open_price):
            return 0, {}
        # 涨跌停：涨停不能买
        if quote.get("limit_buy", False) or quote.get("suspended", False):
            return 0, {}
        # 滑点
        exec_price = open_price * (1 + self.cost_cfg.slippage_rate)
        # 数量：取 max_buy_quantity 和 target_shares 的较小
        stamp_rate, _ = get_stamp_tax(exec_day.date())
        max_qty = max_buy_quantity(self.cash, exec_price, self.cost_cfg, stamp_rate)
        actual = min(target_shares, max_qty)
        if actual <= 0:
            return 0, {}
        # 100 整数手
        actual = adjust_to_lot(actual, self.cost_cfg)
        if actual <= 0:
            return 0, {}
        # 成交量参与率上限
        day_vol = quote.get("$volume", 0)
        if day_vol and not np.isnan(day_vol):
            actual = volume_capped_quantity(actual, day_vol * 100, self.cost_cfg)
            actual = adjust_to_lot(actual, self.cost_cfg)
        if actual <= 0:
            return 0, {}
        # 算成本
        cost = compute_buy_cost(exec_price, actual, self.cost_cfg, stamp_rate)
        total = cost["amount"] + cost["total"]
        if total > self.cash + 1e-6:
            return 0, {}
        # 扣款
        self.cash -= total
        self.holdings[code] = self.holdings.get(code, 0) + actual
        # 记录
        rec = TradeRecord(
            date=exec_day, code=code, side="buy",
            shares=actual, price=exec_price, amount=cost["amount"],
            commission=cost["commission"], stamp_tax=cost["stamp_tax"],
            transfer_fee=cost["transfer_fee"], total_cost=cost["total"],
        )
        self.trades.append(rec)
        return actual, cost

    def _submit_sell(self, code: str, day: pd.Timestamp, target_shares: int) -> tuple[int, dict]:
        """T+1 成交：次日开盘价 - 滑点卖出。"""
        if target_shares <= 0:
            return 0, {}
        next_days = self._get_trading_days()
        try:
            idx = next_days.index(day)
        except ValueError:
            return 0, {}
        if idx + 1 >= len(next_days):
            return 0, {}
        exec_day = next_days[idx + 1]

        quote = self._get_quote_at(code, exec_day)
        open_price = quote.get("$open", np.nan)
        if not open_price or np.isnan(open_price):
            return 0, {}
        # 跌停不能卖
        if quote.get("limit_sell", False) or quote.get("suspended", False):
            return 0, {}
        # 滑点
        exec_price = open_price * (1 - self.cost_cfg.slippage_rate)
        current = self.holdings.get(code, 0)
        actual = min(target_shares, int(current))
        if actual <= 0:
            return 0, {}
        actual = adjust_to_lot(actual, self.cost_cfg)
        if actual <= 0:
            return 0, {}
        # 卖成本
        stamp_rate, _ = get_stamp_tax(exec_day.date())
        cost = compute_sell_cost(exec_price, actual, self.cost_cfg, stamp_rate)
        proceeds = cost["amount"] - cost["total"]
        # 加现金
        self.cash += proceeds
        self.holdings[code] = current - actual
        if self.holdings[code] < 1e-6:
            del self.holdings[code]
        # 记录
        rec = TradeRecord(
            date=exec_day, code=code, side="sell",
            shares=actual, price=exec_price, amount=cost["amount"],
            commission=cost["commission"], stamp_tax=cost["stamp_tax"],
            transfer_fee=cost["transfer_fee"], total_cost=cost["total"],
        )
        self.trades.append(rec)
        return actual, cost

    def _day_record(self, day: pd.Timestamp) -> None:
        """记录当日状态。"""
        nav = self._nav()
        self.daily_records.append({
            "date": day,
            "cash": self.cash,
            "nav": nav,
            "position_value": nav - self.cash,
            "n_holdings": len([s for s in self.holdings.values() if s > 0]),
        })
        # 持仓快照
        snap = {"date": day, "cash": self.cash, "nav": nav}
        for code, shares in self.holdings.items():
            if shares <= 0:
                continue
            row = self._get_quote_at(code, day)
            close = row.get("$close", 0) or 0
            snap[f"shares_{code}"] = shares
            snap[f"value_{code}"] = shares * close
        self.holdings_records.append(snap)

    def _build_history_slice(self, day: pd.Timestamp) -> pd.DataFrame:
        """构造到 day 为止的历史行情（用于策略）。"""
        qf = self._get_history()
        return qf[qf.index.get_level_values("datetime") <= day]

    def run(self) -> BacktestResult:
        """运行回测。"""
        days = self._get_trading_days()
        days = [d for d in days if self.start_date <= d <= self.end_date]
        logger.info(f"回测区间: {self.start_date} ~ {self.end_date}, 共 {len(days)} 个交易日")

        if not days:
            return self._make_result()

        for i, day in enumerate(days):
            self._current_day = day
            # 每日记录（先记开盘前状态）
            self._day_record(day)

            # 最后一天没有 T+1 可成交，跳过订单提交
            if i == len(days) - 1:
                continue

            # 1. 拿历史行情，生成目标权重
            history = self._build_history_slice(day)
            target_w = self.strategy.generate_target(
                trade_date=day, current_holdings=dict(self.holdings),
                history=history, cash=self.cash,
            )
            # 2. 计算每只股票的目标股数（基于当日 nav）
            nav = self._nav()
            desired: dict[str, int] = {}
            for code, w in target_w.items():
                if w <= 0:
                    desired[code] = 0
                    continue
                row = self._get_quote_at(code, day)
                close = row.get("$close", 0)
                if not close or np.isnan(close) or close <= 0:
                    continue
                target_value = nav * w
                target_shares = int(target_value / close)
                desired[code] = adjust_to_lot(target_shares, self.cost_cfg)

            # 3. 对比当前持仓，生成订单
            for code, current_shares in list(self.holdings.items()):
                if current_shares <= 0:
                    continue
                target_shares = desired.get(code, 0)
                if target_shares < current_shares:
                    delta = current_shares - target_shares
                    self._submit_sell(code, day, delta)

            for code, target_shares in desired.items():
                if target_shares <= 0:
                    continue
                current_shares = self.holdings.get(code, 0)
                if target_shares > current_shares:
                    delta = target_shares - current_shares
                    self._submit_buy(code, day, delta)

        return self._make_result()

    def _make_result(self) -> BacktestResult:
        """汇总结果。"""
        daily = pd.DataFrame(self.daily_records).set_index("date") if self.daily_records else pd.DataFrame()
        holdings_df = pd.DataFrame(self.holdings_records).set_index("date") if self.holdings_records else pd.DataFrame()

        if daily.empty:
            return BacktestResult(
                init_cash=self.init_cash, final_value=self.cash,
                total_return=0, annual_return=0, max_drawdown=0, sharpe=0,
                n_trades=0, n_buy=0, n_sell=0,
                total_commission=0, total_stamp_tax=0, total_transfer_fee=0,
                n_days=0, start_date=self.start_date, end_date=self.end_date,
            )

        nav_series = daily["nav"]
        total_return = nav_series.iloc[-1] / nav_series.iloc[0] - 1
        n_days = (nav_series.index[-1] - nav_series.index[0]).days
        annual_return = (1 + total_return) ** (365 / max(n_days, 1)) - 1
        # 最大回撤
        cummax = nav_series.cummax()
        drawdown = (nav_series - cummax) / cummax
        max_dd = drawdown.min()
        # 夏普
        ret = nav_series.pct_change().dropna()
        if len(ret) > 0 and ret.std() > 0:
            sharpe = ret.mean() / ret.std() * np.sqrt(244)
        else:
            sharpe = 0

        n_buy = sum(1 for t in self.trades if t.side == "buy")
        n_sell = sum(1 for t in self.trades if t.side == "sell")
        # holdings 还原成 list of dict，含 date 字段
        holdings_list = []
        for rec in self.holdings_records:
            d = rec.get("date")
            if hasattr(d, "strftime"):
                rec_copy = {**rec, "date": d.strftime("%Y-%m-%d")}
            else:
                rec_copy = rec
            holdings_list.append(rec_copy)
        return BacktestResult(
            init_cash=self.init_cash,
            final_value=nav_series.iloc[-1],
            total_return=total_return,
            annual_return=annual_return,
            max_drawdown=max_dd,
            sharpe=sharpe,
            n_trades=len(self.trades),
            n_buy=n_buy,
            n_sell=n_sell,
            total_commission=sum(t.commission for t in self.trades),
            total_stamp_tax=sum(t.stamp_tax for t in self.trades),
            total_transfer_fee=sum(t.transfer_fee for t in self.trades),
            n_days=len(daily),
            start_date=nav_series.index[0],
            end_date=nav_series.index[-1],
            daily=daily,
            holdings=holdings_list,
            trades=self.trades,
            orders=self.orders,
        )
