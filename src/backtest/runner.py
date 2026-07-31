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
from collections import defaultdict
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.costs import (
    CostConfig,
    apply_slippage,
    get_stamp_tax,
    get_transfer_fee,
    compute_buy_cost,
    compute_sell_cost,
    adjust_to_lot,
    volume_capped_quantity,
)
from src.backtest.a_share_rules import get_board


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
    impact_cost: float = 0.0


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
    submitted_date: pd.Timestamp | None = None


@dataclass
class PendingOrder:
    """信号日创建、下一交易日开盘执行的订单。"""

    submitted_date: pd.Timestamp
    execution_date: pd.Timestamp
    code: str
    side: str
    desired_shares: int


@dataclass
class CorporateActionRecord:
    """由复权因子推导出的现金等价公司行为调整。"""

    date: pd.Timestamp
    code: str
    shares: float
    previous_factor: float
    current_factor: float
    cash_adjustment: float
    mode: str
    previous_close: float = np.nan
    current_pre_close: float = np.nan
    derivation: str = ""
    # 无逐事件 pay_date 时只计应收权益，不计可交易现金。
    receivable_adjustment: float = 0.0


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
    total_impact_cost: float = 0.0
    total_corporate_action_cash: float = 0.0
    total_corporate_action_receivable: float = 0.0
    corporate_actions: list[CorporateActionRecord] = field(default_factory=list)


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
        use_adjusted_signal_prices: bool = True,
        corporate_action_mode: Literal[
            "factor_receivable",
            "factor_cash",
            "strict",
            "none",
        ] = "factor_receivable",
        strict_target_validation: bool = True,
        max_stale_mark_sessions: int | None = 20,
    ) -> None:
        self.exchange = exchange
        self.strategy = strategy
        self.init_cash = init_cash
        self.cost_cfg = cost_cfg or CostConfig()
        self.start_date = pd.Timestamp(start_date) if start_date else exchange.start_time
        self.end_date = pd.Timestamp(end_date) if end_date else exchange.end_time
        self.use_adjusted_signal_prices = use_adjusted_signal_prices
        # factor_cash 是旧配置名；因缺少 pay_date，现统一采用不可交易应收语义。
        self.corporate_action_mode = (
            "factor_receivable"
            if corporate_action_mode == "factor_cash"
            else corporate_action_mode
        )
        self.strict_target_validation = strict_target_validation
        self.max_stale_mark_sessions = max_stale_mark_sessions
        if corporate_action_mode not in (
            "factor_receivable",
            "factor_cash",
            "strict",
            "none",
        ):
            raise ValueError(f"未知 corporate_action_mode: {corporate_action_mode}")
        if self.cost_cfg.volume_reference not in ("previous_day", "open_auction", "none"):
            raise ValueError(f"未知 volume_reference: {self.cost_cfg.volume_reference}")
        if self.cost_cfg.impact_rate > 0 and self.cost_cfg.volume_reference == "none":
            raise ValueError("启用冲击成本时 volume_reference 不能为 none")
        if self.cost_cfg.stamp_tax_mode not in ("historical", "fixed"):
            raise ValueError(
                f"未知 stamp_tax_mode: {self.cost_cfg.stamp_tax_mode}"
            )
        if self.cost_cfg.transfer_fee_mode not in ("historical", "fixed"):
            raise ValueError(
                f"未知 transfer_fee_mode: {self.cost_cfg.transfer_fee_mode}"
            )
        if not np.isfinite(float(init_cash)) or float(init_cash) <= 0:
            raise ValueError("init_cash 必须是有限正数")
        if self.start_date > self.end_date:
            raise ValueError("start_date 不能晚于 end_date")
        if max_stale_mark_sessions is not None and max_stale_mark_sessions < 0:
            raise ValueError("max_stale_mark_sessions 必须为非负整数或 None")

        # 状态
        self.cash = init_cash
        self.holdings: dict[str, float] = {}  # {code: shares}
        self.cost_basis: dict[str, float] = {}  # {code: 持仓成本（含佣金）}，用于计算浮盈
        self.corporate_action_receivable = 0.0

        # 历史记录
        self.daily_records: list[dict] = []
        self.holdings_records: list[dict] = []
        self.trades: list[TradeRecord] = []
        self.orders: list[OrderRecord] = []
        self.corporate_actions: list[CorporateActionRecord] = []
        self._pending_orders: dict[pd.Timestamp, list[PendingOrder]] = defaultdict(list)

        # 历史行情缓存
        self._history: pd.DataFrame | None = None
        self._strategy_history: pd.DataFrame | None = None
        self._last_valid_close: dict[str, float] = {}
        self._last_valid_close_date: dict[str, pd.Timestamp] = {}
        self._trading_days_cache: list[pd.Timestamp] | None = None
        self._day_positions: dict[pd.Timestamp, int] = {}
        self._has_run = False

    def _get_history(self) -> pd.DataFrame:
        """获取历史行情（用 exchange.quote_df 切片）。"""
        if self._history is None:
            self._history = self.exchange.quote_df.copy()
        return self._history

    def _validate_factor_data(self) -> None:
        """需要复权/公司行动时，拒绝把缺失因子静默当作 1。"""
        if not (
            self.use_adjusted_signal_prices
            or self.corporate_action_mode in ("factor_receivable", "strict")
        ):
            return
        history = self._get_history()
        if (
            "factor_source_available" not in history.columns
            and "factor_data_available" not in history.columns
        ):
            return
        active_quote = (
            pd.to_numeric(history.get("$open"), errors="coerce").gt(0)
            | pd.to_numeric(history.get("$close"), errors="coerce").gt(0)
        )
        factor = pd.to_numeric(history.get("$factor"), errors="coerce")
        source_available = history.get("factor_source_available")
        if source_available is None:
            source_available = history["factor_data_available"]
        source_available = source_available.fillna(False).astype(bool)
        observed = history.get(
            "factor_observed",
            source_available,
        ).fillna(False).astype(bool)
        missing = active_quote & (
            ~source_available
            | ~observed
            | factor.isna()
            | factor.le(0)
        )
        if missing.any():
            codes = sorted(
                set(
                    history.index.get_level_values("instrument")[
                        missing.to_numpy()
                    ].astype(str)
                )
            )
            preview = ", ".join(codes[:5])
            suffix = "…" if len(codes) > 5 else ""
            raise ValueError(
                f"{int(missing.sum())} 个有效行情行缺少复权因子"
                f"（{preview}{suffix}）；adjusted 信号/公司行动模式不能把缺失因子"
                "静默当作 1。请拉取并转换 adj_factor，或显式改用 raw + none"
            )

    def _get_trading_days(self) -> list[pd.Timestamp]:
        """交易日列表。"""
        if self._trading_days_cache is None:
            qf = self._get_history()
            self._trading_days_cache = sorted(
                qf.index.get_level_values("datetime").unique()
            )
            self._day_positions = {
                day: position
                for position, day in enumerate(self._trading_days_cache)
            }
        return self._trading_days_cache

    def _get_quote_at(self, code: str, day: pd.Timestamp) -> dict:
        """读某只股票某日行情。"""
        qf = self._get_history()
        try:
            row = qf.loc[(day, code)]
            return row.to_dict()
        except KeyError:
            return {}

    def _previous_trading_day(self, day: pd.Timestamp) -> pd.Timestamp | None:
        days = self._get_trading_days()
        idx = self._day_positions.get(day)
        if idx is None:
            return None
        return days[idx - 1] if idx > 0 else None

    @staticmethod
    def _valid_number(value) -> bool:
        if value is None:
            return False
        try:
            return bool(np.isfinite(float(value))) and float(value) > 0
        except (TypeError, ValueError):
            return False

    def _mark_price(self, code: str, day: pd.Timestamp) -> float:
        """返回收盘估值；临时停牌时沿用上一有效收盘价。"""
        row = self._get_quote_at(code, day)
        close = row.get("$close", np.nan)
        if self._valid_number(close):
            value = float(close)
            self._last_valid_close[code] = value
            self._last_valid_close_date[code] = day
            return value
        last_day = self._last_valid_close_date.get(code)
        if (
            last_day is not None
            and self.max_stale_mark_sessions is not None
            and day in self._day_positions
            and last_day in self._day_positions
        ):
            stale_sessions = self._day_positions[day] - self._day_positions[last_day]
            if stale_sessions > self.max_stale_mark_sessions:
                raise RuntimeError(
                    f"{code} 已连续 {stale_sessions} 个交易日没有有效收盘价；"
                    "无法继续按旧价格估值，请接入退市/停牌估值事件，或显式调高 "
                    "max_stale_mark_sessions"
                )
        return self._last_valid_close.get(code, 0.0)

    def _adjust_buy_quantity(self, code: str, quantity: int | float) -> int:
        """按证券板块约束买入申报数量。"""
        value = max(int(quantity), 0)
        board = get_board(code)
        if self.cost_cfg.enforce_board_lot_rules and board in ("STAR", "BSE"):
            minimum = 200 if board == "STAR" else 100
            return value if value >= minimum else 0
        return adjust_to_lot(value, self.cost_cfg)

    def _adjust_sell_quantity(
        self,
        code: str,
        quantity: int | float,
        current_shares: int | float,
    ) -> int:
        """按证券板块约束卖出数量，并允许一次性卖出全部零股。"""
        desired = min(max(int(quantity), 0), int(current_shares))
        if desired >= int(current_shares):
            return int(current_shares)
        board = get_board(code)
        if self.cost_cfg.enforce_board_lot_rules and board in ("STAR", "BSE"):
            minimum = 200 if board == "STAR" else 100
            return desired if desired >= minimum else 0
        rounded = adjust_to_lot(desired, self.cost_cfg)
        lot = self.cost_cfg.trade_unit
        odd_remainder = int(current_shares) % lot
        if odd_remainder and desired >= odd_remainder:
            # 沪深股票可把持仓中的全部零股单独卖出，或与若干整手合并申报。
            with_remainder = (
                (desired - odd_remainder) // lot
            ) * lot + odd_remainder
            rounded = max(rounded, with_remainder)
        return rounded

    def _buy_quantity_decrement(self, code: str) -> int:
        """现金试算回退步长；科创板和北交所均允许最低数量后逐股递增。"""
        if (
            self.cost_cfg.enforce_board_lot_rules
            and get_board(code) in ("STAR", "BSE")
        ):
            return 1
        return max(self.cost_cfg.trade_unit, 1)

    def _stamp_tax(self, day: pd.Timestamp) -> tuple[float, str]:
        if self.cost_cfg.stamp_tax_mode == "fixed":
            return (
                float(self.cost_cfg.stamp_tax_rate),
                str(self.cost_cfg.stamp_tax_side),
            )
        return get_stamp_tax(day.date())

    def _transfer_fee(self, day: pd.Timestamp) -> tuple[float, str]:
        if self.cost_cfg.transfer_fee_mode == "fixed":
            return (
                float(self.cost_cfg.transfer_fee_rate),
                str(self.cost_cfg.transfer_fee_side),
            )
        return get_transfer_fee(day.date())

    def _nav(self, day: pd.Timestamp | None = None) -> float:
        """当前净值 = 现金 + 按真实价格计量的持仓市值。"""
        day = day or self._current_day
        total = self.cash + self.corporate_action_receivable
        for code, shares in self.holdings.items():
            if shares > 0:
                total += shares * self._mark_price(code, day)
        return total

    def _reference_volume(self, code: str, day: pd.Timestamp) -> float | None:
        """取得开盘时可知的成交量参考，单位统一为股。"""
        mode = self.cost_cfg.volume_reference
        needs_volume = (
            self.cost_cfg.volume_participation > 0 or self.cost_cfg.impact_rate > 0
        )
        if not needs_volume or mode == "none":
            return None

        quote = self._get_quote_at(code, day)
        if mode == "open_auction":
            open_volume = quote.get("$open_volume", np.nan)
            if self._valid_number(open_volume):
                return float(open_volume) * self.cost_cfg.volume_unit_multiplier
            return 0.0
        if mode != "previous_day":
            raise ValueError(f"未知 volume_reference: {mode}")

        days = self._get_trading_days()
        position = self._day_positions.get(day)
        if position is None or position <= 0:
            return 0.0
        lookback = max(int(self.cost_cfg.volume_lookback_sessions), 1)
        for previous_day in reversed(days[max(0, position - lookback):position]):
            previous_quote = self._get_quote_at(code, previous_day)
            volume = previous_quote.get("$volume", np.nan)
            if self._valid_number(volume):
                return float(volume) * self.cost_cfg.volume_unit_multiplier
        return 0.0

    def _append_order_result(
        self,
        order: PendingOrder,
        *,
        dealt_shares: int,
        price: float,
        status: str,
        reason: str = "",
    ) -> None:
        self.orders.append(
            OrderRecord(
                submitted_date=order.submitted_date,
                date=order.execution_date,
                code=order.code,
                side=order.side,
                desired_shares=order.desired_shares,
                dealt_shares=dealt_shares,
                price=price,
                status=status,
                reason=reason,
            )
        )

    def _execute_buy(
        self,
        order: PendingOrder,
        cash_budget: float | None = None,
    ) -> None:
        quote = self._get_quote_at(order.code, order.execution_date)
        open_price = quote.get("$open", np.nan)
        if not self._valid_number(open_price):
            self._append_order_result(
                order, dealt_shares=0, price=np.nan,
                status="rejected", reason="missing_open",
            )
            return
        if quote.get("open_suspended", False):
            self._append_order_result(
                order, dealt_shares=0, price=float(open_price),
                status="rejected", reason="suspended",
            )
            return
        if quote.get("limit_buy", False):
            self._append_order_result(
                order, dealt_shares=0, price=float(open_price),
                status="rejected", reason="open_limit_up",
            )
            return

        exec_price = apply_slippage(float(open_price), "buy", self.cost_cfg)
        limit_up_price = quote.get("limit_up_price", np.nan)
        if self._valid_number(limit_up_price):
            exec_price = min(exec_price, float(limit_up_price))
        stamp_rate, stamp_side = self._stamp_tax(order.execution_date)
        transfer_rate, transfer_side = self._transfer_fee(order.execution_date)
        reference_volume = self._reference_volume(order.code, order.execution_date)
        if reference_volume == 0:
            self._append_order_result(
                order, dealt_shares=0, price=exec_price,
                status="rejected", reason="missing_causal_volume",
            )
            return

        actual = self._adjust_buy_quantity(order.code, order.desired_shares)
        reasons: list[str] = []
        if reference_volume is not None:
            capped = volume_capped_quantity(actual, reference_volume, self.cost_cfg)
            actual = self._adjust_buy_quantity(order.code, capped)
            if actual < order.desired_shares:
                reasons.append("volume_capped")

        available_cash = (
            self.cash
            if cash_budget is None
            else min(self.cash, max(float(cash_budget), 0.0))
        )
        max_qty = self._adjust_buy_quantity(
            order.code,
            int(available_cash / exec_price),
        )
        if max_qty < actual:
            actual = max_qty
            reasons.append(
                "cash_pro_rata" if cash_budget is not None else "cash_capped"
            )

        cost: dict = {}
        while actual > 0:
            participation = (
                actual / reference_volume
                if reference_volume is not None and reference_volume > 0
                else 0.0
            )
            cost = compute_buy_cost(
                exec_price,
                actual,
                self.cost_cfg,
                stamp_rate,
                stamp_side,
                participation,
                transfer_rate,
                transfer_side,
            )
            if cost["amount"] + cost["total"] <= available_cash + 1e-6:
                break
            decrement = self._buy_quantity_decrement(order.code)
            actual = self._adjust_buy_quantity(
                order.code,
                actual - decrement,
            )
            cash_reason = "cash_pro_rata" if cash_budget is not None else "cash_capped"
            if cash_reason not in reasons:
                reasons.append(cash_reason)

        if actual <= 0:
            self._append_order_result(
                order, dealt_shares=0, price=exec_price,
                status="rejected", reason="insufficient_cash_or_lot",
            )
            return

        self.cash -= cost["amount"] + cost["total"]
        self.holdings[order.code] = self.holdings.get(order.code, 0) + actual
        reason = ",".join(reasons)
        self.trades.append(
            TradeRecord(
                date=order.execution_date,
                code=order.code,
                side="buy",
                shares=actual,
                price=exec_price,
                amount=cost["amount"],
                commission=cost["commission"],
                stamp_tax=cost["stamp_tax"],
                transfer_fee=cost["transfer_fee"],
                impact_cost=cost["impact_cost"],
                total_cost=cost["total"],
                reason=reason,
            )
        )
        self._append_order_result(
            order,
            dealt_shares=actual,
            price=exec_price,
            status="filled" if actual == order.desired_shares else "partial",
            reason=reason,
        )

    def _execute_sell(self, order: PendingOrder) -> None:
        current = self.holdings.get(order.code, 0)
        if current <= 0:
            self._append_order_result(
                order, dealt_shares=0, price=np.nan,
                status="rejected", reason="no_position",
            )
            return

        quote = self._get_quote_at(order.code, order.execution_date)
        open_price = quote.get("$open", np.nan)
        if not self._valid_number(open_price):
            self._append_order_result(
                order, dealt_shares=0, price=np.nan,
                status="rejected", reason="missing_open",
            )
            return
        if quote.get("open_suspended", False):
            self._append_order_result(
                order, dealt_shares=0, price=float(open_price),
                status="rejected", reason="suspended",
            )
            return
        if quote.get("limit_sell", False):
            self._append_order_result(
                order, dealt_shares=0, price=float(open_price),
                status="rejected", reason="open_limit_down",
            )
            return

        exec_price = apply_slippage(float(open_price), "sell", self.cost_cfg)
        limit_down_price = quote.get("limit_down_price", np.nan)
        if self._valid_number(limit_down_price):
            exec_price = max(exec_price, float(limit_down_price))
        reference_volume = self._reference_volume(order.code, order.execution_date)
        if reference_volume == 0:
            self._append_order_result(
                order, dealt_shares=0, price=exec_price,
                status="rejected", reason="missing_causal_volume",
            )
            return

        desired = min(order.desired_shares, int(current))
        actual = desired
        reasons: list[str] = []
        if reference_volume is not None:
            actual = volume_capped_quantity(actual, reference_volume, self.cost_cfg)
            if actual < desired:
                reasons.append("volume_capped")

        actual = self._adjust_sell_quantity(order.code, actual, current)
        if actual <= 0:
            self._append_order_result(
                order, dealt_shares=0, price=exec_price,
                status="rejected", reason="below_trade_unit",
            )
            return

        stamp_rate, stamp_side = self._stamp_tax(order.execution_date)
        transfer_rate, transfer_side = self._transfer_fee(order.execution_date)
        participation = (
            actual / reference_volume
            if reference_volume is not None and reference_volume > 0
            else 0.0
        )
        cost = compute_sell_cost(
            exec_price,
            actual,
            self.cost_cfg,
            stamp_rate,
            stamp_side,
            participation,
            transfer_rate,
            transfer_side,
        )
        self.cash += cost["amount"] - cost["total"]
        self.holdings[order.code] = current - actual
        if self.holdings[order.code] < 1e-6:
            del self.holdings[order.code]

        reason = ",".join(reasons)
        self.trades.append(
            TradeRecord(
                date=order.execution_date,
                code=order.code,
                side="sell",
                shares=actual,
                price=exec_price,
                amount=cost["amount"],
                commission=cost["commission"],
                stamp_tax=cost["stamp_tax"],
                transfer_fee=cost["transfer_fee"],
                impact_cost=cost["impact_cost"],
                total_cost=cost["total"],
                reason=reason,
            )
        )
        self._append_order_result(
            order,
            dealt_shares=actual,
            price=exec_price,
            status="filled" if actual == order.desired_shares else "partial",
            reason=reason,
        )

    def _estimate_buy_requirement(self, order: PendingOrder) -> float:
        """估算订单在不受现金约束时的最大所需现金，用于买单同比例分配。"""
        _, required_cash = self._preview_buy_spend(order, cash_budget=None)
        return required_cash

    def _preview_buy_spend(
        self,
        order: PendingOrder,
        cash_budget: float | None,
    ) -> tuple[int, float]:
        """在不改变账户状态的情况下，预估给定预算可成交的数量和总支出。"""
        quote = self._get_quote_at(order.code, order.execution_date)
        open_price = quote.get("$open", np.nan)
        if (
            not self._valid_number(open_price)
            or bool(quote.get("open_suspended", False))
            or bool(quote.get("limit_buy", False))
        ):
            return 0, 0.0

        exec_price = apply_slippage(float(open_price), "buy", self.cost_cfg)
        limit_up_price = quote.get("limit_up_price", np.nan)
        if self._valid_number(limit_up_price):
            exec_price = min(exec_price, float(limit_up_price))

        reference_volume = self._reference_volume(order.code, order.execution_date)
        if reference_volume == 0:
            return 0, 0.0
        quantity = self._adjust_buy_quantity(order.code, order.desired_shares)
        if reference_volume is not None:
            quantity = self._adjust_buy_quantity(
                order.code,
                volume_capped_quantity(quantity, reference_volume, self.cost_cfg),
            )
        if quantity <= 0:
            return 0, 0.0

        available_cash = np.inf if cash_budget is None else max(float(cash_budget), 0.0)
        if np.isfinite(available_cash):
            quantity = min(
                quantity,
                self._adjust_buy_quantity(
                    order.code,
                    int(available_cash / exec_price),
                ),
            )

        stamp_rate, stamp_side = self._stamp_tax(order.execution_date)
        transfer_rate, transfer_side = self._transfer_fee(order.execution_date)
        while quantity > 0:
            participation = (
                quantity / reference_volume
                if reference_volume is not None and reference_volume > 0
                else 0.0
            )
            cost = compute_buy_cost(
                exec_price,
                quantity,
                self.cost_cfg,
                stamp_rate,
                stamp_side,
                participation,
                transfer_rate,
                transfer_side,
            )
            total_spend = float(cost["amount"] + cost["total"])
            if total_spend <= available_cash + 1e-6:
                return quantity, total_spend
            decrement = self._buy_quantity_decrement(order.code)
            quantity = self._adjust_buy_quantity(order.code, quantity - decrement)
        return 0, 0.0

    def _allocate_buy_budgets(
        self,
        buys: list[PendingOrder],
    ) -> dict[int, float]:
        """按目标需求分配现金，并把整手取整后的闲置现金重新分配。"""
        requirements = {
            id(order): self._estimate_buy_requirement(order)
            for order in buys
        }
        total_requirement = sum(requirements.values())
        if total_requirement <= self.cash + 1e-6:
            return {}

        budgets = {
            id(order): self.cash * requirements[id(order)] / total_requirement
            for order in buys
            if requirements[id(order)] > 0
        }
        allocated: dict[int, float] = {}
        for order in buys:
            order_id = id(order)
            _, spend = self._preview_buy_spend(
                order,
                cash_budget=budgets.get(order_id, 0.0),
            )
            allocated[order_id] = spend

        # 连续比例预算经过整手/最低申报数量取整后会留下现金。优先补给当前
        # 完成比例最低的订单；证券代码仅作为稳定的最终并列规则，结果不再
        # 依赖策略 dict 的插入顺序。
        remaining = max(self.cash - sum(allocated.values()), 0.0)
        while remaining > 1e-6:
            candidates = sorted(
                (
                    order
                    for order in buys
                    if requirements[id(order)] > allocated.get(id(order), 0.0) + 1e-6
                ),
                key=lambda order: (
                    allocated.get(id(order), 0.0) / requirements[id(order)],
                    order.code,
                ),
            )
            progressed = False
            for order in candidates:
                order_id = id(order)
                current_spend = allocated.get(order_id, 0.0)
                _, expanded_spend = self._preview_buy_spend(
                    order,
                    cash_budget=current_spend + remaining,
                )
                if expanded_spend > current_spend + 1e-6:
                    allocated[order_id] = expanded_spend
                    remaining -= expanded_spend - current_spend
                    progressed = True
                    break
            if not progressed:
                break
        return allocated

    def _execute_pending_orders(self, day: pd.Timestamp) -> None:
        pending = self._pending_orders.pop(day, [])
        sells = sorted(
            (order for order in pending if order.side == "sell"),
            key=lambda order: order.code,
        )
        buys = sorted(
            (order for order in pending if order.side == "buy"),
            key=lambda order: order.code,
        )
        for order in sells:
            self._execute_sell(order)

        # 隔夜跳空后所有目标买单可能合计超过现金。同比例分配后还要重分配
        # 整手取整留下的余额，否则可能出现明明买得起一手却全部拒单。
        budgets = self._allocate_buy_budgets(buys)
        for order in buys:
            self._execute_buy(order, cash_budget=budgets.get(id(order)))

    def _apply_corporate_actions(self, day: pd.Timestamp) -> None:
        """用前收盘与复权因子变化给隔夜持仓记现金等价调整。

        优先使用 ``上一有效收盘 - 当日除权口径前收``。该差额在开盘前已知，
        也能过滤 adj_factor 四位小数修订造成、但前收未变化的伪事件。旧数据若
        没有可靠前收，仅对显著因子变化使用因子比回退。

        该模式不能区分现金分红、送转和配股；接入逐事件权益分派数据后应替换
        为精确的现金/股数登记。
        """
        if self.corporate_action_mode == "none" or not self.holdings:
            return
        previous_day = self._previous_trading_day(day)
        if previous_day is None:
            return

        for code, shares in list(self.holdings.items()):
            if shares <= 0:
                continue
            previous_quote = self._get_quote_at(code, previous_day)
            current_quote = self._get_quote_at(code, day)
            previous_factor = previous_quote.get("$factor", np.nan)
            current_factor = current_quote.get("$factor", np.nan)
            if not self._valid_number(previous_factor) or not self._valid_number(current_factor):
                continue
            ratio = float(current_factor) / float(previous_factor)
            factor_change = ratio - 1.0
            if abs(factor_change) <= 1e-7:
                continue

            previous_close = previous_quote.get("$close", np.nan)
            if not self._valid_number(previous_close):
                previous_close = self._last_valid_close.get(code, np.nan)
            current_pre_close = current_quote.get("$pre_close", np.nan)

            derivation = ""
            cash_per_share = np.nan
            has_reliable_pre_close = (
                self._valid_number(previous_close)
                and self._valid_number(current_pre_close)
            )
            if has_reliable_pre_close:
                implied_adjustment = float(previous_close) - float(current_pre_close)
                # 半个价格档位以上才视为真实的除权差异。
                if abs(implied_adjustment) >= 0.005 - 1e-12:
                    cash_per_share = implied_adjustment
                    derivation = "pre_close_adjustment"
                else:
                    # 官方前收明确没有除权价差时，因子变化只是数据修订，不能再
                    # 用因子比例伪造一笔现金流。
                    continue

            if not np.isfinite(cash_per_share):
                # 没有可靠前收时才使用低置信度回退；0.1% 以下的变化通常是
                # 四位小数 adj_factor 的数据修订，不应伪造现金流。
                if abs(factor_change) < 0.001:
                    continue
                if self._valid_number(current_pre_close):
                    cash_per_share = float(current_pre_close) * factor_change
                elif self._valid_number(previous_close):
                    cash_per_share = float(previous_close) * (1.0 - 1.0 / ratio)
                else:
                    continue
                derivation = "factor_ratio_fallback"

            cash_adjustment = float(shares) * float(cash_per_share)
            if not np.isfinite(cash_adjustment):
                continue
            if self.corporate_action_mode == "strict":
                raise RuntimeError(
                    f"{day.strftime('%Y-%m-%d')} {code} 检测到公司行动，但当前只有复权因子，"
                    "无法区分现金分红、送转和配股；请接入逐事件权益分派数据，"
                    "或显式选择 factor_receivable 近似"
                )

            # 缺少逐事件派息日时，不能假设除息日开盘前现金已经到账。将近似
            # 权益记为不可交易应收项，保留 NAV，但不让它为买单融资。
            self.corporate_action_receivable += cash_adjustment
            self.corporate_actions.append(
                CorporateActionRecord(
                    date=day,
                    code=code,
                    shares=float(shares),
                    previous_factor=float(previous_factor),
                    current_factor=float(current_factor),
                    cash_adjustment=0.0,
                    mode=self.corporate_action_mode,
                    previous_close=(
                        float(previous_close)
                        if self._valid_number(previous_close)
                        else np.nan
                    ),
                    current_pre_close=(
                        float(current_pre_close)
                        if self._valid_number(current_pre_close)
                        else np.nan
                    ),
                    derivation=derivation,
                    receivable_adjustment=cash_adjustment,
                )
            )

    def _day_record(self, day: pd.Timestamp) -> None:
        """在开盘订单处理完毕后记录当日收盘状态。"""
        nav = self._nav(day)
        corporate_action_cash = sum(
            event.cash_adjustment
            for event in self.corporate_actions
            if event.date == day
        )
        corporate_action_receivable_change = sum(
            event.receivable_adjustment
            for event in self.corporate_actions
            if event.date == day
        )
        self.daily_records.append({
            "date": day,
            "cash": self.cash,
            "nav": nav,
            "position_value": nav - self.cash - self.corporate_action_receivable,
            "n_holdings": len([s for s in self.holdings.values() if s > 0]),
            "corporate_action_cash": corporate_action_cash,
            "corporate_action_receivable_change": corporate_action_receivable_change,
            "corporate_action_receivable": self.corporate_action_receivable,
        })
        # 持仓快照
        snap = {
            "date": day,
            "cash": self.cash,
            "corporate_action_receivable": self.corporate_action_receivable,
            "nav": nav,
        }
        for code, shares in self.holdings.items():
            if shares <= 0:
                continue
            close = self._mark_price(code, day)
            snap[f"shares_{code}"] = shares
            snap[f"value_{code}"] = shares * close
        self.holdings_records.append(snap)

    def _get_strategy_history(self) -> pd.DataFrame:
        if self._strategy_history is None:
            history = self._get_history().copy()
            if self.use_adjusted_signal_prices:
                for field in ("open", "high", "low", "close", "pre_close"):
                    adjusted = f"$adj_{field}"
                    raw = f"${field}"
                    if adjusted in history.columns and raw in history.columns:
                        history[f"$raw_{field}"] = history[raw]
                        history[raw] = history[adjusted]
            self._strategy_history = history
        return self._strategy_history

    def _build_history_slice(self, day: pd.Timestamp) -> pd.DataFrame:
        """构造到 day 为止的历史行情（用于策略）。"""
        qf = self._get_strategy_history()
        return qf[qf.index.get_level_values("datetime") <= day]

    def _validate_target_weights(self, target) -> dict[str, float]:
        if not isinstance(target, dict):
            raise TypeError(f"策略目标必须是 dict，实际为 {type(target).__name__}")
        validated: dict[str, float] = {}
        known_codes = set(
            self._get_history().index.get_level_values("instrument").astype(str)
        )
        for code, weight in target.items():
            if not isinstance(code, str):
                raise TypeError(f"证券代码必须是 str，实际为 {type(code).__name__}")
            if code not in known_codes:
                raise ValueError(f"策略返回了行情池之外的证券代码: {code}")
            if not isinstance(weight, Real) or not np.isfinite(weight):
                raise ValueError(f"{code} 的权重不是有限数值: {weight!r}")
            value = float(weight)
            if value < 0 or value > 1:
                raise ValueError(f"{code} 的权重超出 [0, 1]: {value}")
            validated[code] = value
        total = sum(validated.values())
        if total > 1.0 + 1e-8:
            raise ValueError(f"目标权重之和超过 1.0: {total:.8f}")
        return validated

    def _queue_rebalance(
        self,
        signal_day: pd.Timestamp,
        execution_day: pd.Timestamp,
        target_w: dict[str, float],
    ) -> None:
        nav = self._nav(signal_day)
        desired: dict[str, int] = {}
        for code, weight in target_w.items():
            if weight <= 0:
                desired[code] = 0
                continue
            mark = self._mark_price(code, signal_day)
            if mark <= 0:
                continue
            target_value = nav * weight
            desired[code] = self._adjust_buy_quantity(
                code,
                int(target_value / mark),
            )

        for code, current_shares in list(self.holdings.items()):
            if current_shares <= 0:
                continue
            target_shares = desired.get(code, 0)
            if target_shares < current_shares:
                self._pending_orders[execution_day].append(
                    PendingOrder(
                        submitted_date=signal_day,
                        execution_date=execution_day,
                        code=code,
                        side="sell",
                        desired_shares=int(current_shares - target_shares),
                    )
                )

        for code, target_shares in desired.items():
            if target_shares <= 0:
                continue
            current_shares = self.holdings.get(code, 0)
            if target_shares > current_shares:
                self._pending_orders[execution_day].append(
                    PendingOrder(
                        submitted_date=signal_day,
                        execution_date=execution_day,
                        code=code,
                        side="buy",
                        desired_shares=int(target_shares - current_shares),
                    )
                )

    def run(self) -> BacktestResult:
        """运行回测。"""
        if self._has_run:
            raise RuntimeError("同一个 DailyBacktestRunner 实例不能重复运行")
        self._has_run = True
        self._validate_factor_data()
        days = self._get_trading_days()
        days = [d for d in days if self.start_date <= d <= self.end_date]
        logger.info(f"回测区间: {self.start_date} ~ {self.end_date}, 共 {len(days)} 个交易日")

        if not days:
            return self._make_result()

        for i, day in enumerate(days):
            self._current_day = day
            # 1. 公司行为属于隔夜持仓，必须先于当日开盘新订单处理。
            self._apply_corporate_actions(day)
            # 2. 执行昨日收盘后产生的订单；此时只读取开盘可知信息。
            self._execute_pending_orders(day)
            # 3. 当日收盘估值。
            self._day_record(day)

            # 最后一天没有 T+1 可成交，跳过订单提交
            if i == len(days) - 1:
                continue

            # 4. 收盘后用截至当日的数据生成下一交易日订单。
            history = self._build_history_slice(day)
            target_w = self.strategy.generate_target(
                trade_date=day, current_holdings=dict(self.holdings),
                history=history, cash=self.cash,
            )
            if self.strict_target_validation:
                target_w = self._validate_target_weights(target_w)
            self._queue_rebalance(day, days[i + 1], target_w)

        return self._make_result()

    def _make_result(self) -> BacktestResult:
        """汇总结果。"""
        daily = pd.DataFrame(self.daily_records).set_index("date") if self.daily_records else pd.DataFrame()

        if daily.empty:
            return BacktestResult(
                init_cash=self.init_cash, final_value=self.cash,
                total_return=0, annual_return=0, max_drawdown=0, sharpe=0,
                n_trades=0, n_buy=0, n_sell=0,
                total_commission=0, total_stamp_tax=0, total_transfer_fee=0,
                total_impact_cost=0, total_corporate_action_cash=0,
                total_corporate_action_receivable=0,
                n_days=0, start_date=self.start_date, end_date=self.end_date,
            )

        nav_series = daily["nav"]
        # 与 HTML/评价层使用同一套年化、无风险利率和交易日口径。
        from src.evaluation.metrics import compute_metrics

        metrics = compute_metrics(nav_series, trades=self.trades)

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
            total_return=metrics.total_return,
            annual_return=metrics.annual_return,
            max_drawdown=metrics.max_drawdown,
            sharpe=metrics.sharpe,
            n_trades=len(self.trades),
            n_buy=n_buy,
            n_sell=n_sell,
            total_commission=sum(t.commission for t in self.trades),
            total_stamp_tax=sum(t.stamp_tax for t in self.trades),
            total_transfer_fee=sum(t.transfer_fee for t in self.trades),
            total_impact_cost=sum(t.impact_cost for t in self.trades),
            total_corporate_action_cash=sum(
                event.cash_adjustment for event in self.corporate_actions
            ),
            total_corporate_action_receivable=sum(
                event.receivable_adjustment for event in self.corporate_actions
            ),
            n_days=len(daily),
            start_date=nav_series.index[0],
            end_date=nav_series.index[-1],
            daily=daily,
            holdings=holdings_list,
            trades=self.trades,
            orders=self.orders,
            corporate_actions=self.corporate_actions,
        )
