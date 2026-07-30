"""双均线策略（baseline）。

信号：
- 短期均线上穿长期均线 → 买入
- 短期均线下穿长期均线 → 卖出

权重：均匀分配（最多 N 只，每只等权）
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.runner import Strategy


class DoubleMAStrategy(Strategy):
    """双均线策略。

    Args:
        short_window: 短期均线周期
        long_window: 长期均线周期
        top_n: 最多持有 N 只（按信号强度排序）
        weight_per_stock: 每只权重（默认等分）
    """

    def __init__(
        self,
        short_window: int = 5,
        long_window: int = 20,
        top_n: int = 5,
        weight_per_stock: Optional[float] = None,
    ) -> None:
        self.short_window = short_window
        self.long_window = long_window
        self.top_n = top_n
        self.weight_per_stock = weight_per_stock or (1.0 / top_n)

    def generate_target(
        self,
        trade_date: pd.Timestamp,
        current_holdings: dict[str, float],
        history: pd.DataFrame,
        cash: float,
    ) -> dict[str, float]:
        """生成目标权重。"""
        # history: MultiIndex (datetime, instrument)
        if history.empty:
            return {}
        closes = history["$close"].unstack(level="instrument")
        if closes.shape[1] == 0:
            return {}
        # 计算均线
        ma_short = closes.rolling(self.short_window).mean()
        ma_long = closes.rolling(self.long_window).mean()
        # 最新一天信号
        if len(ma_short) < 2 or len(ma_long) < 2:
            return {}
        # 当日 ma_short > ma_long 即"金叉"
        last_short = ma_short.iloc[-1]
        last_long = ma_long.iloc[-1]
        prev_short = ma_short.iloc[-2]
        prev_long = ma_long.iloc[-2]
        # 选 top_n：今天金叉的（last_short > last_long）按强度排序
        diff = (last_short - last_long) / last_long
        # 选今天金叉 + 昨天还没有金叉（避免重复触发）
        cross_up = (last_short > last_long) & (prev_short <= prev_long)
        # 或者持续在上的也算（按强度排）
        signal = diff.where(last_short > last_long, -diff)
        # 选 top_n
        valid = signal[last_short > last_long].dropna()
        if valid.empty:
            return {}
        top = valid.sort_values(ascending=False).head(self.top_n)
        codes = top.index.tolist()
        return {c: self.weight_per_stock for c in codes}
