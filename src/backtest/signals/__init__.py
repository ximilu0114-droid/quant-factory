"""信号适配器：把 AI 产出的 3 种形态包装成 Strategy。

1. expr_signal: Alpha 表达式（Qlib 算子字符串）
2. func_signal: Python 因子函数
3. class_signal: 完整策略类（直接是 Strategy）
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.runner import Strategy


# ============= 1. Alpha 表达式 -> Strategy =============

def _eval_qlib_expression(expr: str, history: pd.DataFrame) -> pd.Series:
    """用 Qlib 算子计算 Alpha 表达式。

    history: MultiIndex (datetime, instrument)
    返回: pd.Series, 同样的 MultiIndex, 值是因子值
    """
    # 把 $field 映射到 history 的列
    # 简单实现：用 qlib.data 算子（不走 D.features）
    from qlib.data.dataset.handler import DataHandlerLP  # noqa: F401
    # 实际我们直接用 pandas 模拟常见算子
    # 因为 Qlib 的算子是类，我们直接用 lambda 实现最常用的
    closes = history["$close"].unstack(level="instrument")
    opens = history["$open"].unstack(level="instrument")
    highs = history["$high"].unstack(level="instrument")
    lows = history["$low"].unstack(level="instrument")
    volumes = history["$volume"].unstack(level="instrument")
    amounts = history["$amount"].unstack(level="instrument")
    changes = history["$change"].unstack(level="instrument")
    factors = history["$factor"].unstack(level="instrument")
    turnover_rates = history["$turnover_rate"].unstack(level="instrument")
    pes = history["$pe"].unstack(level="instrument")
    pbs = history["$pb"].unstack(level="instrument")

    # 算子命名空间（lambda 形式）
    Ref = lambda x, n: x.shift(n)
    Mean = lambda x, n: x.rolling(n).mean()
    Std = lambda x, n: x.rolling(n).std()
    Sum = lambda x, n: x.rolling(n).sum()
    Max = lambda x, n: x.rolling(n).max()
    Min = lambda x, n: x.rolling(n).min()
    Delta = lambda x, n: x - x.shift(n)
    Corr = lambda x, y, n: x.rolling(n).corr(y)
    Cov = lambda x, y, n: x.rolling(n).cov(y)
    Rank = lambda x: x.rank(axis=1, pct=True)
    Quantile = lambda x, n: x.rolling(n).quantile(0.5)
    Abs = lambda x: x.abs()
    Log = lambda x: np.log(x)
    Sign = lambda x: np.sign(x)
    Greater = lambda x, y: (x > y).astype(float)
    Less = lambda x, y: (x < y).astype(float)
    Eq = lambda x, y: (x == y).astype(float)
    And = lambda x, y: ((x > 0) & (y > 0)).astype(float)
    Or = lambda x, y: ((x > 0) | (y > 0)).astype(float)
    Not = lambda x: (x <= 0).astype(float)
    Where = lambda c, x, y: np.where(c > 0, x, y)
    If = Where  # alias
    # 复合算子
    def signed_power(x, e):
        return np.sign(x) * (np.abs(x) ** e)
    SignedPower = signed_power

    # 评估
    val = eval(expr, {
        "__builtins__": {},
        "np": np,
    }, {
        "$open": opens, "$high": highs, "$low": lows, "$close": closes,
        "$volume": volumes, "$amount": amounts, "$change": changes,
        "$factor": factors, "$turnover_rate": turnover_rates, "$pe": pes, "$pb": pbs,
        "Ref": Ref, "Mean": Mean, "Std": Std, "Sum": Sum,
        "Max": Max, "Min": Min, "Delta": Delta, "Corr": Corr, "Cov": Cov,
        "Rank": Rank, "Quantile": Quantile, "Abs": Abs, "Log": Log, "Sign": Sign,
        "Greater": Greater, "Less": Less, "Eq": Eq,
        "And": And, "Or": Or, "Not": Not, "Where": Where, "If": If,
        "SignedPower": SignedPower,
    })
    # 转回 MultiIndex Series
    val = val.stack().rename("signal")
    val.index.names = ["datetime", "instrument"]
    return val


class ExprStrategy(Strategy):
    """把 Alpha 表达式包装成 Strategy。"""

    def __init__(self, expression: str, top_n: int = 5, weight_per_stock: float | None = None):
        self.expression = expression
        self.top_n = top_n
        self.weight_per_stock = weight_per_stock or (1.0 / top_n)

    def generate_target(
        self, trade_date, current_holdings, history, cash,
    ) -> dict[str, float]:
        try:
            sig = _eval_qlib_expression(self.expression, history)
        except Exception as e:
            return {}
        # 取最新一天
        last_day = sig.index.get_level_values("datetime").max()
        today = sig.xs(last_day, level="datetime").dropna().sort_values(ascending=False)
        if today.empty:
            return {}
        # TopN
        top = today.head(self.top_n)
        return {code: self.weight_per_stock for code in top.index}


# ============= 2. Python 因子函数 -> Strategy =============

class FuncStrategy(Strategy):
    """把 Python 因子函数包装成 Strategy。"""

    def __init__(self, factor_func: Callable, top_n: int = 5, weight_per_stock: float | None = None):
        self.factor_func = factor_func
        self.top_n = top_n
        self.weight_per_stock = weight_per_stock or (1.0 / top_n)

    def generate_target(
        self, trade_date, current_holdings, history, cash,
    ) -> dict[str, float]:
        try:
            sig = self.factor_func(history)
        except Exception as e:
            return {}
        if not isinstance(sig, pd.Series):
            return {}
        # 取最新一天
        if not isinstance(sig.index, pd.MultiIndex):
            return {}
        last_day = sig.index.get_level_values("datetime").max()
        today = sig.xs(last_day, level="datetime").dropna().sort_values(ascending=False)
        if today.empty:
            return {}
        top = today.head(self.top_n)
        return {code: self.weight_per_stock for code in top.index}


# ============= 3. 完整类 -> 直接是 Strategy =============

class ClassStrategy(Strategy):
    """把用户写的完整策略类包装。"""

    def __init__(self, instance):
        self.instance = instance

    def generate_target(
        self, trade_date, current_holdings, history, cash,
    ) -> dict[str, float]:
        try:
            return self.instance.generate_target(
                trade_date=trade_date,
                current_holdings=current_holdings,
                history=history,
                cash=cash,
            )
        except Exception as e:
            return {}
