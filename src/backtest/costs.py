"""A 股交易成本与数量限制。

包含：
- 佣金（按券商，默认万 1.5，最低 5 元）
- 印花税（卖出千 1，2008-09-19 起单向）
- 过户费（万 0.1，双边）
- 滑点
- 冲击成本（基于成交量）
- 数量：100 股整数手

按日期分阶段配置（印花税历史上多次调整）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Callable


@dataclass
class CostConfig:
    """交易成本配置。

    所有费率都是小数（0.001 = 千 1 = 0.1%）。
    """
    # 佣金：万 1.5，双边，最低 5 元
    commission_rate: float = 0.00015
    commission_min: float = 5.0
    commission_side: str = "both"  # both / sell_only

    # 印花税：千 1，卖出
    stamp_tax_rate: float = 0.001
    stamp_tax_side: str = "sell"

    # 过户费：万 0.1，双边
    transfer_fee_rate: float = 0.00001
    transfer_fee_side: str = "both"

    # 滑点：默认 0.1%
    slippage_rate: float = 0.001

    # 冲击成本：基于成交量的比例（默认 0）
    impact_rate: float = 0.0

    # 数量：100 股整数手
    trade_unit: int = 100

    # 参与率上限：单只股票每日买入量占当日成交量比例
    volume_participation: float = 0.10  # 10%


# 印花税历史（按日期分阶段）
# 来源：财政部公告
STAMP_TAX_HISTORY = [
    # (start_date, rate, side)
    (date(1990, 1, 1), 0.006, "both"),     # 1990-2001: 千 6 双向
    (date(2001, 11, 16), 0.004, "both"),   # 2001-11-16: 千 4 双向
    (date(2005, 1, 24), 0.002, "both"),    # 2005-01-24: 千 2 双向
    (date(2007, 5, 30), 0.003, "both"),    # 2007-05-30: 千 3 双向
    (date(2008, 4, 24), 0.001, "both"),    # 2008-04-24: 千 1 双向
    (date(2008, 9, 19), 0.001, "sell"),    # 2008-09-19: 千 1 仅卖出
    (date(2023, 8, 28), 0.0005, "sell"),   # 2023-08-28: 千 0.5 仅卖出（减半）
]


def get_stamp_tax(trade_date: date) -> tuple[float, str]:
    """根据日期获取适用的印花税。"""
    applicable = [(d, r, s) for d, r, s in STAMP_TAX_HISTORY if d <= trade_date]
    if not applicable:
        return 0.0, "none"
    return applicable[-1][1], applicable[-1][2]


def compute_buy_cost(
    price: float,
    quantity: int,
    cfg: CostConfig,
    stamp_tax_rate: float = 0.0,
) -> dict:
    """计算买入成本。

    Returns:
        dict 含 commission, stamp_tax, transfer_fee, total
    """
    amount = price * quantity
    # 佣金
    commission = max(amount * cfg.commission_rate, cfg.commission_min)
    # 印花税
    stamp = amount * stamp_tax_rate if cfg.stamp_tax_side in ("buy", "both") else 0.0
    # 过户费
    transfer = amount * cfg.transfer_fee_rate if cfg.transfer_fee_side in ("buy", "both") else 0.0
    return {
        "amount": amount,
        "commission": commission,
        "stamp_tax": stamp,
        "transfer_fee": transfer,
        "total": commission + stamp + transfer,
    }


def compute_sell_cost(
    price: float,
    quantity: int,
    cfg: CostConfig,
    stamp_tax_rate: float = 0.0,
) -> dict:
    """计算卖出成本。"""
    amount = price * quantity
    commission = max(amount * cfg.commission_rate, cfg.commission_min)
    stamp = amount * stamp_tax_rate if cfg.stamp_tax_side in ("sell", "both") else 0.0
    transfer = amount * cfg.transfer_fee_rate if cfg.transfer_fee_side in ("sell", "both") else 0.0
    return {
        "amount": amount,
        "commission": commission,
        "stamp_tax": stamp,
        "transfer_fee": transfer,
        "total": commission + stamp + transfer,
    }


def apply_slippage(price: float, side: str, cfg: CostConfig) -> float:
    """应用滑点。

    side: 'buy' (买入价上浮) / 'sell' (卖出入价下调)
    """
    if side == "buy":
        return price * (1 + cfg.slippage_rate)
    elif side == "sell":
        return price * (1 - cfg.slippage_rate)
    return price


def adjust_to_lot(quantity: int, cfg: CostConfig) -> int:
    """调整为 100 整数手（向下取整）。"""
    if cfg.trade_unit <= 1:
        return quantity
    return (quantity // cfg.trade_unit) * cfg.trade_unit


def max_buy_quantity(
    cash: float,
    price: float,
    cfg: CostConfig,
    stamp_tax_rate: float = 0.0,
) -> int:
    """根据可用现金计算最大可买数量（向下取整到 trade_unit）。"""
    if price <= 0:
        return 0
    # 含成本反推：commission + transfer + amount = cash
    # amount + amount*rate = cash
    rate_total = cfg.commission_rate + cfg.transfer_fee_rate
    if stamp_tax_rate > 0 and cfg.stamp_tax_side in ("buy", "both"):
        rate_total += stamp_tax_rate
    # amount = (cash - commission_min) / (1 + rate) 但要满足最低佣金
    # 简化：amount ≈ cash / (1 + rate)
    max_amount = cash / (1 + rate_total)
    qty = int(max_amount / price)
    return adjust_to_lot(qty, cfg)


def volume_capped_quantity(
    desired_qty: int,
    day_volume: float,
    cfg: CostConfig,
) -> int:
    """按成交量参与率上限截断可买/可卖数量。

    day_volume 是当日成交量（股）。
    """
    if day_volume <= 0 or cfg.volume_participation <= 0:
        return desired_qty
    cap = int(day_volume * cfg.volume_participation)
    return min(desired_qty, cap)
