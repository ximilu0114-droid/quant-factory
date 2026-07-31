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

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP


_VALID_COST_SIDES = {"both", "buy", "buy_only", "sell", "sell_only", "none"}


def _side_applies(configured_side: str, trade_side: str) -> bool:
    """判断费用方向，兼容既有的 ``*_only`` 写法。"""
    normalized = str(configured_side).lower()
    return normalized == "both" or normalized in (trade_side, f"{trade_side}_only")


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

    # 参与率上限：单只股票单次成交量占参考成交量比例
    volume_participation: float = 0.10  # 10%
    impact_exponent: float = 1.0
    # 日线开盘撮合默认只能使用上一交易日成交量，避免读取当日收盘后才知道的全日量。
    # 若行情提供开盘竞价量，Runner 会优先使用该字段。
    volume_reference: str = "previous_day"
    # Tushare daily.vol 的单位是手；若接入以“股”为单位的数据源可设为 1。
    volume_unit_multiplier: float = 100.0
    # 科创板买入最少 200 股，超过后可按 1 股递增；其他板块沿用 trade_unit。
    enforce_board_lot_rules: bool = True
    # historical=使用内置分段税率；fixed=使用 stamp_tax_rate/stamp_tax_side。
    stamp_tax_mode: str = "historical"
    # 上一日停牌/缺量时，最多向前寻找多少个交易日的最近有效成交量。
    volume_lookback_sessions: int = 20
    # historical=使用 2015-08-01 起的统一过户费；fixed=固定情景费率。
    transfer_fee_mode: str = "historical"
    # A 股股票最小报价单位。
    price_tick: float = 0.01

    def __post_init__(self) -> None:
        for field_name in (
            "commission_side",
            "stamp_tax_side",
            "transfer_fee_side",
        ):
            value = str(getattr(self, field_name)).lower()
            if value not in _VALID_COST_SIDES:
                raise ValueError(
                    f"{field_name} 必须是 {_VALID_COST_SIDES} 之一，实际为 {value!r}"
                )
            setattr(self, field_name, value)

        for field_name in (
            "commission_rate",
            "commission_min",
            "stamp_tax_rate",
            "transfer_fee_rate",
            "slippage_rate",
            "impact_rate",
        ):
            value = float(getattr(self, field_name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field_name} 必须是有限非负数，实际为 {value!r}")
            setattr(self, field_name, value)
        if self.slippage_rate >= 1:
            raise ValueError("slippage_rate 必须小于 1")

        participation = float(self.volume_participation)
        if not math.isfinite(participation) or not 0 <= participation <= 1:
            raise ValueError("volume_participation 必须位于 [0, 1]")
        self.volume_participation = participation

        exponent = float(self.impact_exponent)
        if not math.isfinite(exponent) or exponent <= 0:
            raise ValueError("impact_exponent 必须是有限正数")
        self.impact_exponent = exponent

        multiplier = float(self.volume_unit_multiplier)
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("volume_unit_multiplier 必须是有限正数")
        self.volume_unit_multiplier = multiplier

        price_tick = float(self.price_tick)
        if not math.isfinite(price_tick) or price_tick <= 0:
            raise ValueError("price_tick 必须是有限正数")
        self.price_tick = price_tick

        for field_name in ("trade_unit", "volume_lookback_sessions"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or int(value) != value or int(value) <= 0:
                raise ValueError(f"{field_name} 必须是正整数")
            setattr(self, field_name, int(value))

        if self.volume_reference not in ("previous_day", "open_auction", "none"):
            raise ValueError(f"未知 volume_reference: {self.volume_reference}")
        if self.stamp_tax_mode not in ("historical", "fixed"):
            raise ValueError(f"未知 stamp_tax_mode: {self.stamp_tax_mode}")
        if self.transfer_fee_mode not in ("historical", "fixed"):
            raise ValueError(f"未知 transfer_fee_mode: {self.transfer_fee_mode}")


# 印花税历史（按日期分阶段）。
# 2001-11-16 以前沪深市场曾存在不同起征日/方向，当前按日期而不按市场的
# 接口无法无损表达，因此 historical 模式明确拒绝更早日期，避免静默套错。
STAMP_TAX_SUPPORTED_FROM = date(2001, 11, 16)
STAMP_TAX_HISTORY = [
    # (start_date, rate, side)
    (date(2001, 11, 16), 0.002, "both"),   # 双方分别千 2
    (date(2005, 1, 24), 0.001, "both"),    # 双方分别千 1
    (date(2007, 5, 30), 0.003, "both"),    # 2007-05-30: 千 3 双向
    (date(2008, 4, 24), 0.001, "both"),    # 2008-04-24: 千 1 双向
    (date(2008, 9, 19), 0.001, "sell"),    # 2008-09-19: 千 1 仅卖出
    (date(2023, 8, 28), 0.0005, "sell"),   # 2023-08-28: 千 0.5 仅卖出（减半）
]

# 2015 年统一沪深过户费前，两市口径不同，当前仅按日期的接口无法准确表达。
TRANSFER_FEE_SUPPORTED_FROM = date(2015, 8, 1)
TRANSFER_FEE_HISTORY = [
    (date(2015, 8, 1), 0.00002, "both"),   # 成交金额 0.02‰，双边
    (date(2022, 4, 29), 0.00001, "both"),  # 成交金额 0.01‰，双边
]


def get_stamp_tax(trade_date: date) -> tuple[float, str]:
    """根据日期获取适用的印花税。"""
    if trade_date < STAMP_TAX_SUPPORTED_FROM:
        raise ValueError(
            "historical 印花税目前仅可靠支持 2001-11-16 及以后；"
            "更早回测请补充交易所/方向规则，或显式使用 fixed 模式"
        )
    applicable = [(d, r, s) for d, r, s in STAMP_TAX_HISTORY if d <= trade_date]
    return applicable[-1][1], applicable[-1][2]


def get_transfer_fee(trade_date: date) -> tuple[float, str]:
    """根据日期获取统一 A 股过户费；更早时期需区分沪深市场。"""
    if trade_date < TRANSFER_FEE_SUPPORTED_FROM:
        raise ValueError(
            "historical 过户费目前仅可靠支持 2015-08-01 及以后；"
            "更早回测请补充交易所规则，或显式使用 fixed 模式"
        )
    applicable = [
        (d, rate, side)
        for d, rate, side in TRANSFER_FEE_HISTORY
        if d <= trade_date
    ]
    return applicable[-1][1], applicable[-1][2]


def compute_buy_cost(
    price: float,
    quantity: int,
    cfg: CostConfig,
    stamp_tax_rate: float = 0.0,
    stamp_tax_side: str | None = None,
    participation_rate: float = 0.0,
    transfer_fee_rate: float | None = None,
    transfer_fee_side: str | None = None,
) -> dict:
    """计算买入成本。

    Returns:
        dict 含 commission, stamp_tax, transfer_fee, total
    """
    amount = price * quantity
    # 佣金
    commission = (
        max(amount * cfg.commission_rate, cfg.commission_min)
        if _side_applies(cfg.commission_side, "buy")
        else 0.0
    )
    # 印花税
    tax_side = stamp_tax_side or cfg.stamp_tax_side
    stamp = (
        amount * stamp_tax_rate
        if _side_applies(tax_side, "buy")
        else 0.0
    )
    # 过户费
    transfer_rate = (
        cfg.transfer_fee_rate
        if transfer_fee_rate is None
        else float(transfer_fee_rate)
    )
    transfer_side = transfer_fee_side or cfg.transfer_fee_side
    transfer = (
        amount * transfer_rate
        if _side_applies(transfer_side, "buy")
        else 0.0
    )
    participation = max(float(participation_rate), 0.0)
    impact = (
        amount * cfg.impact_rate * participation ** cfg.impact_exponent
        if cfg.impact_rate > 0 and participation > 0
        else 0.0
    )
    return {
        "amount": amount,
        "commission": commission,
        "stamp_tax": stamp,
        "transfer_fee": transfer,
        "impact_cost": impact,
        "total": commission + stamp + transfer + impact,
    }


def compute_sell_cost(
    price: float,
    quantity: int,
    cfg: CostConfig,
    stamp_tax_rate: float = 0.0,
    stamp_tax_side: str | None = None,
    participation_rate: float = 0.0,
    transfer_fee_rate: float | None = None,
    transfer_fee_side: str | None = None,
) -> dict:
    """计算卖出成本。"""
    amount = price * quantity
    commission = (
        max(amount * cfg.commission_rate, cfg.commission_min)
        if _side_applies(cfg.commission_side, "sell")
        else 0.0
    )
    tax_side = stamp_tax_side or cfg.stamp_tax_side
    stamp = (
        amount * stamp_tax_rate
        if _side_applies(tax_side, "sell")
        else 0.0
    )
    transfer_rate = (
        cfg.transfer_fee_rate
        if transfer_fee_rate is None
        else float(transfer_fee_rate)
    )
    transfer_side = transfer_fee_side or cfg.transfer_fee_side
    transfer = (
        amount * transfer_rate
        if _side_applies(transfer_side, "sell")
        else 0.0
    )
    participation = max(float(participation_rate), 0.0)
    impact = (
        amount * cfg.impact_rate * participation ** cfg.impact_exponent
        if cfg.impact_rate > 0 and participation > 0
        else 0.0
    )
    return {
        "amount": amount,
        "commission": commission,
        "stamp_tax": stamp,
        "transfer_fee": transfer,
        "impact_cost": impact,
        "total": commission + stamp + transfer + impact,
    }


def apply_slippage(price: float, side: str, cfg: CostConfig) -> float:
    """应用滑点并按最小报价单位向不利方向取整。

    side: 'buy' (买入价上浮) / 'sell' (卖出入价下调)
    """
    tick = Decimal(str(cfg.price_tick))
    base = (
        (Decimal(str(float(price))) / tick)
        .quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        * tick
    )
    rate = Decimal(str(cfg.slippage_rate))
    if side == "buy":
        slipped = base * (Decimal("1") + rate)
        units = (slipped / tick).quantize(Decimal("1"), rounding=ROUND_CEILING)
        return float(units * tick)
    if side == "sell":
        slipped = base * (Decimal("1") - rate)
        units = (slipped / tick).quantize(Decimal("1"), rounding=ROUND_FLOOR)
        return float(units * tick)
    return float(base)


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
    if stamp_tax_rate > 0 and _side_applies(cfg.stamp_tax_side, "buy"):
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
