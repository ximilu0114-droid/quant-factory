"""Strict request contracts for the local interactive DEMO surface."""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.backtest.core_contract import CORE_EXECUTION_CONTRACT

_SNAPSHOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_POOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_INDEX_CODE_RE = re.compile(r"^[0-9]{6}\.(?:SH|SZ)$")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DemoCostConfig(_StrictModel):
    """Explicit account/execution assumptions for one DEMO run."""

    commission_rate: float = CORE_EXECUTION_CONTRACT.commission_rate
    commission_min: float = CORE_EXECUTION_CONTRACT.commission_min
    stamp_tax_mode: Literal["historical", "fixed"] = CORE_EXECUTION_CONTRACT.stamp_tax_mode
    stamp_tax_rate: float = 0.001
    transfer_fee_mode: Literal["historical", "fixed"] = CORE_EXECUTION_CONTRACT.transfer_fee_mode
    transfer_fee_rate: float = 0.00001
    slippage_rate: float = CORE_EXECUTION_CONTRACT.slippage_rate
    impact_rate: float = CORE_EXECUTION_CONTRACT.impact_rate
    volume_participation: float = CORE_EXECUTION_CONTRACT.volume_participation
    volume_reference: Literal["previous_day", "open_auction", "none"] = (
        CORE_EXECUTION_CONTRACT.volume_reference
    )

    @model_validator(mode="after")
    def validate_numbers(self) -> DemoCostConfig:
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
                raise ValueError(f"{field_name} 必须是有限非负数")
        if self.slippage_rate >= 1:
            raise ValueError("slippage_rate 必须小于 1")
        if not math.isfinite(self.volume_participation) or not (
            0 <= self.volume_participation <= 1
        ):
            raise ValueError("volume_participation 必须位于 [0, 1]")
        return self


class DemoRunContext(_StrictModel):
    """Inputs that bind one local request to a sealed DEV snapshot."""

    run_mode: Literal["demo"]
    data_snapshot: str
    start: date
    end: date
    cash: float = Field(gt=0)
    pool_name: str | None = None
    index_universe: str | None = None
    signal_price: Literal["adjusted", "raw"] = CORE_EXECUTION_CONTRACT.signal_price
    corporate_actions: Literal["factor_receivable", "factor_cash", "strict", "none"] = (
        CORE_EXECUTION_CONTRACT.corporate_action_mode
    )
    unknown_st_policy: Literal["assume_non_st", "block", "raise"] = (
        CORE_EXECUTION_CONTRACT.unknown_st_policy
    )
    max_stale_mark_sessions: int = Field(
        default=CORE_EXECUTION_CONTRACT.max_stale_mark_sessions,
        gt=0,
    )
    costs: DemoCostConfig = Field(default_factory=DemoCostConfig)

    @model_validator(mode="after")
    def validate_context(self) -> DemoRunContext:
        if _SNAPSHOT_ID_RE.fullmatch(self.data_snapshot) is None:
            raise ValueError("data_snapshot 必须是安全的 snapshot ID")
        if self.start > self.end:
            raise ValueError("start 不得晚于 end")
        if not math.isfinite(self.cash):
            raise ValueError("cash 必须是有限数")
        if self.pool_name is not None and _POOL_NAME_RE.fullmatch(self.pool_name) is None:
            raise ValueError("pool_name 格式非法")
        if self.index_universe is not None:
            normalized = self.index_universe.upper()
            if _INDEX_CODE_RE.fullmatch(normalized) is None:
                raise ValueError("index_universe 必须如 000300.SH")
            self.index_universe = normalized
        if self.pool_name is not None and self.index_universe is not None:
            raise ValueError("pool_name 与 index_universe 不能同时设置")
        if self.pool_name is None and self.index_universe is None:
            raise ValueError("必须显式选择 pool_name 或 index_universe")
        return self


class DoubleMAParams(_StrictModel):
    short_window: int = Field(default=5, gt=0)
    long_window: int = Field(default=20, gt=0)
    top_n: int = Field(default=5, gt=0)
    weight_per_stock: float | None = Field(default=None, gt=0, le=1)

    @model_validator(mode="after")
    def validate_contract(self) -> DoubleMAParams:
        if self.short_window >= self.long_window:
            raise ValueError("short_window 必须小于 long_window")
        if self.weight_per_stock is not None and self.top_n * self.weight_per_stock > 1:
            raise ValueError("top_n × weight_per_stock 不得超过 1")
        return self


class DemoBacktestRequest(DemoRunContext):
    strategy: Literal["double_ma"] = "double_ma"
    params: DoubleMAParams = Field(default_factory=DoubleMAParams)


class DemoGenerateRequest(DemoRunContext):
    display_name: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[^\x00-\x1f\x7f]+$",
    )
    user_request: str = Field(min_length=1, max_length=4000)
    form: Literal["expr", "func", "class"] = "func"
    backend: Literal["mock", "openai", "anthropic", "deepseek", "qwen", "minimax"]
    top_n: int = Field(default=5, gt=0, le=100)
    auto_backtest: bool = True
