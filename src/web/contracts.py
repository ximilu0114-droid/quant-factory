"""Strict request contracts for the local interactive DEMO surface."""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Any, Literal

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


OptimizationMetric = Literal[
    "total_return",
    "annual_return",
    "max_drawdown",
    "sharpe",
    "calmar",
    "information_ratio",
    "volatility",
    "win_rate",
    "profit_loss_ratio",
    "turnover",
    "max_consecutive_loss",
    "beta",
    "alpha",
    "n_trades",
    "n_days",
]


class DemoArtifactSelection(_StrictModel):
    """One immutable generated artifact and its owner-declared parameter candidates."""

    artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    parameter_sets: list[dict[str, Any]] | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    @model_validator(mode="after")
    def validate_parameter_sets(self) -> DemoArtifactSelection:
        for parameters in self.parameter_sets or []:
            for name, value in parameters.items():
                if re.fullmatch(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$", name) is None:
                    raise ValueError(f"参数名格式非法: {name!r}")
                if value is None or isinstance(value, (str, bool, int)):
                    continue
                if isinstance(value, float) and math.isfinite(value):
                    continue
                raise ValueError(f"参数 {name} 必须是有限 JSON 标量")
        return self


class DemoMetricConstraint(_StrictModel):
    metric: OptimizationMetric
    operator: Literal[">=", "<="]
    threshold: float

    @model_validator(mode="after")
    def validate_threshold(self) -> DemoMetricConstraint:
        if not math.isfinite(self.threshold):
            raise ValueError("constraint.threshold 必须是有限数")
        return self


class DemoParameterRelation(_StrictModel):
    left: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    operator: Literal["<", "<=", ">", ">=", "!="]
    right: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

    @model_validator(mode="after")
    def validate_relation(self) -> DemoParameterRelation:
        if self.left == self.right:
            raise ValueError("relation 两端不得是同一参数")
        return self


class DemoOptimizationBudget(_StrictModel):
    """Explicit compute limits; no research budget is silently invented."""

    max_candidates: int = Field(gt=0, le=100)
    max_failures: int = Field(gt=0, le=100)
    max_wallclock_seconds: float = Field(gt=0, le=86_400)
    max_family_size: int = Field(gt=0, le=100)
    early_stop_patience: int | None = Field(default=None, gt=0, le=100)

    @model_validator(mode="after")
    def validate_budget(self) -> DemoOptimizationBudget:
        if not math.isfinite(self.max_wallclock_seconds):
            raise ValueError("max_wallclock_seconds 必须是有限数")
        if self.max_candidates > self.max_family_size:
            raise ValueError("max_candidates 不得超过 max_family_size")
        return self


class DemoArtifactOptimizeRequest(DemoRunContext):
    """Bounded M6 selection over a predeclared immutable artifact family."""

    artifacts: list[DemoArtifactSelection] = Field(min_length=1, max_length=100)
    train_end: date
    validation_start: date
    benchmark_index: str = Field(pattern=r"^[0-9]{6}\.(?:SH|SZ)$")
    objective_metric: OptimizationMetric
    objective_direction: Literal["maximize", "minimize"]
    constraints: list[DemoMetricConstraint] = Field(max_length=32)
    relations: list[DemoParameterRelation] = Field(max_length=32)
    seed: int
    budget: DemoOptimizationBudget

    @model_validator(mode="after")
    def validate_optimization_contract(self) -> DemoArtifactOptimizeRequest:
        if not (self.start <= self.train_end < self.validation_start <= self.end):
            raise ValueError("必须满足 start <= train_end < validation_start <= end")
        artifact_hashes = [item.artifact_hash for item in self.artifacts]
        if len(artifact_hashes) != len(set(artifact_hashes)):
            raise ValueError("artifacts 不得重复；同一 artifact 的参数组应合并")
        constraint_keys = [(item.metric, item.operator) for item in self.constraints]
        if len(constraint_keys) != len(set(constraint_keys)):
            raise ValueError("同一指标/方向的硬约束不得重复")
        relation_keys = [(item.left, item.operator, item.right) for item in self.relations]
        if len(relation_keys) != len(set(relation_keys)):
            raise ValueError("参数关系不得重复")
        return self


class DemoM7ArtifactRequest(_StrictModel):
    """Explicit M7 settings bound to one immutable M6 handoff."""

    m6_run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    capacity_aums: list[float] = Field(min_length=2, max_length=8)
    participation_rates: list[float] = Field(min_length=1, max_length=8)
    minimum_fill_ratio: float
    maximum_capacity_return_degradation: float
    cost_stress_multiplier: float
    maximum_perturbation_return_degradation: float
    maximum_allowed_improvement: float
    n_resamples: int = Field(ge=2, le=1_000_000)
    expected_block_length: float
    confidence_level: float
    trading_days_per_year: int = Field(gt=0, le=1_000)
    seed: int
    pbo_blocks: int = Field(ge=4, le=100)
    pbo_selection_metric: Literal["mean", "sharpe"]
    pbo_max_combinations: int = Field(gt=0, le=1_000_000)
    maximum_family_reality_check_p_value: float
    maximum_pbo_probability: float
    minimum_deflated_sharpe_probability: float
    max_total_replays: int = Field(gt=0, le=1_000)

    @model_validator(mode="after")
    def validate_m7_settings(self) -> DemoM7ArtifactRequest:
        finite_fields = (
            "minimum_fill_ratio",
            "maximum_capacity_return_degradation",
            "cost_stress_multiplier",
            "maximum_perturbation_return_degradation",
            "maximum_allowed_improvement",
            "expected_block_length",
            "confidence_level",
            "maximum_family_reality_check_p_value",
            "maximum_pbo_probability",
            "minimum_deflated_sharpe_probability",
        )
        for field_name in finite_fields:
            if not math.isfinite(float(getattr(self, field_name))):
                raise ValueError(f"{field_name} 必须是有限数")
        if any(not math.isfinite(value) or value <= 0 for value in self.capacity_aums):
            raise ValueError("capacity_aums 必须全部是有限正数")
        if any(right <= left for left, right in zip(self.capacity_aums, self.capacity_aums[1:])):
            raise ValueError("capacity_aums 必须严格递增")
        if any(
            not math.isfinite(value) or not 0 < value <= 1 for value in self.participation_rates
        ) or len(set(self.participation_rates)) != len(self.participation_rates):
            raise ValueError("participation_rates 必须唯一且位于 (0, 1]")
        if not 0 <= self.minimum_fill_ratio <= 1:
            raise ValueError("minimum_fill_ratio 必须位于 [0, 1]")
        for field_name in (
            "maximum_capacity_return_degradation",
            "maximum_perturbation_return_degradation",
            "maximum_allowed_improvement",
        ):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} 必须非负")
        if self.cost_stress_multiplier <= 1:
            raise ValueError("cost_stress_multiplier 必须大于 1")
        if self.expected_block_length < 1:
            raise ValueError("expected_block_length 必须 >= 1")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level 必须位于 (0, 1)")
        for field_name in (
            "maximum_family_reality_check_p_value",
            "maximum_pbo_probability",
            "minimum_deflated_sharpe_probability",
        ):
            if not 0 <= getattr(self, field_name) <= 1:
                raise ValueError(f"{field_name} 必须位于 [0, 1]")
        if self.pbo_blocks % 2:
            raise ValueError("pbo_blocks 必须是偶数")
        return self
