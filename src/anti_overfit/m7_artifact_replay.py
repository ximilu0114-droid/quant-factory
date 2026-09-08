"""Canonical M7 development replay for an immutable M6 artifact family."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

import pandas as pd

from src.anti_overfit.capacity_surface import replay_runner_capacity_surface
from src.anti_overfit.family_statistics import evaluate_oos_candidate_family
from src.anti_overfit.m7_gate import evaluate_m7_engineering_gate
from src.anti_overfit.pbo import estimate_probability_of_backtest_overfitting
from src.anti_overfit.perturbation import PerturbationSpec, replay_runner_perturbations
from src.backtest.costs import CostConfig
from src.backtest.runner import DailyBacktestRunner
from src.data_layer.benchmark import SealedBenchmarkSeries
from src.optimization.m6 import UnifiedStrategyCandidate
from src.optimization.param_opt import BacktestContext


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class M7ReplayPolicy:
    """Owner-declared statistical, perturbation, capacity, and resource policy."""

    capacity_aums: tuple[float, ...]
    participation_rates: tuple[float, ...]
    minimum_fill_ratio: float
    maximum_capacity_return_degradation: float
    cost_stress_multiplier: float
    maximum_perturbation_return_degradation: float
    maximum_allowed_improvement: float
    n_resamples: int
    expected_block_length: float
    confidence_level: float
    trading_days_per_year: int
    seed: int
    pbo_blocks: int
    pbo_selection_metric: str
    pbo_max_combinations: int
    maximum_family_reality_check_p_value: float
    maximum_pbo_probability: float
    minimum_deflated_sharpe_probability: float
    max_total_replays: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _runner(
    *,
    candidate: UnifiedStrategyCandidate,
    context: BacktestContext,
    init_cash: float,
    cost_config: CostConfig,
) -> DailyBacktestRunner:
    return DailyBacktestRunner(
        exchange=context.exchange,
        strategy=candidate.strategy_factory(),
        init_cash=init_cash,
        cost_cfg=cost_config,
        start_date=context.start,
        end_date=context.end,
        use_adjusted_signal_prices=context.signal_price == "adjusted",
        corporate_action_mode=context.corporate_actions,  # type: ignore[arg-type]
        max_stale_mark_sessions=context.max_stale_mark_sessions,
        point_in_time_universe=context.point_in_time_universe,
    )


def _active_return_matrix(
    *,
    candidates: Sequence[UnifiedStrategyCandidate],
    context: BacktestContext,
    benchmark: SealedBenchmarkSeries,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    levels = benchmark.close_series().astype(float)
    if levels.index.tz is not None:
        levels.index = levels.index.tz_convert(None)
    levels.index = pd.DatetimeIndex(levels.index).normalize()
    returns: dict[str, pd.Series] = {}
    results: dict[str, dict[str, object]] = {}
    expected_dates: pd.DatetimeIndex | None = None
    for definition in candidates:
        candidate_id = definition.candidate.candidate_id
        result = _runner(
            candidate=definition,
            context=context,
            init_cash=context.init_cash,
            cost_config=context.cost_cfg,
        ).run()
        nav = result.daily["nav"].astype(float)
        dates = pd.DatetimeIndex(nav.index)
        if dates.tz is not None:
            dates = dates.tz_convert(None)
        dates = dates.normalize()
        nav.index = dates
        selected_benchmark = levels.reindex(dates)
        if selected_benchmark.isna().any():
            raise RuntimeError(f"{candidate_id} 对应 benchmark 交易日缺失")
        if any(not math.isfinite(float(value)) or value <= 0 for value in nav) or any(
            not math.isfinite(float(value)) or value <= 0 for value in selected_benchmark
        ):
            raise RuntimeError(f"{candidate_id} NAV/benchmark 必须是有限正值")
        # Match the exact normalization used by sealed M6 traces before differencing.
        strategy_returns = (nav / float(nav.iloc[0])).pct_change().dropna()
        benchmark_returns = (
            (selected_benchmark / float(selected_benchmark.iloc[0])).pct_change().dropna()
        )
        active = strategy_returns - benchmark_returns
        if active.empty or any(not math.isfinite(float(value)) for value in active):
            raise RuntimeError(f"{candidate_id} active returns 为空或含非有限值")
        if expected_dates is None:
            expected_dates = pd.DatetimeIndex(active.index)
        elif not pd.DatetimeIndex(active.index).equals(expected_dates):
            raise RuntimeError(f"{candidate_id} 与候选家族交易日不完全一致")
        returns[candidate_id] = active
        results[candidate_id] = {
            "total_return": float(result.total_return),
            "max_drawdown": float(result.max_drawdown),
            "sharpe": float(result.sharpe),
            "n_days": int(result.n_days),
            "n_trades": int(result.n_trades),
            "ledger_hash": result.ledger_hash,
        }
    return pd.DataFrame(returns), results


def _scenario_cost(
    baseline: CostConfig,
    *,
    participation: float,
    multiplier: float = 1.0,
) -> CostConfig:
    return replace(
        baseline,
        commission_rate=baseline.commission_rate * multiplier,
        commission_min=baseline.commission_min * multiplier,
        slippage_rate=baseline.slippage_rate * multiplier,
        volume_participation=participation,
    )


def run_m7_artifact_replay(
    *,
    candidates: Sequence[UnifiedStrategyCandidate],
    selected_candidate_id: str,
    context: BacktestContext,
    benchmark: SealedBenchmarkSeries,
    policy: M7ReplayPolicy,
    expected_active_returns: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Replay a complete M6 family on DEV and aggregate canonical M7 evidence."""
    definitions = tuple(candidates)
    by_id = {item.candidate.candidate_id: item for item in definitions}
    if len(definitions) < 2 or len(by_id) != len(definitions):
        raise ValueError("M7 需要至少两个唯一的 M6 候选")
    if selected_candidate_id not in by_id:
        raise ValueError("M7 selected candidate 不在 M6 候选家族")
    if context.data_session is None:
        raise ValueError("M7 必须绑定 sealed DEV data session")
    if benchmark.snapshot_id != context.data_session.context.snapshot_id:
        raise ValueError("M7 benchmark 与 DEV snapshot 身份不一致")
    if not policy.capacity_aums or policy.capacity_aums[0] != context.init_cash:
        raise ValueError("capacity_aums 首点必须精确等于 M6 初始资金")
    total_replays = (
        len(definitions) + 2 + len(policy.capacity_aums) * len(policy.participation_rates)
    )
    if total_replays > policy.max_total_replays:
        raise ValueError(
            f"M7 需要 {total_replays} 次 runner replay，超过显式 max_total_replays="
            f"{policy.max_total_replays}"
        )

    active_returns, candidate_results = _active_return_matrix(
        candidates=definitions,
        context=context,
        benchmark=benchmark,
    )
    if expected_active_returns is not None and not active_returns.equals(expected_active_returns):
        raise ValueError("M7 baseline replay 与封存的完整历史试验曲线不一致；禁止继续统计")
    family = evaluate_oos_candidate_family(
        active_returns,
        family_candidate_count=len(definitions),
        n_resamples=policy.n_resamples,
        expected_block_length=policy.expected_block_length,
        confidence_level=policy.confidence_level,
        trading_days_per_year=policy.trading_days_per_year,
        seed=policy.seed,
    )
    pbo = estimate_probability_of_backtest_overfitting(
        active_returns,
        family_candidate_count=len(definitions),
        n_blocks=policy.pbo_blocks,
        selection_metric=policy.pbo_selection_metric,  # type: ignore[arg-type]
        max_combinations=policy.pbo_max_combinations,
    )

    selected = by_id[selected_candidate_id]
    baseline_cost = asdict(context.cost_cfg)
    stressed_cost = asdict(
        _scenario_cost(
            context.cost_cfg,
            participation=context.cost_cfg.volume_participation,
            multiplier=policy.cost_stress_multiplier,
        )
    )
    perturbation_specs = (
        PerturbationSpec("baseline", "baseline", 0.0, _canonical_hash(baseline_cost)),
        PerturbationSpec(
            "cost-stress",
            "cost",
            policy.cost_stress_multiplier - 1.0,
            _canonical_hash(stressed_cost),
        ),
    )
    perturbation = replay_runner_perturbations(
        perturbation_specs,
        candidate_id=selected_candidate_id,
        runner_factory=lambda spec: _runner(
            candidate=selected,
            context=context,
            init_cash=context.init_cash,
            cost_config=_scenario_cost(
                context.cost_cfg,
                participation=context.cost_cfg.volume_participation,
                multiplier=(
                    1.0 if spec.scenario_id == "baseline" else policy.cost_stress_multiplier
                ),
            ),
        ),
        baseline_scenario_id="baseline",
        required_dimensions=("cost",),
        maximum_return_degradation={"cost": policy.maximum_perturbation_return_degradation},
        maximum_allowed_improvement=policy.maximum_allowed_improvement,
        max_replays=len(perturbation_specs),
    )

    universe_hash = (
        context.point_in_time_universe.schedule_hash
        if context.point_in_time_universe is not None
        else _canonical_hash(sorted(context.pool))
    )
    capacity = replay_runner_capacity_surface(
        policy.capacity_aums,
        policy.participation_rates,
        {0.0: universe_hash},
        candidate_id=selected_candidate_id,
        runner_factory=lambda aum, scenario: _runner(
            candidate=selected,
            context=context,
            init_cash=aum,
            cost_config=_scenario_cost(
                context.cost_cfg,
                participation=scenario.participation_rate,
            ),
        ),
        baseline_aum=context.init_cash,
        minimum_quantity_fill_ratio=policy.minimum_fill_ratio,
        maximum_return_degradation=policy.maximum_capacity_return_degradation,
        max_replays=len(policy.capacity_aums) * len(policy.participation_rates),
    )
    gate = evaluate_m7_engineering_gate(
        family,
        pbo,
        perturbation,
        capacity,
        candidate_id=selected_candidate_id,
        maximum_family_reality_check_p_value=(policy.maximum_family_reality_check_p_value),
        maximum_pbo_probability=policy.maximum_pbo_probability,
        minimum_deflated_sharpe_probability=policy.minimum_deflated_sharpe_probability,
    )
    active_payload = {
        "dates": [item.strftime("%Y-%m-%d") for item in active_returns.index],
        "columns": list(active_returns.columns),
        "values": active_returns.to_numpy(dtype=float).tolist(),
    }
    return {
        "selected_candidate_id": selected_candidate_id,
        "candidate_results": candidate_results,
        "active_returns": active_payload,
        "active_returns_hash": _canonical_hash(active_payload),
        "family_statistics": family.to_dict(),
        "pbo": pbo.to_dict(),
        "perturbation": perturbation.to_dict(),
        "capacity_surface": capacity.to_dict(),
        "m7_gate": gate.to_dict(),
        "replay_count": total_replays,
        "policy": policy.to_dict(),
        "cost_stress_fields": ["commission_rate", "commission_min", "slippage_rate"],
    }


__all__ = ["M7ReplayPolicy", "run_m7_artifact_replay"]
