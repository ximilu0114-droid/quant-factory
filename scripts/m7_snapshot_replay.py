"""Replay the M7 development evidence on one sealed PIT index snapshot.

This command deliberately has no research-policy defaults.  Candidate definitions,
statistical settings, perturbation tolerances, capacity settings, and aggregate M7
thresholds must all be supplied explicitly.  The result is development evidence and
never performs or claims a locked-OOS decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from cli._research_gate import add_data_snapshot_args, add_run_gate_args, preflight
from src.anti_overfit.capacity_surface import replay_runner_capacity_surface
from src.anti_overfit.family_statistics import evaluate_oos_candidate_family
from src.anti_overfit.m7_gate import evaluate_m7_engineering_gate
from src.anti_overfit.pbo import estimate_probability_of_backtest_overfitting
from src.anti_overfit.perturbation import PerturbationSpec, replay_runner_perturbations
from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner
from src.data_access import open_runtime_dev_session
from src.data_layer.benchmark import load_sealed_benchmark_series
from src.data_layer.index_universe import load_point_in_time_index_universe
from src.research_protocol import RunPurpose
from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy


@dataclass(frozen=True, slots=True)
class CandidateDefinition:
    candidate_id: str
    short_window: int
    long_window: int
    top_n: int

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id 不得为空")
        if min(self.short_window, self.long_window, self.top_n) < 1:
            raise ValueError("候选策略参数必须为正整数")
        if self.short_window >= self.long_window:
            raise ValueError("short_window 必须小于 long_window")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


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


def _candidate(value: str) -> CandidateDefinition:
    parts = value.split(":")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--candidate 必须为 ID:SHORT:LONG:TOP_N")
    try:
        return CandidateDefinition(parts[0], *(int(item) for item in parts[1:]))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _float_list(value: str) -> tuple[float, ...]:
    try:
        result = tuple(float(item) for item in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("必须是逗号分隔的有限数") from None
    if not result or any(not math.isfinite(item) for item in result):
        raise argparse.ArgumentTypeError("必须是非空的有限数列表")
    return result


def _cost_config(
    args: argparse.Namespace, *, multiplier: float, participation: float
) -> CostConfig:
    return CostConfig(
        commission_rate=args.commission_rate * multiplier,
        commission_min=args.commission_min * multiplier,
        stamp_tax_rate=0.001,
        stamp_tax_mode="historical",
        transfer_fee_rate=0.00001,
        transfer_fee_mode="historical",
        slippage_rate=args.slippage * multiplier,
        impact_rate=0.0,
        trade_unit=100,
        volume_participation=participation,
        volume_reference="previous_day",
    )


def _runner(
    *,
    exchange: FileFeatureExchange,
    universe,
    candidate: CandidateDefinition,
    args: argparse.Namespace,
    init_cash: float,
    cost_multiplier: float = 1.0,
    participation: float | None = None,
) -> DailyBacktestRunner:
    rate = args.volume_cap if participation is None else participation
    return DailyBacktestRunner(
        exchange=exchange,
        strategy=DoubleMAStrategy(
            short_window=candidate.short_window,
            long_window=candidate.long_window,
            top_n=candidate.top_n,
        ),
        init_cash=init_cash,
        cost_cfg=_cost_config(args, multiplier=cost_multiplier, participation=rate),
        start_date=args.start,
        end_date=args.end,
        use_adjusted_signal_prices=True,
        corporate_action_mode=args.corporate_actions,
        max_stale_mark_sessions=args.max_stale_mark_sessions,
        point_in_time_universe=universe,
    )


def _active_return_matrix(
    *,
    exchange: FileFeatureExchange,
    universe,
    benchmark,
    candidates: tuple[CandidateDefinition, ...],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    levels = benchmark.close_series()
    benchmark_returns = levels.pct_change().dropna()
    returns: dict[str, pd.Series] = {}
    results: dict[str, dict[str, object]] = {}
    for candidate in candidates:
        result = _runner(
            exchange=exchange,
            universe=universe,
            candidate=candidate,
            args=args,
            init_cash=args.baseline_aum,
        ).run()
        nav = result.daily["nav"].astype(float)
        strategy_returns = nav.pct_change().dropna()
        if not strategy_returns.index.equals(benchmark_returns.index):
            raise RuntimeError(f"{candidate.candidate_id} 与 benchmark 交易日不完全一致")
        active = strategy_returns - benchmark_returns
        if not np.isfinite(active.to_numpy(dtype=float)).all():
            raise RuntimeError(f"{candidate.candidate_id} active returns 含非有限值")
        returns[candidate.candidate_id] = active
        results[candidate.candidate_id] = {
            "candidate": candidate.to_dict(),
            "total_return": float(result.total_return),
            "max_drawdown": float(result.max_drawdown),
            "sharpe": float(result.sharpe),
            "n_days": int(result.n_days),
            "n_trades": int(result.n_trades),
            "ledger_hash": result.ledger_hash,
        }
    return pd.DataFrame(returns), results


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="sealed PIT snapshot M7 development replay")
    add_run_gate_args(parser)
    add_data_snapshot_args(parser, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--warmup-days", required=True, type=int)
    parser.add_argument("--index-universe", required=True)
    parser.add_argument("--benchmark-index", required=True)
    parser.add_argument("--candidate", required=True, action="append", type=_candidate)
    parser.add_argument("--selected-candidate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--commission-rate", required=True, type=float)
    parser.add_argument("--commission-min", required=True, type=float)
    parser.add_argument("--slippage", required=True, type=float)
    parser.add_argument("--volume-cap", required=True, type=float)
    parser.add_argument(
        "--corporate-actions",
        required=True,
        choices=("factor_receivable", "strict", "none"),
    )
    parser.add_argument("--unknown-st-policy", required=True, choices=("block", "raise"))
    parser.add_argument("--max-stale-mark-sessions", required=True, type=int)
    parser.add_argument("--baseline-aum", required=True, type=float)
    parser.add_argument("--capacity-aums", required=True, type=_float_list)
    parser.add_argument("--participation-rates", required=True, type=_float_list)
    parser.add_argument("--minimum-fill-ratio", required=True, type=float)
    parser.add_argument("--maximum-capacity-return-degradation", required=True, type=float)
    parser.add_argument("--cost-stress-multiplier", required=True, type=float)
    parser.add_argument("--maximum-perturbation-return-degradation", required=True, type=float)
    parser.add_argument("--maximum-allowed-improvement", required=True, type=float)
    parser.add_argument("--n-resamples", required=True, type=int)
    parser.add_argument("--expected-block-length", required=True, type=float)
    parser.add_argument("--confidence-level", required=True, type=float)
    parser.add_argument("--trading-days-per-year", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--pbo-blocks", required=True, type=int)
    parser.add_argument("--pbo-selection-metric", required=True, choices=("mean", "sharpe"))
    parser.add_argument("--pbo-max-combinations", required=True, type=int)
    parser.add_argument("--maximum-family-reality-check-p-value", required=True, type=float)
    parser.add_argument("--maximum-pbo-probability", required=True, type=float)
    parser.add_argument("--minimum-deflated-sharpe-probability", required=True, type=float)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if not args.data_audit_ledger:
        raise SystemExit("[BLOCKED] sealed M7 replay 必须显式指定 --data-audit-ledger")
    candidates = tuple(args.candidate)
    candidate_ids = [item.candidate_id for item in candidates]
    if len(candidates) < 2 or len(candidate_ids) != len(set(candidate_ids)):
        raise SystemExit("[BLOCKED] M7 候选家族至少两个且 candidate_id 唯一")
    if args.selected_candidate not in candidate_ids:
        raise SystemExit("[BLOCKED] selected candidate 不在候选家族")
    if args.warmup_days < 0:
        raise SystemExit("[BLOCKED] warmup-days 不得为负")
    if args.cost_stress_multiplier <= 1:
        raise SystemExit("[BLOCKED] cost-stress-multiplier 必须大于 1")

    authorization = preflight(
        args,
        RunPurpose.ANTI_OVERFIT,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    history_start = (pd.Timestamp(args.start) - pd.Timedelta(days=args.warmup_days)).strftime(
        "%Y-%m-%d"
    )
    data_session = open_runtime_dev_session(
        authorization,
        start=history_start,
        end=args.end,
        actor="scripts.m7_snapshot_replay.market",
        snapshot_id=args.data_snapshot,
        snapshot_store_dir=args.snapshot_store,
        audit_path=args.data_audit_ledger,
    )
    benchmark_session = open_runtime_dev_session(
        authorization,
        start=args.start,
        end=args.end,
        actor="scripts.m7_snapshot_replay.benchmark",
        snapshot_id=args.data_snapshot,
        snapshot_store_dir=args.snapshot_store,
        audit_path=args.data_audit_ledger,
    )
    universe = load_point_in_time_index_universe(data_session, args.index_universe)
    pool = sorted(universe.members_between(args.start, args.end))
    benchmark = load_sealed_benchmark_series(benchmark_session, args.benchmark_index)
    exchange = FileFeatureExchange(
        codes=pool,
        start_time=args.start,
        end_time=args.end,
        history_start_time=history_start,
        data_session=data_session,
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
        unknown_st_policy=args.unknown_st_policy,
    )

    active_returns, candidate_results = _active_return_matrix(
        exchange=exchange,
        universe=universe,
        benchmark=benchmark,
        candidates=candidates,
        args=args,
    )
    family = evaluate_oos_candidate_family(
        active_returns,
        family_candidate_count=len(candidates),
        n_resamples=args.n_resamples,
        expected_block_length=args.expected_block_length,
        confidence_level=args.confidence_level,
        trading_days_per_year=args.trading_days_per_year,
        seed=args.seed,
    )
    pbo = estimate_probability_of_backtest_overfitting(
        active_returns,
        family_candidate_count=len(candidates),
        n_blocks=args.pbo_blocks,
        selection_metric=args.pbo_selection_metric,
        max_combinations=args.pbo_max_combinations,
    )
    selected = next(item for item in candidates if item.candidate_id == args.selected_candidate)
    baseline_config = {
        "commission_rate": args.commission_rate,
        "commission_min": args.commission_min,
        "slippage": args.slippage,
        "volume_cap": args.volume_cap,
    }
    stressed_config = {
        **baseline_config,
        "cost_multiplier": args.cost_stress_multiplier,
    }
    perturbation_specs = (
        PerturbationSpec("baseline", "baseline", 0.0, _canonical_hash(baseline_config)),
        PerturbationSpec(
            "cost-stress",
            "cost",
            args.cost_stress_multiplier - 1.0,
            _canonical_hash(stressed_config),
        ),
    )
    perturbation = replay_runner_perturbations(
        perturbation_specs,
        candidate_id=selected.candidate_id,
        runner_factory=lambda spec: _runner(
            exchange=exchange,
            universe=universe,
            candidate=selected,
            args=args,
            init_cash=args.baseline_aum,
            cost_multiplier=(
                1.0 if spec.scenario_id == "baseline" else args.cost_stress_multiplier
            ),
        ),
        baseline_scenario_id="baseline",
        required_dimensions=("cost",),
        maximum_return_degradation={
            "cost": args.maximum_perturbation_return_degradation,
        },
        maximum_allowed_improvement=args.maximum_allowed_improvement,
        max_replays=len(perturbation_specs),
    )
    capacity = replay_runner_capacity_surface(
        args.capacity_aums,
        args.participation_rates,
        {0.0: universe.schedule_hash},
        candidate_id=selected.candidate_id,
        runner_factory=lambda aum, scenario: _runner(
            exchange=exchange,
            universe=universe,
            candidate=selected,
            args=args,
            init_cash=aum,
            participation=scenario.participation_rate,
        ),
        baseline_aum=args.baseline_aum,
        minimum_quantity_fill_ratio=args.minimum_fill_ratio,
        maximum_return_degradation=args.maximum_capacity_return_degradation,
        max_replays=(len(args.capacity_aums) * len(args.participation_rates)),
    )
    gate = evaluate_m7_engineering_gate(
        family,
        pbo,
        perturbation,
        capacity,
        candidate_id=selected.candidate_id,
        maximum_family_reality_check_p_value=args.maximum_family_reality_check_p_value,
        maximum_pbo_probability=args.maximum_pbo_probability,
        minimum_deflated_sharpe_probability=args.minimum_deflated_sharpe_probability,
    )
    active_return_payload = {
        "dates": [item.strftime("%Y-%m-%d") for item in active_returns.index],
        "columns": list(active_returns.columns),
        "values": active_returns.to_numpy(dtype=float).tolist(),
    }
    payload = {
        "schema_version": "quantfactory.sealed-pit-m7-replay.v1",
        "credibility": "EXPERIMENTAL",
        "research_ready": False,
        "run_id": authorization.run_id,
        "run_config": {
            "start": args.start,
            "end": args.end,
            "warmup_days": args.warmup_days,
            "index_universe": args.index_universe,
            "benchmark_index": args.benchmark_index,
            "candidates": [item.to_dict() for item in candidates],
            "selected_candidate": selected.candidate_id,
            "baseline_cost": asdict(
                _cost_config(args, multiplier=1.0, participation=args.volume_cap)
            ),
            "corporate_actions": args.corporate_actions,
            "unknown_st_policy": args.unknown_st_policy,
            "max_stale_mark_sessions": args.max_stale_mark_sessions,
            "baseline_aum": args.baseline_aum,
            "capacity_aums": list(args.capacity_aums),
            "participation_rates": list(args.participation_rates),
            "cost_stress_multiplier": args.cost_stress_multiplier,
            "statistics": {
                "n_resamples": args.n_resamples,
                "expected_block_length": args.expected_block_length,
                "confidence_level": args.confidence_level,
                "trading_days_per_year": args.trading_days_per_year,
                "seed": args.seed,
                "pbo_blocks": args.pbo_blocks,
                "pbo_selection_metric": args.pbo_selection_metric,
                "pbo_max_combinations": args.pbo_max_combinations,
            },
        },
        "data_session": data_session.to_manifest_dict(),
        "benchmark_session": benchmark_session.to_manifest_dict(),
        "universe": universe.diagnostics(),
        "benchmark": benchmark.diagnostics(),
        "candidate_results": candidate_results,
        "active_returns": active_return_payload,
        "active_returns_hash": _canonical_hash(active_return_payload),
        "family_statistics": family.to_dict(),
        "pbo": pbo.to_dict(),
        "perturbation": perturbation.to_dict(),
        "capacity_surface": capacity.to_dict(),
        "m7_gate": gate.to_dict(),
        "blockers": sorted(
            {
                "locked_oos_not_evaluated",
                *universe.research_blockers,
                *benchmark.research_blockers,
            }
        ),
    }
    payload["replay_hash"] = _canonical_hash(payload)
    target = Path(args.output).expanduser().absolute()
    if target.parent.is_symlink() or not target.parent.is_dir():
        raise SystemExit("[BLOCKED] output 父目录必须已存在且不得为 symlink")
    with target.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": gate.status,
                "research_ready": gate.research_ready,
                "report_hash": gate.report_hash,
                "replay_hash": payload["replay_hash"],
                "output": str(target),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
