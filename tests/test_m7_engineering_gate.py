from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.anti_overfit.capacity_replay import (
    CapacityReplayObservation,
    evaluate_capacity_replay,
)
from src.anti_overfit.capacity_surface import (
    CapacitySurfaceReport,
    CapacitySurfaceScenario,
    CapacitySurfaceSlice,
)
from src.anti_overfit.family_statistics import evaluate_oos_candidate_family
from src.anti_overfit.m7_gate import M7GateError, evaluate_m7_engineering_gate
from src.anti_overfit.pbo import estimate_probability_of_backtest_overfitting
from src.anti_overfit.perturbation import (
    PerturbationObservation,
    PerturbationSpec,
    evaluate_perturbation_matrix,
)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _seal(report):
    payload = report.to_dict()
    for key in ("report_hash", "research_ready", "blockers"):
        payload.pop(key)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return replace(report, report_hash=_hash(encoded))


def _returns() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=120)
    phase = np.arange(len(dates), dtype=float)
    return pd.DataFrame(
        {
            "candidate-a": 0.0012 + 0.003 * np.sin(phase / 5.0),
            "candidate-b": 0.0002 + 0.003 * np.cos(phase / 7.0),
            "candidate-c": -0.0003 + 0.003 * np.sin(phase / 9.0),
        },
        index=dates,
    )


def _perturbation():
    observations = []
    for scenario_id, dimension, severity, total_return in (
        ("base", "baseline", 0.0, 0.10),
        ("cost-1", "cost", 1.0, 0.09),
    ):
        observations.append(
            PerturbationObservation(
                spec=PerturbationSpec(
                    scenario_id=scenario_id,
                    dimension=dimension,
                    severity=severity,
                    configuration_hash=_hash("config-" + scenario_id),
                ),
                total_return=total_return,
                max_drawdown=-0.1,
                total_cost=10.0,
                requested_shares=100,
                dealt_shares=80,
                ledger_hash=_hash("ledger-" + scenario_id),
            )
        )
    return evaluate_perturbation_matrix(
        observations,
        candidate_id="candidate-a",
        baseline_scenario_id="base",
        required_dimensions=("cost",),
        maximum_return_degradation={"cost": 0.02},
        maximum_allowed_improvement=0.0,
    )


def _capacity():
    scenario_hash = _hash("scenario")
    capacity = evaluate_capacity_replay(
        (
            CapacityReplayObservation(
                aum=1_000.0,
                total_return=0.10,
                requested_shares=100,
                dealt_shares=100,
                total_cost=1.0,
                trade_count=1,
                order_count=1,
                rejected_order_count=0,
                partial_order_count=0,
                ledger_hash=_hash("ledger-1000"),
                scenario_hash=scenario_hash,
            ),
            CapacityReplayObservation(
                aum=2_000.0,
                total_return=0.08,
                requested_shares=200,
                dealt_shares=50,
                total_cost=1.0,
                trade_count=1,
                order_count=1,
                rejected_order_count=0,
                partial_order_count=1,
                ledger_hash=_hash("ledger-2000"),
                scenario_hash=scenario_hash,
            ),
        ),
        baseline_aum=1_000.0,
        minimum_quantity_fill_ratio=0.5,
        maximum_return_degradation=0.01,
    )
    scenario = CapacitySurfaceScenario(
        participation_rate=0.1,
        liquidity_floor=1_000_000.0,
        universe_hash=_hash("universe"),
        scenario_hash=scenario_hash,
    )
    report = CapacitySurfaceReport(
        candidate_id="candidate-a",
        baseline_aum=1_000.0,
        aum_grid=(1_000.0, 2_000.0),
        participation_rates=(0.1,),
        liquidity_floors=(1_000_000.0,),
        replay_count=2,
        return_improvement_slice_count=0,
        non_monotonic_slice_count=0,
        slices=(CapacitySurfaceSlice(scenario=scenario, capacity=capacity),),
        report_hash=_hash("surface"),
    )
    return _seal(report)


def _evidence():
    returns = _returns()
    family = evaluate_oos_candidate_family(
        returns,
        family_candidate_count=3,
        n_resamples=199,
        expected_block_length=5.0,
        confidence_level=0.95,
        trading_days_per_year=244,
        seed=17,
    )
    pbo = estimate_probability_of_backtest_overfitting(
        returns,
        family_candidate_count=3,
        n_blocks=6,
        selection_metric="mean",
        max_combinations=20,
    )
    return family, pbo, _perturbation(), _capacity()


def _evaluate(**overrides):
    family, pbo, perturbation, capacity = _evidence()
    arguments = {
        "family_statistics": family,
        "pbo": pbo,
        "perturbation": perturbation,
        "capacity_surface": capacity,
        "candidate_id": "candidate-a",
        "maximum_family_reality_check_p_value": 1.0,
        "maximum_pbo_probability": 1.0,
        "minimum_deflated_sharpe_probability": 0.0,
    }
    arguments.update(overrides)
    return evaluate_m7_engineering_gate(**arguments)


def test_complete_identity_bound_evidence_passes_only_the_engineering_gate() -> None:
    report = _evaluate()

    assert report.status == "ENGINEERING_VALID"
    assert report.research_ready is False
    assert report.blockers == ("locked_oos_not_evaluated",)
    assert dict(report.evidence_hashes).keys() == {
        "capacity_surface",
        "family_statistics",
        "pbo",
        "perturbation",
    }
    assert len(report.report_hash) == 64


def test_identity_and_calendar_mismatch_fail_closed() -> None:
    _, pbo, _, capacity = _evidence()
    with pytest.raises(M7GateError, match="同一冻结候选"):
        _evaluate(capacity_surface=replace(capacity, candidate_id="candidate-b"))
    with pytest.raises(M7GateError, match="同一日历"):
        _evaluate(pbo=replace(pbo, dates_hash=_hash("different-calendar")))


def test_declared_statistical_threshold_failure_is_blocked() -> None:
    report = _evaluate(maximum_family_reality_check_p_value=0.0)

    assert report.status == "BLOCKED"
    assert "m7_development_gate_failed" in report.blockers


@pytest.mark.parametrize("kind", ["family", "pbo", "perturbation", "capacity"])
def test_changed_report_content_cannot_reuse_original_evidence_hash(kind: str) -> None:
    family, pbo, perturbation, capacity = _evidence()
    changes = {
        "family": {"family_statistics": replace(family, family_reality_check_p_value=0.5)},
        "pbo": {"pbo": replace(pbo, probability_of_backtest_overfitting=0.5)},
        "perturbation": {"perturbation": replace(perturbation, baseline_return=0.5)},
        "capacity": {"capacity_surface": replace(capacity, replay_count=9)},
    }
    with pytest.raises(M7GateError, match="report_hash"):
        _evaluate(**changes[kind])


def test_capacity_subreport_hash_must_match_even_when_surface_hash_is_valid() -> None:
    capacity = _capacity()
    changed = replace(capacity.slices[0].capacity, capacity_status="LOWER_BOUND_ONLY")
    surface = _seal(replace(capacity, slices=(replace(capacity.slices[0], capacity=changed),)))

    with pytest.raises(M7GateError, match="report_hash"):
        _evaluate(capacity_surface=surface)


def test_incomplete_capacity_bracket_is_indeterminate() -> None:
    capacity = _capacity()
    lower_bound = _seal(
        replace(
            capacity.slices[0].capacity,
            capacity_status="LOWER_BOUND_ONLY",
            first_ineligible_aum=None,
            supported_aum_lower_bound=2_000.0,
        )
    )
    capacity = _seal(
        replace(
            capacity,
            slices=(replace(capacity.slices[0], capacity=lower_bound),),
        )
    )
    report = _evaluate(capacity_surface=capacity)

    assert report.status == "INDETERMINATE"
    assert "m7_development_evidence_indeterminate" in report.blockers
