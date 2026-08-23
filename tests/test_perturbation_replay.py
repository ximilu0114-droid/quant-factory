from __future__ import annotations

import hashlib
import inspect

import pytest

from src.anti_overfit.perturbation import (
    PerturbationError,
    PerturbationObservation,
    PerturbationSpec,
    evaluate_perturbation_matrix,
)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _observation(
    scenario_id: str,
    dimension: str,
    severity: float,
    total_return: float,
) -> PerturbationObservation:
    return PerturbationObservation(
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


def _evaluate(observations, **overrides):
    arguments = {
        "candidate_id": "candidate-a",
        "baseline_scenario_id": "base",
        "required_dimensions": ("cost", "delay", "universe"),
        "maximum_return_degradation": {"cost": 0.03, "delay": 0.03, "universe": 0.03},
        "maximum_allowed_improvement": 0.005,
    }
    arguments.update(overrides)
    return evaluate_perturbation_matrix(observations, **arguments)


def _passing_observations():
    return [
        _observation("base", "baseline", 0, 0.10),
        _observation("cost-1", "cost", 1, 0.09),
        _observation("delay-1", "delay", 1, 0.08),
        _observation("universe-1", "universe", 1, 0.085),
    ]


def test_complete_perturbation_matrix_passes_without_a_compensating_score() -> None:
    report = _evaluate(_passing_observations())

    assert report.status == "PASSED"
    assert all(item.passed for item in report.assessments)
    assert len(report.report_hash) == 64
    assert report.research_ready is False
    assert report.blockers == ("locked_oos_not_evaluated",)


def test_degradation_and_unexplained_improvement_block_independently() -> None:
    degraded = _passing_observations()
    degraded[1] = _observation("cost-1", "cost", 1, 0.01)
    assert _evaluate(degraded).status == "BLOCKED"

    improved = _passing_observations()
    improved[2] = _observation("delay-1", "delay", 1, 0.12)
    report = _evaluate(improved)
    assert report.status == "BLOCKED"
    assert next(
        item for item in report.assessments if item.observation.spec.dimension == "delay"
    ).anomalous_improvement


def test_fail_then_pass_at_higher_severity_is_indeterminate() -> None:
    observations = _passing_observations()
    observations[1] = _observation("cost-1", "cost", 1, 0.01)
    observations.append(_observation("cost-2", "cost", 2, 0.09))

    assert _evaluate(observations).status == "INDETERMINATE_NON_MONOTONIC"


@pytest.mark.parametrize(
    ("observations", "overrides", "message"),
    [
        (
            [_observation("base", "baseline", 0, 0.1)],
            {},
            "至少",
        ),
        (
            _passing_observations()[:-1],
            {},
            "精确覆盖",
        ),
        (
            _passing_observations(),
            {"maximum_return_degradation": {"cost": 0.1}},
            "精确覆盖",
        ),
    ],
)
def test_incomplete_or_ambiguous_matrix_fails_closed(observations, overrides, message) -> None:
    with pytest.raises(PerturbationError, match=message):
        _evaluate(observations, **overrides)


def test_perturbation_policy_has_no_defaults() -> None:
    signature = inspect.signature(evaluate_perturbation_matrix)
    for name in (
        "candidate_id",
        "baseline_scenario_id",
        "required_dimensions",
        "maximum_return_degradation",
        "maximum_allowed_improvement",
    ):
        assert signature.parameters[name].default is inspect.Parameter.empty
