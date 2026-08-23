from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from src.anti_overfit.family_statistics import (
    FamilyStatisticsError,
    evaluate_oos_candidate_family,
)


def _family(*, periods: int = 120) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=periods)
    phase = np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            "candidate-a": 0.0012 + 0.003 * np.sin(phase / 5.0),
            "candidate-b": 0.0002 + 0.003 * np.cos(phase / 7.0),
            "candidate-c": -0.0003 + 0.003 * np.sin(phase / 9.0),
        },
        index=dates,
    )


def _evaluate(frame: pd.DataFrame, **overrides):
    arguments = {
        "family_candidate_count": frame.shape[1],
        "n_resamples": 999,
        "expected_block_length": 5.0,
        "confidence_level": 0.95,
        "trading_days_per_year": 244,
        "seed": 17,
    }
    arguments.update(overrides)
    return evaluate_oos_candidate_family(frame, **arguments)


def test_family_statistics_are_deterministic_and_use_one_shared_calendar() -> None:
    frame = _family()

    first = _evaluate(frame)
    second = _evaluate(frame.copy())

    assert first == second
    assert first.best_candidate_id == "candidate-a"
    assert first.scored_candidate_count == 3
    assert first.family_candidate_count == 3
    assert first.reality_check_status == "COMPUTED_FULL_FAMILY"
    assert first.dsr_status == "COMPUTED"
    assert first.family_reality_check_p_value < 0.05
    assert all(item.deflated_sharpe_probability is not None for item in first.candidates)
    assert len(first.dates_hash) == 64
    assert len(first.report_hash) == 64
    assert first.research_ready is False
    assert "locked_oos_not_evaluated" in first.blockers


def test_all_recorded_candidates_are_required_for_dsr_but_not_hidden_from_report() -> None:
    report = _evaluate(_family(), family_candidate_count=5)

    assert report.scored_candidate_count == 3
    assert report.family_candidate_count == 5
    assert report.reality_check_status == "INDETERMINATE_UNSCORED_ATTEMPTS"
    assert report.family_reality_check_p_value is None
    assert report.scored_subset_reality_check_p_value < 0.05
    assert report.dsr_status == "INDETERMINATE_UNSCORED_ATTEMPTS"
    assert report.expected_max_daily_sharpe is None
    assert all(item.deflated_sharpe_probability is None for item in report.candidates)
    assert "indeterminate_unscored_attempts" in report.blockers


def test_candidate_column_order_does_not_change_family_evidence() -> None:
    frame = _family()

    assert _evaluate(frame) == _evaluate(frame.loc[:, list(reversed(frame.columns))])


def test_constant_candidate_makes_dsr_indeterminate_instead_of_fabricating_zero() -> None:
    frame = _family()
    frame["candidate-c"] = 0.001

    report = _evaluate(frame)

    assert report.dsr_status == "INDETERMINATE_UNDEFINED_SHARPE"
    constant = next(item for item in report.candidates if item.candidate_id == "candidate-c")
    assert constant.daily_sharpe is None
    assert constant.annualized_sharpe is None
    assert constant.deflated_sharpe_probability is None


def test_stationary_bootstrap_configuration_is_explicit_and_changes_evidence_hash() -> None:
    signature = inspect.signature(evaluate_oos_candidate_family)
    for name in (
        "family_candidate_count",
        "n_resamples",
        "expected_block_length",
        "confidence_level",
        "trading_days_per_year",
        "seed",
    ):
        assert signature.parameters[name].default is inspect.Parameter.empty

    short_blocks = _evaluate(_family(), expected_block_length=2.0)
    long_blocks = _evaluate(_family(), expected_block_length=20.0)
    assert short_blocks.report_hash != long_blocks.report_hash


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda frame: frame.iloc[::-1], "严格递增"),
        (lambda frame: frame.rename(columns={"candidate-b": "candidate-a"}), "不得重复"),
        (lambda frame: frame.assign(**{"candidate-a": np.nan}), "NaN/Infinity"),
        (lambda frame: frame.iloc[:3], "至少需要 4"),
    ],
)
def test_invalid_family_matrix_fails_closed(mutator, message: str) -> None:
    with pytest.raises(FamilyStatisticsError, match=message):
        _evaluate(mutator(_family()))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"family_candidate_count": 2}, "不得小于"),
        ({"n_resamples": 1}, "n_resamples"),
        ({"expected_block_length": 0.5}, "expected_block_length"),
        ({"expected_block_length": 121}, "expected_block_length"),
        ({"confidence_level": 1.0}, "confidence_level"),
        ({"trading_days_per_year": 0}, "trading_days_per_year"),
        ({"seed": True}, "seed"),
    ],
)
def test_invalid_research_configuration_fails_closed(override, message: str) -> None:
    with pytest.raises(FamilyStatisticsError, match=message):
        _evaluate(_family(), **override)
