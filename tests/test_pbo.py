from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from src.anti_overfit.pbo import PBOError, estimate_probability_of_backtest_overfitting


def _matrix(periods: int = 120) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=periods)
    block = np.arange(periods) // 20
    alternating = np.where(block % 2 == 0, 0.01, -0.01)
    return pd.DataFrame(
        {
            "stable": 0.001 + 0.002 * np.sin(np.arange(periods) / 5.0),
            "regime-fit": alternating + 0.0001,
            "weak": -0.0005 + 0.002 * np.cos(np.arange(periods) / 7.0),
        },
        index=dates,
    )


def _estimate(frame: pd.DataFrame, **overrides):
    arguments = {
        "family_candidate_count": frame.shape[1],
        "n_blocks": 6,
        "selection_metric": "mean",
        "max_combinations": 20,
    }
    arguments.update(overrides)
    return estimate_probability_of_backtest_overfitting(frame, **arguments)


def test_pbo_uses_all_exact_symmetric_combinations_and_is_deterministic() -> None:
    frame = _matrix()

    first = _estimate(frame)
    second = _estimate(frame.loc[:, list(reversed(frame.columns))])

    assert first == second
    assert first.status == "COMPUTED_FULL_FAMILY"
    assert first.combination_count == 20
    assert sum(first.block_sizes) == len(frame)
    assert first.probability_of_backtest_overfitting is not None
    assert 0 <= first.probability_of_backtest_overfitting <= 1
    assert len(first.report_hash) == 64
    assert first.research_ready is False
    assert "locked_oos_not_evaluated" in first.blockers


def test_unscored_attempts_and_selection_ties_are_indeterminate() -> None:
    incomplete = _estimate(_matrix(), family_candidate_count=4)
    assert incomplete.status == "INDETERMINATE_UNSCORED_ATTEMPTS"
    assert incomplete.probability_of_backtest_overfitting is None

    tied = _matrix()
    tied["weak"] = tied["stable"]
    report = _estimate(tied)
    assert report.status == "INDETERMINATE_SELECTION_TIES"
    assert report.selection_tie_count > 0
    assert report.probability_of_backtest_overfitting is None


def test_combination_cap_rejects_instead_of_sampling_paths() -> None:
    with pytest.raises(PBOError, match="超过 max_combinations"):
        _estimate(_matrix(), max_combinations=19)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"n_blocks": 5}, "偶数"),
        ({"n_blocks": 2}, "n_blocks"),
        ({"selection_metric": "sortino"}, "selection_metric"),
        ({"family_candidate_count": 2}, "不得小于"),
        ({"max_combinations": 0}, "max_combinations"),
    ],
)
def test_invalid_configuration_fails_closed(override, message: str) -> None:
    with pytest.raises(PBOError, match=message):
        _estimate(_matrix(), **override)


def test_pbo_has_no_result_affecting_defaults() -> None:
    signature = inspect.signature(estimate_probability_of_backtest_overfitting)
    for name in (
        "family_candidate_count",
        "n_blocks",
        "selection_metric",
        "max_combinations",
    ):
        assert signature.parameters[name].default is inspect.Parameter.empty
