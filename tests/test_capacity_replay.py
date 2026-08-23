from __future__ import annotations

import hashlib
import inspect

import numpy as np
import pandas as pd
import pytest

from src.anti_overfit.capacity_replay import (
    CapacityReplayError,
    CapacityReplayObservation,
    evaluate_capacity_replay,
    replay_runner_capacity,
)
from src.backtest.costs import CostConfig
from src.backtest.runner import DailyBacktestRunner, Strategy

_SCENARIO_HASH = hashlib.sha256(b"fixed-capacity-scenario").hexdigest()


def _observation(
    aum: float,
    *,
    dealt: int,
    total_return: float = 0.01,
    scenario_hash: str = _SCENARIO_HASH,
) -> CapacityReplayObservation:
    return CapacityReplayObservation(
        aum=aum,
        total_return=total_return,
        requested_shares=100,
        dealt_shares=dealt,
        total_cost=aum / 10_000,
        trade_count=1,
        order_count=1,
        rejected_order_count=int(dealt == 0),
        partial_order_count=int(0 < dealt < 100),
        ledger_hash=hashlib.sha256(f"ledger-{aum}".encode()).hexdigest(),
        scenario_hash=scenario_hash,
    )


def _evaluate(observations, **overrides):
    arguments = {
        "baseline_aum": 1_000.0,
        "minimum_quantity_fill_ratio": 0.7,
        "maximum_return_degradation": 0.01,
    }
    arguments.update(overrides)
    return evaluate_capacity_replay(observations, **arguments)


def test_capacity_report_brackets_only_observed_aum_and_is_order_independent() -> None:
    observations = [
        _observation(1_000.0, dealt=100),
        _observation(2_000.0, dealt=80),
        _observation(4_000.0, dealt=50),
    ]

    first = _evaluate(observations)
    second = _evaluate(list(reversed(observations)))

    assert first == second
    assert first.capacity_status == "BRACKETED"
    assert first.supported_aum_lower_bound == 2_000.0
    assert first.first_ineligible_aum == 4_000.0
    assert first.research_ready is False
    assert first.to_dict()["fill_ratio_definition"] == (
        "aggregate_dealt_shares/aggregate_desired_shares"
    )
    assert len(first.report_hash) == 64


def test_capacity_reports_lower_bound_when_grid_never_fails() -> None:
    report = _evaluate(
        [
            _observation(1_000.0, dealt=100),
            _observation(2_000.0, dealt=90),
        ]
    )

    assert report.capacity_status == "LOWER_BOUND_ONLY"
    assert report.supported_aum_lower_bound == 2_000.0
    assert report.first_ineligible_aum is None
    assert "capacity_not_bracketed_by_tested_grid" in report.blockers


def test_non_monotonic_capacity_curve_is_indeterminate() -> None:
    report = _evaluate(
        [
            _observation(1_000.0, dealt=100),
            _observation(2_000.0, dealt=50),
            _observation(3_000.0, dealt=80),
        ]
    )

    assert report.capacity_status == "INDETERMINATE_NON_MONOTONIC"
    assert report.supported_aum_lower_bound is None
    assert report.first_ineligible_aum is None
    assert "non_monotonic_capacity_curve" in report.blockers


def test_return_improvement_is_exposed_instead_of_silently_treated_as_capacity() -> None:
    report = _evaluate(
        [
            _observation(1_000.0, dealt=100, total_return=0.01),
            _observation(2_000.0, dealt=100, total_return=0.02),
        ]
    )

    assert report.return_improvement_observed is True
    assert "return_improvement_requires_explanation" in report.blockers


@pytest.mark.parametrize(
    ("observations", "message"),
    [
        ([_observation(1_000.0, dealt=100)], "至少需要两个"),
        (
            [
                _observation(1_000.0, dealt=100),
                _observation(1_000.0, dealt=80),
            ],
            "不得重复",
        ),
        (
            [
                _observation(1_000.0, dealt=100),
                _observation(2_000.0, dealt=80, scenario_hash="b" * 64),
            ],
            "scenario_hash",
        ),
    ],
)
def test_incomparable_replay_evidence_fails_closed(observations, message: str) -> None:
    with pytest.raises(CapacityReplayError, match=message):
        _evaluate(observations)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"baseline_aum": 2_000.0}, "最小"),
        ({"minimum_quantity_fill_ratio": 1.1}, "minimum_quantity_fill_ratio"),
        ({"maximum_return_degradation": -0.1}, "maximum_return_degradation"),
    ],
)
def test_capacity_policy_requires_valid_explicit_thresholds(override, message: str) -> None:
    with pytest.raises(CapacityReplayError, match=message):
        _evaluate(
            [
                _observation(1_000.0, dealt=100),
                _observation(2_000.0, dealt=80),
            ],
            **override,
        )


class _Exchange:
    def __init__(self, quote_df: pd.DataFrame):
        self.quote_df = quote_df
        dates = quote_df.index.get_level_values("datetime")
        self.start_time = dates.min()
        self.end_time = dates.max()


class _FullAllocation(Strategy):
    def generate_target(self, trade_date, current_holdings, history, cash):
        return {"000001.SZ": 1.0}


def _quotes() -> pd.DataFrame:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    index = pd.MultiIndex.from_arrays(
        [dates, ["000001.SZ"] * len(dates)],
        names=["datetime", "instrument"],
    )
    prices = np.full(len(dates), 10.0)
    return pd.DataFrame(
        {
            "$open": prices,
            "$high": prices,
            "$low": prices,
            "$close": prices,
            "$pre_close": prices,
            "$volume": np.full(len(dates), 150.0),
            "$factor": np.ones(len(dates)),
            "$adj_open": prices,
            "$adj_high": prices,
            "$adj_low": prices,
            "$adj_close": prices,
            "$adj_pre_close": prices,
            "suspended": False,
            "limit_buy": False,
            "limit_sell": False,
        },
        index=index,
    )


def _runner(aum: float) -> DailyBacktestRunner:
    return DailyBacktestRunner(
        exchange=_Exchange(_quotes()),
        strategy=_FullAllocation(),
        init_cash=aum,
        cost_cfg=CostConfig(
            commission_rate=0.0,
            commission_min=0.0,
            stamp_tax_rate=0.0,
            transfer_fee_rate=0.0,
            slippage_rate=0.0,
            impact_rate=0.0,
            trade_unit=1,
            volume_participation=1.0,
            volume_reference="previous_day",
            volume_unit_multiplier=1.0,
            stamp_tax_mode="fixed",
            transfer_fee_mode="fixed",
        ),
        corporate_action_mode="none",
    )


def test_existing_daily_runner_is_replayed_at_each_aum() -> None:
    report = replay_runner_capacity(
        [1_000.0, 2_000.0, 4_000.0],
        runner_factory=_runner,
        scenario_hash=_SCENARIO_HASH,
        baseline_aum=1_000.0,
        minimum_quantity_fill_ratio=0.7,
        maximum_return_degradation=0.0,
    )

    assert report.capacity_status == "BRACKETED"
    assert report.supported_aum_lower_bound == 2_000.0
    assert report.first_ineligible_aum == 4_000.0
    assert [item.observation.quantity_fill_ratio for item in report.assessments] == pytest.approx(
        [1.0, 0.8, 400 / 750]
    )
    assert len({item.observation.ledger_hash for item in report.assessments}) == 3
    assert all(item.observation.total_cost == 0 for item in report.assessments)


def test_runner_replay_rejects_wrong_aum_before_execution() -> None:
    with pytest.raises(CapacityReplayError, match="init_cash"):
        replay_runner_capacity(
            [1_000.0, 2_000.0],
            runner_factory=lambda _: _runner(999.0),
            scenario_hash=_SCENARIO_HASH,
            baseline_aum=1_000.0,
            minimum_quantity_fill_ratio=0.7,
            maximum_return_degradation=0.0,
        )


def test_capacity_replay_has_no_policy_defaults() -> None:
    for function in (evaluate_capacity_replay, replay_runner_capacity):
        signature = inspect.signature(function)
        for name in (
            "baseline_aum",
            "minimum_quantity_fill_ratio",
            "maximum_return_degradation",
        ):
            assert signature.parameters[name].default is inspect.Parameter.empty
