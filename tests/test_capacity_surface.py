from __future__ import annotations

import hashlib
import inspect

import numpy as np
import pandas as pd
import pytest

from src.anti_overfit.capacity_surface import (
    CapacitySurfaceError,
    replay_runner_capacity_surface,
)
from src.backtest.costs import CostConfig
from src.backtest.runner import DailyBacktestRunner, Strategy


class _Exchange:
    def __init__(self, frame: pd.DataFrame):
        self.quote_df = frame
        dates = frame.index.get_level_values("datetime")
        self.start_time = dates.min()
        self.end_time = dates.max()


class _FullAllocation(Strategy):
    def generate_target(self, trade_date, current_holdings, history, cash):
        return {"000001.SZ": 1.0}


def _quotes(volume: float) -> pd.DataFrame:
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
            "$volume": np.full(len(dates), volume),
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


def _runner(aum, scenario):
    volume = 150.0 if scenario.liquidity_floor == 0 else 100.0
    return DailyBacktestRunner(
        exchange=_Exchange(_quotes(volume)),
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
            volume_participation=scenario.participation_rate,
            volume_reference="previous_day",
            volume_unit_multiplier=1.0,
            stamp_tax_mode="fixed",
            transfer_fee_mode="fixed",
        ),
        corporate_action_mode="none",
    )


def _surface(**overrides):
    arguments = {
        "candidate_id": "candidate-a",
        "aum_grid": (1_000.0, 2_000.0),
        "participation_rates": (0.5, 1.0),
        "liquidity_universes": {
            0.0: hashlib.sha256(b"all").hexdigest(),
            1_000_000.0: hashlib.sha256(b"liquid").hexdigest(),
        },
        "runner_factory": _runner,
        "baseline_aum": 1_000.0,
        "minimum_quantity_fill_ratio": 0.4,
        "maximum_return_degradation": 0.0,
        "max_replays": 8,
    }
    arguments.update(overrides)
    return replay_runner_capacity_surface(**arguments)


def test_capacity_surface_replays_every_dimension_serially() -> None:
    report = _surface()

    assert report.replay_count == 8
    assert len(report.slices) == 4
    assert report.participation_rates == (0.5, 1.0)
    assert report.liquidity_floors == (0.0, 1_000_000.0)
    assert all(len(item.capacity.assessments) == 2 for item in report.slices)
    assert len(report.report_hash) == 64
    assert report.research_ready is False
    assert "locked_oos_not_evaluated" in report.blockers


def test_capacity_surface_rejects_oversized_work_before_runner_creation() -> None:
    calls: list[object] = []

    with pytest.raises(CapacitySurfaceError, match="超过 max_replays"):
        _surface(
            runner_factory=lambda *args: calls.append(args),
            max_replays=7,
        )
    assert calls == []


def test_runner_must_apply_the_requested_participation_rate() -> None:
    def wrong_runner(aum, scenario):
        runner = _runner(aum, scenario)
        runner.cost_cfg.volume_participation = 0.123
        return runner

    with pytest.raises(CapacitySurfaceError, match="volume_participation"):
        _surface(runner_factory=wrong_runner)


def test_zero_participation_is_rejected_instead_of_meaning_unlimited() -> None:
    with pytest.raises(CapacitySurfaceError, match="participation_rates"):
        _surface(participation_rates=(0.0,))


def test_capacity_surface_has_no_policy_or_work_defaults() -> None:
    signature = inspect.signature(replay_runner_capacity_surface)
    for name in (
        "candidate_id",
        "baseline_aum",
        "minimum_quantity_fill_ratio",
        "maximum_return_degradation",
        "max_replays",
    ):
        assert signature.parameters[name].default is inspect.Parameter.empty
