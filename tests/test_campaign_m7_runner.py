"""Real daily-runner arithmetic on invented quotes; no production data authority."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from src.anti_overfit.m7_artifact_replay import _active_return_matrix
from src.data_access import DateWindow
from src.data_layer.benchmark import BenchmarkLevelObservation, SealedBenchmarkSeries
from src.experiments.campaign_evidence import _curve
from src.optimization.m6 import UnifiedStrategyCandidate, _run_strategy_slice
from src.optimization.orchestrator import OptimizationCandidate
from src.optimization.param_opt import BacktestContext
from tests.test_backtest_runner import DateTargets, FakeExchange, make_quotes, zero_cost_config


def test_real_m6_trace_and_m7_replay_have_exact_normalized_active_returns():
    """Persisted normalized NAV arithmetic must match before any campaign statistics."""
    days = pd.bdate_range("2024-01-02", periods=18)
    dates = [day.date().isoformat() for day in days]
    opens = [29.13 + index * 0.11 + (index % 3) * 0.07 for index in range(len(days))]
    closes = [value + (0.17 if index % 2 else -0.13) for index, value in enumerate(opens)]
    quotes = make_quotes(
        dates,
        opens=opens,
        closes=closes,
        volumes=[1_000_000.0] * len(days),
        pre_closes=[29.00, *closes[:-1]],
    )
    quotes.index = pd.MultiIndex.from_arrays(
        [quotes.index.get_level_values("datetime"), ["000001.SZ"] * len(days)],
        names=["datetime", "instrument"],
    )
    # A real runner consumes this explicit invented quote table. Avoid constructing
    # a data certification or substituting a runner/metric function in this test.
    context = object.__new__(BacktestContext)
    context.exchange = FakeExchange(quotes)
    context.init_cash = 123_456.789
    context.cost_cfg = zero_cost_config(commission_rate=0.00019, slippage_rate=0.00031)
    context.start, context.end = dates[8], dates[-1]
    context.signal_price = "adjusted"
    context.corporate_actions = "none"
    context.max_stale_mark_sessions = 20
    context.point_in_time_universe = None
    levels = [3029.137 + index * 0.277 + (index % 4) * 0.093 for index in range(len(days))]
    benchmark = SealedBenchmarkSeries(
        snapshot_id="synthetic-m7-arithmetic",
        manifest_hash="b" * 64,
        authorized_window=DateWindow(dates[0], dates[-1]),
        index_code="000300.SH",
        observations=tuple(
            BenchmarkLevelObservation(day.date(), level, levels[index - 1] if index else level)
            for index, (day, level) in enumerate(zip(days, levels, strict=True))
        ),
        first_available_at=datetime(2024, 1, 2, tzinfo=UTC),
        last_available_at=datetime(2024, 1, 25, tzinfo=UTC),
        series_hash="a" * 64,
    )
    candidates = tuple(
        UnifiedStrategyCandidate(
            OptimizationCandidate("parameters", {"parameters": {"weight": weight}}),
            lambda weight=weight: DateTargets({}, {"000001.SZ": weight}),
        )
        for weight in (0.37, 0.61)
    )
    expected = {}
    traces = {}
    for candidate in candidates:
        collected = []
        for start, end in ((dates[0], dates[7]), (dates[8], dates[-1])):
            _run_strategy_slice(
                candidate.strategy_factory(),
                context,
                start=start,
                end=end,
                benchmark=benchmark,
                trace_sink=collected.append,
            )
        # JSON disk serialization preserves these exact float64 round trips.
        stored = json.loads(json.dumps(collected, allow_nan=False))
        assert len(stored) == 2
        assert all(
            trace["portfolio_nav"][0] == trace["benchmark_nav"][0] == 1.0 for trace in stored
        )
        assert all(trace["n_trades"] > 0 for trace in stored)
        _, _, active = _curve(stored[1], DateWindow(context.start, context.end), "validation")
        expected[candidate.candidate.candidate_id] = active
        traces[candidate.candidate.candidate_id] = stored
    observed, summaries = _active_return_matrix(
        candidates=candidates, context=context, benchmark=benchmark
    )
    assert observed.equals(pd.DataFrame(expected))
    assert np.isfinite(observed.to_numpy()).all()
    assert observed.nunique().gt(1).all()
    assert set(summaries) == set(traces)
    assert all(summaries[key]["n_days"] == len(days[8:]) for key in summaries)
    assert observed.index.min().date() == date.fromisoformat(dates[9])
