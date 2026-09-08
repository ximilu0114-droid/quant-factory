"""参数寻优的单元测试。

用 monkeypatch 替换 FileFeatureExchange / DailyBacktestRunner，
让 BacktestContext 与 _run_slice 完全脱离真实数据，跑得极快。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.costs import CostConfig
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.optimization.param_opt import (
    BacktestContext,
    Categorical,
    FloatRange,
    IntRange,
    StrategySpec,
    _to_finite,
    _train_validate_slices,
    optimize_grid,
    save_opt_result,
    summarize,
)

# ============= 合成策略 + stub =============


class AlwaysWinStrategy:
    """合成策略：short_window 越大 sharpe 越高。"""

    def __init__(self, short_window: int = 5, top_n: int = 5, weight: float = 0.5) -> None:
        self.short_window = short_window
        self.top_n = top_n
        self.weight = weight

    def generate_target(self, *args, **kwargs) -> dict[str, float]:
        return {"000001.SZ": self.weight}


def _make_fake_result(strategy: AlwaysWinStrategy, n_days: int = 60) -> _FakeResult:
    # base 跟 short_window 成正比（10x 噪声），保证 sharpe 排序稳定
    base = 0.002 * strategy.short_window
    noise = np.random.default_rng(seed=strategy.short_window).normal(0, 0.002, n_days)
    daily_returns = base + noise
    nav = 1_000_000 * np.cumprod(1 + daily_returns)
    idx = pd.date_range("2024-01-02", periods=n_days, freq="D")
    nav_series = pd.Series(nav, index=idx, name="nav")
    return _FakeResult(
        daily=pd.DataFrame({"nav": nav_series}),
        n_trades=10,
        n_buy=5,
        n_sell=5,
        n_days=n_days,
        init_cash=1_000_000,
        final_value=float(nav[-1]),
        total_return=float(nav[-1] / 1_000_000 - 1),
        annual_return=float(daily_returns.mean() * 244),
        max_drawdown=-0.05,
        sharpe=0.0,
        start_date=idx[0],
        end_date=idx[-1],
    )


class _FakeResult:
    """与 BacktestResult 字段对齐的最小 stub。"""

    def __init__(
        self,
        *,
        daily,
        n_trades,
        n_buy,
        n_sell,
        n_days,
        init_cash,
        final_value,
        total_return,
        annual_return,
        max_drawdown,
        sharpe,
        start_date,
        end_date,
    ) -> None:
        self.daily = daily
        self.trades: list = []
        self.orders: list = []
        self.holdings: list = []
        self.corporate_actions: list = []
        self.n_trades = n_trades
        self.n_buy = n_buy
        self.n_sell = n_sell
        self.n_days = n_days
        self.init_cash = init_cash
        self.final_value = final_value
        self.total_return = total_return
        self.annual_return = annual_return
        self.max_drawdown = max_drawdown
        self.sharpe = sharpe
        self.total_commission = 0.0
        self.total_stamp_tax = 0.0
        self.total_transfer_fee = 0.0
        self.total_impact_cost = 0.0
        self.total_corporate_action_cash = 0.0
        self.total_corporate_action_receivable = 0.0
        self.start_date = start_date
        self.end_date = end_date


class _StubRunner:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def run(self) -> _FakeResult:
        return _make_fake_result(self.kwargs["strategy"])


class _StubExchange:
    def __init__(self, *args, **kwargs) -> None:
        self.kwargs = kwargs

    quote_df = pd.DataFrame()
    coverage_diagnostics: ClassVar[dict[str, object]] = {}
    factor_diagnostics: ClassVar[dict[str, object]] = {
        "missing_factor_rows": 0,
        "missing_factor_codes": [],
    }
    rule_diagnostics: ClassVar[dict[str, object]] = {
        "rows": 0,
        "st_status_unknown_rows": 0,
        "limit_rule_unknown_rows": 0,
    }
    start_time = pd.Timestamp("2024-01-02")
    end_time = pd.Timestamp("2024-12-31")


@pytest.fixture
def patched(monkeypatch):
    from src.optimization import param_opt

    monkeypatch.setattr(param_opt, "DailyBacktestRunner", _StubRunner)
    monkeypatch.setattr(param_opt, "FileFeatureExchange", _StubExchange)


def _make_ctx() -> BacktestContext:
    return BacktestContext(
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        train_end="2024-09-30",
        valid_end="2024-12-31",
        warmup_days=60,
        cost_cfg=CostConfig(),
    )


def test_backtest_context_forwards_point_in_time_universe_to_runner(monkeypatch):
    from src.optimization import param_opt

    sentinel = object()
    runner_kwargs = {}

    class CapturingRunner(_StubRunner):
        def __init__(self, **kwargs) -> None:
            runner_kwargs.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(param_opt, "DailyBacktestRunner", CapturingRunner)
    monkeypatch.setattr(param_opt, "FileFeatureExchange", _StubExchange)
    context = BacktestContext(
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        train_end="2024-09-30",
        valid_end="2024-12-31",
        warmup_days=60,
        cost_cfg=CostConfig(),
        point_in_time_universe=sentinel,
    )
    spec = StrategySpec(name="pit", strategy_cls=AlwaysWinStrategy, space={})

    param_opt._run_slice(
        spec,
        {},
        context,
        slice_start="2024-01-02",
        slice_end="2024-09-30",
    )

    assert runner_kwargs["point_in_time_universe"] is sentinel


# ============= 搜索空间数据类 =============


def test_int_range_validation():
    with pytest.raises(TypeError):
        IntRange(1.5, 5)
    with pytest.raises(ValueError):
        IntRange(10, 5)
    r = IntRange(3, 7)
    assert r.low == 3 and r.high == 7


def test_float_range_validation():
    with pytest.raises(ValueError):
        FloatRange(float("inf"), 1.0)
    with pytest.raises(ValueError):
        FloatRange(2.0, 1.0)
    r = FloatRange(0.1, 0.5)
    assert r.low == 0.1 and r.high == 0.5


def test_categorical_validation():
    with pytest.raises(ValueError):
        Categorical(())
    with pytest.raises(ValueError):
        Categorical((1, 1, 2))
    c = Categorical(("a", "b", "c"))
    assert c.choices == ("a", "b", "c")


def test_to_finite_handles_nan_inf():
    assert _to_finite(float("nan")) == -float("inf")
    assert _to_finite(float("inf")) == -float("inf")
    assert _to_finite(0.5) == 0.5
    assert _to_finite(None) == -float("inf")


# ============= 切分 =============


def test_train_validate_slices_raises_when_invalid(patched):
    ctx = _make_ctx()
    ctx.train_end = "2024-09-30"
    ctx.valid_end = "2024-09-30"
    with pytest.raises(ValueError):
        _train_validate_slices(ctx)


def test_train_validate_slices_returns_correct_dates(patched):
    ctx = _make_ctx()
    train_start, train_end, valid_start, valid_end = _train_validate_slices(ctx)
    assert train_start == "2024-01-02"
    assert train_end == "2024-09-30"
    assert valid_start == "2024-10-01"
    assert valid_end == "2024-12-31"


# ============= BacktestContext 校验 =============


def test_backtest_context_rejects_empty_pool(patched):
    with pytest.raises(ValueError, match="pool"):
        BacktestContext(
            pool=[],
            start="2024-01-02",
            end="2024-12-31",
            warmup_days=60,
            cost_cfg=CostConfig(),
        )


def test_backtest_context_rejects_bad_dates(patched):
    with pytest.raises(ValueError, match="start"):
        BacktestContext(
            pool=["X"],
            start="2024-12-31",
            end="2024-01-02",
            warmup_days=60,
            cost_cfg=CostConfig(),
        )


# ============= optimize_grid 行为 =============


def test_optimize_grid_picks_max_sharpe(patched):
    spec = StrategySpec(
        name="always_win",
        strategy_cls=AlwaysWinStrategy,
        space={
            "short_window": IntRange(2, 10),
            "top_n": IntRange(2, 5),
        },
        fixed_params={"weight": 0.5},
    )
    res = optimize_grid(
        spec, _make_ctx(), grid={"short_window": [3, 5, 10], "top_n": [3]}, objective="sharpe"
    )
    assert res.best_params["short_window"] == 10
    assert res.best_value > 0
    assert res.best_train_metrics["sharpe"] == res.best_value
    assert res.best_valid_metrics is not None
    assert res.n_trials == 3


def test_optimize_grid_registers_every_train_attempt_and_best_validation(
    patched,
    tmp_path,
):
    spec = StrategySpec(
        name="always_win",
        strategy_cls=AlwaysWinStrategy,
        space={"short_window": IntRange(2, 10), "top_n": IntRange(2, 5)},
        fixed_params={"weight": 0.5},
    )
    registry = ExperimentRegistry(tmp_path / "experiments.sqlite3")

    result = optimize_grid(
        spec,
        _make_ctx(),
        grid={"short_window": [3, 10], "top_n": [3]},
        objective="sharpe",
        experiment_registry=registry,
        experiment_context={"run_id": "test", "snapshot_id": "sealed-1"},
    )

    assert result.family_id is not None
    attempts = registry.attempts(result.family_id)
    completed = [event for event in attempts if event.status is not ExperimentStatus.STARTED]
    assert {(event.attempt_number, event.stage) for event in completed} == {
        (0, "train"),
        (1, "train"),
        (0, "valid"),
    }
    assert all(event.status is ExperimentStatus.SUCCESS for event in completed)
    assert [event.status for event in attempts] == [
        ExperimentStatus.STARTED,
        ExperimentStatus.SUCCESS,
        ExperimentStatus.STARTED,
        ExperimentStatus.SUCCESS,
        ExperimentStatus.STARTED,
        ExperimentStatus.SUCCESS,
    ]
    assert len(result.trials) == 2


def test_optimize_grid_rejects_grid_outside_space(patched):
    spec = StrategySpec(
        name="always_win",
        strategy_cls=AlwaysWinStrategy,
        space={"short_window": IntRange(2, 10)},
    )
    with pytest.raises(ValueError, match="search space"):
        optimize_grid(spec, _make_ctx(), grid={"missing_param": [1, 2]})


def test_optimize_grid_rejects_empty_grid(patched):
    spec = StrategySpec(
        name="always_win",
        strategy_cls=AlwaysWinStrategy,
        space={"short_window": IntRange(2, 10)},
    )
    with pytest.raises(ValueError, match="grid 不能为空"):
        optimize_grid(spec, _make_ctx(), grid={})


# ============= 保存与汇总 =============


def test_save_opt_result(tmp_path, patched):
    spec = StrategySpec(
        name="always_win",
        strategy_cls=AlwaysWinStrategy,
        space={"short_window": IntRange(2, 4), "top_n": IntRange(2, 3)},
        fixed_params={"weight": 0.5},
    )
    res = optimize_grid(spec, _make_ctx(), grid={"short_window": [3, 4], "top_n": [3]})
    out = tmp_path / "opt.json"
    save_opt_result(res, out)
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["spec_name"] == "always_win"
    assert payload["n_trials"] == 2
    assert len(payload["trials"]) == 2


def test_summarize_contains_key_fields(patched):
    spec = StrategySpec(
        name="always_win",
        strategy_cls=AlwaysWinStrategy,
        space={"short_window": IntRange(3, 5), "top_n": IntRange(3, 4)},
        fixed_params={"weight": 0.5},
    )
    res = optimize_grid(spec, _make_ctx(), grid={"short_window": [3], "top_n": [3]})
    text = summarize(res)
    assert "always_win" in text
    assert "best params" in text
    assert "train 指标" in text
    assert "valid 指标" in text
