"""P5.6 参数平原的单元测试。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.anti_overfit.robustness import (
    ParamSpec,
    PlateauResult,
    _rate_plateau,
    parameter_plateau,
    perturb_params,
)

# ============= ParamSpec =============


def test_param_spec_basic():
    s = ParamSpec("window", base_value=20, low_pct=0.9, high_pct=1.1, is_int=True)
    assert s.name == "window"
    assert s.base_value == 20


def test_param_spec_rejects_invalid_range():
    with pytest.raises(ValueError, match="low_pct"):
        ParamSpec("a", 1.0, low_pct=1.1, high_pct=0.9)
    with pytest.raises(ValueError, match="low_pct"):
        ParamSpec("a", 1.0, low_pct=0, high_pct=1.1)
    with pytest.raises(ValueError, match="base_value"):
        ParamSpec("a", 0, low_pct=0.9, high_pct=1.1)


def test_param_spec_sample_within_range():
    import numpy as np

    s = ParamSpec("x", base_value=10.0, low_pct=0.9, high_pct=1.1)
    rng = np.random.default_rng(0)
    for _ in range(100):
        v = s.sample(rng)
        assert 9.0 <= v <= 11.0


def test_param_spec_int_round():
    import numpy as np

    s = ParamSpec("x", base_value=10.0, low_pct=0.9, high_pct=1.1, is_int=True)
    rng = np.random.default_rng(0)
    v = s.sample(rng)
    assert isinstance(v, int)


# ============= perturb_params =============


def test_perturb_params_count():
    specs = [ParamSpec("a", 1.0, 0.9, 1.1), ParamSpec("b", 10.0, 0.5, 1.5)]
    out = perturb_params(specs, n_samples=20, seed=0)
    assert len(out) == 20
    for p in out:
        assert "a" in p and "b" in p
        assert 0.9 <= p["a"] <= 1.1
        assert 5.0 <= p["b"] <= 15.0


def test_perturb_params_rejects_empty():
    with pytest.raises(ValueError, match="specs"):
        perturb_params([], n_samples=5)


def test_perturb_params_rejects_zero_n():
    with pytest.raises(ValueError, match="n_samples"):
        perturb_params([ParamSpec("a", 1.0)], n_samples=0)


# ============= _rate_plateau =============


def test_rate_plateau():
    assert _rate_plateau(0.9) == "good"
    assert _rate_plateau(0.7) == "good"
    assert _rate_plateau(0.5) == "fair"
    assert _rate_plateau(0.3) == "fair"
    assert _rate_plateau(0.1) == "poor"
    assert _rate_plateau(0.0) == "poor"


# ============= parameter_plateau 端到端 =============


def _run_async(coro):
    return asyncio.run(coro)


def make_stub_with_sharpe(scenario: str, value: float):
    """根据 scenario 决定 stub 返回的 sharpe。

    scenario:
    - 'flat': 始终返回 value（参数扰动不影响 sharpe → 高 plateau_ratio）
    - 'spike': 仅第一次调用（base）返回 value，其他返回 -1
    - 'random': 在 (value-0.1, value+0.1) 范围随机
    """
    state = {"call_idx": 0}

    def fake(strategy_obj, pool, start, end, cost_cfg, **kwargs):
        state["call_idx"] += 1
        if scenario == "flat":
            sharpe = value
        elif scenario == "spike":
            # 只有第一次调用（base）返回 value
            if state["call_idx"] == 1:
                sharpe = value
            else:
                sharpe = -1.0
        else:  # random
            import random

            sharpe = value + random.uniform(-0.1, 0.1)
        return {
            "start": start,
            "end": end,
            "n_days": 60,
            "total_return": sharpe * 0.1,
            "annual_return": sharpe * 0.1,
            "max_drawdown": -0.10,
            "sharpe": sharpe,
            "calmar": sharpe * 0.5,
            "volatility": 0.15,
            "win_rate": 0.55,
            "turnover": 0.5,
            "n_trades": 50,
        }

    return fake


def test_plateau_flat_scenario(monkeypatch):
    """flat 场景：所有参数扰动都给出相同 sharpe → plateau_ratio 应该接近 1.0。"""
    monkeypatch.setattr(
        "src.anti_overfit.robustness._run_backtest_sync", make_stub_with_sharpe("flat", value=1.5)
    )

    class Strat:
        def __init__(self, **k):
            pass

    specs = [ParamSpec("window", base_value=20, low_pct=0.9, high_pct=1.1, is_int=True)]
    progress = []
    result = _run_async(
        parameter_plateau(
            strategy_factory=Strat,
            strategy_name="flat",
            base_params={"window": 20},
            specs=specs,
            pool=["000001.SZ"],
            start="2024-01-01",
            end="2024-12-31",
            n_samples=30,
            on_sample_done=lambda i, pr: progress.append(i),
        )
    )
    assert isinstance(result, PlateauResult)
    assert result.n_samples == 30
    assert result.plateau_ratio == 1.0
    assert result.rating == "good"
    assert progress == list(range(30))


def test_plateau_forwards_same_point_in_time_universe_to_all_backtests(monkeypatch):
    sentinel = object()
    observed = []

    def capturing_backtest(strategy_obj, pool, start, end, cost_cfg, **kwargs):
        observed.append(kwargs["point_in_time_universe"])
        return {
            "start": start,
            "end": end,
            "n_days": 60,
            "total_return": 0.1,
            "annual_return": 0.1,
            "max_drawdown": -0.1,
            "sharpe": 1.0,
            "calmar": 1.0,
            "volatility": 0.15,
            "win_rate": 0.55,
            "turnover": 0.5,
            "n_trades": 10,
        }

    monkeypatch.setattr("src.anti_overfit.robustness._run_backtest_sync", capturing_backtest)

    class Strat:
        def __init__(self, **_kwargs):
            pass

    _run_async(
        parameter_plateau(
            strategy_factory=Strat,
            strategy_name="pit",
            base_params={"window": 20},
            specs=[ParamSpec("window", 20, is_int=True)],
            pool=["000001.SZ"],
            start="2024-01-01",
            end="2024-12-31",
            n_samples=2,
            point_in_time_universe=sentinel,
        )
    )

    assert observed == [sentinel, sentinel, sentinel]


def test_plateau_spike_scenario(monkeypatch):
    """spike 场景：base 表现好，但扰动都崩 → plateau_ratio = 0 (rating=poor)。"""
    monkeypatch.setattr(
        "src.anti_overfit.robustness._run_backtest_sync", make_stub_with_sharpe("spike", value=2.0)
    )

    class Strat:
        def __init__(self, **k):
            pass

    specs = [ParamSpec("window", base_value=20, low_pct=0.9, high_pct=1.1, is_int=True)]
    result = _run_async(
        parameter_plateau(
            strategy_factory=Strat,
            strategy_name="spike",
            base_params={"window": 20},
            specs=specs,
            pool=["000001.SZ"],
            start="2024-01-01",
            end="2024-12-31",
            n_samples=20,
        )
    )
    # base sharpe=2.0, 但 20 个扰动都是 -1.0
    # threshold = 0.8 * 2.0 = 1.6, 0 个扰动达到
    assert result.base_sharpe == 2.0
    assert result.n_above_threshold == 0
    assert result.plateau_ratio == 0.0
    assert result.rating == "poor"


def test_plateau_rejects_empty_specs(monkeypatch):
    monkeypatch.setattr(
        "src.anti_overfit.robustness._run_backtest_sync", make_stub_with_sharpe("flat", 1.0)
    )

    class Strat:
        def __init__(self, **k):
            pass

    with pytest.raises(ValueError, match="specs 不能为空"):
        _run_async(
            parameter_plateau(
                strategy_factory=Strat,
                strategy_name="x",
                base_params={},
                specs=[],
                pool=["000001.SZ"],
                start="2024-01-01",
                end="2024-12-31",
            )
        )


def test_plateau_rejects_empty_pool(monkeypatch):
    monkeypatch.setattr(
        "src.anti_overfit.robustness._run_backtest_sync", make_stub_with_sharpe("flat", 1.0)
    )

    class Strat:
        def __init__(self, **k):
            pass

    with pytest.raises(ValueError, match="pool 不能为空"):
        _run_async(
            parameter_plateau(
                strategy_factory=Strat,
                strategy_name="x",
                base_params={"a": 1},
                specs=[ParamSpec("a", 1.0)],
                pool=[],
                start="2024-01-01",
                end="2024-12-31",
            )
        )


def test_plateau_serialization(monkeypatch):
    monkeypatch.setattr(
        "src.anti_overfit.robustness._run_backtest_sync", make_stub_with_sharpe("flat", 1.5)
    )

    class Strat:
        def __init__(self, **k):
            pass

    result = _run_async(
        parameter_plateau(
            strategy_factory=Strat,
            strategy_name="x",
            base_params={"w": 20},
            specs=[ParamSpec("w", 20, is_int=True)],
            pool=["000001.SZ"],
            start="2024-01-01",
            end="2024-12-31",
            n_samples=10,
        )
    )
    import json

    d = result.to_dict()
    s = json.dumps(d, default=str)
    assert "plateau_ratio" in s
    assert "rating" in s
    assert "samples" in s
