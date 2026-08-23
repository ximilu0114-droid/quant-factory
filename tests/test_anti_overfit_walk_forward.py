"""P5.2 walk-forward 评估的单元测试。

为不依赖真实回测，monkeypatch ``_run_backtest_sync`` 为返回固定指标的 stub。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.anti_overfit.splitter import (
    DateRange,
    WalkForwardWindow,
)
from src.anti_overfit.walk_forward import (
    WalkForwardResult,
    WFStats,
    WindowResult,
    _aggregate,
    _compute_robustness_score,
    evaluate_walk_forward,
)

# ============= Stub =============


def make_stub_backtest(scenario: dict[str, float]):
    """生成一个 monkeypatch 用的 _run_backtest_sync 替代品。

    scenario 字段：
    - ``train_sharpe``, ``test_sharpe``: 不同窗口的夏普
    - 可选 ``error``: 让该窗口报错
    """

    def fake(strategy_obj, pool, start, end, cost_cfg, **_):
        # 简单从 start 判断用 train 还是 test
        if "error" in scenario:
            raise RuntimeError(scenario["error"])
        if start < "2024-07-01":  # 训练段（实际用日期判断）
            sharpe = scenario.get("train_sharpe", 1.0)
            annual = scenario.get("train_annual", 0.1)
        else:
            sharpe = scenario.get("test_sharpe", 0.5)
            annual = scenario.get("test_annual", 0.05)
        return {
            "start": start,
            "end": end,
            "n_days": 60,
            "total_return": annual,
            "annual_return": annual,
            "max_drawdown": -0.10,
            "sharpe": sharpe,
            "calmar": sharpe * 0.5,
            "volatility": 0.15,
            "win_rate": 0.55,
            "turnover": 0.5,
            "n_trades": 50,
        }

    return fake


@pytest.fixture
def sample_windows() -> list[WalkForwardWindow]:
    """3 个 walk-forward 窗口，train/test 时间段互不重叠。"""
    return [
        WalkForwardWindow(
            index=0,
            train=DateRange("2023-01-02", "2023-04-30", label="train"),
            test=DateRange("2023-05-01", "2023-08-31", label="test"),
        ),
        WalkForwardWindow(
            index=1,
            train=DateRange("2023-05-01", "2023-08-31", label="train"),
            test=DateRange("2023-09-01", "2023-12-31", label="test"),
        ),
        WalkForwardWindow(
            index=2,
            train=DateRange("2024-01-02", "2024-04-30", label="train"),
            test=DateRange("2024-05-01", "2024-08-31", label="test"),
        ),
    ]


def make_dated_stub_backtest(
    train_window: tuple[str, str],
    test_window: tuple[str, str],
    *,
    train_sharpe: float,
    test_sharpe: float,
    train_annual: float = 0.1,
    test_annual: float = 0.05,
):
    """生成按日期段区分 train / test 的 stub。用 Timestamp 比较避免字符串字典序坑。"""
    train_start, train_end = pd.Timestamp(train_window[0]), pd.Timestamp(train_window[1])
    test_start, test_end = pd.Timestamp(test_window[0]), pd.Timestamp(test_window[1])

    def fake(strategy_obj, pool, start, end, cost_cfg, **kwargs):
        if "error" in kwargs:
            raise RuntimeError(kwargs["error"])
        ts = pd.Timestamp(start)
        if train_start <= ts <= train_end:
            sharpe, annual = train_sharpe, train_annual
        elif test_start <= ts <= test_end:
            sharpe, annual = test_sharpe, test_annual
        else:
            sharpe, annual = 0.0, 0.0
        return {
            "start": start,
            "end": end,
            "n_days": 60,
            "total_return": annual,
            "annual_return": annual,
            "max_drawdown": -0.10,
            "sharpe": sharpe,
            "calmar": sharpe * 0.5,
            "volatility": 0.15,
            "win_rate": 0.55,
            "turnover": 0.5,
            "n_trades": 50,
        }

    return fake


@pytest.fixture
def stub_factory():
    """返回可调用 factory，用于 evaluate_walk_forward 的 strategy_factory。"""

    class _Stub:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    return _Stub


# ============= _aggregate =============


def test_aggregate_basic_values():
    stats = _aggregate("sharpe", [1.0, 2.0, 3.0, 4.0], [0, 1, 2, 3])
    assert stats.metric == "sharpe"
    assert stats.n_windows == 4
    assert stats.n_positive == 4
    assert stats.n_negative == 0
    assert stats.mean == 2.5
    assert stats.median == 2.5
    assert stats.min == 1.0
    assert stats.max == 4.0
    assert stats.worst_window == 0  # min=1.0 在 index 0


def test_aggregate_handles_nan_and_inf():
    stats = _aggregate("sharpe", [1.0, float("nan"), float("inf"), -0.5, 2.0], [0, 1, 2, 3, 4])
    assert stats.n_windows == 3  # 只算 1.0, -0.5, 2.0
    assert stats.n_positive == 2
    assert stats.n_negative == 1
    assert stats.min == -0.5
    assert stats.max == 2.0


def test_aggregate_empty():
    stats = _aggregate("sharpe", [], [])
    assert stats.n_windows == 0
    assert math.isnan(stats.mean)


# ============= _compute_robustness_score =============


def test_robustness_score_perfect():
    """test sharpe 全为正、train/test 比值 1.0-1.5 → 满分。"""
    sharpe = WFStats(
        metric="sharpe",
        n_windows=3,
        n_positive=3,
        n_negative=0,
        mean=1.0,
        median=1.0,
        std=0.0,
        min=1.0,
        max=1.0,
        worst_window=0,
    )
    train_sharpe = WFStats(
        metric="train_sharpe",
        n_windows=3,
        n_positive=3,
        n_negative=0,
        mean=1.2,
        median=1.2,
        std=0.0,
        min=1.2,
        max=1.2,
        worst_window=0,
    )
    windows = [
        WindowResult(
            index=0,
            train={"sharpe": 1.2},
            test={"sharpe": 1.0},
            gap=None,
            n_train_days=100,
            n_test_days=50,
        ),
        WindowResult(
            index=1,
            train={"sharpe": 1.2},
            test={"sharpe": 1.0},
            gap=None,
            n_train_days=100,
            n_test_days=50,
        ),
        WindowResult(
            index=2,
            train={"sharpe": 1.2},
            test={"sharpe": 1.0},
            gap=None,
            n_train_days=100,
            n_test_days=50,
        ),
    ]
    score, breakdown = _compute_robustness_score(
        {"sharpe": sharpe, "train_sharpe": train_sharpe}, windows
    )
    assert score == 1.0
    assert breakdown["n_positive_windows"] == 3


def test_robustness_score_all_negative():
    sharpe = WFStats(
        metric="sharpe",
        n_windows=2,
        n_positive=0,
        n_negative=2,
        mean=-0.5,
        median=-0.5,
        std=0.0,
        min=-1.0,
        max=0.0,
        worst_window=0,
    )
    train_sharpe = WFStats(
        metric="train_sharpe",
        n_windows=2,
        n_positive=2,
        n_negative=0,
        mean=1.0,
        median=1.0,
        std=0.0,
        min=1.0,
        max=1.0,
        worst_window=0,
    )
    windows = [
        WindowResult(
            index=0,
            train={"sharpe": 1.0},
            test={"sharpe": -1.0},
            gap=None,
            n_train_days=100,
            n_test_days=50,
        ),
        WindowResult(
            index=1,
            train={"sharpe": 1.0},
            test={"sharpe": 0.0},
            gap=None,
            n_train_days=100,
            n_test_days=50,
        ),
    ]
    score, _ = _compute_robustness_score({"sharpe": sharpe, "train_sharpe": train_sharpe}, windows)
    assert score < 0.5  # 严重过拟合


def test_robustness_score_moderate():
    """2 窗口为正，1 窗口为负。"""
    sharpe = WFStats(
        metric="sharpe",
        n_windows=3,
        n_positive=2,
        n_negative=1,
        mean=0.3,
        median=0.3,
        std=0.5,
        min=-0.5,
        max=0.8,
        worst_window=1,
    )
    train_sharpe = WFStats(
        metric="train_sharpe",
        n_windows=3,
        n_positive=3,
        n_negative=0,
        mean=0.6,
        median=0.6,
        std=0.0,
        min=0.6,
        max=0.6,
        worst_window=0,
    )
    windows = [
        WindowResult(
            index=0,
            train={"sharpe": 0.6},
            test={"sharpe": 0.5},
            gap=None,
            n_train_days=100,
            n_test_days=50,
        ),
        WindowResult(
            index=1,
            train={"sharpe": 0.6},
            test={"sharpe": -0.5},
            gap=None,
            n_train_days=100,
            n_test_days=50,
        ),
        WindowResult(
            index=2,
            train={"sharpe": 0.6},
            test={"sharpe": 0.8},
            gap=None,
            n_train_days=100,
            n_test_days=50,
        ),
    ]
    score, breakdown = _compute_robustness_score(
        {"sharpe": sharpe, "train_sharpe": train_sharpe}, windows
    )
    assert 0.0 < score < 1.0
    assert breakdown["n_positive_windows"] == 2


# ============= evaluate_walk_forward 端到端 =============


def _run_async(coro):
    import asyncio

    return asyncio.run(coro)


def make_per_call_stub_backtest(call_sharpes: list[float], call_annuals: list[float] | None = None):
    """按调用顺序从列表取 sharpe 的 stub。"""
    if call_annuals is None:
        call_annuals = [0.1] * len(call_sharpes)
    state = {"idx": 0}

    def fake(strategy_obj, pool, start, end, cost_cfg, **kwargs):
        i = state["idx"]
        state["idx"] = i + 1
        if i >= len(call_sharpes):
            sharpe, annual = 0.0, 0.0
        else:
            sharpe, annual = call_sharpes[i], call_annuals[i]
        return {
            "start": start,
            "end": end,
            "n_days": 60,
            "total_return": annual,
            "annual_return": annual,
            "max_drawdown": -0.10,
            "sharpe": sharpe,
            "calmar": sharpe * 0.5,
            "volatility": 0.15,
            "win_rate": 0.55,
            "turnover": 0.5,
            "n_trades": 50,
        }

    return fake


def test_evaluate_walk_forward_all_positive(monkeypatch, sample_windows, stub_factory):
    # 3 窗口 × (train + test) = 6 次调用
    # 偶数索引 0,2,4 = train, 奇数 1,3,5 = test
    sharpes = [1.5, 0.8, 1.5, 0.8, 1.5, 0.8]
    annual = [0.15, 0.08, 0.15, 0.08, 0.15, 0.08]
    fake = make_per_call_stub_backtest(sharpes, annual)
    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", fake)
    progress = []
    result = _run_async(
        evaluate_walk_forward(
            strategy_factory=stub_factory,
            strategy_name="stub",
            params={"p": 1},
            pool=["000001.SZ"],
            windows=sample_windows,
            on_window_done=lambda i, w: progress.append(i),
        )
    )
    assert isinstance(result, WalkForwardResult)
    assert len(result.windows) == 3
    assert all(not w.error for w in result.windows)
    assert result.robustness_score == 1.0
    assert progress == [0, 1, 2]
    assert result.stats["sharpe"].mean == 0.8
    assert result.stats["train_sharpe"].mean == 1.5


def test_walk_forward_forwards_same_point_in_time_universe_to_every_backtest(
    monkeypatch, sample_windows, stub_factory
):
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

    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", capturing_backtest)

    _run_async(
        evaluate_walk_forward(
            strategy_factory=stub_factory,
            strategy_name="pit",
            params={},
            pool=["000001.SZ"],
            windows=sample_windows[:1],
            point_in_time_universe=sentinel,
        )
    )

    assert observed == [sentinel, sentinel]


def test_evaluate_walk_forward_with_errors(monkeypatch, sample_windows, stub_factory):
    """第 4 次调用（windows[1] 的 test 段）报错。"""
    state = {"idx": 0}

    def fake_with_error(strategy_obj, pool, start, end, cost_cfg, **kwargs):
        i = state["idx"]
        state["idx"] = i + 1
        if i == 3:  # windows[1] 的 test 段
            raise RuntimeError("simulated failure")
        return {
            "start": start,
            "end": end,
            "n_days": 60,
            "total_return": 0.1,
            "annual_return": 0.1,
            "max_drawdown": -0.10,
            "sharpe": 1.0,
            "calmar": 1.0,
            "volatility": 0.15,
            "win_rate": 0.55,
            "turnover": 0.5,
            "n_trades": 50,
        }

    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", fake_with_error)
    result = _run_async(
        evaluate_walk_forward(
            strategy_factory=stub_factory,
            strategy_name="stub",
            params={},
            pool=["000001.SZ"],
            windows=sample_windows,
        )
    )
    assert len(result.windows) == 3
    assert result.windows[0].error == ""  # 完整
    assert "simulated failure" in result.windows[1].error
    assert result.windows[2].error == ""  # 完整
    # windows[0] 和 windows[2] 完整，共 2 个有效窗口
    assert result.stats["sharpe"].n_windows == 2


def test_evaluate_walk_forward_rejects_empty(monkeypatch, stub_factory):
    with pytest.raises(ValueError, match="windows 不能为空"):
        _run_async(
            evaluate_walk_forward(
                strategy_factory=stub_factory,
                strategy_name="stub",
                params={},
                pool=["000001.SZ"],
                windows=[],
            )
        )
    with pytest.raises(ValueError, match="pool 不能为空"):
        _run_async(
            evaluate_walk_forward(
                strategy_factory=stub_factory,
                strategy_name="stub",
                params={},
                pool=[],
                windows=[
                    WalkForwardWindow(
                        index=0,
                        train=DateRange("2024-01-01", "2024-06-30"),
                        test=DateRange("2024-07-01", "2024-12-31"),
                    ),
                ],
            )
        )


def test_evaluate_walk_forward_serialization(monkeypatch, sample_windows, stub_factory):
    fake = make_per_call_stub_backtest([1.0, 0.5, 1.0, 0.5, 1.0, 0.5])
    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", fake)
    import json

    result = _run_async(
        evaluate_walk_forward(
            strategy_factory=stub_factory,
            strategy_name="stub",
            params={"p": 1},
            pool=["000001.SZ"],
            windows=sample_windows,
        )
    )
    d = result.to_dict()
    s = json.dumps(d, default=str)
    assert "windows" in s
    assert "robustness_score" in s
    assert d["strategy_name"] == "stub"
    assert d["params"] == {"p": 1}
