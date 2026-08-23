"""P5.7 编排器的单元测试。

为不依赖真实回测，monkeypatch ``_run_backtest_sync`` 返回固定 sharpe。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.anti_overfit.orchestrator import (
    OrchestratorReport,
    run_full_anti_overfit,
)

# ============= stub =============


def make_scenario_stub(scenario: str):
    """根据 scenario 返回不同 sharpe。

    - 'all_positive': 始终返回 sharpe=1.5（所有窗口都好）
    - 'mixed': 偶数次调用返回 0.5（test），奇数次返回 1.5（train）
    - 'all_negative': 始终返回 sharpe=-0.5
    """
    state = {"call": 0}

    def fake(strategy_obj, pool, start, end, cost_cfg, **kwargs):
        state["call"] += 1
        if scenario == "all_positive":
            sharpe = 1.5
        elif scenario == "all_negative":
            sharpe = -0.5
        else:  # mixed
            sharpe = 1.5 if state["call"] % 2 == 1 else 0.8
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


def _run_async(coro):
    return asyncio.run(coro)


# ============= 端到端 =============


def test_orchestrator_all_positive(monkeypatch):
    stub = make_scenario_stub("all_positive")
    monkeypatch.setattr("src.anti_overfit.orchestrator._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.robustness._run_backtest_sync", stub)

    class Strat:
        def __init__(self, **k):
            pass

    progress = []
    report = _run_async(
        run_full_anti_overfit(
            strategy_factory=Strat,
            strategy_name="test_strat",
            base_params={"p": 1},
            pool=["000001.SZ"],
            start="2023-01-02",
            end="2025-12-31",
            skip_p55=True,  # 跳过容量
            skip_p56=True,  # 跳过参数平原
            on_progress=lambda phase, info: progress.append(phase),
        )
    )
    assert isinstance(report, OrchestratorReport)
    assert report.p51_test_sharpe == 1.5
    assert report.p52_robustness is not None
    assert report.p52_robustness > 0.7  # 全正时 robustness 应该高
    assert report.p53_cpcv_mean is None
    assert report.p53_cpcv_ci_low is None
    assert "CPCV_DISABLED_DISCONTINUOUS_MASK_UNSAFE" in report.risk_notes
    assert report.p54_holm_p_adjusted is not None
    # CPCV 被强制禁用时，旧编排器不得给出高可信分。
    assert report.risk_score is not None
    assert report.risk_score <= 0.5
    # 进度回调应触发
    assert "p51" in progress
    assert "p52" in progress
    assert "p53" in progress
    assert "p54" in progress
    assert "done" in progress


def test_orchestrator_records_point_in_time_universe_research_blockers(monkeypatch):
    stub = make_scenario_stub("all_positive")
    monkeypatch.setattr("src.anti_overfit.orchestrator._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", stub)

    class Strat:
        def __init__(self, **_kwargs):
            pass

    universe = type(
        "Universe",
        (),
        {
            "research_blockers": (
                "index_weight_historical_available_at_unverified",
                "index_weight_provider_completeness_unverified",
            )
        },
    )()
    report = _run_async(
        run_full_anti_overfit(
            strategy_factory=Strat,
            strategy_name="pit_universe",
            base_params={"p": 1},
            pool=["000001.SZ"],
            start="2023-01-02",
            end="2025-12-31",
            point_in_time_universe=universe,
            skip_p55=True,
            skip_p56=True,
        )
    )

    assert "index_weight_historical_available_at_unverified" in report.risk_notes
    assert "index_weight_provider_completeness_unverified" in report.risk_notes


def test_orchestrator_forwards_same_point_in_time_universe_through_all_backtest_phases(
    monkeypatch,
):
    from src.anti_overfit.robustness import ParamSpec

    sentinel = object()
    observed = []

    def make_capturing_backtest(phase):
        def fake(strategy_obj, pool, start, end, cost_cfg, **kwargs):
            observed.append((phase, kwargs["point_in_time_universe"]))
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

        return fake

    monkeypatch.setattr(
        "src.anti_overfit.orchestrator._run_backtest_sync",
        make_capturing_backtest("p51"),
    )
    monkeypatch.setattr(
        "src.anti_overfit.walk_forward._run_backtest_sync",
        make_capturing_backtest("p52"),
    )
    monkeypatch.setattr(
        "src.anti_overfit.cpcv._run_backtest_sync",
        make_capturing_backtest("p53"),
    )
    monkeypatch.setattr(
        "src.anti_overfit.robustness._run_backtest_sync",
        make_capturing_backtest("p56"),
    )

    class Strat:
        def __init__(self, **_kwargs):
            pass

    _run_async(
        run_full_anti_overfit(
            strategy_factory=Strat,
            strategy_name="pit",
            base_params={"window": 20},
            pool=["000001.SZ"],
            start="2023-01-02",
            end="2025-12-31",
            specs=[ParamSpec("window", 20, is_int=True)],
            skip_p55=True,
            n_plateau_samples=1,
            point_in_time_universe=sentinel,
        )
    )

    assert {phase for phase, _universe in observed} == {"p51", "p52", "p56"}
    assert all(universe is sentinel for _phase, universe in observed)


def test_orchestrator_all_negative(monkeypatch):
    stub = make_scenario_stub("all_negative")
    monkeypatch.setattr("src.anti_overfit.orchestrator._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.robustness._run_backtest_sync", stub)

    class Strat:
        def __init__(self, **k):
            pass

    report = _run_async(
        run_full_anti_overfit(
            strategy_factory=Strat,
            strategy_name="bad",
            base_params={},
            pool=["000001.SZ"],
            start="2023-01-02",
            end="2025-12-31",
            skip_p55=True,
            skip_p56=True,
        )
    )
    # 全部 sharpe 负 → 各防线分数低 → 综合风险低分
    assert report.p51_test_sharpe == -0.5
    assert report.risk_score is not None
    assert report.risk_score < 0.5
    assert report.risk_level == "high"


def test_orchestrator_mixed_with_capacity(monkeypatch):
    stub = make_scenario_stub("all_positive")
    monkeypatch.setattr("src.anti_overfit.orchestrator._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.robustness._run_backtest_sync", stub)

    class Strat:
        def __init__(self, **k):
            pass

    from src.anti_overfit.capacity import PoolLiquidity

    pool_liq = [PoolLiquidity("000001.SZ", 1e9)]  # 茅台级 10 亿日均

    report = _run_async(
        run_full_anti_overfit(
            strategy_factory=Strat,
            strategy_name="with_cap",
            base_params={},
            pool=["000001.SZ"],
            start="2023-01-02",
            end="2025-12-31",
            pool_liquidity=pool_liq,
            daily_turnover=0.05,
            annual_volatility=0.15,
            skip_p56=True,  # 没有 specs
        )
    )
    assert report.p55_recommended_aum is not None
    assert report.p55_recommended_aum > 0
    assert report.p55_risk_level in ("low", "medium", "high")


def test_orchestrator_with_plateau(monkeypatch):
    stub = make_scenario_stub("all_positive")
    monkeypatch.setattr("src.anti_overfit.orchestrator._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.robustness._run_backtest_sync", stub)

    class Strat:
        def __init__(self, **k):
            pass

    from src.anti_overfit.robustness import ParamSpec

    specs = [ParamSpec("p", base_value=1, low_pct=0.9, high_pct=1.1)]

    report = _run_async(
        run_full_anti_overfit(
            strategy_factory=Strat,
            strategy_name="with_plateau",
            base_params={"p": 1},
            pool=["000001.SZ"],
            start="2023-01-02",
            end="2025-12-31",
            specs=specs,
            skip_p55=True,
        )
    )
    assert report.p56_plateau_ratio is not None
    assert report.p56_plateau_ratio == 1.0  # flat scenario
    assert report.p56_rating == "good"


def test_orchestrator_skip_flags(monkeypatch):
    """P5.3 / P5.5 / P5.6 skip 后, 报告字段为 None。"""
    stub = make_scenario_stub("all_positive")
    monkeypatch.setattr("src.anti_overfit.orchestrator._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.robustness._run_backtest_sync", stub)

    class Strat:
        def __init__(self, **k):
            pass

    report = _run_async(
        run_full_anti_overfit(
            strategy_factory=Strat,
            strategy_name="skip_test",
            base_params={},
            pool=["000001.SZ"],
            start="2023-01-02",
            end="2025-12-31",
            skip_p53=True,
            skip_p55=True,
            skip_p56=True,
        )
    )
    assert report.p53_cpcv_mean is None
    assert report.p55_recommended_aum is None
    assert report.p56_plateau_ratio is None
    # P5.1 + P5.2 + P5.4 应该有
    assert report.p51_test_sharpe is not None
    assert report.p52_robustness is not None
    assert report.p54_holm_p_adjusted is not None
    # 综合分用 None 时退化为 0
    assert report.risk_score is not None


def test_orchestrator_serialization(monkeypatch):
    stub = make_scenario_stub("all_positive")
    monkeypatch.setattr("src.anti_overfit.orchestrator._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.walk_forward._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", stub)
    monkeypatch.setattr("src.anti_overfit.robustness._run_backtest_sync", stub)

    class Strat:
        def __init__(self, **k):
            pass

    report = _run_async(
        run_full_anti_overfit(
            strategy_factory=Strat,
            strategy_name="ser",
            base_params={"p": 1},
            pool=["000001.SZ"],
            start="2023-01-02",
            end="2025-12-31",
            skip_p55=True,
            skip_p56=True,
        )
    )
    import json

    d = report.to_dict()
    s = json.dumps(d, default=str)
    assert "risk_score" in s
    assert "risk_level" in s
    assert "p51_test_sharpe" in s
    assert "risk_notes" in s
