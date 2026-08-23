"""P5.3 CPCV 的单元测试。

不依赖真实回测：构造固定收益序列 + monkeypatch backtest stub。
"""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.anti_overfit.cpcv import (
    CPCVDisabledError,
    CPCVResult,
    _enumerate_cpcv_paths_unsafe_legacy,
    _run_cpcv_unsafe_legacy,
    compute_sharpe_ci,
    enumerate_cpcv_paths,
    run_cpcv,
    split_into_blocks,
    t_test_sharpe_gt_zero,
)

# The following legacy aliases keep unit coverage over the historical prototype only.
# Production callers import the public names, which must fail closed below.
legacy_enumerate_cpcv_paths = _enumerate_cpcv_paths_unsafe_legacy
legacy_run_cpcv = _run_cpcv_unsafe_legacy


# ============= 工具 =============


def make_trading_series(start: str, end: str, n_days: int = 500, seed: int = 0) -> pd.Series:
    """构造一个单调递增的"假"净值序列（DatetimeIndex 工作日）。"""
    dates = pd.bdate_range(start=start, periods=n_days)
    rng = np.random.default_rng(seed)
    # 0.0005 日收益的随机漫步
    rets = rng.normal(0.0005, 0.01, size=n_days)
    nav = 1.0 * (1 + pd.Series(rets, index=dates)).cumprod()
    nav.iloc[0] = 1.0
    return nav


# ============= Block 划分 =============


def test_split_into_blocks_basic():
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    blocks = split_into_blocks(s, n_blocks=5)
    assert len(blocks) == 5
    assert [b.index for b in blocks] == [0, 1, 2, 3, 4]
    # blocks 应该连续：上一个 end 的下一个工作日 <= 下一个 start
    for i in range(len(blocks) - 1):
        assert blocks[i].end < blocks[i + 1].start
    # 第一个 start == 序列最早日
    assert blocks[0].start == s.index[0]
    # 最后一个 end == 序列最晚日
    assert blocks[-1].end == s.index[-1]


def test_split_into_blocks_rejects_invalid_n():
    s = make_trading_series("2023-01-02", "2023-12-31", n_days=200)
    with pytest.raises(ValueError, match="n_blocks 必须"):
        split_into_blocks(s, n_blocks=1)
    with pytest.raises(ValueError, match="n_blocks 必须"):
        split_into_blocks(s, n_blocks=0)


def test_split_into_blocks_rejects_too_short():
    s = make_trading_series("2023-01-02", "2023-02-15", n_days=30)
    with pytest.raises(ValueError, match="序列太短"):
        split_into_blocks(s, n_blocks=5)


# ============= 路径枚举 =============


def test_enumerate_cpcv_paths_count():
    """N=5, k=2 → C(5,2)=10 paths。"""
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    blocks, paths = legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=2, purge_days=0)
    assert len(blocks) == 5
    assert len(paths) == 10
    # 每个 path 的 test block 都是 2 个，train block 都是 3 个
    for p in paths:
        assert len(p.test_block_indices) == 2
        assert len(p.train_block_indices) == 3
        # test/train block 互不重叠
        assert set(p.test_block_indices) | set(p.train_block_indices) == {0, 1, 2, 3, 4}
        assert set(p.test_block_indices) & set(p.train_block_indices) == set()


def test_enumerate_cpcv_paths_unique():
    """所有 paths 的 (test, train) 组合互不相同。"""
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    _, paths = legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=2, purge_days=0)
    seen = set()
    for p in paths:
        key = (tuple(sorted(p.test_block_indices)), tuple(sorted(p.train_block_indices)))
        assert key not in seen
        seen.add(key)


def test_enumerate_cpcv_paths_with_purge():
    """purge_days > 0 时, train block 紧邻 test block 的尾部会被扣减。"""
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    _, paths_no = legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=2, purge_days=0)
    _, paths_purge = legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=2, purge_days=30)
    # 有 purge 时, 那些 train 块紧邻 test 块的 path, train 段更短
    for p_no, p_p in zip(paths_no, paths_purge):
        assert p_p.train.end <= p_no.train.end


def test_enumerate_cpcv_paths_rejects_invalid_k():
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    with pytest.raises(ValueError, match="k_test 必须在"):
        legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=5)  # k_test == n_blocks 不行
    with pytest.raises(ValueError, match="k_test 必须在"):
        legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=0)


def test_public_cpcv_path_enumeration_is_fail_closed():
    series = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    with pytest.raises(CPCVDisabledError, match="不连续"):
        enumerate_cpcv_paths(series, n_blocks=5, k_test=2, purge_days=0)


# ============= Sharps 统计 =============


def test_compute_sharpe_ci_basic():
    sharpes = [1.0, 1.2, 0.8, 1.1, 0.9, 1.0]
    lo, hi, mean = compute_sharpe_ci(sharpes, alpha=0.05, n_bootstrap=500, seed=42)
    assert lo < mean < hi
    assert 0.8 < lo < 1.0
    assert 1.0 < hi < 1.3


def test_compute_sharpe_ci_handles_nan():
    sharpes = [1.0, float("nan"), 0.8, float("inf"), 1.2]
    lo, hi, mean = compute_sharpe_ci(sharpes, alpha=0.05, n_bootstrap=200, seed=42)
    assert math.isfinite(lo) and math.isfinite(hi) and math.isfinite(mean)


def test_compute_sharpe_ci_empty():
    lo, hi, mean = compute_sharpe_ci([])
    assert math.isnan(lo) and math.isnan(hi) and math.isnan(mean)


def test_t_test_sharpe_gt_zero_significant():
    sharpes = [1.5, 1.4, 1.6, 1.5, 1.4, 1.5]
    t, p = t_test_sharpe_gt_zero(sharpes)
    assert t > 0
    assert p < 0.01  # 高度显著


def test_t_test_sharpe_gt_zero_not_significant():
    sharpes = [0.1, -0.2, 0.3, -0.1, 0.0, 0.2]
    t, p = t_test_sharpe_gt_zero(sharpes)
    assert abs(t) < 3
    assert p > 0.05


# ============= run_cpcv 端到端 =============


def _run_async(coro):
    return asyncio.run(coro)


def make_sharpe_stub(sharpes: list[float], train_sharpes: list[float] | None = None):
    """生成按 path 调用顺序返回 sharpe 的 stub。

    调用顺序：每个 path 跑两次（train + test），所以 sharpes 长度应当是 2 * n_paths。
    """
    state = {"idx": 0}
    if train_sharpes is None:
        train_sharpes = [1.0] * len(sharpes)
    annual_map = {0.8: 0.08, 1.0: 0.10, 1.2: 0.12, 1.5: 0.15, -0.5: -0.05}

    def fake(strategy_obj, pool, start, end, cost_cfg, **kwargs):
        i = state["idx"]
        state["idx"] = i + 1
        if i % 2 == 0:
            sharpe = train_sharpes[i // 2] if i // 2 < len(train_sharpes) else 1.0
        else:
            sharpe = sharpes[i // 2] if i // 2 < len(sharpes) else 0.0
        annual = annual_map.get(sharpe, 0.1)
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


def test_run_cpcv_all_positive(monkeypatch):
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    _blocks, paths = legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=2, purge_days=0)
    n = len(paths)
    sharpes = [1.2] * n
    train = [1.5] * n
    fake = make_sharpe_stub(sharpes, train)
    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", fake)

    progress = []

    def on_done(idx, pr):
        progress.append(idx)

    result = _run_async(
        legacy_run_cpcv(
            strategy_factory=lambda **k: object(),
            strategy_name="stub",
            params={"p": 1},
            pool=["000001.SZ"],
            paths=paths,
            on_path_done=on_done,
        )
    )
    assert isinstance(result, CPCVResult)
    assert result.n_paths == n
    assert all(not p.error for p in result.paths)
    assert result.n_positive_paths == n
    assert result.n_negative_paths == 0
    assert progress == list(range(n))
    # sharpe 全部相同 → 均值 = 1.2, std = 0
    assert math.isclose(result.mean_sharpe, 1.2, abs_tol=1e-6)
    assert math.isclose(result.std_sharpe, 0.0, abs_tol=1e-6)
    # 全正且高 → p_value 接近 0
    assert result.p_value < 0.01
    # CI 上下界都接近 1.2
    assert math.isclose(result.ci_low, 1.2, abs_tol=1e-3)
    assert math.isclose(result.ci_high, 1.2, abs_tol=1e-3)


def test_cpcv_forwards_same_point_in_time_universe_to_train_and_test(monkeypatch):
    series = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    _, paths = legacy_enumerate_cpcv_paths(series, n_blocks=5, k_test=2, purge_days=0)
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

    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", capturing_backtest)

    _run_async(
        legacy_run_cpcv(
            strategy_factory=lambda **_kwargs: object(),
            strategy_name="pit",
            params={},
            pool=["000001.SZ"],
            paths=paths[:1],
            point_in_time_universe=sentinel,
            n_bootstrap=10,
        )
    )

    assert observed == [sentinel, sentinel]


def test_run_cpcv_mixed(monkeypatch):
    """5 正 5 负 → mean ≈ 0, p_value 应该不显著。"""
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    _, paths = legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=2, purge_days=0)
    sharpes = [1.2, 1.0, 0.8, -0.5, 1.5, -0.3, 0.9, 1.1, -0.7, 0.6]
    fake = make_sharpe_stub(sharpes)
    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", fake)
    result = _run_async(
        legacy_run_cpcv(
            strategy_factory=lambda **k: object(),
            strategy_name="stub",
            params={},
            pool=["000001.SZ"],
            paths=paths,
        )
    )
    assert result.n_positive_paths == 7
    assert result.n_negative_paths == 3
    # mean = 0.66, p_value 应不显著（因为有负值拉低）
    assert -0.2 < result.mean_sharpe - 0.66 < 0.2


def test_run_cpcv_with_error(monkeypatch):
    """让 path 0 的 train 报错 → path 0 整体标记失败。"""
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    _, paths = legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=2, purge_days=0)
    # 第一次 factory 调用返回 poison obj → fake raise → path 0 整体失败
    path0_obj = object()

    def fake_by_obj(strategy_obj, pool, start, end, cost_cfg, **kwargs):
        if strategy_obj is path0_obj:
            raise RuntimeError("simulated")
        return {
            "start": start,
            "end": end,
            "n_days": 60,
            "total_return": 0.1,
            "annual_return": 0.1,
            "max_drawdown": -0.10,
            "sharpe": 1.0,
            "calmar": 0.5,
            "volatility": 0.15,
            "win_rate": 0.55,
            "turnover": 0.5,
            "n_trades": 50,
        }

    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", fake_by_obj)
    state_f = {"n": 0}

    def factory(**k):
        state_f["n"] += 1
        # 第一次调用 (path 0 train) 返回 path0_obj → raise → path 0 整体失败
        return path0_obj if state_f["n"] == 1 else object()

    result = _run_async(
        legacy_run_cpcv(
            strategy_factory=factory,
            strategy_name="stub",
            params={},
            pool=["000001.SZ"],
            paths=paths,
        )
    )
    assert result.n_paths == 10
    assert result.n_paths_with_error == 1
    failed = [p for p in result.paths if p.error]
    assert len(failed) == 1
    assert failed[0].path_index == 0
    # 其余 9 个 path 的 sharpe 全部 = 1.0
    assert result.n_positive_paths == 9
    assert result.mean_sharpe == 1.0


def test_run_cpcv_rejects_empty(monkeypatch):
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    with pytest.raises(ValueError, match="paths 不能为空"):
        _run_async(
            legacy_run_cpcv(
                strategy_factory=lambda **k: object(),
                strategy_name="stub",
                params={},
                pool=["000001.SZ"],
                paths=[],
            )
        )
    _, paths = legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=2, purge_days=0)
    with pytest.raises(ValueError, match="pool 不能为空"):
        _run_async(
            legacy_run_cpcv(
                strategy_factory=lambda **k: object(),
                strategy_name="stub",
                params={},
                pool=[],
                paths=paths,
            )
        )


def test_run_cpcv_serialization(monkeypatch):
    s = make_trading_series("2023-01-02", "2025-01-01", n_days=500)
    _, paths = legacy_enumerate_cpcv_paths(s, n_blocks=5, k_test=2, purge_days=0)
    n = len(paths)
    fake = make_sharpe_stub([1.0] * n, [1.2] * n)
    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", fake)
    result = _run_async(
        legacy_run_cpcv(
            strategy_factory=lambda **k: object(),
            strategy_name="stub",
            params={"p": 1},
            pool=["000001.SZ"],
            paths=paths,
        )
    )
    import json

    d = result.to_dict()
    s_json = json.dumps(d, default=str)
    assert "n_paths" in s_json
    assert "sharpe_distribution" in s_json
    assert "ci_low" in s_json
    assert d["strategy_name"] == "stub"
    assert d["n_paths"] == 10


def test_public_cpcv_runner_is_fail_closed_before_backtest(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("backtest must not run")

    monkeypatch.setattr("src.anti_overfit.cpcv._run_backtest_sync", forbidden)
    with pytest.raises(CPCVDisabledError, match="不连续"):
        _run_async(
            run_cpcv(
                strategy_factory=lambda **_kwargs: object(),
                strategy_name="blocked",
                params={},
                pool=["000001.SZ"],
                paths=[],
            )
        )
