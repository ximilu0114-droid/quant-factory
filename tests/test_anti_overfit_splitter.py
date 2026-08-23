"""P5.1 时间切分工具的单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.anti_overfit.splitter import (
    DateRange,
    Split,
    WalkForwardWindow,
    _next_trading_day,
    _to_datetime_index,
    date_range_for,
    len_days,
    split_by_dates,
    split_three_way,
    walk_forward_windows,
)

# ============= Fixtures =============


@pytest.fixture
def daily_index() -> pd.DatetimeIndex:
    """250 个交易日的简单索引。"""
    return pd.bdate_range("2023-01-02", periods=250)


@pytest.fixture
def nav_series(daily_index) -> pd.Series:
    """单调递增的简单净值序列。"""
    return pd.Series(np.linspace(1.0, 1.2, len(daily_index)), index=daily_index)


# ============= 基础工具 =============


def test_to_datetime_index_sorts_and_dedupes():
    idx = pd.DatetimeIndex(["2024-03-05", "2024-01-02", "2024-01-02", "2024-02-01"])
    series = pd.Series([1, 2, 3, 4], index=idx)
    out = _to_datetime_index(series)
    assert out.is_monotonic_increasing
    assert not out.has_duplicates
    assert len(out) == 3


def test_to_datetime_index_rejects_non_datetime():
    series = pd.Series([1, 2, 3], index=["a", "b", "c"])
    with pytest.raises(TypeError, match="DatetimeIndex"):
        _to_datetime_index(series)


def test_next_trading_day(daily_index):
    day = daily_index[0]
    nxt = _next_trading_day(daily_index, day)
    assert nxt == daily_index[1]


def test_next_trading_day_no_more(daily_index):
    last = daily_index[-1]
    with pytest.raises(ValueError, match="之后无交易日"):
        _next_trading_day(daily_index, last)


def test_len_days():
    r = DateRange("2024-01-01", "2024-01-10", label="x")
    assert len_days(r) == 10


# ============= split_three_way =============


def test_split_three_way_basic(nav_series, daily_index):
    split = split_three_way(nav_series, train_ratio=0.5, valid_ratio=0.2)
    assert isinstance(split, Split)
    assert split.train.start == daily_index[0]
    assert split.train.end == daily_index[124]  # 250 * 0.5 - 1 = 124
    assert split.valid.start == daily_index[125]
    assert split.valid.end == daily_index[174]  # 250 * 0.7 - 1 = 174
    assert split.test.start == daily_index[175]
    assert split.test.end == daily_index[-1]
    assert split.method == "three_way"
    n = split.n_days()
    assert n["train"] + n["valid"] + n["test"] >= 250


def test_split_three_way_rejects_invalid_ratios(nav_series):
    with pytest.raises(ValueError, match="train_ratio"):
        split_three_way(nav_series, train_ratio=0, valid_ratio=0.2)
    with pytest.raises(ValueError, match="train_ratio"):
        split_three_way(nav_series, train_ratio=1.0, valid_ratio=0.2)
    with pytest.raises(ValueError, match="valid_ratio"):
        split_three_way(nav_series, train_ratio=0.5, valid_ratio=-0.1)
    with pytest.raises(ValueError, match="train_ratio \\+ valid_ratio"):
        split_three_way(nav_series, train_ratio=0.8, valid_ratio=0.3)


def test_split_three_way_rejects_short_series(daily_index):
    short = pd.Series(np.arange(20), index=daily_index[:20])
    with pytest.raises(ValueError, match="序列太短"):
        split_three_way(short, train_ratio=0.5, valid_ratio=0.2)


# ============= split_by_dates =============


def test_split_by_dates_basic(nav_series, daily_index):
    # train_end = 2023-04-30, valid_end = 2023-08-31
    train_end = daily_index[80]  # 2023-04-04 approx
    valid_end = daily_index[160]  # 2023-08-09 approx
    split = split_by_dates(nav_series, train_end, valid_end)
    assert split.train.end == train_end
    assert split.valid.end == valid_end
    assert split.train.start == daily_index[0]
    assert split.test.end == daily_index[-1]
    assert split.test.start > valid_end


def test_split_by_dates_rejects_invalid_order(nav_series, daily_index):
    # train_end >= valid_end
    with pytest.raises(ValueError, match="train_end"):
        split_by_dates(nav_series, daily_index[100], daily_index[50])
    # valid_end 超过序列最后一天
    beyond_last = daily_index[-1] + pd.Timedelta(days=30)
    with pytest.raises(ValueError, match="valid_end"):
        split_by_dates(nav_series, daily_index[100], beyond_last)


# ============= walk_forward_windows =============


def test_walk_forward_windows_count(nav_series):
    windows = walk_forward_windows(nav_series, n_windows=3, train_ratio=0.6)
    assert len(windows) == 3
    indices = [w.index for w in windows]
    assert indices == [0, 1, 2]


def test_walk_forward_windows_advance(nav_series, daily_index):
    windows = walk_forward_windows(nav_series, n_windows=2, train_ratio=0.5)
    # 250 / 3 = 83
    # 窗口 0: train [0, 41]  test [42, 82]
    # 窗口 1: train [83, 124] test [125, 165]
    assert windows[0].train.start == daily_index[0]
    assert windows[1].train.start == daily_index[83]
    assert windows[1].test.end > windows[0].test.end


def test_walk_forward_windows_with_purge(nav_series, daily_index):
    windows = walk_forward_windows(
        nav_series,
        n_windows=2,
        train_ratio=0.5,
        purge_days=5,
    )
    for w in windows:
        assert w.gap is not None
        assert w.gap.end < w.test.start
        assert w.gap.start > w.train.end


def test_walk_forward_windows_no_purge(nav_series):
    windows = walk_forward_windows(
        nav_series,
        n_windows=2,
        train_ratio=0.5,
        purge_days=0,
    )
    for w in windows:
        assert w.gap is None


def test_walk_forward_windows_rejects_bad_params(nav_series):
    with pytest.raises(ValueError, match="n_windows"):
        walk_forward_windows(nav_series, n_windows=0)
    with pytest.raises(ValueError, match="train_ratio"):
        walk_forward_windows(nav_series, n_windows=2, train_ratio=0)
    with pytest.raises(ValueError, match="purge_days"):
        walk_forward_windows(nav_series, n_windows=2, purge_days=-1)


def test_walk_forward_windows_rejects_short_series(daily_index):
    short = pd.Series(np.arange(50), index=daily_index[:50])
    with pytest.raises(ValueError, match="序列太短"):
        walk_forward_windows(short, n_windows=3, train_ratio=0.6)


# ============= date_range_for =============


def test_date_range_for_subsets(nav_series, daily_index):
    split = split_three_way(nav_series, train_ratio=0.5, valid_ratio=0.2)
    sub = date_range_for(nav_series, split.train)
    assert sub.index[0] == split.train.start
    assert sub.index[-1] == split.train.end
    assert len(sub) == 125  # 250 * 0.5


# ============= Window labels =============


def test_walk_forward_label():
    w = WalkForwardWindow(
        index=0,
        train=DateRange("2024-01-02", "2024-06-30", label="train"),
        test=DateRange("2024-07-01", "2024-12-31", label="test"),
    )
    s = w.label()
    assert "WF#0" in s
    assert "2024-01-02" in s
    assert "2024-12-31" in s
