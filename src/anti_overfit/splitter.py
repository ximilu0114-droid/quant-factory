"""P5.1 时间序列切分工具。

A 股时序数据存在自相关、事件集中和幸存者偏差，时间切分必须按"交易日"严格
边界对齐，并避免 train/test 跨年段重叠。本模块提供：

- ``split_three_way``：固定比例三段（train / valid / test）。
- ``split_by_dates``：显式指定三段端点日期。
- ``walk_forward_windows``：滚动窗口，输出 N 个 ``(train, test)`` 窗口
  （P5.2 walk-forward 的核心）。
- ``purged_split``：在 train/test 之间留出 purge gap，避免事件期内数据泄漏。

所有切分都基于 ``pd.Series`` 的索引（必须是 DatetimeIndex 且单调递增），
返回日期列表或区间，**不直接**做回测。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


def _to_datetime_index(series: pd.Series) -> pd.DatetimeIndex:
    """把任意 DatetimeIndex-like 转成 DatetimeIndex，并按时间排序去重。"""
    if not isinstance(series, pd.Series):
        raise TypeError("需要 pd.Series 类型的净值序列")
    idx = series.index
    if not isinstance(idx, pd.DatetimeIndex):
        try:
            idx = pd.DatetimeIndex(idx)
        except Exception as exc:
            raise TypeError(f"索引必须是 DatetimeIndex: {type(idx)}") from exc
    if not idx.is_monotonic_increasing:
        idx = idx.sort_values()
    if idx.has_duplicates:
        idx = idx[~idx.duplicated(keep="last")]
    return idx


def _slice_dates(
    idx: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp
) -> list[pd.Timestamp]:
    """截取 ``[start, end]`` 闭区间内的日期列表，强制两端为交易日。"""
    if start > end:
        raise ValueError(f"start {start} > end {end}")
    sub = idx[(idx >= start) & (idx <= end)]
    return list(sub)


@dataclass(frozen=True)
class DateRange:
    """闭区间日期范围。``end`` 可以是 ``None`` 表示 open-ended。"""

    start: pd.Timestamp
    end: pd.Timestamp
    label: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.start, pd.Timestamp):
            object.__setattr__(self, "start", pd.Timestamp(self.start))
        if not isinstance(self.end, pd.Timestamp):
            object.__setattr__(self, "end", pd.Timestamp(self.end))
        if self.start > self.end:
            raise ValueError(f"DateRange start {self.start} > end {self.end}")


@dataclass(frozen=True)
class Split:
    """三段切分结果。"""

    train: DateRange
    valid: DateRange
    test: DateRange
    method: str = ""  # "three_way" / "by_dates" / "walk_forward"

    def n_days(self) -> dict[str, int]:
        return {
            "train": len_days(self.train),
            "valid": len_days(self.valid),
            "test": len_days(self.test),
        }


def len_days(r: DateRange) -> int:
    if r.end < r.start:
        return 0
    return int((r.end - r.start).days) + 1


# ============= P5.1 三段切分 =============


def split_three_way(
    series: pd.Series,
    train_ratio: float = 0.5,
    valid_ratio: float = 0.2,
) -> Split:
    """按比例把时间序列切成 train / valid / test 三段。

    Args:
        series: 净值序列（索引必须为 DatetimeIndex）
        train_ratio: train 段占总长度的比例
        valid_ratio: valid 段比例；test 段 = 1 - train - valid

    Returns:
        ``Split`` 包含三个 ``DateRange``。
    """
    if not 0 < train_ratio < 1:
        raise ValueError(f"train_ratio 必须在 (0, 1), 实际 {train_ratio}")
    if not 0 <= valid_ratio < 1:
        raise ValueError(f"valid_ratio 必须在 [0, 1), 实际 {valid_ratio}")
    if train_ratio + valid_ratio >= 1:
        raise ValueError(f"train_ratio + valid_ratio 必须 < 1, 实际 {train_ratio + valid_ratio}")
    idx = _to_datetime_index(series)
    n = len(idx)
    if n < 30:
        raise ValueError(f"序列太短（{n} 个交易日），无法切分；至少需要 30 个")
    train_end_pos = int(n * train_ratio) - 1
    valid_end_pos = int(n * (train_ratio + valid_ratio)) - 1
    if train_end_pos < 0 or valid_end_pos <= train_end_pos:
        raise ValueError("切分比例导致段过短，比例或样本量需要调整")
    train = DateRange(idx[0], idx[train_end_pos], label="train")
    valid = DateRange(
        idx[train_end_pos + 1],
        idx[valid_end_pos],
        label="valid",
    )
    test = DateRange(idx[valid_end_pos + 1], idx[-1], label="test")
    return Split(train=train, valid=valid, test=test, method="three_way")


def split_by_dates(
    series: pd.Series,
    train_end: str | pd.Timestamp,
    valid_end: str | pd.Timestamp,
) -> Split:
    """按显式日期切分三段。

    Args:
        series: 净值序列
        train_end: train 段最后一天（inclusive）
        valid_end: valid 段最后一天（inclusive），test = valid_end+1 到末尾
    """
    idx = _to_datetime_index(series)
    train_end = pd.Timestamp(train_end)
    valid_end = pd.Timestamp(valid_end)
    if train_end >= valid_end:
        raise ValueError(f"train_end {train_end} 必须早于 valid_end {valid_end}")
    if valid_end >= idx[-1]:
        raise ValueError(f"valid_end {valid_end} 必须早于序列最后一天 {idx[-1]}")
    train = DateRange(idx[0], train_end, label="train")
    valid = DateRange(_next_trading_day(idx, train_end), valid_end, label="valid")
    test = DateRange(_next_trading_day(idx, valid_end), idx[-1], label="test")
    return Split(train=train, valid=valid, test=test, method="by_dates")


def _next_trading_day(idx: pd.DatetimeIndex, day: pd.Timestamp) -> pd.Timestamp:
    """返回 ``day`` 之后最近的交易日；如果 ``day`` 在 idx 中则返回再后一个。"""
    candidates = idx[idx > day]
    if len(candidates) == 0:
        raise ValueError(f"day {day} 之后无交易日")
    return candidates[0]


# ============= P5.2 Walk-Forward =============


@dataclass(frozen=True)
class WalkForwardWindow:
    """单个 walk-forward 窗口。"""

    index: int  # 0-based 窗口序号
    train: DateRange
    test: DateRange  # 真实 OOS 段
    gap: DateRange | None = None  # 可选 purge 间隔

    def label(self) -> str:
        return f"WF#{self.index} train={self.train.start:%Y-%m-%d}..{self.train.end:%Y-%m-%d} test={self.test.start:%Y-%m-%d}..{self.test.end:%Y-%m-%d}"


def walk_forward_windows(
    series: pd.Series,
    *,
    n_windows: int = 3,
    train_ratio: float = 0.6,
    purge_days: int = 0,
) -> list[WalkForwardWindow]:
    """把时间序列切成 N 个滚动 train→test 窗口。

    切法：序列被均分成 ``n_windows + 1`` 段（每段窗口数 = ``n // (n_windows + 1)``），
    第 i 个窗口的 train = [0, i*w + w)，test = [(i+1)*w, (i+2)*w)。
    ``purge_days`` 在 train 末尾和 test 开始之间留 gap，避免事件期内的数据泄漏。

    Args:
        series: 净值序列
        n_windows: 窗口数（推荐 3-5）
        train_ratio: 训练段占每个窗口的比例（test 段 = 1 - train_ratio）
        purge_days: train 末尾和 test 开始之间的间隔天数（0 = 不 purge）
    """
    if n_windows < 1:
        raise ValueError(f"n_windows 必须 >= 1, 实际 {n_windows}")
    if not 0 < train_ratio < 1:
        raise ValueError(f"train_ratio 必须在 (0, 1), 实际 {train_ratio}")
    if purge_days < 0:
        raise ValueError(f"purge_days 必须 >= 0, 实际 {purge_days}")
    idx = _to_datetime_index(series)
    n = len(idx)
    min_total = (n_windows + 1) * 20
    if n < min_total:
        raise ValueError(f"序列太短（{n} 个交易日），至少需要 {min_total} 个交易日")
    segment_len = n // (n_windows + 1)
    if segment_len < 10:
        raise ValueError(f"每段 {segment_len} 个交易日太少，建议减少 n_windows 或加长序列")
    train_len = int(segment_len * train_ratio)
    test_len = segment_len - train_len
    if train_len < 5 or test_len < 5:
        raise ValueError(
            f"train/test 段过短（train={train_len}, test={test_len}），"
            "请调整 train_ratio 或 n_windows"
        )
    out: list[WalkForwardWindow] = []
    for i in range(n_windows):
        train_start_pos = i * segment_len
        train_end_pos = train_start_pos + train_len - 1
        test_start_pos = train_end_pos + 1 + purge_days
        test_end_pos = test_start_pos + test_len - 1
        if test_end_pos >= n:
            break
        gap = None
        if purge_days > 0:
            gap_start_pos = train_end_pos + 1
            gap_end_pos = test_start_pos - 1
            if gap_end_pos >= gap_start_pos:
                gap = DateRange(
                    idx[gap_start_pos],
                    idx[gap_end_pos],
                    label="purge",
                )
        window = WalkForwardWindow(
            index=len(out),
            train=DateRange(
                idx[train_start_pos],
                idx[train_end_pos],
                label="train",
            ),
            test=DateRange(
                idx[test_start_pos],
                idx[test_end_pos],
                label="test",
            ),
            gap=gap,
        )
        out.append(window)
    if not out:
        raise ValueError("n_windows 太多或序列太短，无法生成窗口")
    return out


# ============= 工具函数 =============


def date_range_for(series: pd.Series, r: DateRange) -> pd.Series:
    """从原始序列里截取 DateRange 对应的子序列。"""
    idx = _to_datetime_index(series)
    sub_idx = idx[(idx >= r.start) & (idx <= r.end)]
    return series.loc[sub_idx]


def all_split_dates(series: pd.Series) -> list[pd.Timestamp]:
    """返回序列的所有交易日（去重 + 排序）。"""
    return list(_to_datetime_index(series))
