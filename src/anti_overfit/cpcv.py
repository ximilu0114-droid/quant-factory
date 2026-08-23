"""P5.3 Combinatorial Purged Cross-Validation (CPCV)。

参考：Marcos López de Prado, "Advances in Financial Machine Learning" Ch. 7。

核心思想：
- 把时间序列均分成 ``N`` 块（典型 5-6 块）。
- 枚举所有 C(N, k) 种 test 块组合，每种组合的 (train, test) 是一次独立 backtest path。
- 收集每个 path 的 OOS sharpe，做分布统计（均值、置信区间、p-value）。
- **purging**: 训练段尾部与 test 段相邻时，移除一段 purge 间隔，避免事件期内数据泄漏。
- **embargo**（可选）: test 段之后一段时间禁止该样本被其他 path 当作 train。

CPCV 的优势：
- 比 walk-forward 用到更多 OOS 数据（每个时间点都多次被测）。
- 提供 sharpe 的完整分布 → 置信区间 → 显著性判断。
- 计算复杂度：C(N, k) 次回测。N=5, k=2 → 10 paths；N=6, k=2 → 15 paths。

注意：
- 本模块**只做评估**——不内置寻优。寻优流程应在外层（用 CPCV 选 best params）。
- 单次回测由 :func:`_run_backtest_sync` 提供，与 P5.2 walk-forward 共享。
"""

from __future__ import annotations

import asyncio
import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from src.anti_overfit.splitter import DateRange, _to_datetime_index
from src.anti_overfit.walk_forward import _run_backtest_sync
from src.backtest.costs import CostConfig
from src.data_access import DevDataSession
from src.data_layer.index_universe import PointInTimeIndexUniverse


class CPCVDisabledError(RuntimeError):
    """Raised because the legacy CPCV cannot preserve discontinuous masks safely."""


_CPCV_DISABLED_MESSAGE = (
    "CPCV 已禁用：旧实现会把不连续 train/test block 压成 min..max 日期范围，"
    "重新引入被隔离区间；在支持显式交易日 mask 的实现落地前不得用于研究结论"
)

# ============= Block 划分 =============


@dataclass(frozen=True)
class Block:
    """一个连续时间块。"""

    index: int
    start: pd.Timestamp
    end: pd.Timestamp
    label: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.start, pd.Timestamp):
            object.__setattr__(self, "start", pd.Timestamp(self.start))
        if not isinstance(self.end, pd.Timestamp):
            object.__setattr__(self, "end", pd.Timestamp(self.end))
        if self.start > self.end:
            raise ValueError(f"Block start {self.start} > end {self.end}")

    def n_days(self) -> int:
        return int((self.end - self.start).days) + 1


def split_into_blocks(
    series: pd.Series,
    n_blocks: int = 5,
    label_prefix: str = "block",
) -> list[Block]:
    """把时间序列均分成 ``n_blocks`` 个连续块。

    每块天数 = total // n_blocks（最后一块可能稍短以吸收余数）。
    """
    if n_blocks < 2:
        raise ValueError(f"n_blocks 必须 >= 2, 实际 {n_blocks}")
    idx = _to_datetime_index(series)
    n = len(idx)
    if n < n_blocks * 10:
        raise ValueError(
            f"序列太短（{n} 个交易日），n_blocks={n_blocks} 至少需要 {n_blocks * 10} 个"
        )
    block_size = n // n_blocks
    remainder = n - block_size * n_blocks
    blocks: list[Block] = []
    pos = 0
    for i in range(n_blocks):
        # 余数均匀分给前面的块
        this_size = block_size + (1 if i < remainder else 0)
        start_pos = pos
        end_pos = pos + this_size - 1
        if end_pos >= n:
            end_pos = n - 1
        blocks.append(
            Block(
                index=i,
                start=idx[start_pos],
                end=idx[end_pos],
                label=f"{label_prefix}{i}",
            )
        )
        pos = end_pos + 1
    return blocks


# ============= 路径枚举 =============


@dataclass(frozen=True)
class CPCVPath:
    """一个 CPCV (train_blocks, test_blocks) 组合，含 purging 处理后的日期范围。"""

    index: int
    test_block_indices: tuple[int, ...]
    train_block_indices: tuple[int, ...]
    train: DateRange  # 含 purge gap 后的 train 日期范围
    test: DateRange
    purged_test: DateRange  # 实际跑回测的 test 范围（已扣除 purge gap）

    def label(self) -> str:
        return (
            f"path#{self.index} test={list(self.test_block_indices)} "
            f"train={list(self.train_block_indices)}"
        )


def _build_path(
    *,
    index: int,
    test_idxs: tuple[int, ...],
    train_idxs: tuple[int, ...],
    blocks: list[Block],
    purge_days: int,
) -> CPCVPath:
    """根据 train/test block 索引构造 path（应用 purging）。

    Purge 规则：
    - 若 test 段紧跟在某个 train 段后面（即 train block index + 1 = test block index），
      则在 train 段尾部扣除 ``purge_days`` 个交易日，避免事件期内数据泄漏。
    """
    test_blocks = [blocks[i] for i in test_idxs]
    train_blocks = [blocks[i] for i in train_idxs]

    # 应用 purging: 对每个 train block，如果它的下一个块是 test block，扣尾部
    purged_train_ranges: list[DateRange] = []
    for tb in train_blocks:
        if tb.index + 1 in test_idxs and purge_days > 0:
            # 扣除尾部 purge_days
            # 在 test 段开始的日历日往前数 purge_days 个工作日 → 简化版本：直接用日历日
            # 但更稳妥：按交易日。trail 段对应的 idx 这里我们不能直接拿到，所以用近似：
            # 训练段结束日 = 紧接 test 块 start 的前一天 - purge_days
            # 找 tb 内部靠后 purge_days 个交易日的边界。
            # 由于我们没有原始 idx，这里用日历日减 purge_days 的近似
            # 真实实现应该在 path 构造时传入交易日历
            # 简化：直接用 tb.end - purge_days (视为日历日)
            adjusted_end = tb.end - pd.Timedelta(days=purge_days)
            if adjusted_end >= tb.start:
                purged_train_ranges.append(DateRange(tb.start, adjusted_end, label="train_purged"))
            else:
                # purge 太大导致 train 段为空，跳过该 block
                pass
        else:
            purged_train_ranges.append(DateRange(tb.start, tb.end, label="train"))

    if not purged_train_ranges:
        # 所有 train block 都被 purge 干掉了，path 无效
        raise ValueError(f"path#{index} purge 后 train 段为空")

    # 合并 train 日期范围
    train_start = min(r.start for r in purged_train_ranges)
    train_end = max(r.end for r in purged_train_ranges)
    train = DateRange(train_start, train_end, label="train")

    # test 段：合并所有 test block
    test_start = min(b.start for b in test_blocks)
    test_end = max(b.end for b in test_blocks)
    test = DateRange(test_start, test_end, label="test")
    purged_test = test  # 简化：不做 test 内部 purge

    return CPCVPath(
        index=index,
        test_block_indices=test_idxs,
        train_block_indices=train_idxs,
        train=train,
        test=test,
        purged_test=purged_test,
    )


def _enumerate_cpcv_paths_unsafe_legacy(
    series: pd.Series,
    *,
    n_blocks: int = 5,
    k_test: int = 2,
    purge_days: int = 0,
) -> tuple[list[Block], list[CPCVPath]]:
    """枚举所有 CPCV 路径。

    Args:
        series: 净值序列（索引 = DatetimeIndex）
        n_blocks: 切块数（推荐 5-6）
        k_test: 每个 path 选作 test 的 block 数（C(N,k) = paths 总数）
        purge_days: 训练段尾部与 test 段重叠时的 purge 间隔

    Returns:
        (blocks, paths)
    """
    if k_test < 1 or k_test >= n_blocks:
        raise ValueError(f"k_test 必须在 [1, n_blocks-1], 实际 {k_test}（n_blocks={n_blocks}）")
    if purge_days < 0:
        raise ValueError(f"purge_days 必须 >= 0, 实际 {purge_days}")

    blocks = split_into_blocks(series, n_blocks=n_blocks)
    all_idxs = tuple(range(n_blocks))
    paths: list[CPCVPath] = []
    for path_idx, test_idxs in enumerate(combinations(all_idxs, k_test)):
        train_idxs = tuple(i for i in all_idxs if i not in test_idxs)
        try:
            path = _build_path(
                index=path_idx,
                test_idxs=test_idxs,
                train_idxs=train_idxs,
                blocks=blocks,
                purge_days=purge_days,
            )
            paths.append(path)
        except ValueError:
            # purge 干掉了 train 段 → 跳过
            continue
    if not paths:
        raise ValueError("n_blocks / k_test / purge_days 组合导致无有效路径")
    return blocks, paths


def enumerate_cpcv_paths(
    series: pd.Series,
    *,
    n_blocks: int = 5,
    k_test: int = 2,
    purge_days: int = 0,
) -> tuple[list[Block], list[CPCVPath]]:
    """Fail closed until CPCV can execute exact discontinuous market-session masks."""
    del series, n_blocks, k_test, purge_days
    raise CPCVDisabledError(_CPCV_DISABLED_MESSAGE)


# ============= 统计 =============


def compute_sharpe_ci(
    sharpes: list[float],
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """用 bootstrap 估计 sharpe 均值的置信区间。

    Returns:
        (ci_low, ci_high, ci_mean)
    """
    finite = [s for s in sharpes if s is not None and math.isfinite(s)]
    if not finite:
        return float("nan"), float("nan"), float("nan")
    arr = np.array(finite)
    rng = np.random.default_rng(seed)
    n = len(arr)
    means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        means.append(float(sample.mean()))
    means_arr = np.array(means)
    ci_low = float(np.quantile(means_arr, alpha / 2))
    ci_high = float(np.quantile(means_arr, 1 - alpha / 2))
    return ci_low, ci_high, float(arr.mean())


def t_test_sharpe_gt_zero(sharpes: list[float]) -> tuple[float, float]:
    """单边 t 检验：H0: mean(sharpe) <= 0 vs H1: mean(sharpe) > 0。

    Returns:
        (t_stat, p_value_one_sided)
    """
    finite = [s for s in sharpes if s is not None and math.isfinite(s)]
    if len(finite) < 2:
        return float("nan"), float("nan")
    n = len(finite)
    mean = statistics.mean(finite)
    sd = statistics.stdev(finite) if n > 1 else 0.0
    if sd == 0:
        return float("inf") if mean > 0 else float("-inf"), 0.0 if mean > 0 else 1.0
    t = mean / (sd / math.sqrt(n))
    # 单边 p-value（正侧）：用正态近似，避免引入 scipy
    from math import erf, sqrt

    p = 0.5 * (1 - erf(t / sqrt(2)))
    return float(t), float(p)


# ============= 回测执行 =============


@dataclass
class PathResult:
    """单个 CPCV path 的回测结果。"""

    path_index: int
    train_block_indices: list[int]
    test_block_indices: list[int]
    train_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "path_index": self.path_index,
            "train_block_indices": list(self.train_block_indices),
            "test_block_indices": list(self.test_block_indices),
            "train_metrics": self.train_metrics,
            "test_metrics": self.test_metrics,
            "error": self.error,
        }


@dataclass
class CPCVResult:
    """完整 CPCV 评估结果。"""

    strategy_name: str
    params: dict[str, Any]
    pool: list[str]
    n_blocks: int
    k_test: int
    n_paths: int
    paths: list[PathResult]
    sharpe_distribution: list[float]  # 每个 path 的 OOS sharpe
    mean_sharpe: float
    std_sharpe: float
    median_sharpe: float
    min_sharpe: float
    max_sharpe: float
    ci_low: float
    ci_high: float
    t_stat: float
    p_value: float
    n_positive_paths: int
    n_negative_paths: int
    n_paths_with_error: int
    started_at: str
    finished_at: str

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "params": self.params,
            "pool": list(self.pool),
            "n_blocks": self.n_blocks,
            "k_test": self.k_test,
            "n_paths": self.n_paths,
            "paths": [p.to_dict() for p in self.paths],
            "sharpe_distribution": list(self.sharpe_distribution),
            "mean_sharpe": self.mean_sharpe,
            "std_sharpe": self.std_sharpe,
            "median_sharpe": self.median_sharpe,
            "min_sharpe": self.min_sharpe,
            "max_sharpe": self.max_sharpe,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "n_positive_paths": self.n_positive_paths,
            "n_negative_paths": self.n_negative_paths,
            "n_paths_with_error": self.n_paths_with_error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


async def _run_cpcv_unsafe_legacy(
    *,
    strategy_factory: Callable[..., Any],
    strategy_name: str,
    params: dict[str, Any],
    pool: list[str],
    paths: list[CPCVPath],
    cost_cfg: CostConfig | None = None,
    on_path_done: Callable[[int, PathResult], None] | None = None,
    signal_price: str = "adjusted",
    corporate_actions: str = "strict",
    data_session: DevDataSession | None = None,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
    ci_alpha: float = 0.05,
    n_bootstrap: int = 1000,
) -> CPCVResult:
    """对每个 CPCV path 跑一次 backtest，收集 sharpe 分布。

    Args:
        strategy_factory: 接收 kwargs=params 返回 strategy 实例
        strategy_name: 策略名
        params: 策略参数
        pool: 股票池
        paths: :func:`enumerate_cpcv_paths` 输出的路径
        cost_cfg: 成本配置
        on_path_done: 单 path 完成回调（用于推送 WS 进度）
        data_session: 由上层授权并覆盖所有路径的 DEV 数据会话
        ci_alpha: 置信区间显著性水平（默认 0.05 → 95% CI）
        n_bootstrap: bootstrap 次数
    """
    if not paths:
        raise ValueError("paths 不能为空")
    if not pool:
        raise ValueError("pool 不能为空")
    cost_cfg = cost_cfg or CostConfig()
    started_at = datetime.now(UTC).isoformat()

    results: list[PathResult] = []
    for path in paths:
        try:
            train_strategy = strategy_factory(**params)
            train_metrics = await asyncio.to_thread(
                _run_backtest_sync,
                train_strategy,
                list(pool),
                path.train.start.strftime("%Y-%m-%d"),
                path.train.end.strftime("%Y-%m-%d"),
                cost_cfg,
                signal_price=signal_price,
                corporate_actions=corporate_actions,
                data_session=data_session,
                point_in_time_universe=point_in_time_universe,
            )
            test_strategy = strategy_factory(**params)
            test_metrics = await asyncio.to_thread(
                _run_backtest_sync,
                test_strategy,
                list(pool),
                path.purged_test.start.strftime("%Y-%m-%d"),
                path.purged_test.end.strftime("%Y-%m-%d"),
                cost_cfg,
                signal_price=signal_price,
                corporate_actions=corporate_actions,
                data_session=data_session,
                point_in_time_universe=point_in_time_universe,
            )
            pr = PathResult(
                path_index=path.index,
                train_block_indices=list(path.train_block_indices),
                test_block_indices=list(path.test_block_indices),
                train_metrics=train_metrics,
                test_metrics=test_metrics,
            )
        except Exception as exc:  # noqa: BLE001
            pr = PathResult(
                path_index=path.index,
                train_block_indices=list(path.train_block_indices),
                test_block_indices=list(path.test_block_indices),
                train_metrics={"error": str(exc)},
                test_metrics={"error": str(exc)},
                error=str(exc),
            )
        results.append(pr)
        if on_path_done:
            try:
                on_path_done(path.index, pr)
            except Exception:  # noqa: BLE001, S110 - progress callback is isolated
                pass

    # sharpe 分布
    valid = [r for r in results if not r.error]
    sharpes = [
        r.test_metrics.get("sharpe") for r in valid if r.test_metrics.get("sharpe") is not None
    ]
    finite = [s for s in sharpes if s is not None and math.isfinite(s)]
    mean_s = statistics.mean(finite) if finite else float("nan")
    std_s = statistics.stdev(finite) if len(finite) > 1 else 0.0
    median_s = statistics.median(finite) if finite else float("nan")
    min_s = min(finite) if finite else float("nan")
    max_s = max(finite) if finite else float("nan")
    n_pos = sum(1 for s in finite if s > 0)
    n_neg = sum(1 for s in finite if s < 0)
    n_err = sum(1 for r in results if r.error)

    ci_low, ci_high, _ = compute_sharpe_ci(finite, alpha=ci_alpha, n_bootstrap=n_bootstrap)
    t_stat, p_val = t_test_sharpe_gt_zero(finite)

    finished_at = datetime.now(UTC).isoformat()
    # n_blocks 从 paths 推: train + test 覆盖所有 blocks
    n_blocks = (
        max(
            (max(list(p.test_block_indices) + list(p.train_block_indices)) for p in paths),
            default=0,
        )
        + 1
    )
    k_test = len(paths[0].test_block_indices) if paths else 0
    return CPCVResult(
        strategy_name=strategy_name,
        params=params,
        pool=list(pool),
        n_blocks=n_blocks,
        k_test=k_test,
        n_paths=len(paths),
        paths=results,
        sharpe_distribution=finite,
        mean_sharpe=float(mean_s),
        std_sharpe=float(std_s),
        median_sharpe=float(median_s),
        min_sharpe=float(min_s),
        max_sharpe=float(max_s),
        ci_low=ci_low,
        ci_high=ci_high,
        t_stat=t_stat,
        p_value=p_val,
        n_positive_paths=n_pos,
        n_negative_paths=n_neg,
        n_paths_with_error=n_err,
        started_at=started_at,
        finished_at=finished_at,
    )


async def run_cpcv(
    *,
    strategy_factory: Callable[..., Any],
    strategy_name: str,
    params: dict[str, Any],
    pool: list[str],
    paths: list[CPCVPath],
    cost_cfg: CostConfig | None = None,
    on_path_done: Callable[[int, PathResult], None] | None = None,
    signal_price: str = "adjusted",
    corporate_actions: str = "strict",
    data_session: DevDataSession | None = None,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
    ci_alpha: float = 0.05,
    n_bootstrap: int = 1000,
) -> CPCVResult:
    """Fail closed; accepting these arguments must never start a backtest."""
    del (
        strategy_factory,
        strategy_name,
        params,
        pool,
        paths,
        cost_cfg,
        on_path_done,
        signal_price,
        corporate_actions,
        data_session,
        point_in_time_universe,
        ci_alpha,
        n_bootstrap,
    )
    raise CPCVDisabledError(_CPCV_DISABLED_MESSAGE)
