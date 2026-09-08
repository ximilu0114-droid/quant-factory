"""P5.2 Walk-forward 评估框架。

对一组滚动窗口（train → [purge] → test）跑策略，收集每个窗口的 train 和
test 指标，并产出聚合统计（均值 / 中位数 / 最差 / 胜率），用于判断策略的
样本外稳健性。

输入：
- 一个策略（StrategySpec / strategy_cls + params）
- 一个时间序列 / 池子
- 窗口列表（用 :func:`walk_forward_windows` 生成）

输出：
- 每个窗口的 train / test 指标
- 跨窗口聚合指标

设计原则：
- **不预设"train 寻优"**——这里固定一组 params 跑多窗口 OOS 评估；
  真正带寻优的"train 找 best params / test 验证"流程交给调用方组织，
  本模块只做无状态评估。
- **慢过程**：每个窗口都是一次完整回测，N 窗口 = N 次回测；
  异步包装由调用方（CLI / Web）决定。
"""

from __future__ import annotations

import asyncio
import math
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from src.anti_overfit.splitter import DateRange, WalkForwardWindow
from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner
from src.data_access import DevDataSession
from src.data_layer.index_universe import PointInTimeIndexUniverse
from src.evaluation.metrics import compute_metrics

# ============= 单次回测封装 =============


def _build_exchange(
    pool: list[str],
    start: str,
    end: str,
    *,
    data_session: DevDataSession | None = None,
    **kwargs: Any,
) -> FileFeatureExchange:
    from pandas import Timedelta, Timestamp

    history_start = (Timestamp(start) - Timedelta(days=120)).strftime("%Y-%m-%d")
    return FileFeatureExchange(
        codes=list(pool),
        start_time=start,
        end_time=end,
        data_session=data_session,  # type: ignore[arg-type]
        history_start_time=history_start,
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
        unknown_st_policy=kwargs.get("unknown_st_policy", "block"),
    )


def _run_backtest_sync(
    strategy_obj: Any,
    pool: list[str],
    start: str,
    end: str,
    cost_cfg: CostConfig,
    *,
    signal_price: str = "adjusted",
    corporate_actions: str = "strict",
    use_adjusted_signal_prices: bool = True,
    data_session: DevDataSession | None = None,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
) -> dict[str, Any]:
    """同步跑一次回测，返回核心指标 dict。"""
    if not pool:
        raise ValueError("pool 不能为空")
    ex = _build_exchange(
        pool,
        start,
        end,
        data_session=data_session,
        unknown_st_policy="block",
    )
    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strategy_obj,
        init_cash=1_000_000,
        cost_cfg=cost_cfg,
        start_date=start,
        end_date=end,
        use_adjusted_signal_prices=use_adjusted_signal_prices,
        corporate_action_mode=corporate_actions,  # type: ignore[arg-type]
        point_in_time_universe=point_in_time_universe,
    )
    result = runner.run()
    if result.daily.empty or len(result.daily) < 2:
        raise RuntimeError(f"区间 {start} ~ {end} 回测结果为空")
    metrics = compute_metrics(nav=result.daily["nav"], trades=result.trades)
    return {
        "start": str(result.start_date),
        "end": str(result.end_date),
        "n_days": int(result.n_days),
        "total_return": float(metrics.total_return),
        "annual_return": float(metrics.annual_return),
        "max_drawdown": float(metrics.max_drawdown),
        "sharpe": float(metrics.sharpe),
        "calmar": float(metrics.calmar),
        "volatility": float(metrics.volatility),
        "win_rate": float(metrics.win_rate),
        "turnover": float(metrics.turnover),
        "n_trades": int(result.n_trades),
    }


async def run_backtest_async(
    strategy_obj: Any,
    pool: list[str],
    start: str,
    end: str,
    cost_cfg: CostConfig,
    *,
    data_session: DevDataSession | None = None,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """异步包装：在线程池里跑回测。"""
    return await asyncio.to_thread(
        _run_backtest_sync,
        strategy_obj,
        pool,
        start,
        end,
        cost_cfg,
        data_session=data_session,
        point_in_time_universe=point_in_time_universe,
        **kwargs,
    )


# ============= Walk-forward 评估 =============


@dataclass
class WindowResult:
    """单个 walk-forward 窗口的评估结果。"""

    index: int
    train: dict[str, Any]
    test: dict[str, Any]
    gap: DateRange | None
    n_train_days: int
    n_test_days: int
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "train": self.train,
            "test": self.test,
            "gap": (
                None
                if self.gap is None
                else {
                    "start": str(self.gap.start),
                    "end": str(self.gap.end),
                }
            ),
            "n_train_days": self.n_train_days,
            "n_test_days": self.n_test_days,
            "error": self.error,
        }


@dataclass
class WFStats:
    """一组窗口的聚合统计。"""

    metric: str
    n_windows: int
    n_positive: int
    n_negative: int
    mean: float
    median: float
    std: float
    min: float
    max: float
    worst_window: int  # 最差窗口的 index

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WalkForwardResult:
    """完整 walk-forward 评估结果。"""

    strategy_name: str
    params: dict[str, Any]
    pool: list[str]
    windows: list[WindowResult]
    stats: dict[str, WFStats]
    robustness_score: float  # 0-1 综合得分
    robustness_breakdown: dict[str, Any]
    started_at: str
    finished_at: str

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "params": self.params,
            "pool": self.pool,
            "windows": [w.to_dict() for w in self.windows],
            "stats": {k: v.to_dict() for k, v in self.stats.items()},
            "robustness_score": self.robustness_score,
            "robustness_breakdown": self.robustness_breakdown,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def _aggregate(metric_name: str, values: list[float], window_indices: list[int]) -> WFStats:
    """对一组窗口的同一指标做聚合统计。"""
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return WFStats(
            metric=metric_name,
            n_windows=0,
            n_positive=0,
            n_negative=0,
            mean=float("nan"),
            median=float("nan"),
            std=float("nan"),
            min=float("nan"),
            max=float("nan"),
            worst_window=-1,
        )
    n_pos = sum(1 for v in finite if v > 0)
    n_neg = sum(1 for v in finite if v < 0)
    mn = statistics.mean(finite)
    md = statistics.median(finite)
    sd = statistics.pstdev(finite) if len(finite) > 1 else 0.0
    min_v = min(finite)
    max_v = max(finite)
    worst_idx = -1
    for v, idx in zip(values, window_indices):
        if v is not None and math.isfinite(v) and v == min_v:
            worst_idx = idx
            break
    return WFStats(
        metric=metric_name,
        n_windows=len(finite),
        n_positive=n_pos,
        n_negative=n_neg,
        mean=mn,
        median=md,
        std=sd,
        min=min_v,
        max=max_v,
        worst_window=worst_idx,
    )


def _compute_robustness_score(
    test_stats: dict[str, WFStats],
    windows: list[WindowResult],
) -> tuple[float, dict[str, Any]]:
    """综合"过拟合风险"得分。0 = 高风险，1 = 低风险。

    评估 3 件事：
    1. ``test_sharpe_mean > 0``（所有窗口 OOS 夏普均为正）
    2. ``test_sharpe_min > 0``（最差窗口也为正——稳健性）
    3. ``train_sharpe_mean / test_sharpe_mean`` 接近 1（无显著过拟合）

    加权得分（每项满分 1/3）：
    - sharpe 整体为正：mean > 0
    - 最差窗口也为正：min > 0
    - train/test 比值：0.7 ~ 2.0 最佳（轻微过拟合可接受），> 4 或 < 0.4 减分

    阈值参考：López de Prado "Advances in Financial ML" Ch.11 —
    train/test sharpe ratio 1.5~2.0 是"健康"的过拟合水平。
    """
    sharpe_stats = test_stats.get("sharpe")
    if sharpe_stats is None or sharpe_stats.n_windows == 0:
        return 0.0, {"reason": "no test sharpe stats"}

    # 收集 train / test sharpe
    train_sharpes = [
        w.train.get("sharpe")
        for w in windows
        if w.error == "" and w.train.get("sharpe") is not None
    ]
    test_sharpes = [
        w.test.get("sharpe") for w in windows if w.error == "" and w.test.get("sharpe") is not None
    ]
    mean_sharpe = sharpe_stats.mean
    min_sharpe = sharpe_stats.min
    n_pos = sharpe_stats.n_positive
    n_total = sharpe_stats.n_windows

    # 维度 1：整体为正
    score_mean = 1.0 if mean_sharpe > 0 else max(0.0, 1.0 + mean_sharpe)

    # 维度 2：所有窗口为正
    score_all_pos = n_pos / n_total if n_total > 0 else 0.0

    # 维度 3：train/test 比值（ratio = train_sharpe / test_sharpe）
    score_overfit = 0.0
    if train_sharpes and test_sharpes:
        train_mean = statistics.mean([s for s in train_sharpes if math.isfinite(s)])
        test_mean = statistics.mean([s for s in test_sharpes if math.isfinite(s)])
        if train_mean > 0 and test_mean > 0:
            ratio = train_mean / test_mean
            # 0.7 ~ 2.0 给满分；< 0.4 或 > 4.0 给 0
            if 0.7 <= ratio <= 2.0:
                score_overfit = 1.0
            elif ratio < 0.7:
                # 0.4 ~ 0.7 线性映射到 0~1
                score_overfit = max(0.0, (ratio - 0.4) / 0.3)
            else:  # ratio > 2.0
                # 2.0 ~ 4.0 线性映射到 1~0
                score_overfit = max(0.0, 1.0 - (ratio - 2.0) / 2.0)
    else:
        score_overfit = 0.5  # 数据不足，给中间分

    score = (score_mean + score_all_pos + score_overfit) / 3.0
    breakdown = {
        "mean_sharpe": mean_sharpe,
        "min_sharpe": min_sharpe,
        "n_positive_windows": n_pos,
        "n_total_windows": n_total,
        "score_mean_positive": score_mean,
        "score_all_positive": score_all_pos,
        "score_overfit_ratio": score_overfit,
    }
    return float(max(0.0, min(1.0, score))), breakdown


async def evaluate_walk_forward(
    *,
    strategy_factory: Callable[..., Any],
    strategy_name: str,
    params: dict[str, Any],
    pool: list[str],
    windows: list[WalkForwardWindow],
    cost_cfg: CostConfig | None = None,
    on_window_done: Callable[[int, WindowResult], None] | None = None,
    signal_price: str = "adjusted",
    corporate_actions: str = "strict",
    data_session: DevDataSession | None = None,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
) -> WalkForwardResult:
    """在每个 walk-forward 窗口上跑策略，汇总指标 + 算稳健性得分。

    Args:
        strategy_factory: 接收 kwargs=params 返回 strategy 实例的可调用
        strategy_name: 策略名（用于记录）
        params: 策略参数
        pool: 股票池
        windows: walk-forward 窗口列表（``walk_forward_windows`` 输出）
        cost_cfg: 成本配置
        on_window_done: 每完成一个窗口的回调（用于推送 WS 进度）
        data_session: 由上层授权并覆盖所有子窗口的 DEV 数据会话
    """
    if isinstance(data_session, DevDataSession):
        data_session.assert_strategy_execution_allowed()
    if not windows:
        raise ValueError("windows 不能为空")
    if not pool:
        raise ValueError("pool 不能为空")
    cost_cfg = cost_cfg or CostConfig()
    started_at = datetime.now(UTC).isoformat()
    results: list[WindowResult] = []

    for w in windows:
        try:
            strategy_obj = strategy_factory(**params)
            train_metrics = await run_backtest_async(
                strategy_obj,
                list(pool),
                w.train.start.strftime("%Y-%m-%d"),
                w.train.end.strftime("%Y-%m-%d"),
                cost_cfg,
                signal_price=signal_price,
                corporate_actions=corporate_actions,
                data_session=data_session,
                point_in_time_universe=point_in_time_universe,
            )
            # test 段：每个窗口 new 一个 strategy 实例（避免 state 串台）
            test_strategy = strategy_factory(**params)
            test_metrics = await run_backtest_async(
                test_strategy,
                list(pool),
                w.test.start.strftime("%Y-%m-%d"),
                w.test.end.strftime("%Y-%m-%d"),
                cost_cfg,
                signal_price=signal_price,
                corporate_actions=corporate_actions,
                data_session=data_session,
                point_in_time_universe=point_in_time_universe,
            )
            wr = WindowResult(
                index=w.index,
                train=train_metrics,
                test=test_metrics,
                gap=w.gap,
                n_train_days=int((w.train.end - w.train.start).days) + 1,
                n_test_days=int((w.test.end - w.test.start).days) + 1,
            )
        except Exception as exc:  # noqa: BLE001
            wr = WindowResult(
                index=w.index,
                train={"error": str(exc)},
                test={"error": str(exc)},
                gap=w.gap,
                n_train_days=int((w.train.end - w.train.start).days) + 1,
                n_test_days=int((w.test.end - w.test.start).days) + 1,
                error=str(exc),
            )
        results.append(wr)
        if on_window_done:
            try:
                on_window_done(w.index, wr)
            except Exception:  # noqa: BLE001, S110 - progress callback is isolated
                pass

    # 聚合统计（test 段是 OOS，train 段是 in-sample）
    valid_windows = [r for r in results if not r.error]
    test_metrics_to_agg = {
        "sharpe": [w.test.get("sharpe") for w in valid_windows],
        "annual_return": [w.test.get("annual_return") for w in valid_windows],
        "max_drawdown": [w.test.get("max_drawdown") for w in valid_windows],
        "calmar": [w.test.get("calmar") for w in valid_windows],
    }
    train_metrics_to_agg = {
        "train_sharpe": [w.train.get("sharpe") for w in valid_windows],
        "train_annual_return": [w.train.get("annual_return") for w in valid_windows],
    }
    valid_indices = [w.index for w in valid_windows]
    stats: dict[str, WFStats] = {}
    for k, vs in test_metrics_to_agg.items():
        stats[k] = _aggregate(k, vs, valid_indices)
    for k, vs in train_metrics_to_agg.items():
        stats[k] = _aggregate(k, vs, valid_indices)

    score, breakdown = _compute_robustness_score(stats, valid_windows)
    finished_at = datetime.now(UTC).isoformat()
    return WalkForwardResult(
        strategy_name=strategy_name,
        params=params,
        pool=list(pool),
        windows=results,
        stats=stats,
        robustness_score=score,
        robustness_breakdown=breakdown,
        started_at=started_at,
        finished_at=finished_at,
    )
