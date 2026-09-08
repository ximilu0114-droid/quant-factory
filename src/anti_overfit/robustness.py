"""P5.6 参数平原 (Parameter Plateau)。

概念：在最优参数附近做小幅扰动（±10%），看性能（sharpe / 年化）下降多快。
好的策略应该有"高原"——很多参数组合都能给出接近最优的结果。
过拟合的策略只有一个尖锐的最优峰。

计算方式：
1. 选一个基础参数组合（一般是寻优得到的最优参数）
2. 在基础值附近 ± ``sigma_pct`` (默认 10%) 随机采样 N 个参数组合
3. 每个组合跑一次回测，记录 sharpe
4. plateau_ratio = sharpe ≥ threshold_ratio × base_sharpe 的样本比例
5. 通常阈值取 0.8（sharpe 不掉到最优的 80% 以下）

判定：
- plateau_ratio >= 0.7: 良好（参数稳健）
- 0.3 <= ratio < 0.7: 一般
- ratio < 0.3: 差（可能过拟合）
"""

from __future__ import annotations

import asyncio
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from src.anti_overfit.walk_forward import _run_backtest_sync
from src.backtest.costs import CostConfig
from src.data_access import DevDataSession
from src.data_layer.index_universe import PointInTimeIndexUniverse


@dataclass
class ParamSpec:
    """单个参数的扰动范围。

    ``base_value`` 为基础（一般是最优）值。``low_pct`` / ``high_pct`` 是
    相对基础值的扰动比例（如 0.9 = 基础值的 90%）。``is_int`` 标记是否为整数。
    """

    name: str
    base_value: float
    low_pct: float = 0.9  # 90% of base
    high_pct: float = 1.1  # 110% of base
    is_int: bool = False

    def __post_init__(self) -> None:
        if self.low_pct >= self.high_pct:
            raise ValueError(f"low_pct ({self.low_pct}) 必须 < high_pct ({self.high_pct})")
        if self.low_pct <= 0:
            raise ValueError(f"low_pct 必须 > 0, 实际 {self.low_pct}")
        if self.base_value <= 0:
            raise ValueError(f"base_value 必须 > 0, 实际 {self.base_value}")

    def sample(self, rng: np.random.Generator) -> float:
        v = self.base_value * rng.uniform(self.low_pct, self.high_pct)
        if self.is_int:
            return round(v)
        return float(v)

    def to_dict(self) -> dict:
        return asdict(self)


def perturb_params(
    specs: Sequence[ParamSpec],
    n_samples: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """在基础值附近均匀采样 ``n_samples`` 组参数。

    每组参数至少包含 1 个 spec 的扰动值（n_samples=1 也合法）。
    """
    if n_samples < 1:
        raise ValueError(f"n_samples 必须 >= 1, 实际 {n_samples}")
    if not specs:
        raise ValueError("specs 不能为空")
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for _ in range(n_samples):
        out.append({s.name: s.sample(rng) for s in specs})
    return out


@dataclass
class PerturbResult:
    """单次扰动参数回测的结果。"""

    params: dict[str, Any]
    sharpe: float
    annual_return: float
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "params": self.params,
            "sharpe": self.sharpe,
            "annual_return": self.annual_return,
            "error": self.error,
        }


@dataclass
class PlateauResult:
    """参数平原完整结果。"""

    strategy_name: str
    base_params: dict[str, Any]
    base_sharpe: float
    n_samples: int
    threshold_ratio: float
    sigma_pct: float
    samples: list[PerturbResult]
    sharpe_distribution: list[float]
    mean_sharpe: float
    median_sharpe: float
    min_sharpe: float
    max_sharpe: float
    std_sharpe: float
    plateau_ratio: float  # sharpe >= threshold * base_sharpe 的比例
    n_above_threshold: int
    rating: str  # "good" / "fair" / "poor"
    started_at: str
    finished_at: str

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "base_params": self.base_params,
            "base_sharpe": self.base_sharpe,
            "n_samples": self.n_samples,
            "threshold_ratio": self.threshold_ratio,
            "sigma_pct": self.sigma_pct,
            "samples": [s.to_dict() for s in self.samples],
            "sharpe_distribution": list(self.sharpe_distribution),
            "mean_sharpe": self.mean_sharpe,
            "median_sharpe": self.median_sharpe,
            "min_sharpe": self.min_sharpe,
            "max_sharpe": self.max_sharpe,
            "std_sharpe": self.std_sharpe,
            "plateau_ratio": self.plateau_ratio,
            "n_above_threshold": self.n_above_threshold,
            "rating": self.rating,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def _rate_plateau(ratio: float) -> str:
    if ratio >= 0.7:
        return "good"
    if ratio >= 0.3:
        return "fair"
    return "poor"


async def parameter_plateau(
    *,
    strategy_factory: Callable[..., Any],
    strategy_name: str,
    base_params: dict[str, Any],
    specs: Sequence[ParamSpec],
    pool: list[str],
    start: str,
    end: str,
    cost_cfg: CostConfig | None = None,
    n_samples: int = 100,
    threshold_ratio: float = 0.8,
    on_sample_done: Callable[[int, PerturbResult], None] | None = None,
    signal_price: str = "adjusted",
    corporate_actions: str = "strict",
    data_session: DevDataSession | None = None,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
    seed: int = 42,
) -> PlateauResult:
    """跑参数扰动，统计 plateau_ratio。

    Args:
        strategy_factory: 接收 kwargs=params 返回 strategy 实例
        strategy_name: 策略名
        base_params: 基础参数（一般是最优）
        specs: 参数扰动规格
        pool: 股票池
        start, end: 回测区间
        cost_cfg: 成本配置
        n_samples: 扰动样本数（默认 100）
        threshold_ratio: plateau 阈值（默认 0.8 = sharpe 不掉到 80% 以下）
        on_sample_done: 单次扰动完成回调
        signal_price, corporate_actions: 传给回测
        data_session: 由上层授权并覆盖回测区间的 DEV 数据会话
        seed: 随机种子
    """
    if isinstance(data_session, DevDataSession):
        data_session.assert_strategy_execution_allowed()
    if not specs:
        raise ValueError("specs 不能为空")
    if not pool:
        raise ValueError("pool 不能为空")
    cost_cfg = cost_cfg or CostConfig()
    started_at = datetime.now(UTC).isoformat()

    # 1. 跑基础参数回测
    base_strategy = strategy_factory(**base_params)
    base_metrics = await asyncio.to_thread(
        _run_backtest_sync,
        base_strategy,
        list(pool),
        start,
        end,
        cost_cfg,
        signal_price=signal_price,
        corporate_actions=corporate_actions,
        data_session=data_session,
        point_in_time_universe=point_in_time_universe,
    )
    base_sharpe = base_metrics.get("sharpe", float("nan"))

    # 2. 采样扰动参数
    perturbed = perturb_params(specs, n_samples, seed=seed)

    # 3. 跑每个扰动回测
    samples: list[PerturbResult] = []
    for i, params in enumerate(perturbed):
        try:
            strat = strategy_factory(**params)
            metrics = await asyncio.to_thread(
                _run_backtest_sync,
                strat,
                list(pool),
                start,
                end,
                cost_cfg,
                signal_price=signal_price,
                corporate_actions=corporate_actions,
                data_session=data_session,
                point_in_time_universe=point_in_time_universe,
            )
            pr = PerturbResult(
                params=params,
                sharpe=float(metrics.get("sharpe", float("nan"))),
                annual_return=float(metrics.get("annual_return", float("nan"))),
            )
        except Exception as exc:  # noqa: BLE001
            pr = PerturbResult(
                params=params,
                sharpe=float("nan"),
                annual_return=float("nan"),
                error=str(exc),
            )
        samples.append(pr)
        if on_sample_done:
            try:
                on_sample_done(i, pr)
            except Exception:  # noqa: BLE001, S110 - progress callback is isolated
                pass

    # 4. 统计
    valid = [s for s in samples if not s.error and math.isfinite(s.sharpe)]
    sharpes = [s.sharpe for s in valid]
    mean_s = statistics.mean(sharpes) if sharpes else float("nan")
    median_s = statistics.median(sharpes) if sharpes else float("nan")
    min_s = min(sharpes) if sharpes else float("nan")
    max_s = max(sharpes) if sharpes else float("nan")
    std_s = statistics.pstdev(sharpes) if len(sharpes) > 1 else 0.0
    threshold = threshold_ratio * base_sharpe if math.isfinite(base_sharpe) else float("nan")
    n_above = sum(1 for s in sharpes if s >= threshold)
    ratio = n_above / len(sharpes) if sharpes else 0.0
    rating = _rate_plateau(ratio)

    finished_at = datetime.now(UTC).isoformat()
    return PlateauResult(
        strategy_name=strategy_name,
        base_params=dict(base_params),
        base_sharpe=base_sharpe,
        n_samples=n_samples,
        threshold_ratio=threshold_ratio,
        sigma_pct=max(1.0 - specs[0].low_pct, specs[0].high_pct - 1.0),  # 用第一个 spec 估算
        samples=samples,
        sharpe_distribution=sharpes,
        mean_sharpe=mean_s,
        median_sharpe=median_s,
        min_sharpe=min_s,
        max_sharpe=max_s,
        std_sharpe=std_s,
        plateau_ratio=ratio,
        n_above_threshold=n_above,
        rating=rating,
        started_at=started_at,
        finished_at=finished_at,
    )
