"""基于 Optuna 的参数寻优。

设计目标：
1. 把"策略族 + 参数空间"抽象出来，与具体策略解耦
2. 复用 FileFeatureExchange：每个 trial 构造一次 runner，开销可接受
3. train/valid 切分：先在 train 段寻优，再在 valid 段验证
4. 内置贝叶斯（TPE）+ 网格两种 sampler，可选

不在此处执行 AI 代码迭代；代码迭代请走 :mod:`src.optimization.code_iter`。
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from loguru import logger

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import optuna
from optuna.samplers import GridSampler, TPESampler

from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner, Strategy
from src.data_access import DateWindow, DevDataSession
from src.data_layer.index_universe import PointInTimeIndexUniverse
from src.evaluation.evidence import normalize_metric_mapping, strategy_identity
from src.experiments import (
    ExperimentIntegrityError,
    ExperimentRegistry,
    ExperimentStatus,
    TemporalStrategyContract,
)
from src.utils.redaction import redact_secrets

# ============= 搜索空间 =============


@dataclass(frozen=True)
class IntRange:
    """整数参数范围。闭区间 [low, high]。"""

    low: int
    high: int

    def __post_init__(self) -> None:
        if not isinstance(self.low, int) or not isinstance(self.high, int):
            raise TypeError("IntRange 端点必须为 int")
        if self.low > self.high:
            raise ValueError(f"IntRange low {self.low} > high {self.high}")


@dataclass(frozen=True)
class FloatRange:
    """浮点参数范围。闭区间 [low, high]。"""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.low) or not math.isfinite(self.high):
            raise ValueError("FloatRange 端点必须为有限数")
        if self.low > self.high:
            raise ValueError(f"FloatRange low {self.low} > high {self.high}")


@dataclass(frozen=True)
class Categorical:
    """离散候选集合。"""

    choices: tuple[Any, ...]

    def __post_init__(self) -> None:
        if not self.choices:
            raise ValueError("Categorical 必须至少有一个候选值")
        if len(set(self.choices)) != len(self.choices):
            raise ValueError("Categorical choices 必须互不相同")


SearchSpace = dict[str, IntRange | FloatRange | Categorical]


def _sample_dict(space: SearchSpace, trial: optuna.Trial) -> dict[str, Any]:
    """根据搜索空间采样完整参数字典。"""
    params: dict[str, Any] = {}
    for name, spec in space.items():
        if isinstance(spec, IntRange):
            params[name] = trial.suggest_int(name, spec.low, spec.high)
        elif isinstance(spec, FloatRange):
            params[name] = trial.suggest_float(name, spec.low, spec.high)
        elif isinstance(spec, Categorical):
            params[name] = trial.suggest_categorical(name, list(spec.choices))
        else:
            raise TypeError(f"{name}: 未知参数类型 {type(spec).__name__}")
    return params


# ============= 回测上下文 =============


@dataclass
class BacktestContext:
    """所有 trial 共享的回测上下文。

    共享的部分：
    - 股票池、起止时间
    - FileFeatureExchange（构造一次即可，所有 trial 复用）
    - CostConfig（成本参数不属于寻优范围）

    不共享：每个 trial 构造独立的 DailyBacktestRunner（runner 内部维护
    历史/持仓状态，天然需要独立）。

    NOTE（PLAN §10 P2）：``train_end`` / ``valid_end`` 缺省不再静默退化成
    单日 train 段，改为 fail-closed——若不显式提供，必须在
    ``optimize()`` 调用前由 ``make_default_train_end()`` 推导出有效值
    并赋值给 context。直接构造 BacktestContext 而不指定 train_end
    会在 __post_init__ 抛 ValueError。
    """

    pool: list[str]
    start: str
    end: str
    warmup_days: int
    cost_cfg: CostConfig
    data_session: DevDataSession | None = None
    point_in_time_universe: PointInTimeIndexUniverse | None = None
    exchange: FileFeatureExchange = field(init=False)
    train_end: str = ""
    valid_end: str = ""
    signal_price: str = "adjusted"
    corporate_actions: str = "strict"
    unknown_st_policy: str = "block"
    max_stale_mark_sessions: int = 20
    init_cash: float = 1_000_000.0

    def __post_init__(self) -> None:
        if isinstance(self.data_session, DevDataSession):
            self.data_session.assert_strategy_execution_allowed()
        if not self.pool:
            raise ValueError("pool 不能为空")
        if not math.isfinite(float(self.init_cash)) or float(self.init_cash) <= 0:
            raise ValueError("init_cash 必须是有限正数")
        self.init_cash = float(self.init_cash)
        if pd.Timestamp(self.start) > pd.Timestamp(self.end):
            raise ValueError("start 不能晚于 end")
        history_start = (pd.Timestamp(self.start) - pd.Timedelta(days=self.warmup_days)).strftime(
            "%Y-%m-%d"
        )
        self.exchange = FileFeatureExchange(
            codes=list(self.pool),
            start_time=self.start,
            end_time=self.end,
            data_session=self.data_session,  # type: ignore[arg-type]
            history_start_time=history_start,
            deal_price=("$open", "$open"),
            open_cost=0.0003,
            close_cost=0.0013,
            unknown_st_policy=self.unknown_st_policy,
        )
        if not self.train_end:
            # PLAN §10 P2：缺省值不再静默退化为 train_end=start（单日 train 段）
            raise ValueError(
                "BacktestContext.train_end 不能为空（PLAN §10 P2）。"
                "请显式传入 train_end，或在 optimize() 调用前用 "
                "make_default_train_end(start, end, ratio) 推导默认值。"
            )
        if not self.valid_end:
            self.valid_end = self.end


def make_default_train_end(start: str, end: str, ratio: float = 0.7) -> str:
    """按比例把 ``[start, end]`` 切成 train / valid，返回 train 段最后一天。

    Args:
        start: 区间起点（ISO 字符串）
        end: 区间终点（ISO 字符串）
        ratio: train 段占整体的比例。``0 < ratio < 1``。默认 ``0.7``。
            必须留出 ``>0`` 的 valid 段。

    Returns:
        train 段最后一天的 ISO 字符串（YYYY-MM-DD）。

    Raises:
        ValueError: ratio 越界、start >= end 或 end - start 不足 2 天。
    """
    if not (0.0 < ratio < 1.0):
        raise ValueError(f"ratio 必须在 (0, 1) 区间内，实际: {ratio}")
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts >= end_ts:
        raise ValueError(f"start ({start_ts}) 必须早于 end ({end_ts})")
    total_days = (end_ts - start_ts).days
    if total_days < 2:
        raise ValueError(f"start ~ end 仅 {total_days} 天，至少需要 2 天才能切出 train / valid")
    # 切点：从 start 向前推 ratio * total_days，向下取整并夹紧到 [start+1, end-1]
    cut_days = int(total_days * ratio)
    cut_days = max(1, min(total_days - 1, cut_days))
    cut_ts = start_ts + pd.Timedelta(days=cut_days)
    return cut_ts.strftime("%Y-%m-%d")


# ============= 策略族描述 =============


@dataclass
class StrategySpec:
    """策略族描述：策略类 + 搜索空间 + 不可被搜索的固定 kwargs。"""

    name: str
    strategy_cls: type[Strategy]
    space: SearchSpace
    fixed_params: dict[str, Any] = field(default_factory=dict)
    temporal_contract: TemporalStrategyContract | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("StrategySpec.name 不能为空")
        if not callable(self.strategy_cls):
            raise TypeError("strategy_cls 必须是 Strategy 子类")
        overlap = set(self.space) & set(self.fixed_params)
        if overlap:
            raise ValueError(f"参数同时出现在 space 和 fixed_params 中: {sorted(overlap)}")
        if self.temporal_contract is not None and not isinstance(
            self.temporal_contract,
            TemporalStrategyContract,
        ):
            raise TypeError("temporal_contract 必须是 TemporalStrategyContract")


# ============= 寻优结果 =============


@dataclass
class TrialRecord:
    """单次 trial 的完整记录。"""

    number: int
    params: dict[str, Any]
    train_metrics: dict[str, float]
    valid_metrics: dict[str, float] | None
    error: str = ""


@dataclass
class OptResult:
    """参数寻优的最终结果。"""

    spec: StrategySpec
    best_params: dict[str, Any]
    best_value: float
    best_train_metrics: dict[str, float]
    best_valid_metrics: dict[str, float] | None
    n_trials: int
    sampler_name: str
    started_at: str
    finished_at: str
    trials: list[TrialRecord] = field(default_factory=list)
    study_path: Path | None = None
    family_id: str | None = None

    def to_dict(self) -> dict:
        best_train_values, best_train_status = _json_metrics(self.best_train_metrics)
        if self.best_valid_metrics is None:
            best_valid_values = None
            best_valid_status = None
        else:
            best_valid_values, best_valid_status = _json_metrics(self.best_valid_metrics)
        return {
            "spec_name": self.spec.name,
            "best_params": self.best_params,
            "best_value": self.best_value,
            "best_train_metrics": best_train_values,
            "best_train_metric_status": best_train_status,
            "best_valid_metrics": best_valid_values,
            "best_valid_metric_status": best_valid_status,
            "n_trials": self.n_trials,
            "sampler_name": self.sampler_name,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "trials": [
                {
                    "number": t.number,
                    "params": t.params,
                    "train_metrics": _json_metrics(t.train_metrics)[0],
                    "train_metric_status": _json_metrics(t.train_metrics)[1],
                    "valid_metrics": (
                        _json_metrics(t.valid_metrics)[0] if t.valid_metrics is not None else None
                    ),
                    "valid_metric_status": (
                        _json_metrics(t.valid_metrics)[1] if t.valid_metrics is not None else None
                    ),
                    "error": t.error,
                }
                for t in self.trials
            ],
            "study_path": str(self.study_path) if self.study_path else None,
            "family_id": self.family_id,
            "selection_path": "legacy_parameter_exploration",
            "freeze_capable": False,
            "promotion_allowed": False,
        }


def _json_metrics(
    metrics: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    status = normalize_metric_mapping(metrics)
    values = {name: item["value"] for name, item in status.items()}
    return values, status


# ============= 评价函数 =============


def _train_validate_slices(context: BacktestContext) -> tuple[str, str, str, str]:
    """返回 (train_start, train_end, valid_start, valid_end) 四个 ISO 字符串。

    切分规则：train_end < valid_end，且 valid_end <= end。
    """
    train_end = pd.Timestamp(context.train_end)
    valid_end = pd.Timestamp(context.valid_end)
    full_end = pd.Timestamp(context.end)
    if train_end >= valid_end:
        raise ValueError(f"train_end ({train_end}) 必须早于 valid_end ({valid_end})")
    if valid_end > full_end:
        raise ValueError(f"valid_end ({valid_end}) 不能晚于 end ({full_end})")
    return (
        context.start,
        train_end.strftime("%Y-%m-%d"),
        (train_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        valid_end.strftime("%Y-%m-%d"),
    )


def _run_slice(
    spec: StrategySpec,
    params: dict[str, Any],
    context: BacktestContext,
    *,
    slice_start: str,
    slice_end: str,
) -> dict[str, float]:
    """在指定子区间跑一次回测，返回核心指标 dict。"""
    from src.evaluation.metrics import compute_metrics

    strategy = spec.strategy_cls(**params, **spec.fixed_params)
    runner = DailyBacktestRunner(
        exchange=context.exchange,
        strategy=strategy,
        init_cash=1_000_000,
        cost_cfg=context.cost_cfg,
        start_date=slice_start,
        end_date=slice_end,
        use_adjusted_signal_prices=context.signal_price == "adjusted",
        corporate_action_mode=context.corporate_actions,  # type: ignore[arg-type]
        max_stale_mark_sessions=context.max_stale_mark_sessions,
        point_in_time_universe=context.point_in_time_universe,
    )
    result = runner.run()
    if result.daily.empty or len(result.daily) < 2:
        raise RuntimeError(f"子区间 {slice_start} ~ {slice_end} 没有产生足够交易日")
    metrics = compute_metrics(nav=result.daily["nav"], trades=result.trades)
    return {
        "total_return": float(metrics.total_return),
        "annual_return": float(metrics.annual_return),
        "max_drawdown": float(metrics.max_drawdown),
        "sharpe": float(metrics.sharpe),
        "calmar": float(metrics.calmar),
        "n_trades": int(result.n_trades),
        "n_days": int(result.n_days),
    }


# ============= Optuna 优化器 =============

Objective = Literal["sharpe", "calmar", "annual_return"]


def _to_finite(value: float) -> float:
    """把非有限值映射到 -inf，方便 Optuna 跳过坏 trial。"""
    if value is None or not math.isfinite(float(value)):
        return -math.inf
    return float(value)


def _make_sampler(sampler: str, seed: int) -> optuna.samplers.BaseSampler:
    if sampler == "tpe":
        return TPESampler(seed=seed)
    if sampler == "grid":
        raise ValueError("grid sampler 需要 explicit_grid，请使用 optimize_grid()")
    raise ValueError(f"未知 sampler: {sampler}, 可选: tpe, grid")


def _validate_objective(objective: str) -> None:
    if objective not in ("sharpe", "calmar", "annual_return"):
        raise ValueError(f"未知 objective: {objective}, 可选: sharpe, calmar, annual_return")


def _direction(objective: str) -> str:
    return "maximize"


def _search_space_manifest(space: SearchSpace) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, spec in sorted(space.items()):
        if isinstance(spec, IntRange):
            result[name] = {"type": "int", "low": spec.low, "high": spec.high}
        elif isinstance(spec, FloatRange):
            result[name] = {"type": "float", "low": spec.low, "high": spec.high}
        elif isinstance(spec, Categorical):
            result[name] = {"type": "categorical", "choices": list(spec.choices)}
        else:
            raise TypeError(f"{name}: 未知参数类型 {type(spec).__name__}")
    return result


def _optimization_definition(
    *,
    spec: StrategySpec,
    context: BacktestContext,
    objective: str,
    method: str,
    seed: int,
    budget: Mapping[str, object],
    train_start: str,
    train_end: str,
    valid_start: str,
    valid_end: str,
    grid: Mapping[str, list[Any]] | None = None,
) -> dict[str, object]:
    return {
        "strategy": strategy_identity(spec.strategy_cls, registry_name=spec.name),
        "search_space": _search_space_manifest(spec.space),
        "fixed_params": spec.fixed_params,
        "temporal_contract": (
            spec.temporal_contract.to_dict() if spec.temporal_contract is not None else None
        ),
        "grid": dict(grid) if grid is not None else None,
        "pool": sorted(context.pool),
        "window": {
            "full_start": context.start,
            "full_end": context.end,
            "train_start": train_start,
            "train_end": train_end,
            "valid_start": valid_start,
            "valid_end": valid_end,
            "warmup_days": context.warmup_days,
        },
        "cost_config": asdict(context.cost_cfg),
        "signal_price": context.signal_price,
        "corporate_actions": context.corporate_actions,
        "unknown_st_policy": context.unknown_st_policy,
        "max_stale_mark_sessions": context.max_stale_mark_sessions,
        "objective": objective,
        "method": method,
        "seed": seed,
        "budget": dict(budget),
        "data_snapshot": (
            context.data_session.to_manifest_dict() if context.data_session is not None else None
        ),
        "protocol_hash": (
            context.data_session.context.protocol_hash if context.data_session is not None else None
        ),
        "point_in_time_universe": (
            context.point_in_time_universe.diagnostics()
            if context.point_in_time_universe is not None
            else None
        ),
    }


def _register_optimization_family(
    registry: ExperimentRegistry | None,
    *,
    experiment_context: Mapping[str, Any] | object | None,
    definition: Mapping[str, Any],
    campaign_revision_hash: str | None,
) -> str | None:
    if registry is None:
        return None
    if experiment_context is None:
        raise ValueError("experiment_registry 需要 experiment_context")
    return registry.register_family(
        context=experiment_context,
        experiment_type="parameter_optimization",
        definition=definition,
        campaign_revision_hash=campaign_revision_hash,
    ).family_id


def _claim_optimization_attempt(
    registry: ExperimentRegistry | None,
    *,
    experiment_context: Mapping[str, Any] | object | None,
    family_id: str | None,
    attempt_number: int,
    stage: str,
) -> None:
    if registry is None:
        return
    if experiment_context is None or family_id is None:
        raise ExperimentIntegrityError("experiment registry 缺少 context/family_id")
    registry.claim_attempt(
        context=experiment_context,
        family_id=family_id,
        attempt_number=attempt_number,
        stage=stage,
        payload={"evaluation_stage": stage},
    )


def _record_optimization_attempt(
    registry: ExperimentRegistry | None,
    *,
    experiment_context: Mapping[str, Any] | object | None,
    family_id: str | None,
    attempt_number: int,
    stage: str,
    status: ExperimentStatus,
    payload: Mapping[str, Any],
) -> None:
    if registry is None:
        return
    if experiment_context is None or family_id is None:
        raise ValueError("experiment registry 缺少 context/family_id")
    registry.record_attempt(
        context=experiment_context,
        family_id=family_id,
        attempt_number=attempt_number,
        stage=stage,
        status=status,
        payload=payload,
    )


def _registry_metrics(
    registry: ExperimentRegistry | None,
    metrics: object,
) -> dict[str, dict[str, object]]:
    if registry is None:
        return {}
    raw_metrics = metrics if isinstance(metrics, Mapping) else getattr(metrics, "metrics", None)
    if not isinstance(raw_metrics, Mapping):
        raise TypeError("experiment metrics 必须是 mapping")
    return normalize_metric_mapping(raw_metrics)


def optimize(
    spec: StrategySpec,
    context: BacktestContext,
    *,
    n_trials: int = 50,
    objective: Objective = "sharpe",
    sampler: str = "tpe",
    seed: int = 42,
    train_end: str | None = None,
    valid_end: str | None = None,
    default_train_ratio: float = 0.7,
    study_path: str | Path | None = None,
    timeout: float | None = None,
    experiment_registry: ExperimentRegistry | None = None,
    experiment_context: Mapping[str, Any] | object | None = None,
    campaign_revision_hash: str | None = None,
) -> OptResult:
    """在 train 段寻优，可选在 valid 段做最终验证。

    Args:
        spec: 策略族描述
        context: 回测上下文
        n_trials: 总 trial 数
        objective: 优化目标（"sharpe" / "calmar" / "annual_return"）
        sampler: "tpe"（贝叶斯）
        seed: 随机种子
        train_end: train 段结束日期（默认 context.train_end）
        valid_end: valid 段结束日期（默认 context.valid_end）
        default_train_ratio: 当 ``context.train_end`` 为空且调用方也没传
            ``train_end`` 时，按该比例从 ``[start, end]`` 推导 train 段
            边界（默认 0.7）。PLAN §10 P2：禁止默认退化成单日 train。
        study_path: 可选保存 study 的 sqlite/journal 路径
        timeout: 全局超时（秒）
    """
    if isinstance(context.data_session, DevDataSession):
        context.data_session.assert_strategy_execution_allowed()
    from src.optimization.campaign_binding import verify_campaign_binding

    verify_campaign_binding(
        experiment_registry,
        campaign_revision_hash,
        data_session=context.data_session,
        window=DateWindow(context.start, context.end),
        pool=context.pool,
        point_in_time_universe=context.point_in_time_universe,
    )
    _validate_objective(objective)
    if n_trials <= 0:
        raise ValueError("n_trials 必须为正整数")
    if train_end:
        context.train_end = train_end
    if valid_end:
        context.valid_end = valid_end
    # PLAN §10 P2：context 仍无 train_end 时，用 ratio 推导并显式打日志。
    if not context.train_end:
        derived = make_default_train_end(context.start, context.end, ratio=default_train_ratio)
        logger.warning(
            f"[PLAN §10 P2] context.train_end 为空，按 ratio={default_train_ratio} "
            f"从 [{context.start}, {context.end}] 推导 train_end={derived}。"
            f"如需自定义，请在 BacktestContext 构造时显式传入 train_end 或 "
            f"在 optimize() 调用前给 context.train_end 赋值。"
        )
        context.train_end = derived
    train_start, train_end_iso, valid_start, valid_end_iso = _train_validate_slices(context)
    logger.info(
        f"寻优区间 train {train_start}~{train_end_iso}, " f"valid {valid_start}~{valid_end_iso}"
    )
    family_id = _register_optimization_family(
        experiment_registry,
        experiment_context=experiment_context,
        campaign_revision_hash=campaign_revision_hash,
        definition=_optimization_definition(
            spec=spec,
            context=context,
            objective=objective,
            method=sampler,
            seed=seed,
            budget={"n_trials": n_trials, "timeout_seconds": timeout},
            train_start=train_start,
            train_end=train_end_iso,
            valid_start=valid_start,
            valid_end=valid_end_iso,
        ),
    )
    sampler_obj = _make_sampler(sampler, seed)
    storage = None
    study_name = f"{spec.name}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
    if study_path:
        path = Path(study_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        storage = f"sqlite:///{path}"
    direction = _direction(objective)
    study = optuna.create_study(
        study_name=study_name,
        direction=direction,
        sampler=sampler_obj,
        storage=storage,
        load_if_exists=bool(storage),
    )
    started_at = datetime.now(UTC).isoformat()
    trials: list[TrialRecord] = []
    records_by_number: dict[int, TrialRecord] = {}

    def _objective(trial: optuna.Trial) -> float:
        _claim_optimization_attempt(
            experiment_registry,
            experiment_context=experiment_context,
            family_id=family_id,
            attempt_number=trial.number,
            stage="train",
        )
        params = _sample_dict(spec.space, trial)
        try:
            train_metrics = _run_slice(
                spec,
                params,
                context,
                slice_start=train_start,
                slice_end=train_end_iso,
            )
        except Exception as exc:  # noqa: BLE001 - 任何 trial 失败都要记录
            safe_error = redact_secrets(exc)
            logger.warning(f"trial {trial.number} 训练段失败: {safe_error}")
            trials.append(
                TrialRecord(
                    number=trial.number,
                    params=params,
                    train_metrics={},
                    valid_metrics=None,
                    error=safe_error,
                )
            )
            records_by_number[trial.number] = trials[-1]
            _record_optimization_attempt(
                experiment_registry,
                experiment_context=experiment_context,
                family_id=family_id,
                attempt_number=trial.number,
                stage="train",
                status=ExperimentStatus.PRUNED,
                payload={
                    "params": params,
                    "reason_code": "train_backtest_error",
                    "error_type": type(exc).__name__,
                },
            )
            raise optuna.TrialPruned(f"训练段失败: {safe_error}")
        score = _to_finite(train_metrics.get(objective, float("nan")))
        record = TrialRecord(
            number=trial.number,
            params=params,
            train_metrics=train_metrics,
            valid_metrics=None,
        )
        trials.append(record)
        records_by_number[trial.number] = record
        score_is_defined = math.isfinite(score)
        _record_optimization_attempt(
            experiment_registry,
            experiment_context=experiment_context,
            family_id=family_id,
            attempt_number=trial.number,
            stage="train",
            status=(ExperimentStatus.SUCCESS if score_is_defined else ExperimentStatus.REJECTED),
            payload={
                "params": params,
                "metrics": _registry_metrics(experiment_registry, train_metrics),
                "objective": objective,
                "objective_value": score if score_is_defined else None,
                "reason_code": None if score_is_defined else "objective_undefined",
            },
        )
        return score

    study.optimize(_objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    n_completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    logger.info(f"寻优完成: {n_completed} 成功 / 总 {len(study.trials)} 个 trial")

    if not study.best_trials:
        raise RuntimeError("所有 trial 都失败，无法产出 best params")

    best_trial = study.best_trial
    if best_trial.value is None or not math.isfinite(float(best_trial.value)):
        raise RuntimeError("所有 trial 的优化目标均未定义")
    best_params = dict(best_trial.params)
    recorded_best = records_by_number.get(best_trial.number)
    if recorded_best is None and experiment_registry is not None:
        raise ExperimentIntegrityError("best trial has no claimed evaluation in this run")
    best_train_metrics = (
        recorded_best.train_metrics
        if recorded_best is not None
        else _run_slice(
            spec,
            best_params,
            context,
            slice_start=train_start,
            slice_end=train_end_iso,
        )
    )
    best_valid_metrics: dict[str, float] | None = None
    _claim_optimization_attempt(
        experiment_registry,
        experiment_context=experiment_context,
        family_id=family_id,
        attempt_number=best_trial.number,
        stage="valid",
    )
    try:
        best_valid_metrics = _run_slice(
            spec,
            best_params,
            context,
            slice_start=valid_start,
            slice_end=valid_end_iso,
        )
    except Exception as exc:  # noqa: BLE001
        safe_error = redact_secrets(exc)
        logger.warning(f"best params 在 valid 段回测失败: {safe_error}")
        best_valid_metrics = None
        _record_optimization_attempt(
            experiment_registry,
            experiment_context=experiment_context,
            family_id=family_id,
            attempt_number=best_trial.number,
            stage="valid",
            status=ExperimentStatus.BACKTEST_ERROR,
            payload={
                "params": best_params,
                "reason_code": "valid_backtest_error",
                "error_type": type(exc).__name__,
            },
        )
    else:
        _record_optimization_attempt(
            experiment_registry,
            experiment_context=experiment_context,
            family_id=family_id,
            attempt_number=best_trial.number,
            stage="valid",
            status=ExperimentStatus.SUCCESS,
            payload={
                "params": best_params,
                "metrics": _registry_metrics(experiment_registry, best_valid_metrics),
            },
        )

    finished_at = datetime.now(UTC).isoformat()
    return OptResult(
        spec=spec,
        best_params=best_params,
        best_value=float(best_trial.value),
        best_train_metrics=best_train_metrics,
        best_valid_metrics=best_valid_metrics,
        n_trials=len(study.trials),
        sampler_name=sampler,
        started_at=started_at,
        finished_at=finished_at,
        trials=trials,
        study_path=Path(study_path) if study_path else None,
        family_id=family_id,
    )


def optimize_grid(
    spec: StrategySpec,
    context: BacktestContext,
    *,
    grid: dict[str, list[Any]],
    objective: Objective = "sharpe",
    train_end: str | None = None,
    valid_end: str | None = None,
    experiment_registry: ExperimentRegistry | None = None,
    experiment_context: Mapping[str, Any] | object | None = None,
    campaign_revision_hash: str | None = None,
) -> OptResult:
    """网格搜索：参数名 -> 候选值列表。

    与 ``optimize`` 共享 train/valid 切分与评估逻辑；只是 sampler 换为
    :class:`optuna.samplers.GridSampler`。
    """
    if isinstance(context.data_session, DevDataSession):
        context.data_session.assert_strategy_execution_allowed()
    from src.optimization.campaign_binding import verify_campaign_binding

    verify_campaign_binding(
        experiment_registry,
        campaign_revision_hash,
        data_session=context.data_session,
        window=DateWindow(context.start, context.end),
        pool=context.pool,
        point_in_time_universe=context.point_in_time_universe,
    )
    _validate_objective(objective)
    if not grid:
        raise ValueError("grid 不能为空")
    overlap = set(grid) - set(spec.space)
    if overlap:
        raise ValueError(f"grid 中存在 search space 之外的参数: {sorted(overlap)}")
    if train_end:
        context.train_end = train_end
    if valid_end:
        context.valid_end = valid_end
    train_start, train_end_iso, valid_start, valid_end_iso = _train_validate_slices(context)
    logger.info(
        f"网格区间 train {train_start}~{train_end_iso}, " f"valid {valid_start}~{valid_end_iso}"
    )
    family_id = _register_optimization_family(
        experiment_registry,
        experiment_context=experiment_context,
        campaign_revision_hash=campaign_revision_hash,
        definition=_optimization_definition(
            spec=spec,
            context=context,
            objective=objective,
            method="grid",
            seed=42,
            budget={
                "grid_combinations": math.prod(len(values) for values in grid.values()),
            },
            train_start=train_start,
            train_end=train_end_iso,
            valid_start=valid_start,
            valid_end=valid_end_iso,
            grid=grid,
        ),
    )
    grid_sampler = GridSampler(
        search_space={name: list(values) for name, values in grid.items()},
        seed=42,
    )
    study_name = f"{spec.name}_grid_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=grid_sampler,
    )
    started_at = datetime.now(UTC).isoformat()
    trials: list[TrialRecord] = []
    records_by_number: dict[int, TrialRecord] = {}

    def _objective(trial: optuna.Trial) -> float:
        _claim_optimization_attempt(
            experiment_registry,
            experiment_context=experiment_context,
            family_id=family_id,
            attempt_number=trial.number,
            stage="train",
        )
        params = _sample_dict(spec.space, trial)
        try:
            train_metrics = _run_slice(
                spec,
                params,
                context,
                slice_start=train_start,
                slice_end=train_end_iso,
            )
        except Exception as exc:  # noqa: BLE001
            safe_error = redact_secrets(exc)
            logger.warning(f"trial {trial.number} 训练段失败: {safe_error}")
            trials.append(
                TrialRecord(
                    number=trial.number,
                    params=params,
                    train_metrics={},
                    valid_metrics=None,
                    error=safe_error,
                )
            )
            records_by_number[trial.number] = trials[-1]
            _record_optimization_attempt(
                experiment_registry,
                experiment_context=experiment_context,
                family_id=family_id,
                attempt_number=trial.number,
                stage="train",
                status=ExperimentStatus.PRUNED,
                payload={
                    "params": params,
                    "reason_code": "train_backtest_error",
                    "error_type": type(exc).__name__,
                },
            )
            raise optuna.TrialPruned(f"训练段失败: {safe_error}")
        score = _to_finite(train_metrics.get(objective, float("nan")))
        record = TrialRecord(
            number=trial.number,
            params=params,
            train_metrics=train_metrics,
            valid_metrics=None,
        )
        trials.append(record)
        records_by_number[trial.number] = record
        score_is_defined = math.isfinite(score)
        _record_optimization_attempt(
            experiment_registry,
            experiment_context=experiment_context,
            family_id=family_id,
            attempt_number=trial.number,
            stage="train",
            status=(ExperimentStatus.SUCCESS if score_is_defined else ExperimentStatus.REJECTED),
            payload={
                "params": params,
                "metrics": _registry_metrics(experiment_registry, train_metrics),
                "objective": objective,
                "objective_value": score if score_is_defined else None,
                "reason_code": None if score_is_defined else "objective_undefined",
            },
        )
        return score

    study.optimize(_objective, n_trials=None, show_progress_bar=False)

    if not study.best_trials:
        raise RuntimeError("所有 trial 都失败，无法产出 best params")

    best_trial = study.best_trial
    if best_trial.value is None or not math.isfinite(float(best_trial.value)):
        raise RuntimeError("所有 trial 的优化目标均未定义")
    best_params = dict(best_trial.params)
    recorded_best = records_by_number.get(best_trial.number)
    if recorded_best is None and experiment_registry is not None:
        raise ExperimentIntegrityError("best trial has no claimed evaluation in this run")
    best_train_metrics = (
        recorded_best.train_metrics
        if recorded_best is not None
        else _run_slice(
            spec,
            best_params,
            context,
            slice_start=train_start,
            slice_end=train_end_iso,
        )
    )
    _claim_optimization_attempt(
        experiment_registry,
        experiment_context=experiment_context,
        family_id=family_id,
        attempt_number=best_trial.number,
        stage="valid",
    )
    try:
        best_valid_metrics: dict[str, float] | None = _run_slice(
            spec,
            best_params,
            context,
            slice_start=valid_start,
            slice_end=valid_end_iso,
        )
    except Exception as exc:  # noqa: BLE001
        safe_error = redact_secrets(exc)
        logger.warning(f"best params 在 valid 段回测失败: {safe_error}")
        best_valid_metrics = None
        _record_optimization_attempt(
            experiment_registry,
            experiment_context=experiment_context,
            family_id=family_id,
            attempt_number=best_trial.number,
            stage="valid",
            status=ExperimentStatus.BACKTEST_ERROR,
            payload={
                "params": best_params,
                "reason_code": "valid_backtest_error",
                "error_type": type(exc).__name__,
            },
        )
    else:
        _record_optimization_attempt(
            experiment_registry,
            experiment_context=experiment_context,
            family_id=family_id,
            attempt_number=best_trial.number,
            stage="valid",
            status=ExperimentStatus.SUCCESS,
            payload={
                "params": best_params,
                "metrics": _registry_metrics(experiment_registry, best_valid_metrics),
            },
        )

    finished_at = datetime.now(UTC).isoformat()
    return OptResult(
        spec=spec,
        best_params=best_params,
        best_value=float(best_trial.value),
        best_train_metrics=best_train_metrics,
        best_valid_metrics=best_valid_metrics,
        n_trials=len(study.trials),
        sampler_name="grid",
        started_at=started_at,
        finished_at=finished_at,
        trials=trials,
        family_id=family_id,
    )


# ============= 保存与汇总 =============


def save_opt_result(result: OptResult, path: str | Path) -> Path:
    """把 OptResult 写成 JSON，方便后续做对比报告。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    out.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    logger.info(f"寻优结果已保存: {out}")
    return out


def summarize(result: OptResult) -> str:
    """返回一段人话总结。"""
    train = result.best_train_metrics
    valid = result.best_valid_metrics or {}
    parts = [
        f"策略: {result.spec.name}",
        f"sampler: {result.sampler_name}, trials: {result.n_trials}",
        f"best params: {result.best_params}",
        f"best train value: {result.best_value:.4f}",
        "train 指标: "
        + ", ".join(f"{k}={v:.4f}" for k, v in train.items() if isinstance(v, float)),
    ]
    if valid:
        parts.append(
            "valid 指标: "
            + ", ".join(f"{k}={v:.4f}" for k, v in valid.items() if isinstance(v, float))
        )
    return "\n".join(parts)
