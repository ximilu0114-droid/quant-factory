"""AI 代码迭代。

把"当前代码 + 最近回测结果"喂给 LLM，让它改代码；新代码通过校验后再次回测，
按指定标准决定是否采纳。保留完整历史版本，方便回滚与归因。

不做参数寻优（那是 :mod:`src.optimization.param_opt` 的事）。
不做代码生成初版（那是 :mod:`src.strategy_factory.generator` 的事）。
"""

from __future__ import annotations

import hashlib
import json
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

from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner
from src.backtest.signals import (
    ClassStrategy,
    ExprStrategy,
    FuncStrategy,
    StrategyExecutionError,
)
from src.data_access import DevDataSession
from src.data_layer.index_universe import PointInTimeIndexUniverse
from src.evaluation.evidence import normalize_metric_mapping
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.strategy_factory.generator import StrategyForm, _strip_code_block
from src.strategy_factory.llm_client import LLMClient, create_client
from src.strategy_factory.validator import (
    ValidationResult,
    validate_expr,
    validate_factor_func,
    validate_full_strategy,
)
from src.utils.redaction import redact_secrets

# ============= 迭代结果数据 =============

AcceptCriterion = Literal["sharpe", "calmar", "annual_return"]


@dataclass
class IterationRecord:
    """一轮迭代的完整记录。"""

    round: int
    code: str
    metrics: dict[str, float]
    accepted: bool
    improvement: float  # 与上一版目标值之差
    llm_error: str = ""
    validation_error: str = ""
    backtest_error: str = ""


@dataclass
class CodeIterResult:
    """完整迭代结果。"""

    initial_code: str
    final_code: str
    form: StrategyForm
    backend: str
    accept_criterion: AcceptCriterion
    initial_value: float
    final_value: float
    n_rounds: int
    rounds: list[IterationRecord] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    family_id: str | None = None

    def to_dict(self) -> dict:
        objective_values, objective_status = _json_metrics(
            {"initial_value": self.initial_value, "final_value": self.final_value}
        )
        return {
            "initial_code": self.initial_code,
            "final_code": self.final_code,
            "form": self.form,
            "backend": self.backend,
            "accept_criterion": self.accept_criterion,
            "initial_value": objective_values["initial_value"],
            "final_value": objective_values["final_value"],
            "objective_value_status": objective_status,
            "n_rounds": self.n_rounds,
            "rounds": [
                {
                    "round": r.round,
                    "code": r.code,
                    "metrics": _json_metrics(r.metrics)[0],
                    "metric_status": _json_metrics(r.metrics)[1],
                    "accepted": r.accepted,
                    "improvement": r.improvement,
                    "llm_error": r.llm_error,
                    "validation_error": r.validation_error,
                    "backtest_error": r.backtest_error,
                }
                for r in self.rounds
            ],
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "family_id": self.family_id,
            "selection_path": "legacy_code_iteration_exploration",
            "freeze_capable": False,
            "promotion_allowed": False,
        }


def _json_metrics(
    metrics: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    status = normalize_metric_mapping(metrics)
    values = {name: item["value"] for name, item in status.items()}
    return values, status


# ============= Prompt 模板 =============

_ITER_PROMPT_TMPL = """你是一个量化策略研究员。给你一个**已经能跑通**的策略，请你**改写**它。

## 任务背景
{user_request}

## 策略形态
form={form}（必须是这种输出形态）

## 当前回测指标
- 总收益: {total_return:.2%}
- 年化: {annual_return:.2%}
- 夏普: {sharpe:.3f}
- 卡玛: {calmar:.3f}
- 最大回撤: {max_drawdown:.2%}
- 年化波动率: {volatility:.2%}
- 交易笔数: {n_trades}
- 胜率: {win_rate:.2%}

## 当前代码
```{form}
{code}
```

## 改进要求
1. 保留策略骨架（核心信号逻辑不能丢），可以调整窗口、阈值、加过滤、加权重分配
2. 不要 import 任何网络/文件 IO/exec/eval 相关模块
3. 输出必须能被 {form} 适配器解析（见下方的格式约定）
4. 重点改进方向：稳定性优于激进收益（避免过度拟合到当前区间）
5. 给出与上一版**不同的**实现（调整参数、加约束、改条件、引入新因子等），避免输出原封不动的代码

## 输出格式约定
{format_hint}

## 输出
只输出新代码，不要解释，不要 markdown 包装（除非 form=class 需要 class 头）。
"""


_FORMAT_HINTS = {
    "expr": "单行 Qlib 算子表达式，如 ($close - Ref($close, 20)) / Ref($close, 20)",
    "func": "完整 Python 函数：def factor_func(df: pd.DataFrame) -> pd.Series: ...",
    "class": "完整 Python 类：含 __init__(self, ...) 和 generate_target(self, trade_date, current_holdings, history, cash) -> dict[str, float]",
}


def _build_prompt(
    form: StrategyForm,
    user_request: str,
    code: str,
    metrics: dict[str, float],
) -> str:
    return _ITER_PROMPT_TMPL.format(
        user_request=user_request,
        form=form,
        code=code,
        total_return=float(metrics.get("total_return", 0.0)),
        annual_return=float(metrics.get("annual_return", 0.0)),
        sharpe=float(metrics.get("sharpe", 0.0)),
        calmar=float(metrics.get("calmar", 0.0)),
        max_drawdown=float(metrics.get("max_drawdown", 0.0)),
        volatility=float(metrics.get("volatility", 0.0)),
        n_trades=int(metrics.get("n_trades", 0)),
        win_rate=float(metrics.get("win_rate", 0.0)),
        format_hint=_FORMAT_HINTS[form],
    )


def _code_hash(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _experiment_definition(
    *,
    initial_code: str,
    form: StrategyForm,
    user_request: str,
    pool: list[str],
    start: str,
    end: str,
    warmup_days: int,
    cost_cfg: CostConfig,
    init_cash: float,
    backend: str,
    model: str | None,
    n_rounds: int,
    accept_criterion: AcceptCriterion,
    min_improvement: float,
    top_n: int,
    signal_price: str,
    corporate_actions: str,
    unknown_st_policy: str,
    data_session: DevDataSession | None,
    point_in_time_universe: PointInTimeIndexUniverse | None,
) -> dict[str, object]:
    return {
        "initial_code": initial_code,
        "initial_code_hash": _code_hash(initial_code),
        "form": form,
        "user_request": user_request,
        "pool": sorted(pool),
        "window": {"start": start, "end": end, "warmup_days": warmup_days},
        "cost_config": asdict(cost_cfg),
        "init_cash": init_cash,
        "llm": {
            "backend": backend,
            "model": model,
            "temperature": 0.7,
            "max_tokens": 2048,
            "system_prompt": f"请只返回代码，不要解释。form={form}",
        },
        "budget": {"n_rounds": n_rounds},
        "acceptance": {
            "criterion": accept_criterion,
            "min_improvement": min_improvement,
        },
        "top_n": top_n,
        "signal_price": signal_price,
        "corporate_actions": corporate_actions,
        "unknown_st_policy": unknown_st_policy,
        "data_snapshot": (data_session.to_manifest_dict() if data_session is not None else None),
        "protocol_hash": (data_session.context.protocol_hash if data_session is not None else None),
        "point_in_time_universe": (
            point_in_time_universe.diagnostics() if point_in_time_universe is not None else None
        ),
    }


def _record_experiment_attempt(
    registry: ExperimentRegistry | None,
    *,
    context: Mapping[str, Any] | object | None,
    family_id: str | None,
    attempt_number: int,
    status: ExperimentStatus,
    payload: Mapping[str, Any],
) -> None:
    if registry is None:
        return
    if context is None or family_id is None:
        raise ValueError("experiment registry 需要 context 和 family_id")
    registry.record_attempt(
        context=context,
        family_id=family_id,
        attempt_number=attempt_number,
        stage="candidate" if attempt_number else "baseline",
        status=status,
        payload=payload,
    )


# ============= 回测单次 =============


def _make_strategy(
    form: StrategyForm, code: str, top_n: int
) -> ExprStrategy | FuncStrategy | ClassStrategy:
    if form == "expr":
        return ExprStrategy(code, top_n=top_n)
    if form == "func":
        return FuncStrategy(code, top_n=top_n)
    return ClassStrategy(code)


def _validate(form: StrategyForm, code: str) -> ValidationResult:
    if form == "expr":
        return validate_expr(code)
    if form == "func":
        return validate_factor_func(code)
    return validate_full_strategy(code)


def _backtest_once(
    *,
    strategy,
    pool: list[str],
    start: str,
    end: str,
    warmup_days: int,
    cost_cfg: CostConfig,
    init_cash: float,
    signal_price: str,
    corporate_actions: str,
    unknown_st_policy: str,
    data_session: DevDataSession | None = None,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
) -> dict[str, Any]:
    """跑一次回测，返回关键指标 + daily/trades 用于下一轮 prompt。"""
    from src.evaluation.metrics import compute_metrics

    history_start = (pd.Timestamp(start) - pd.Timedelta(days=warmup_days)).strftime("%Y-%m-%d")
    ex = FileFeatureExchange(
        codes=list(pool),
        start_time=start,
        end_time=end,
        data_session=data_session,  # type: ignore[arg-type]
        history_start_time=history_start,
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
        unknown_st_policy=unknown_st_policy,
    )
    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strategy,
        init_cash=init_cash,
        cost_cfg=cost_cfg,
        start_date=start,
        end_date=end,
        use_adjusted_signal_prices=signal_price == "adjusted",
        corporate_action_mode=corporate_actions,  # type: ignore[arg-type]
        point_in_time_universe=point_in_time_universe,
    )
    result = runner.run()
    if result.daily.empty or len(result.daily) < 2:
        raise RuntimeError(f"区间 {start}~{end} 没有产生足够交易日")
    metrics = compute_metrics(nav=result.daily["nav"], trades=result.trades)
    return {
        "metrics": {
            "total_return": float(metrics.total_return),
            "annual_return": float(metrics.annual_return),
            "max_drawdown": float(metrics.max_drawdown),
            "sharpe": float(metrics.sharpe),
            "calmar": float(metrics.calmar),
            "volatility": float(metrics.volatility),
            "win_rate": float(metrics.win_rate),
            "profit_loss_ratio": float(metrics.profit_loss_ratio),
            "turnover": float(metrics.turnover),
            "max_consecutive_loss": int(metrics.max_consecutive_loss),
            "beta": float(metrics.beta),
            "alpha": float(metrics.alpha),
            "n_trades": int(result.n_trades),
            "n_days": int(result.n_days),
        },
        "trades": result.trades,
        "orders": result.orders,
    }


# ============= 主入口 =============


def iterate_strategy(
    initial_code: str,
    form: StrategyForm,
    *,
    user_request: str,
    pool: list[str],
    start: str,
    end: str,
    warmup_days: int = 120,
    cost_cfg: CostConfig | None = None,
    init_cash: float = 1_000_000,
    backend: str = "mock",
    n_rounds: int = 3,
    accept_criterion: AcceptCriterion = "sharpe",
    min_improvement: float = 0.0,
    top_n: int = 5,
    client: LLMClient | None = None,
    signal_price: str = "adjusted",
    corporate_actions: str = "strict",
    unknown_st_policy: str = "block",
    data_session: DevDataSession | None = None,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
    experiment_registry: ExperimentRegistry | None = None,
    experiment_context: Mapping[str, Any] | object | None = None,
    campaign_revision_hash: str | None = None,
) -> CodeIterResult:
    """对一段已通过校验的策略代码做 N 轮 LLM 迭代改进。

    Args:
        initial_code: 起始代码（必须已通过对应 form 的 validate_*）
        form: 策略形态
        user_request: 用户原始需求（用于构造 prompt）
        pool / start / end / warmup_days / cost_cfg / init_cash: 回测参数
        backend: LLM backend
        n_rounds: 最多跑几轮
        accept_criterion: 用哪个指标判断是否采纳新版
        min_improvement: 相对上一版的最小提升，低于则回滚
        top_n: 选股数量
        client: 自定义 LLM 客户端
        signal_price / corporate_actions / unknown_st_policy: 传给 runner
        data_session: 由调用方授权的 DEV 数据会话；真实回测缺失时关闭失败
    """
    if isinstance(data_session, DevDataSession):
        data_session.assert_strategy_execution_allowed()
    from src.data_access import DateWindow
    from src.optimization.campaign_binding import verify_campaign_binding

    verify_campaign_binding(
        experiment_registry,
        campaign_revision_hash,
        data_session=data_session,
        window=DateWindow(start, end),
        pool=pool,
        point_in_time_universe=point_in_time_universe,
    )
    if not initial_code.strip():
        raise ValueError("initial_code 不能为空")
    if n_rounds <= 0:
        raise ValueError("n_rounds 必须为正整数")
    if accept_criterion not in ("sharpe", "calmar", "annual_return"):
        raise ValueError(f"未知 accept_criterion: {accept_criterion}")

    if client is None:
        client = create_client(backend)
        if hasattr(client, "set_form"):
            client.set_form(form)
    cost_cfg = cost_cfg or CostConfig()

    family_id: str | None = None
    if experiment_registry is not None:
        if experiment_context is None:
            raise ValueError("experiment_registry 需要 experiment_context")
        family = experiment_registry.register_family(
            context=experiment_context,
            experiment_type="code_iteration",
            campaign_revision_hash=campaign_revision_hash,
            definition=_experiment_definition(
                initial_code=initial_code,
                form=form,
                user_request=user_request,
                pool=pool,
                start=start,
                end=end,
                warmup_days=warmup_days,
                cost_cfg=cost_cfg,
                init_cash=init_cash,
                backend=getattr(client, "backend", backend),
                model=getattr(client, "model", None),
                n_rounds=n_rounds,
                accept_criterion=accept_criterion,
                min_improvement=min_improvement,
                top_n=top_n,
                signal_price=signal_price,
                corporate_actions=corporate_actions,
                unknown_st_policy=unknown_st_policy,
                data_session=data_session,
                point_in_time_universe=point_in_time_universe,
            ),
        )
        family_id = family.family_id

    started_at = datetime.now(UTC).isoformat()
    rounds: list[IterationRecord] = []

    # 0. 跑一次"初版"做基线
    if experiment_registry is not None:
        experiment_registry.claim_attempt(
            context=experiment_context,
            family_id=family_id,
            attempt_number=0,
            stage="baseline",
            payload={"code_hash": _code_hash(initial_code)},
        )
    try:
        baseline_strategy = _make_strategy(form, initial_code, top_n)
        baseline = _backtest_once(
            strategy=baseline_strategy,
            pool=pool,
            start=start,
            end=end,
            warmup_days=warmup_days,
            cost_cfg=cost_cfg,
            init_cash=init_cash,
            signal_price=signal_price,
            corporate_actions=corporate_actions,
            unknown_st_policy=unknown_st_policy,
            data_session=data_session,
            point_in_time_universe=point_in_time_universe,
        )
    except StrategyExecutionError as exc:
        _record_experiment_attempt(
            experiment_registry,
            context=experiment_context,
            family_id=family_id,
            attempt_number=0,
            status=ExperimentStatus.BACKTEST_ERROR,
            payload={
                "code": initial_code,
                "code_hash": _code_hash(initial_code),
                "reason_code": "baseline_backtest_error",
                "error_type": type(exc).__name__,
            },
        )
        raise RuntimeError(f"初版策略跑不通: {redact_secrets(exc)}") from exc
    except Exception as exc:
        _record_experiment_attempt(
            experiment_registry,
            context=experiment_context,
            family_id=family_id,
            attempt_number=0,
            status=ExperimentStatus.BACKTEST_ERROR,
            payload={
                "code": initial_code,
                "code_hash": _code_hash(initial_code),
                "reason_code": "baseline_backtest_error",
                "error_type": type(exc).__name__,
            },
        )
        raise

    current_code = initial_code
    current_metrics = baseline["metrics"]
    current_value = float(current_metrics[accept_criterion])
    initial_value = current_value
    _record_experiment_attempt(
        experiment_registry,
        context=experiment_context,
        family_id=family_id,
        attempt_number=0,
        status=ExperimentStatus.SUCCESS,
        payload={
            "code": initial_code,
            "code_hash": _code_hash(initial_code),
            "metrics": normalize_metric_mapping(current_metrics),
        },
    )
    logger.info(
        f"初版 baseline {accept_criterion}={current_value:.4f}, "
        f"sharpe={current_metrics['sharpe']:.3f}, "
        f"回撤={current_metrics['max_drawdown']:.2%}"
    )

    for round_idx in range(1, n_rounds + 1):
        if experiment_registry is not None:
            experiment_registry.claim_attempt(
                context=experiment_context,
                family_id=family_id,
                attempt_number=round_idx,
                stage="candidate",
                payload={"parent_code_hash": _code_hash(current_code)},
            )
        prompt = _build_prompt(form, user_request, current_code, current_metrics)
        try:
            resp = client.chat(
                prompt,
                system=f"请只返回代码，不要解释。form={form}",
                temperature=0.7,
                max_tokens=2048,
            )
        except Exception as exc:  # noqa: BLE001
            safe_error = redact_secrets(exc)
            logger.warning(f"第 {round_idx} 轮 LLM 调用失败: {safe_error}")
            rounds.append(
                IterationRecord(
                    round=round_idx,
                    code=current_code,
                    metrics=current_metrics,
                    accepted=False,
                    improvement=0.0,
                    llm_error=safe_error,
                )
            )
            _record_experiment_attempt(
                experiment_registry,
                context=experiment_context,
                family_id=family_id,
                attempt_number=round_idx,
                status=ExperimentStatus.LLM_ERROR,
                payload={
                    "prompt": prompt,
                    "prompt_hash": _code_hash(prompt),
                    "reason_code": "llm_client_error",
                    "error_type": type(exc).__name__,
                },
            )
            continue
        new_code = _strip_code_block(resp.content)
        if new_code.strip() == current_code.strip():
            logger.info(f"第 {round_idx} 轮 LLM 返回与上一版完全相同，停止迭代")
            rounds.append(
                IterationRecord(
                    round=round_idx,
                    code=current_code,
                    metrics=current_metrics,
                    accepted=False,
                    improvement=0.0,
                    validation_error="llm_returned_identical_code",
                )
            )
            _record_experiment_attempt(
                experiment_registry,
                context=experiment_context,
                family_id=family_id,
                attempt_number=round_idx,
                status=ExperimentStatus.REJECTED,
                payload={
                    "prompt": prompt,
                    "prompt_hash": _code_hash(prompt),
                    "raw_response": resp.content,
                    "response_hash": _code_hash(resp.content),
                    "response_backend": resp.backend,
                    "response_model": resp.model,
                    "reason_code": "llm_returned_identical_code",
                },
            )
            break

        val = _validate(form, new_code)
        if not val.ok:
            err = redact_secrets(val.error or "; ".join(val.issues))
            logger.warning(f"第 {round_idx} 轮新代码校验失败: {err}")
            rounds.append(
                IterationRecord(
                    round=round_idx,
                    code=new_code,
                    metrics=current_metrics,
                    accepted=False,
                    improvement=0.0,
                    validation_error=err,
                )
            )
            _record_experiment_attempt(
                experiment_registry,
                context=experiment_context,
                family_id=family_id,
                attempt_number=round_idx,
                status=ExperimentStatus.VALIDATION_ERROR,
                payload={
                    "prompt": prompt,
                    "prompt_hash": _code_hash(prompt),
                    "raw_response": resp.content,
                    "response_hash": _code_hash(resp.content),
                    "response_backend": resp.backend,
                    "response_model": resp.model,
                    "candidate_code": new_code,
                    "candidate_code_hash": _code_hash(new_code),
                    "reason_code": err,
                },
            )
            continue

        try:
            new_strategy = _make_strategy(form, new_code, top_n)
            new_result = _backtest_once(
                strategy=new_strategy,
                pool=pool,
                start=start,
                end=end,
                warmup_days=warmup_days,
                cost_cfg=cost_cfg,
                init_cash=init_cash,
                signal_price=signal_price,
                corporate_actions=corporate_actions,
                unknown_st_policy=unknown_st_policy,
                data_session=data_session,
                point_in_time_universe=point_in_time_universe,
            )
            new_metrics = new_result["metrics"]
            new_value = float(new_metrics[accept_criterion])
        except Exception as exc:  # noqa: BLE001 - 任何 LLM/校验/执行失败都要记录
            safe_error = redact_secrets(exc)
            logger.warning(f"第 {round_idx} 轮新代码回测失败: {safe_error}")
            rounds.append(
                IterationRecord(
                    round=round_idx,
                    code=new_code,
                    metrics=current_metrics,
                    accepted=False,
                    improvement=0.0,
                    backtest_error=safe_error,
                )
            )
            _record_experiment_attempt(
                experiment_registry,
                context=experiment_context,
                family_id=family_id,
                attempt_number=round_idx,
                status=ExperimentStatus.BACKTEST_ERROR,
                payload={
                    "prompt": prompt,
                    "prompt_hash": _code_hash(prompt),
                    "raw_response": resp.content,
                    "response_hash": _code_hash(resp.content),
                    "response_backend": resp.backend,
                    "response_model": resp.model,
                    "candidate_code": new_code,
                    "candidate_code_hash": _code_hash(new_code),
                    "reason_code": "candidate_backtest_error",
                    "error_type": type(exc).__name__,
                },
            )
            continue

        improvement = new_value - current_value
        accept = improvement > min_improvement
        if accept:
            logger.info(
                f"第 {round_idx} 轮采纳: {accept_criterion} "
                f"{current_value:.4f} → {new_value:.4f} "
                f"(Δ={improvement:+.4f})"
            )
            current_code = new_code
            current_metrics = new_metrics
            current_value = new_value
        else:
            logger.info(
                f"第 {round_idx} 轮未采纳: {accept_criterion} "
                f"{current_value:.4f} → {new_value:.4f} "
                f"(Δ={improvement:+.4f} ≤ min_improvement={min_improvement})"
            )
        rounds.append(
            IterationRecord(
                round=round_idx,
                code=new_code,
                metrics=new_metrics,
                accepted=accept,
                improvement=improvement,
            )
        )
        _record_experiment_attempt(
            experiment_registry,
            context=experiment_context,
            family_id=family_id,
            attempt_number=round_idx,
            status=(ExperimentStatus.ACCEPTED if accept else ExperimentStatus.REJECTED),
            payload={
                "prompt": prompt,
                "prompt_hash": _code_hash(prompt),
                "raw_response": resp.content,
                "response_hash": _code_hash(resp.content),
                "response_backend": resp.backend,
                "response_model": resp.model,
                "candidate_code": new_code,
                "candidate_code_hash": _code_hash(new_code),
                "metrics": normalize_metric_mapping(new_metrics),
                "criterion": accept_criterion,
                "previous_value": current_value if not accept else current_value - improvement,
                "candidate_value": new_value,
                "improvement": improvement,
                "min_improvement": min_improvement,
            },
        )

    finished_at = datetime.now(UTC).isoformat()
    return CodeIterResult(
        initial_code=initial_code,
        final_code=current_code,
        form=form,
        backend=client.backend,
        accept_criterion=accept_criterion,
        initial_value=initial_value,
        final_value=current_value,
        n_rounds=len(rounds),
        rounds=rounds,
        started_at=started_at,
        finished_at=finished_at,
        family_id=family_id,
    )


# ============= 保存 =============


def save_iter_result(result: CodeIterResult, path: str | Path) -> Path:
    """把迭代结果写成 JSON。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            result.to_dict(),
            indent=2,
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    logger.info(f"迭代结果已保存: {out}")
    return out


def summarize(result: CodeIterResult) -> str:
    parts = [
        f"form: {result.form}, backend: {result.backend}",
        f"接受标准: {result.accept_criterion}",
        f"初版值: {result.initial_value:.4f}",
        f"终版值: {result.final_value:.4f} (Δ={result.final_value - result.initial_value:+.4f})",
        f"轮数: {result.n_rounds}",
    ]
    for r in result.rounds:
        status = "✅采纳" if r.accepted else "❌拒绝"
        line = f"  轮 {r.round}: {status}  Δ={r.improvement:+.4f}"
        if r.llm_error:
            line += f"  [llm_err: {r.llm_error[:60]}]"
        if r.validation_error:
            line += f"  [val_err: {r.validation_error[:60]}]"
        if r.backtest_error:
            line += f"  [bt_err: {r.backtest_error[:60]}]"
        parts.append(line)
    return "\n".join(parts)
