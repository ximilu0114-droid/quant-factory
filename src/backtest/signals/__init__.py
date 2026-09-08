"""信号适配器：把 AI 产出的三种受控形态包装成 ``Strategy``。

``expr`` 使用本模块的 AST 解释器；``func`` 和 ``class`` 生成代码只会交给
``strategy_factory.validator`` 中的隔离子进程执行。策略计算失败会显式抛出异常，
不会再用空目标字典伪装成一次成功的“全清仓”信号。
"""

from __future__ import annotations

import ast
import operator
import sys
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.runner import Strategy
from src.strategy_factory.artifact import StrategyArtifact
from src.strategy_factory.validator import (
    QLIB_PLACEHOLDER_TO_FIELD,
    RestrictedExecutionError,
    execute_factor_code,
    execute_strategy_code,
    get_strategy_class_name,
    parse_qlib_expression,
)


class StrategyExecutionError(RuntimeError):
    """策略没有成功产生可执行目标；调用方不应把它解释成主动空仓。"""


class _RebalanceSchedule:
    """Strategy-declared session schedule; ``None`` means no decision today."""

    def _configure_rebalance(self, every_sessions: int) -> None:
        if isinstance(every_sessions, bool) or not isinstance(every_sessions, int):
            raise TypeError("rebalance_every_sessions 必须是 int")
        if every_sessions < 1:
            raise ValueError("rebalance_every_sessions 必须 >= 1")
        self.rebalance_every_sessions = every_sessions
        self._last_rebalance_date: pd.Timestamp | None = None

    def _rebalance_due(self, trade_date, history: pd.DataFrame) -> bool:
        current = pd.Timestamp(trade_date).normalize()
        if self.rebalance_every_sessions == 1:
            self._last_rebalance_date = current
            return True
        if self._last_rebalance_date is None:
            self._last_rebalance_date = current
            return True
        if not isinstance(history.index, pd.MultiIndex) or "datetime" not in history.index.names:
            raise StrategyExecutionError("调仓日程需要 history 的 datetime 索引")
        sessions = (
            pd.DatetimeIndex(pd.to_datetime(history.index.get_level_values("datetime")))
            .normalize()
            .unique()
            .sort_values()
        )
        current_position = sessions.searchsorted(current, side="right") - 1
        previous_position = sessions.searchsorted(self._last_rebalance_date, side="left")
        if current_position - previous_position < self.rebalance_every_sessions:
            return False
        self._last_rebalance_date = current
        return True

    def _artifact_history_view(self, trade_date, history: pd.DataFrame) -> pd.DataFrame:
        """Bound generated-code input after scheduling on the complete session calendar."""
        artifact = getattr(self, "strategy_artifact", None)
        if artifact is None:
            return history
        if not isinstance(artifact, StrategyArtifact):
            raise StrategyExecutionError("strategy_artifact 必须是不可变 StrategyArtifact")
        if (
            not isinstance(history, pd.DataFrame)
            or not isinstance(history.index, pd.MultiIndex)
            or not {"datetime", "instrument"}.issubset(history.index.names)
        ):
            raise StrategyExecutionError("artifact history 必须使用 datetime/instrument 索引")
        required = artifact.contract.required_fields
        missing = sorted(set(required) - set(history.columns))
        if missing:
            raise StrategyExecutionError(f"artifact history 缺少 required_fields: {missing}")

        current = pd.Timestamp(trade_date).normalize()
        dates = pd.DatetimeIndex(history.index.get_level_values("datetime"))
        sessions = dates[dates <= current].unique().sort_values()
        if sessions.empty or sessions[-1] != current:
            raise StrategyExecutionError("artifact history 缺少当前信号会话")
        # A declared lag L (Ref/pct_change/iloc[-1-L]) needs the current close
        # plus L prior sessions. Never expand gaps or forward-fill missing rows.
        session_count = artifact.contract.max_signal_lookback_sessions + 1
        first_session = sessions[max(0, len(sessions) - session_count)]
        view = history.loc[(dates >= first_session) & (dates <= current), list(required)].copy()
        # DataFrame attrs can retain full-snapshot metadata through a row/column
        # slice; generated code receives only its declared price/feature view.
        view.attrs = {}
        return view


# ============= 公共目标构造 =============


def _validate_selection_config(
    top_n: int,
    weight_per_stock: float | None,
) -> tuple[int, float]:
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("top_n 必须是正整数")
    weight = 1.0 / top_n if weight_per_stock is None else float(weight_per_stock)
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("weight_per_stock 必须是有限非负数")
    if weight * top_n > 1.0 + 1e-9:
        raise ValueError("top_n * weight_per_stock 不能超过 1.0")
    return top_n, weight


def _targets_from_signal(
    signal: pd.Series,
    *,
    top_n: int,
    weight_per_stock: float,
) -> dict[str, float]:
    if not isinstance(signal, pd.Series):
        raise StrategyExecutionError(
            f"因子返回类型必须是 pd.Series，实际是 {type(signal).__name__}"
        )
    if not isinstance(signal.index, pd.MultiIndex):
        raise StrategyExecutionError("因子结果必须使用 MultiIndex")
    if "datetime" not in signal.index.names or "instrument" not in signal.index.names:
        raise StrategyExecutionError("因子结果索引必须包含 datetime 和 instrument 两层")
    if signal.empty:
        raise StrategyExecutionError("因子结果为空，无法区分无信号与主动空仓")

    datetimes = signal.index.get_level_values("datetime")
    if len(datetimes) == 0:
        raise StrategyExecutionError("因子结果没有交易日期")
    last_day = datetimes.max()
    today = signal.xs(last_day, level="datetime")
    if isinstance(today.index, pd.MultiIndex):
        # 除 datetime/instrument 外的层不属于策略契约。
        raise StrategyExecutionError("因子结果包含额外索引层")
    today = pd.to_numeric(today, errors="coerce").replace(
        [np.inf, -np.inf],
        np.nan,
    )
    today = today.dropna().sort_values(ascending=False)
    if today.empty:
        raise StrategyExecutionError("最新交易日没有有限因子值，拒绝把计算失败解释为清仓")

    top = today.head(top_n)
    return {str(code): weight_per_stock for code in top.index}


def _validate_target(target) -> dict[str, float]:
    if not isinstance(target, dict):
        raise StrategyExecutionError(
            f"generate_target 必须返回 dict，实际是 {type(target).__name__}"
        )
    normalized: dict[str, float] = {}
    for code, weight in target.items():
        if not isinstance(code, str):
            raise StrategyExecutionError("目标持仓代码必须是字符串")
        if isinstance(weight, bool):
            raise StrategyExecutionError(f"{code} 的目标权重不是数值")
        try:
            number = float(weight)
        except (TypeError, ValueError) as exc:
            raise StrategyExecutionError(f"{code} 的目标权重不是数值") from exc
        if not np.isfinite(number):
            raise StrategyExecutionError(f"{code} 的目标权重不是有限数值")
        normalized[code] = number
    return normalized


# ============= 1. Alpha 表达式 -> Strategy =============


@lru_cache(maxsize=256)
def _parsed_expression(expression: str) -> ast.Expression:
    return parse_qlib_expression(expression)


def _window(value, operator_name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer, float)):
        raise StrategyExecutionError(f"{operator_name} 的窗口必须是整数")
    if not np.isfinite(float(value)):
        raise StrategyExecutionError(f"{operator_name} 的窗口必须是有限整数")
    number = int(value)
    if float(value) != number:
        raise StrategyExecutionError(f"{operator_name} 的窗口必须是整数")
    minimum = 0 if allow_zero else 1
    if number < minimum:
        if operator_name == "Ref":
            raise StrategyExecutionError("Ref 不允许负窗口（会引入未来数据）")
        raise StrategyExecutionError(f"{operator_name} 的窗口必须大于 0")
    return number


def _first_observation(value):
    if not isinstance(value, (pd.DataFrame, pd.Series)):
        raise StrategyExecutionError("Ref/Delta 只能作用于 Series/DataFrame")
    if value.empty:
        return value.copy()
    if isinstance(value, pd.DataFrame):
        repeated = np.broadcast_to(value.iloc[0].to_numpy(), value.shape)
        return pd.DataFrame(repeated, index=value.index, columns=value.columns)
    return pd.Series(value.iloc[0], index=value.index, name=value.name)


def _rank(value, window: int):
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return value.rolling(window, min_periods=1).rank(pct=True)
    raise StrategyExecutionError("Rank 只能作用于 Series/DataFrame")


def _if(condition, true_value, false_value):
    result = np.where(condition, true_value, false_value)
    if isinstance(condition, pd.DataFrame):
        return pd.DataFrame(
            result,
            index=condition.index,
            columns=condition.columns,
        )
    if isinstance(condition, pd.Series):
        return pd.Series(result, index=condition.index, name=condition.name)
    return result


_BINARY_IMPL = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
}
_UNARY_IMPL = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_COMPARE_IMPL = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _call_qlib_operator(name: str, args: list):
    if name == "Ref":
        window = _window(args[1], name, allow_zero=True)
        return _first_observation(args[0]) if window == 0 else args[0].shift(window)
    if name in {"Mean", "Std", "Sum", "Max", "Min"}:
        window = _window(args[1], name)
        rolling = args[0].rolling(window, min_periods=1)
        method = {
            "Mean": "mean",
            "Std": "std",
            "Sum": "sum",
            "Max": "max",
            "Min": "min",
        }[name]
        return getattr(rolling, method)()
    if name == "Delta":
        window = _window(args[1], name, allow_zero=True)
        reference = _first_observation(args[0]) if window == 0 else args[0].shift(window)
        return args[0] - reference
    if name == "Corr":
        window = _window(args[2], name)
        result = args[0].rolling(window, min_periods=1).corr(args[1])
        left_std = args[0].rolling(window, min_periods=1).std()
        right_std = args[1].rolling(window, min_periods=1).std()
        return result.mask(np.isclose(left_std, 0, atol=2e-5) | np.isclose(right_std, 0, atol=2e-5))
    if name == "Cov":
        return (
            args[0]
            .rolling(
                _window(args[2], name),
                min_periods=1,
            )
            .cov(args[1])
        )
    if name == "Rank":
        return _rank(args[0], _window(args[1], name))
    if name == "Quantile":
        return (
            args[0]
            .rolling(
                _window(args[1], name),
                min_periods=1,
            )
            .quantile(float(args[2]))
        )
    if name == "Abs":
        return np.abs(args[0])
    if name == "Log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(args[0])
    if name == "Sign":
        value = args[0].astype(np.float32) if hasattr(args[0], "astype") else args[0]
        return np.sign(value)
    if name == "Greater":
        return np.greater(args[0], args[1])
    if name == "Less":
        return np.less(args[0], args[1])
    if name == "Eq":
        return np.equal(args[0], args[1])
    if name == "And":
        return np.logical_and(args[0], args[1])
    if name == "Or":
        return np.logical_or(args[0], args[1])
    if name == "Not":
        return np.logical_not(args[0])
    if name == "If":
        return _if(args[0], args[1], args[2])
    raise StrategyExecutionError(f"未实现的表达式算子: {name}")


def _interpret_expression(node: ast.AST, fields: dict[str, pd.DataFrame]):
    if isinstance(node, ast.Expression):
        return _interpret_expression(node.body, fields)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        field = QLIB_PLACEHOLDER_TO_FIELD.get(node.id)
        if field is None:
            raise StrategyExecutionError(f"表达式名称不是行情字段: {node.id}")
        try:
            return fields[field]
        except KeyError as exc:
            raise StrategyExecutionError(f"历史行情缺少字段 {field}") from exc
    if isinstance(node, ast.BinOp):
        left = _interpret_expression(node.left, fields)
        right = _interpret_expression(node.right, fields)
        return _BINARY_IMPL[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp):
        value = _interpret_expression(node.operand, fields)
        return _UNARY_IMPL[type(node.op)](value)
    if isinstance(node, ast.Compare):
        left = _interpret_expression(node.left, fields)
        right = _interpret_expression(node.comparators[0], fields)
        return _COMPARE_IMPL[type(node.ops[0])](left, right)
    if isinstance(node, ast.Call):
        args = [_interpret_expression(arg, fields) for arg in node.args]
        return _call_qlib_operator(node.func.id, args)
    raise StrategyExecutionError(f"未实现的表达式节点: {type(node).__name__}")


def _eval_qlib_expression(expr: str, history: pd.DataFrame) -> pd.Series:
    """安全解释一个已白名单化的 Qlib 风格表达式。"""
    if not isinstance(history, pd.DataFrame):
        raise StrategyExecutionError("history 必须是 pd.DataFrame")
    if not isinstance(history.index, pd.MultiIndex):
        raise StrategyExecutionError("history 必须使用 MultiIndex")
    if "datetime" not in history.index.names or "instrument" not in history.index.names:
        raise StrategyExecutionError("history 索引必须包含 datetime 和 instrument 两层")

    try:
        tree = _parsed_expression(expr)
    except (TypeError, ValueError) as exc:
        raise StrategyExecutionError(str(exc)) from exc
    referenced = {
        QLIB_PLACEHOLDER_TO_FIELD[node.id]
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id in QLIB_PLACEHOLDER_TO_FIELD
    }
    missing = sorted(referenced - set(history.columns))
    if missing:
        raise StrategyExecutionError(f"历史行情缺少字段: {', '.join(missing)}")

    fields = {field: history[field].unstack(level="instrument") for field in referenced}
    value = _interpret_expression(tree, fields)
    if not isinstance(value, (pd.DataFrame, pd.Series)):
        raise StrategyExecutionError("表达式结果必须是 Series/DataFrame")

    if isinstance(value, pd.DataFrame):
        try:
            signal = value.stack(future_stack=True)
        except TypeError:
            signal = value.stack(dropna=False)
    elif isinstance(value.index, pd.MultiIndex):
        signal = value
    else:
        raise StrategyExecutionError("表达式结果无法映射回股票 MultiIndex")

    signal = signal.rename("signal")
    signal.index.names = ["datetime", "instrument"]
    return signal.sort_index()


class ExprStrategy(_RebalanceSchedule, Strategy):
    """把 Alpha 表达式包装成 Strategy。"""

    def __init__(
        self,
        expression: str,
        top_n: int = 5,
        weight_per_stock: float | None = None,
        rebalance_every_sessions: int = 1,
        strict_runtime_policy=None,
    ):
        # 构造时即验证，避免跑到回测中途才发现表达式非法。
        _parsed_expression(expression)
        self.expression = expression
        self.strict_runtime_policy = strict_runtime_policy
        self.top_n, self.weight_per_stock = _validate_selection_config(
            top_n,
            weight_per_stock,
        )
        self._configure_rebalance(rebalance_every_sessions)

    def generate_target(
        self,
        trade_date,
        current_holdings,
        history,
        cash,
    ) -> dict[str, float] | None:
        if not self._rebalance_due(trade_date, history):
            return None
        history = self._artifact_history_view(trade_date, history)
        if self.strict_runtime_policy is None:
            signal = _eval_qlib_expression(self.expression, history)
        else:
            from src.strategy_factory.strict_expression import execute_strict_expression

            try:
                signal = execute_strict_expression(
                    self.expression, history, policy=self.strict_runtime_policy
                )
            except RestrictedExecutionError as exc:
                raise StrategyExecutionError(str(exc)) from exc
        return _targets_from_signal(
            signal,
            top_n=self.top_n,
            weight_per_stock=self.weight_per_stock,
        )


# ============= 2. Python 因子函数 -> Strategy =============


class FuncStrategy(_RebalanceSchedule, Strategy):
    """包装可信 callable，或在受限子进程运行生成的函数源码。"""

    def __init__(
        self,
        factor_func: Callable | str,
        top_n: int = 5,
        weight_per_stock: float | None = None,
        execution_timeout: int = 15,
        rebalance_every_sessions: int = 1,
        strict_runtime_policy=None,
    ):
        if not callable(factor_func) and not isinstance(factor_func, str):
            raise TypeError("factor_func 必须是 callable 或源码字符串")
        self.factor_func = factor_func if callable(factor_func) else None
        self.code = factor_func if isinstance(factor_func, str) else None
        self.top_n, self.weight_per_stock = _validate_selection_config(
            top_n,
            weight_per_stock,
        )
        self.execution_timeout = execution_timeout
        self.strict_runtime_policy = strict_runtime_policy
        if strict_runtime_policy is not None and self.code is None:
            raise StrategyExecutionError(
                "strict execution requires immutable source, not a callable"
            )
        self._configure_rebalance(rebalance_every_sessions)

    def generate_target(
        self,
        trade_date,
        current_holdings,
        history,
        cash,
    ) -> dict[str, float] | None:
        if not self._rebalance_due(trade_date, history):
            return None
        history = self._artifact_history_view(trade_date, history)
        if self.code is not None:
            try:
                signal = execute_factor_code(
                    self.code,
                    history,
                    timeout=self.execution_timeout,
                    **(
                        {"strict_runtime_policy": self.strict_runtime_policy}
                        if self.strict_runtime_policy is not None
                        else {}
                    ),
                )
            except RestrictedExecutionError as exc:
                raise StrategyExecutionError(str(exc)) from exc
        else:
            # 兼容调用方显式传入的可信本地函数；异常故意不吞掉。
            signal = self.factor_func(history)

        return _targets_from_signal(
            signal,
            top_n=self.top_n,
            weight_per_stock=self.weight_per_stock,
        )


# ============= 3. 完整策略类 -> Strategy =============


class ClassStrategy(_RebalanceSchedule, Strategy):
    """包装可信实例，或在受限子进程运行生成的完整类源码。"""

    def __init__(
        self,
        instance_or_code,
        class_name: str | None = None,
        execution_timeout: int = 20,
        rebalance_every_sessions: int = 1,
        selection_count: int | None = None,
        constructor_params: Mapping[str, object] | None = None,
        strict_runtime_policy=None,
        state_contract: str | None = None,
    ):
        if isinstance(instance_or_code, str):
            self.code = instance_or_code
            self.class_name = class_name or get_strategy_class_name(instance_or_code)
            self.instance = None
            self.state: dict | None = None
        else:
            if class_name is not None:
                raise ValueError("可信实例不需要 class_name")
            self.code = None
            self.class_name = None
            self.instance = instance_or_code
            self.state = None
        self.execution_timeout = execution_timeout
        self.strict_runtime_policy = strict_runtime_policy
        self.state_contract = state_contract
        if strict_runtime_policy is not None and self.code is None:
            raise StrategyExecutionError(
                "strict execution requires immutable source, not an instance"
            )
        if state_contract not in (None, "STATELESS_VERIFIED") or (
            state_contract is not None and strict_runtime_policy is None
        ):
            raise StrategyExecutionError("unsupported or unconfined state contract")
        self.constructor_params = dict(constructor_params or {})
        if selection_count is not None and (
            isinstance(selection_count, bool)
            or not isinstance(selection_count, int)
            or selection_count < 1
        ):
            raise ValueError("selection_count 必须是正整数或 None")
        self.selection_count = selection_count
        self._configure_rebalance(rebalance_every_sessions)

    def generate_target(
        self,
        trade_date,
        current_holdings,
        history,
        cash,
    ) -> dict[str, float] | None:
        if not self._rebalance_due(trade_date, history):
            return None
        history = self._artifact_history_view(trade_date, history)
        if self.code is not None:
            try:
                target, updated_state = execute_strategy_code(
                    self.code,
                    self.class_name,
                    trade_date=trade_date,
                    current_holdings=current_holdings,
                    history=history,
                    cash=cash,
                    constructor_params=self.constructor_params,
                    state=None if self.state_contract == "STATELESS_VERIFIED" else self.state,
                    return_state=True,
                    selection_limit=(
                        self.selection_count if self.selection_count is not None else 10
                    ),
                    timeout=self.execution_timeout,
                    **(
                        {
                            "strict_runtime_policy": self.strict_runtime_policy,
                            "state_contract": self.state_contract,
                        }
                        if self.strict_runtime_policy is not None
                        else {}
                    ),
                )
                self.state = updated_state
            except RestrictedExecutionError as exc:
                raise StrategyExecutionError(str(exc)) from exc
        else:
            # 可信实例抛出的异常同样向上传播，不再静默转换为 {}。
            target = self.instance.generate_target(
                trade_date=trade_date,
                current_holdings=current_holdings,
                history=history,
                cash=cash,
            )
        validated = _validate_target(target)
        if self.selection_count is not None:
            selected = sum(weight > 0.0 for weight in validated.values())
            if selected > self.selection_count:
                raise StrategyExecutionError(
                    f"策略返回 {selected} 个正权重标的，超过声明 selection_count="
                    f"{self.selection_count}"
                )
        return validated
