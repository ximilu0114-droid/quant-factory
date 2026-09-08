"""Immutable, deterministic contract for generated strategy responses."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from src.strategy_factory.validator import QLIB_FIELDS

StrategyForm = Literal["expr", "func", "class"]
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FIELD_RE = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*")


class StrategyArtifactError(ValueError):
    """A generated response does not satisfy the executable artifact contract."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _freeze_json(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise StrategyArtifactError("parameter_constraints 只允许有限 JSON 值")


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise StrategyArtifactError(f"{name} 必须是正整数")
    return value


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StrategyArtifactError(f"{name} 必须是有限数值")
    number = float(value)
    if not math.isfinite(number):
        raise StrategyArtifactError(f"{name} 必须是有限数值")
    return number


def _strategy_class(tree: ast.Module) -> ast.ClassDef:
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name not in {"Strategy", "Signal"}
    ]
    if len(classes) != 1:
        raise StrategyArtifactError("class 产物必须精确包含一个策略类")
    return classes[0]


def _class_parameters(code: str) -> tuple[ast.Module, dict[str, object]]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise StrategyArtifactError(f"策略代码语法错误: {exc}") from exc
    strategy_class = _strategy_class(tree)
    initializer = next(
        (
            node
            for node in strategy_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        ),
        None,
    )
    if initializer is None:
        raise StrategyArtifactError("class 产物必须声明 __init__")
    if initializer.args.vararg is not None or initializer.args.kwarg is not None:
        raise StrategyArtifactError("__init__ 不允许 *args/**kwargs")
    positional = [*initializer.args.posonlyargs, *initializer.args.args]
    if not positional or positional[0].arg != "self":
        raise StrategyArtifactError("__init__ 第一个参数必须是 self")
    parameters = positional[1:]
    positional_defaults: list[ast.expr | None] = [None] * (
        len(parameters) - len(initializer.args.defaults)
    ) + list(initializer.args.defaults)
    all_parameters = [*parameters, *initializer.args.kwonlyargs]
    all_defaults = [*positional_defaults, *initializer.args.kw_defaults]
    defaults: dict[str, object] = {}
    for parameter, default_node in zip(all_parameters, all_defaults, strict=True):
        if default_node is None:
            raise StrategyArtifactError(f"参数 {parameter.arg} 必须有确定性默认值")
        try:
            default = ast.literal_eval(default_node)
        except (TypeError, ValueError) as exc:
            raise StrategyArtifactError(f"参数 {parameter.arg} 默认值必须是 JSON 标量") from exc
        if not isinstance(default, (str, int, float, bool)) or (
            isinstance(default, float) and not math.isfinite(default)
        ):
            raise StrategyArtifactError(f"参数 {parameter.arg} 默认值必须是有限 JSON 标量")
        defaults[parameter.arg] = default
    return tree, defaults


def _constraint_bounds(name: str, default: object, value: object) -> tuple[float, float] | None:
    if not isinstance(value, dict):
        raise StrategyArtifactError(f"参数 {name} 的约束必须是对象")
    constraint_type = value.get("type")
    if isinstance(default, bool):
        if set(value) != {"type"} or constraint_type != "boolean":
            raise StrategyArtifactError(f"布尔参数 {name} 必须精确声明 type=boolean")
        return None
    if isinstance(default, str):
        if set(value) != {"type", "enum"} or constraint_type != "string":
            raise StrategyArtifactError(f"字符串参数 {name} 必须声明 type=string 和 enum")
        enum = value.get("enum")
        if (
            not isinstance(enum, list)
            or not enum
            or any(not isinstance(item, str) for item in enum)
            or len(set(enum)) != len(enum)
            or default not in enum
        ):
            raise StrategyArtifactError(f"字符串参数 {name} 的 enum 非法或不含默认值")
        return None
    if set(value) != {"type", "minimum", "maximum"}:
        raise StrategyArtifactError(f"数值参数 {name} 必须精确声明 type/minimum/maximum")
    expected_type = "integer" if isinstance(default, int) else "number"
    if constraint_type != expected_type:
        raise StrategyArtifactError(f"参数 {name} 的 type 与默认值不一致")
    minimum = _finite_number(value["minimum"], f"{name}.minimum")
    maximum = _finite_number(value["maximum"], f"{name}.maximum")
    if expected_type == "integer" and (not minimum.is_integer() or not maximum.is_integer()):
        raise StrategyArtifactError(f"整数参数 {name} 的上下界必须是整数")
    if minimum > maximum or not minimum <= float(default) <= maximum:
        raise StrategyArtifactError(f"参数 {name} 的默认值必须位于声明边界内")
    return minimum, maximum


def _self_parameters(node: ast.AST, names: set[str]) -> set[str]:
    return {
        child.attr
        for child in ast.walk(node)
        if isinstance(child, ast.Attribute)
        and isinstance(child.value, ast.Name)
        and child.value.id == "self"
        and child.attr in names
    }


def _parameter_roles(tree: ast.Module, names: set[str]) -> tuple[set[str], set[str]]:
    lookbacks: set[str] = set()
    selections: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and node.value.attr in {"iloc", "iat"}:
                lookbacks.update(_self_parameters(node.slice, names))
            continue
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        method = node.func.attr
        arguments: list[ast.AST] = list(node.args)
        arguments.extend(keyword.value for keyword in node.keywords if keyword.arg is not None)
        referenced = set().union(*(_self_parameters(item, names) for item in arguments))
        if method in {"shift", "diff", "pct_change", "rolling", "tail"}:
            lookbacks.update(referenced)
        if method in {"head", "nlargest", "nsmallest"}:
            selections.update(referenced)
    return lookbacks, selections


def _validate_parameter_contract(
    form: StrategyForm,
    code: str,
    constraints: object,
    *,
    max_lookback: int,
    selection_count: int,
) -> None:
    if not isinstance(constraints, dict):
        raise StrategyArtifactError("parameter_constraints 必须是对象")
    if form != "class":
        if constraints:
            raise StrategyArtifactError("expr/func 不暴露构造参数，parameter_constraints 必须为空")
        return
    tree, defaults = _class_parameters(code)
    if set(constraints) != set(defaults):
        raise StrategyArtifactError("parameter_constraints 必须与 __init__ 参数精确一致")
    bounds = {
        name: _constraint_bounds(name, default, constraints[name])
        for name, default in defaults.items()
    }
    lookback_parameters, selection_parameters = _parameter_roles(tree, set(defaults))
    for name in lookback_parameters:
        interval = bounds[name]
        if interval is None or interval[0] < 1 or interval[1] > max_lookback:
            raise StrategyArtifactError(f"回看参数 {name} 的边界超出 max_signal_lookback_sessions")
    for name in selection_parameters:
        interval = bounds[name]
        if interval is None or interval[0] < 1 or interval[1] > selection_count:
            raise StrategyArtifactError(f"选股参数 {name} 的边界超出 selection_count")


@dataclass(frozen=True, slots=True)
class StrategyExecutionContract:
    """Strategy-owned timing and input contract; the platform does not invent it."""

    required_fields: tuple[str, ...]
    max_signal_lookback_sessions: int
    signal_time: str
    execution_time: str
    rebalance_every_sessions: int
    max_holding_sessions: int | None
    selection_count: int
    parameter_constraints: Mapping[str, object]

    def __post_init__(self) -> None:
        fields = tuple(sorted(set(self.required_fields)))
        if not fields or any(field not in QLIB_FIELDS for field in fields):
            raise StrategyArtifactError("required_fields 必须是非空平台字段白名单")
        object.__setattr__(self, "required_fields", fields)
        _positive_int(self.max_signal_lookback_sessions, "max_signal_lookback_sessions")
        _positive_int(self.rebalance_every_sessions, "rebalance_every_sessions")
        _positive_int(self.selection_count, "selection_count")
        if self.max_holding_sessions is not None:
            _positive_int(self.max_holding_sessions, "max_holding_sessions")
        if self.signal_time != "close" or self.execution_time != "next_open":
            raise StrategyArtifactError(
                "当前只支持 close 信号、next_open 执行，但必须由策略显式声明"
            )
        if not isinstance(self.parameter_constraints, Mapping):
            raise StrategyArtifactError("parameter_constraints 必须是对象（无参数时为空对象）")
        frozen = _freeze_json(dict(self.parameter_constraints))
        object.__setattr__(self, "parameter_constraints", frozen)

    def to_dict(self) -> dict[str, object]:
        return {
            "required_fields": list(self.required_fields),
            "max_signal_lookback_sessions": self.max_signal_lookback_sessions,
            "signal_time": self.signal_time,
            "execution_time": self.execution_time,
            "rebalance_every_sessions": self.rebalance_every_sessions,
            "max_holding_sessions": self.max_holding_sessions,
            "selection_count": self.selection_count,
            "parameter_constraints": _thaw_json(self.parameter_constraints),
        }


@dataclass(frozen=True, slots=True)
class StrategyArtifact:
    """One frozen model response transformed into a reproducible strategy identity."""

    form: StrategyForm
    code: str
    contract: StrategyExecutionContract
    backend: str
    model: str
    prompt_hash: str
    response_hash: str
    credibility: str
    artifact_hash: str

    def __post_init__(self) -> None:
        if self.form not in {"expr", "func", "class"}:
            raise StrategyArtifactError("form 不受支持")
        if not self.code.strip():
            raise StrategyArtifactError("code 不能为空")
        for name in ("prompt_hash", "response_hash", "artifact_hash"):
            if _SHA256_RE.fullmatch(getattr(self, name)) is None:
                raise StrategyArtifactError(f"{name} 必须是 SHA-256")
        if self.credibility not in {"DEMO", "EXPERIMENTAL"}:
            raise StrategyArtifactError("credibility 非法")
        if self.artifact_hash != self.compute_hash():
            raise StrategyArtifactError("artifact_hash 与内容不一致")

    def identity_payload(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "form": self.form,
            "code": self.code,
            "contract": self.contract.to_dict(),
            "backend": self.backend,
            "model": self.model,
            "prompt_hash": self.prompt_hash,
            "response_hash": self.response_hash,
            "credibility": self.credibility,
        }

    def compute_hash(self) -> str:
        return hashlib.sha256(_canonical_json(self.identity_payload()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {**self.identity_payload(), "artifact_hash": self.artifact_hash}


def strategy_artifact_from_dict(payload: Mapping[str, object]) -> StrategyArtifact:
    """Reconstruct and revalidate a persisted immutable StrategyArtifact."""
    if not isinstance(payload, Mapping):
        raise StrategyArtifactError("StrategyArtifact 必须是对象")
    expected = {
        "schema_version",
        "form",
        "code",
        "contract",
        "backend",
        "model",
        "prompt_hash",
        "response_hash",
        "credibility",
        "artifact_hash",
    }
    if set(payload) != expected or payload.get("schema_version") != 1:
        raise StrategyArtifactError("StrategyArtifact 持久化字段不完整或含未知字段")
    contract_payload = payload.get("contract")
    if not isinstance(contract_payload, Mapping):
        raise StrategyArtifactError("StrategyArtifact contract 必须是对象")
    expected_contract = {
        "required_fields",
        "max_signal_lookback_sessions",
        "signal_time",
        "execution_time",
        "rebalance_every_sessions",
        "max_holding_sessions",
        "selection_count",
        "parameter_constraints",
    }
    if set(contract_payload) != expected_contract:
        raise StrategyArtifactError("StrategyArtifact contract 字段不完整或含未知字段")
    required_fields = contract_payload.get("required_fields")
    if not isinstance(required_fields, (list, tuple)) or any(
        not isinstance(item, str) for item in required_fields
    ):
        raise StrategyArtifactError("StrategyArtifact required_fields 类型非法")
    form = payload.get("form")
    code = payload.get("code")
    if form not in {"expr", "func", "class"} or not isinstance(code, str):
        raise StrategyArtifactError("StrategyArtifact form/code 类型非法")
    contract = StrategyExecutionContract(
        required_fields=tuple(required_fields),
        max_signal_lookback_sessions=contract_payload["max_signal_lookback_sessions"],
        signal_time=contract_payload["signal_time"],
        execution_time=contract_payload["execution_time"],
        rebalance_every_sessions=contract_payload["rebalance_every_sessions"],
        max_holding_sessions=contract_payload["max_holding_sessions"],
        selection_count=contract_payload["selection_count"],
        parameter_constraints=contract_payload["parameter_constraints"],
    )
    artifact = StrategyArtifact(
        form=form,
        code=code,
        contract=contract,
        backend=_required_artifact_text(payload.get("backend"), "backend"),
        model=_required_artifact_text(payload.get("model"), "model"),
        prompt_hash=_required_artifact_text(payload.get("prompt_hash"), "prompt_hash"),
        response_hash=_required_artifact_text(payload.get("response_hash"), "response_hash"),
        credibility=_required_artifact_text(payload.get("credibility"), "credibility"),
        artifact_hash=_required_artifact_text(payload.get("artifact_hash"), "artifact_hash"),
    )
    _validate_parameter_contract(
        artifact.form,
        artifact.code,
        _thaw_json(artifact.contract.parameter_constraints),
        max_lookback=artifact.contract.max_signal_lookback_sessions,
        selection_count=artifact.contract.selection_count,
    )
    return artifact


def _required_artifact_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StrategyArtifactError(f"StrategyArtifact {field_name} 不得为空")
    return value


def validate_strategy_parameters(
    artifact: StrategyArtifact,
    parameters: Mapping[str, object] | None,
) -> dict[str, object]:
    """Validate one constructor override set against the frozen artifact contract."""
    if not isinstance(artifact, StrategyArtifact):
        raise TypeError("artifact 必须是 StrategyArtifact")
    supplied = dict(parameters or {})
    constraints = dict(artifact.contract.parameter_constraints)
    if set(supplied) != set(constraints):
        raise StrategyArtifactError("策略参数必须与 parameter_constraints 精确一致")
    normalized: dict[str, object] = {}
    for name, constraint in constraints.items():
        if not isinstance(constraint, Mapping):
            raise StrategyArtifactError(f"参数 {name} 约束类型非法")
        value = supplied[name]
        constraint_type = constraint.get("type")
        if constraint_type == "boolean":
            if not isinstance(value, bool):
                raise StrategyArtifactError(f"参数 {name} 必须是 boolean")
        elif constraint_type == "string":
            allowed = constraint.get("enum")
            if not isinstance(value, str) or not isinstance(allowed, (tuple, list)):
                raise StrategyArtifactError(f"参数 {name} 必须是 string enum")
            if value not in allowed:
                raise StrategyArtifactError(f"参数 {name} 不在 enum 范围")
        elif constraint_type == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                raise StrategyArtifactError(f"参数 {name} 必须是 integer")
            minimum = constraint.get("minimum")
            maximum = constraint.get("maximum")
            if value < minimum or value > maximum:  # type: ignore[operator]
                raise StrategyArtifactError(f"参数 {name} 越出边界")
        elif constraint_type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise StrategyArtifactError(f"参数 {name} 必须是 number")
            number = float(value)
            if not math.isfinite(number):
                raise StrategyArtifactError(f"参数 {name} 必须是有限数")
            minimum = float(constraint.get("minimum"))
            maximum = float(constraint.get("maximum"))
            if number < minimum or number > maximum:
                raise StrategyArtifactError(f"参数 {name} 越出边界")
            value = number
        else:
            raise StrategyArtifactError(f"参数 {name} 约束类型非法")
        normalized[name] = value
    return normalized


def _strip_response_fence(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        first_newline = value.find("\n")
        if first_newline > 0:
            value = value[first_newline + 1 :]
        value = value.removesuffix("```").strip()
    return value


def _literal_python_lookbacks(code: str) -> tuple[int, ...]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ()
    lookbacks: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in {"shift", "diff", "pct_change", "rolling"}:
            continue
        candidate = node.args[0] if node.args else None
        keyword_names = ("periods",) if node.func.attr != "rolling" else ("window",)
        for keyword in node.keywords:
            if keyword.arg in keyword_names:
                candidate = keyword.value
        if candidate is not None:
            try:
                value = ast.literal_eval(candidate)
            except (TypeError, ValueError):
                value = None
            if isinstance(value, int) and not isinstance(value, bool):
                lookbacks.append(value)
    return tuple(lookbacks)


def _literal_expression_lookbacks(code: str) -> tuple[int, ...]:
    rewritten = _FIELD_RE.sub("1", code)
    try:
        tree = ast.parse(rewritten, mode="eval")
    except SyntaxError:
        return ()
    values: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        position = 2 if node.func.id in {"Corr", "Cov"} else 1
        if node.func.id not in {
            "Ref",
            "Mean",
            "Std",
            "Sum",
            "Max",
            "Min",
            "Delta",
            "Corr",
            "Cov",
            "Rank",
            "Quantile",
        }:
            continue
        if len(node.args) > position:
            window = node.args[position]
            try:
                value = ast.literal_eval(window)
            except (TypeError, ValueError):
                value = None
            if isinstance(value, int) and not isinstance(value, bool):
                values.append(value)
    return tuple(values)


def build_strategy_artifact(
    response_text: str,
    *,
    expected_form: StrategyForm,
    backend: str,
    model: str,
    prompt: str,
    selection_limit: int,
) -> StrategyArtifact:
    """Parse one frozen response and derive a deterministic artifact or reject it."""
    try:
        payload = json.loads(_strip_response_fence(response_text))
    except (TypeError, json.JSONDecodeError) as exc:
        raise StrategyArtifactError("模型响应必须是 StrategyArtifact JSON") from exc
    if not isinstance(payload, dict):
        raise StrategyArtifactError("模型响应顶层必须是对象")
    if set(payload) != {"schema_version", "form", "code", "contract"}:
        raise StrategyArtifactError("模型响应字段必须精确为 schema_version/form/code/contract")
    if payload["schema_version"] != 1 or payload["form"] != expected_form:
        raise StrategyArtifactError("StrategyArtifact schema_version/form 不匹配")
    code = payload["code"]
    contract_payload = payload["contract"]
    if not isinstance(code, str) or not isinstance(contract_payload, dict):
        raise StrategyArtifactError("code/contract 类型非法")
    expected_contract_fields = {
        "required_fields",
        "max_signal_lookback_sessions",
        "signal_time",
        "execution_time",
        "rebalance_every_sessions",
        "max_holding_sessions",
        "selection_count",
        "parameter_constraints",
    }
    if set(contract_payload) != expected_contract_fields:
        raise StrategyArtifactError("contract 字段不完整或含未知字段")
    required = contract_payload["required_fields"]
    if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
        raise StrategyArtifactError("required_fields 必须是字符串数组")
    max_lookback = _positive_int(
        contract_payload["max_signal_lookback_sessions"],
        "max_signal_lookback_sessions",
    )
    selection_count = _positive_int(contract_payload["selection_count"], "selection_count")
    if selection_count > _positive_int(selection_limit, "selection_limit"):
        raise StrategyArtifactError("selection_count 超出调用方显式上限")
    _validate_parameter_contract(
        expected_form,
        code,
        contract_payload["parameter_constraints"],
        max_lookback=max_lookback,
        selection_count=selection_count,
    )
    contract = StrategyExecutionContract(
        required_fields=tuple(required),
        max_signal_lookback_sessions=max_lookback,
        signal_time=contract_payload["signal_time"],
        execution_time=contract_payload["execution_time"],
        rebalance_every_sessions=contract_payload["rebalance_every_sessions"],
        max_holding_sessions=contract_payload["max_holding_sessions"],
        selection_count=selection_count,
        parameter_constraints=contract_payload["parameter_constraints"],
    )
    referenced_fields = tuple(sorted(set(_FIELD_RE.findall(code))))
    if referenced_fields != contract.required_fields:
        raise StrategyArtifactError("required_fields 必须与代码实际字段精确一致")
    lookbacks = (
        _literal_expression_lookbacks(code)
        if expected_form == "expr"
        else _literal_python_lookbacks(code)
    )
    if any(value < 0 for value in lookbacks):
        raise StrategyArtifactError("代码不允许负回看窗口（会引入未来数据）")
    if lookbacks and max(lookbacks) > contract.max_signal_lookback_sessions:
        raise StrategyArtifactError("代码字面量回看窗口超过声明上限")

    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    response_hash = hashlib.sha256(response_text.encode("utf-8")).hexdigest()
    credibility = "DEMO" if backend == "mock" else "EXPERIMENTAL"
    identity = {
        "schema_version": 1,
        "form": expected_form,
        "code": code.strip(),
        "contract": contract.to_dict(),
        "backend": backend,
        "model": model,
        "prompt_hash": prompt_hash,
        "response_hash": response_hash,
        "credibility": credibility,
    }
    artifact_hash = hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()
    return StrategyArtifact(
        form=expected_form,
        code=code.strip(),
        contract=contract,
        backend=backend,
        model=model,
        prompt_hash=prompt_hash,
        response_hash=response_hash,
        credibility=credibility,
        artifact_hash=artifact_hash,
    )
