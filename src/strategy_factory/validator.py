"""AI 产出代码校验与受限执行。

安全模型分成两层：

1. 表达式使用严格 AST 白名单，由回测端解释执行，不调用 Python ``eval``。
2. Python 因子/策略代码先经过 import、属性和调用白名单检查，然后仅在独立子进程
   中执行。macOS 上额外使用 ``sandbox-exec`` 禁止网络并限制文件系统访问；其他平台
   仍有隔离进程、最小 builtins、受控 import、临时工作目录和超时保护。

这不是允许任意 Python 的通用沙箱。生成代码只应使用本文件声明的数值计算子集。
"""

from __future__ import annotations

import ast
import json
import math
import os
import pickle
import re
import secrets
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

# ============= 校验结果与执行错误 =============


@dataclass
class ValidationResult:
    ok: bool
    issues: list[str] = field(default_factory=list)
    parsed: object | None = None
    error: str = ""


class RestrictedExecutionError(RuntimeError):
    """受限子进程无法安全、正确地执行生成代码。"""


# ============= Qlib 表达式白名单 =============

QLIB_FIELDS = frozenset(
    {
        "$open",
        "$high",
        "$low",
        "$close",
        "$volume",
        "$amount",
        "$change",
        "$factor",
        "$turnover_rate",
        "$pe",
        "$pb",
    }
)

QLIB_OPERATORS: dict[str, tuple[int, int]] = {
    "Ref": (2, 2),
    "Mean": (2, 2),
    "Std": (2, 2),
    "Sum": (2, 2),
    "Max": (2, 2),
    "Min": (2, 2),
    "Delta": (2, 2),
    "Corr": (3, 3),
    "Cov": (3, 3),
    "Rank": (2, 2),
    "Quantile": (3, 3),
    "Abs": (1, 1),
    "Log": (1, 1),
    "Sign": (1, 1),
    "Greater": (2, 2),
    "Less": (2, 2),
    "Eq": (2, 2),
    "And": (2, 2),
    "Or": (2, 2),
    "Not": (1, 1),
    "If": (3, 3),
}

_FIELD_RE = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*")
QLIB_PLACEHOLDER_TO_FIELD = {f"_field_{field[1:]}": field for field in QLIB_FIELDS}

_EXPR_BINARY_OPERATORS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
)
_EXPR_UNARY_OPERATORS = (ast.UAdd, ast.USub)
_EXPR_COMPARISON_OPERATORS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)
_EXPR_NODE_TYPES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Compare,
    *_EXPR_BINARY_OPERATORS,
    *_EXPR_UNARY_OPERATORS,
    *_EXPR_COMPARISON_OPERATORS,
)


def _literal_number(node: ast.AST) -> int | float | None:
    if (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and isinstance(node.value, (int, float))
    ):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and not isinstance(node.operand.value, bool)
        and isinstance(node.operand.value, (int, float))
    ):
        value = node.operand.value
        return value if isinstance(node.op, ast.UAdd) else -value
    return None


def parse_qlib_expression(code: str) -> ast.Expression:
    """把 ``$field`` 改写为内部名字，并验证严格的表达式 AST 白名单。"""
    expression = code.strip()
    if not expression:
        raise ValueError("表达式为空")

    referenced_fields = set(_FIELD_RE.findall(expression))
    unknown_fields = sorted(referenced_fields - QLIB_FIELDS)
    if unknown_fields:
        raise ValueError(f"未知字段: {', '.join(unknown_fields)}")

    rewritten = _FIELD_RE.sub(
        lambda match: f"_field_{match.group(0)[1:]}",
        expression,
    )
    if "$" in rewritten:
        raise ValueError("字段引用格式无效")

    try:
        tree = ast.parse(rewritten, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"表达式语法错误: {exc}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, _EXPR_NODE_TYPES):
            raise TypeError(f"表达式不允许 {type(node).__name__}")

        if isinstance(node, ast.Name):
            if node.id not in QLIB_PLACEHOLDER_TO_FIELD and node.id not in QLIB_OPERATORS:
                raise ValueError(f"表达式名称不在白名单: {node.id}")

        elif isinstance(node, ast.Constant):
            if (
                isinstance(node.value, bool)
                or not isinstance(node.value, (int, float))
                or not math.isfinite(float(node.value))
            ):
                raise ValueError("表达式只允许有限数值常量")

        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, _EXPR_BINARY_OPERATORS):
                raise TypeError(f"表达式不允许运算符 {type(node.op).__name__}")

        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _EXPR_UNARY_OPERATORS):
                raise TypeError(f"表达式不允许一元运算符 {type(node.op).__name__}")
            if not isinstance(node.operand, ast.Constant):
                raise TypeError("Qlib 只支持对数值字面量使用一元正负号")

        elif isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError("表达式不允许链式比较")
            if not isinstance(node.ops[0], _EXPR_COMPARISON_OPERATORS):
                raise TypeError(f"表达式不允许比较符 {type(node.ops[0]).__name__}")

        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise TypeError("表达式只允许直接调用白名单算子")
            operator_name = node.func.id
            if operator_name not in QLIB_OPERATORS:
                raise ValueError(f"表达式算子不在白名单: {operator_name}")
            if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
                raise ValueError("表达式算子不允许关键字参数或展开参数")
            min_args, max_args = QLIB_OPERATORS[operator_name]
            if not min_args <= len(node.args) <= max_args:
                raise ValueError(
                    f"{operator_name} 参数数量应为 {min_args}"
                    if min_args == max_args
                    else f"{operator_name} 参数数量应在 {min_args}-{max_args} 之间"
                )
            window_position = {
                "Ref": 1,
                "Mean": 1,
                "Std": 1,
                "Sum": 1,
                "Max": 1,
                "Min": 1,
                "Delta": 1,
                "Corr": 2,
                "Cov": 2,
                "Rank": 1,
                "Quantile": 1,
            }.get(operator_name)
            if window_position is not None:
                window = _literal_number(node.args[window_position])
                if window is None:
                    raise ValueError(f"{operator_name} 的窗口必须是有限整数字面量")
                integer_window = int(window)
                if float(window) != integer_window:
                    raise ValueError(f"{operator_name} 的窗口必须是整数")
                if integer_window < 0 and operator_name in {"Ref", "Delta"}:
                    raise ValueError(f"{operator_name} 不允许负窗口（会引入未来数据）")
                if integer_window <= 0 and operator_name not in {"Ref", "Delta"}:
                    raise ValueError(f"{operator_name} 的窗口必须大于 0")

            if operator_name == "Quantile":
                qscore = _literal_number(node.args[2])
                if qscore is None:
                    raise ValueError("Quantile 的 qscore 必须是有限数值字面量")
                if not 0.0 <= float(qscore) <= 1.0:
                    raise ValueError("Quantile 的 qscore 必须在 0 到 1 之间")

    return tree


def validate_expr(code: str) -> ValidationResult:
    """校验 Alpha 表达式并返回已验证的 AST。"""
    try:
        tree = parse_qlib_expression(code)
    except (TypeError, ValueError) as exc:
        return ValidationResult(ok=False, error=str(exc))
    return ValidationResult(ok=True, parsed=tree)


# ============= Python 代码静态白名单 =============

# 保留公开常量名，兼容已有调用方；实际策略采用“允许列表”而非依赖黑名单。
FORBIDDEN_IMPORTS = {
    "builtins",
    "os",
    "sys",
    "subprocess",
    "socket",
    "urllib",
    "urllib3",
    "requests",
    "http",
    "ftplib",
    "smtplib",
    "telnetlib",
    "asyncio",
    "shutil",
    "pathlib",
    "tempfile",
    "io",
    "pickle",
    "marshal",
    "shelve",
    "ctypes",
    "cffi",
    "multiprocessing",
    "threading",
}
FORBIDDEN_CALLS = {
    "exec",
    "eval",
    "compile",
    "__import__",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "print",
}
FORBIDDEN_ATTRS = {
    "__class__",
    "__bases__",
    "__subclasses__",
    "__globals__",
    "__code__",
    "__reduce__",
    "__reduce_ex__",
    "__getattribute__",
    "__dict__",
}

_ALLOWED_IMPORT_MODULES = frozenset(
    {
        "pandas",
        "numpy",
        "scipy",
        "scipy.stats",
    }
)

_SAFE_MODULE_ATTRIBUTES: dict[str, frozenset[str]] = {
    "pandas": frozenset(
        {
            "DataFrame",
            "Series",
            "Index",
            "MultiIndex",
            "Timestamp",
            "Timedelta",
            "Categorical",
            "NA",
            "NaT",
            "concat",
            "merge",
            "crosstab",
            "cut",
            "qcut",
            "date_range",
            "factorize",
            "isna",
            "notna",
            "to_datetime",
            "to_numeric",
            "unique",
        }
    ),
    "numpy": frozenset(
        {
            "abs",
            "absolute",
            "all",
            "any",
            "arange",
            "array",
            "asarray",
            "average",
            "bool_",
            "clip",
            "corrcoef",
            "cov",
            "cumprod",
            "cumsum",
            "diff",
            "divide",
            "e",
            "exp",
            "expm1",
            "fabs",
            "finfo",
            "float32",
            "float64",
            "floor",
            "full",
            "full_like",
            "inf",
            "int32",
            "int64",
            "isfinite",
            "isinf",
            "isnan",
            "log",
            "log1p",
            "maximum",
            "mean",
            "median",
            "minimum",
            "nan",
            "nan_to_num",
            "nanmax",
            "nanmean",
            "nanmedian",
            "nanmin",
            "nanpercentile",
            "nanstd",
            "nansum",
            "nanvar",
            "newaxis",
            "ones",
            "ones_like",
            "percentile",
            "pi",
            "power",
            "quantile",
            "rank",
            "repeat",
            "reshape",
            "roll",
            "sign",
            "sqrt",
            "square",
            "std",
            "sum",
            "tile",
            "var",
            "where",
            "zeros",
            "zeros_like",
            "linalg",
            "linalg.norm",
        }
    ),
    "scipy": frozenset({"stats"}),
    "scipy.stats": frozenset(
        {
            "rankdata",
            "spearmanr",
            "winsorize",
            "zscore",
        }
    ),
}

_SAFE_MODULE_CALLS = {
    (module, path)
    for module, paths in _SAFE_MODULE_ATTRIBUTES.items()
    for path in paths
    if path
    not in {
        "NA",
        "NaT",
        "nan",
        "inf",
        "pi",
        "e",
        "newaxis",
        "linalg",
        "stats",
    }
}

_SAFE_DIRECT_CALLS = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "Exception",
        "filter",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "map",
        "max",
        "min",
        "pow",
        "range",
        "reversed",
        "round",
        "RuntimeError",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "TypeError",
        "ValueError",
        "zip",
    }
)

_SAFE_OBJECT_ATTRIBUTES = frozenset(
    {
        # pandas / numpy data properties
        "T",
        "array",
        "at",
        "axes",
        "cat",
        "columns",
        "data",
        "date",
        "day",
        "dtype",
        "dtypes",
        "dt",
        "empty",
        "flags",
        "flat",
        "hour",
        "iat",
        "iloc",
        "index",
        "is_monotonic_increasing",
        "loc",
        "minute",
        "month",
        "name",
        "names",
        "ndim",
        "quarter",
        "second",
        "shape",
        "size",
        "str",
        "values",
        "year",
        # safe methods
        "abs",
        "add",
        "agg",
        "aggregate",
        "all",
        "any",
        "append",
        "apply",
        "asfreq",
        "astype",
        "between",
        "clip",
        "combine",
        "combine_first",
        "contains",
        "copy",
        "corr",
        "count",
        "cov",
        "cumcount",
        "cummax",
        "cummin",
        "cumprod",
        "cumsum",
        "diff",
        "div",
        "divide",
        "dot",
        "drop",
        "drop_duplicates",
        "dropna",
        "duplicated",
        "ewm",
        "expanding",
        "extend",
        "factorize",
        "fillna",
        "first",
        "floordiv",
        "get",
        "get_level_values",
        "groupby",
        "head",
        "idxmax",
        "idxmin",
        "interpolate",
        "isin",
        "isna",
        "isnull",
        "items",
        "join",
        "keys",
        "kurt",
        "last",
        "le",
        "lt",
        "map",
        "mask",
        "max",
        "mean",
        "median",
        "merge",
        "min",
        "mod",
        "mul",
        "multiply",
        "nlargest",
        "notna",
        "notnull",
        "nsmallest",
        "nunique",
        "pct_change",
        "pop",
        "pow",
        "prod",
        "quantile",
        "rank",
        "reindex",
        "rename",
        "replace",
        "resample",
        "reset_index",
        "rolling",
        "round",
        "set_index",
        "shift",
        "skew",
        "sort_index",
        "sort_values",
        "squeeze",
        "stack",
        "std",
        "strftime",
        "sub",
        "subtract",
        "sum",
        "swaplevel",
        "tail",
        "take",
        "to_dict",
        "to_frame",
        "to_list",
        "to_numpy",
        "tolist",
        "transform",
        "transpose",
        "truediv",
        "unique",
        "unstack",
        "update",
        "value_counts",
        "var",
        "where",
        "xs",
    }
)

_SAFE_OBJECT_CALLS = _SAFE_OBJECT_ATTRIBUTES - {
    "T",
    "array",
    "at",
    "axes",
    "cat",
    "columns",
    "data",
    "day",
    "dtype",
    "dtypes",
    "dt",
    "empty",
    "flags",
    "flat",
    "hour",
    "iat",
    "iloc",
    "index",
    "is_monotonic_increasing",
    "loc",
    "minute",
    "month",
    "name",
    "names",
    "ndim",
    "quarter",
    "second",
    "shape",
    "size",
    "str",
    "values",
    "year",
}

# pandas treats strings passed to these methods as attribute names and can
# invoke methods that never appear as ast.Attribute nodes (including eval and
# file writers). Keep indirect string dispatch narrower than direct calls;
# time-shifting operations also need their explicit argument checks below.
_PANDAS_DISPATCH_METHODS = frozenset({"agg", "aggregate", "apply", "transform"})
_SAFE_PANDAS_DISPATCH_NAMES = frozenset(
    {
        "all",
        "any",
        "count",
        "cummax",
        "cummin",
        "cumprod",
        "cumsum",
        "first",
        "idxmax",
        "idxmin",
        "kurt",
        "last",
        "max",
        "mean",
        "median",
        "min",
        "nunique",
        "prod",
        "quantile",
        "rank",
        "size",
        "skew",
        "std",
        "sum",
        "var",
    }
)

_BANNED_AST_NODES = (
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.AsyncWith,
    ast.Await,
    ast.Delete,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.Yield,
    ast.YieldFrom,
)


def _attribute_chain(node: ast.Attribute) -> tuple[str | None, list[str]]:
    attrs: list[str] = []
    current: ast.AST = node
    while isinstance(current, ast.Attribute):
        attrs.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        return current.id, list(reversed(attrs))
    return None, list(reversed(attrs))


def _assigned_names(node: ast.AST) -> set[str]:
    return {
        item.id
        for item in ast.walk(node)
        if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
    }


def _module_path_allowed(module: str, path: str) -> bool:
    allowed = _SAFE_MODULE_ATTRIBUTES.get(module, frozenset())
    return path in allowed or any(item.startswith(f"{path}.") for item in allowed)


def ast_check(
    code: str,
    *,
    allow_strategy_class: bool = True,
) -> ValidationResult:
    """校验生成代码使用的受控 Python 子集。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationResult(ok=False, error=f"语法错误: {exc}")

    issues: list[str] = []
    module_aliases: dict[str, str] = {
        "pd": "pandas",
        "np": "numpy",
        "sp": "scipy",
    }
    imported_symbols: dict[str, tuple[str, str]] = {}

    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    bare_function_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and not isinstance(parents.get(node), ast.ClassDef)
    }
    class_method_names = {
        class_node: {item.name for item in class_node.body if isinstance(item, ast.FunctionDef)}
        for class_node in ast.walk(tree)
        if isinstance(class_node, ast.ClassDef)
    }
    function_names = bare_function_names | {
        method for methods in class_method_names.values() for method in methods
    }
    class_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}

    def enclosing_class(node: ast.AST) -> ast.ClassDef | None:
        parent = parents.get(node)
        while parent is not None:
            if isinstance(parent, ast.ClassDef):
                return parent
            parent = parents.get(parent)
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_IMPORT_MODULES:
                    issues.append(f"禁止 import: {alias.name}")
                    continue
                local_name = alias.asname or alias.name.split(".")[0]
                if local_name.startswith("_"):
                    issues.append(f"禁止 import 别名: {local_name}")
                module_aliases[local_name] = alias.name

        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module not in _ALLOWED_IMPORT_MODULES:
                issues.append(f"禁止 from {module or '<relative>'} import")
                continue
            for alias in node.names:
                if alias.name == "*":
                    issues.append("禁止 import *")
                    continue
                local_name = alias.asname or alias.name
                if local_name.startswith("_"):
                    issues.append(f"禁止 import 别名: {local_name}")
                    continue
                if not _module_path_allowed(module, alias.name):
                    issues.append(f"禁止导入符号: {module}.{alias.name}")
                    continue
                imported_symbols[local_name] = (module, alias.name)

    protected_names = (
        set(_SAFE_DIRECT_CALLS)
        | set(FORBIDDEN_CALLS)
        | set(module_aliases)
        | set(imported_symbols)
        | function_names
        | class_names
        | {"Strategy", "Signal", "self"}
    )

    def safe_dispatch_spec(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, str) and node.value in _SAFE_PANDAS_DISPATCH_NAMES
        if isinstance(node, (ast.List, ast.Tuple)):
            return bool(node.elts) and all(safe_dispatch_spec(item) for item in node.elts)
        if isinstance(node, ast.Dict):
            return bool(node.values) and all(safe_dispatch_spec(item) for item in node.values)
        if isinstance(node, ast.Lambda):
            return True  # Its entire body is checked by the enclosing AST walk.
        if isinstance(node, ast.Name):
            return (
                node.id in bare_function_names
                or node.id in _SAFE_DIRECT_CALLS
                or (node.id in imported_symbols and imported_symbols[node.id] in _SAFE_MODULE_CALLS)
            )
        if isinstance(node, ast.Attribute):
            root, attrs = _attribute_chain(node)
            return (
                root in module_aliases
                and (module_aliases[root], ".".join(attrs)) in _SAFE_MODULE_CALLS
            )
        return False

    for node in ast.walk(tree):
        if isinstance(node, _BANNED_AST_NODES):
            issues.append(f"禁止语法: {type(node).__name__}")

        if isinstance(node, ast.ClassDef):
            if not allow_strategy_class:
                issues.append("因子函数代码不能定义类")
            if node.name in {"Strategy", "Signal"}:
                issues.append(f"禁止覆盖保留类名: {node.name}")
            if node.name in module_aliases or node.name in imported_symbols:
                issues.append(f"类覆盖受保护导入名称: {node.name}")
            if node.decorator_list or node.keywords:
                issues.append(f"类 {node.name} 不允许装饰器或 metaclass")

        elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
            decorators = getattr(node, "decorator_list", [])
            if decorators:
                issues.append("函数不允许装饰器")
            if isinstance(node, ast.FunctionDef) and node.name in FORBIDDEN_CALLS:
                issues.append(f"禁止定义保留函数名: {node.name}")
            if isinstance(node, ast.FunctionDef) and (
                node.name in module_aliases or node.name in imported_symbols
            ):
                issues.append(f"函数覆盖受保护导入名称: {node.name}")

        if isinstance(node, ast.Name) and node.id.startswith("__"):
            issues.append(f"禁止使用名称: {node.id}")
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in FORBIDDEN_CALLS
        ):
            issues.append(f"禁止引用名称: {node.id}")

        if isinstance(node, ast.arg) and node.arg.startswith("__"):
            issues.append(f"禁止使用参数名: {node.arg}")
        elif isinstance(node, ast.arg) and node.arg in protected_names:
            arguments = parents.get(node)
            function = parents.get(arguments)
            positional = (
                [*arguments.posonlyargs, *arguments.args]
                if isinstance(arguments, ast.arguments)
                else []
            )
            is_method_self = (
                node.arg == "self"
                and isinstance(function, ast.FunctionDef)
                and isinstance(parents.get(function), ast.ClassDef)
                and bool(positional)
                and positional[0] is node
            )
            if not is_method_self:
                issues.append(f"参数覆盖受保护名称: {node.arg}")

        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            issues.append("字符串不能包含双下划线反射名称")

        if isinstance(node, ast.Starred):
            issues.append("禁止展开参数")

        if isinstance(node, ast.keyword) and node.arg is None:
            issues.append("禁止 **kwargs 展开")

        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            rebound = _assigned_names(node) & protected_names
            if rebound:
                issues.append(f"禁止覆盖受保护名称: {', '.join(sorted(rebound))}")

        if isinstance(node, ast.NamedExpr):
            rebound = _assigned_names(node.target) & protected_names
            if rebound:
                issues.append(f"禁止覆盖受保护名称: {', '.join(sorted(rebound))}")

        if isinstance(node, ast.ExceptHandler) and node.name in protected_names:
            issues.append(f"异常变量覆盖受保护名称: {node.name}")

        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name in protected_names:
            issues.append(f"模式匹配覆盖受保护名称: {node.name}")
        if isinstance(node, ast.MatchMapping) and node.rest in protected_names:
            issues.append(f"模式匹配覆盖受保护名称: {node.rest}")

        if isinstance(node, (ast.For, ast.comprehension)):
            rebound = _assigned_names(node.target) & protected_names
            if rebound:
                issues.append(f"循环变量覆盖受保护名称: {', '.join(sorted(rebound))}")

        if isinstance(node, ast.Attribute):
            root, attrs = _attribute_chain(node)
            if node.attr in _PANDAS_DISPATCH_METHODS:
                parent = parents.get(node)
                if not isinstance(parent, ast.Call) or parent.func is not node:
                    issues.append(f"{node.attr} 分派方法必须直接调用以校验其参数")
            if isinstance(node.ctx, ast.Store) and not (
                (root == "self" and len(attrs) == 1)
                or (
                    root not in module_aliases
                    and node.attr in {"name", "names", "index", "columns"}
                )
            ):
                issues.append(f"禁止覆盖对象方法或模块属性: {'.'.join(attrs)}")
            if any(attr.startswith("_") or attr in FORBIDDEN_ATTRS for attr in attrs):
                issues.append(f"禁止访问属性: {'.'.join(attrs)}")
                continue
            if root in module_aliases:
                module = module_aliases[root]
                path = ".".join(attrs)
                if not _module_path_allowed(module, path):
                    issues.append(
                        f"模块属性不在白名单: {root}.{path}"
                        f"（如需使用请在 _SAFE_MODULE_ATTRIBUTES['{module}'] 中添加 '{attrs[-1]}'）"
                    )
            elif root == "self":
                # 允许直接访问公开策略参数；继续解引用后的对象仍必须服从固定白名单。
                if len(attrs) > 1 and attrs[-1] not in _SAFE_OBJECT_ATTRIBUTES:
                    issues.append(f"对象属性不在白名单: {attrs[-1]}")
            elif attrs and attrs[-1] not in _SAFE_OBJECT_ATTRIBUTES:
                issues.append(f"对象属性不在白名单: {attrs[-1]}")

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id
                allowed = name not in FORBIDDEN_CALLS and (
                    name in _SAFE_DIRECT_CALLS
                    or name in bare_function_names
                    or name in imported_symbols
                )
                if not allowed:
                    issues.append(
                        f"调用不在白名单: {name}()"
                        "（如需使用请在 _SAFE_DIRECT_CALLS 或 bare_function_names 中添加）"
                    )
            elif isinstance(node.func, ast.Attribute):
                root, attrs = _attribute_chain(node.func)
                if root in module_aliases:
                    module = module_aliases[root]
                    path = ".".join(attrs)
                    if (module, path) not in _SAFE_MODULE_CALLS:
                        issues.append(
                            f"模块调用不在白名单: {root}.{path}()"
                            f"（如需使用请在 _SAFE_MODULE_CALLS 中添加 ('{module}', '{path}')）"
                        )
                elif root == "self" and len(attrs) == 1:
                    owner = enclosing_class(node)
                    own_methods = class_method_names.get(owner, set())
                    if attrs[0] not in own_methods:
                        issues.append(f"策略方法调用不在本类定义中: {attrs[0]}()")
                elif not attrs or attrs[-1] not in _SAFE_OBJECT_CALLS:
                    name = attrs[-1] if attrs else type(node.func.value).__name__
                    issues.append(f"方法调用不在白名单: {name}()")

                method = attrs[-1] if attrs else ""
                keyword_values = {
                    keyword.arg: keyword.value
                    for keyword in node.keywords
                    if keyword.arg is not None
                }
                if method in _PANDAS_DISPATCH_METHODS:
                    dispatch = keyword_values.get("func") or (node.args[0] if node.args else None)
                    if dispatch is None and method in {"agg", "aggregate"}:
                        # pandas named aggregation: output=(column, callable).
                        named = [value for key, value in keyword_values.items() if key != "axis"]
                        dispatch_ok = bool(named) and all(
                            isinstance(value, ast.Tuple)
                            and len(value.elts) == 2
                            and safe_dispatch_spec(value.elts[1])
                            for value in named
                        )
                    else:
                        dispatch_ok = dispatch is not None and safe_dispatch_spec(dispatch)
                    if not dispatch_ok:
                        issues.append(
                            f"{method} 分派只允许显式数值算子或已校验函数；"
                            "禁止动态方法名、I/O、eval 和间接时间位移"
                        )
                if method in {"shift", "diff", "pct_change"}:
                    period_node = keyword_values.get("periods") or (
                        node.args[0] if node.args else None
                    )
                    period = _literal_number(period_node) if period_node is not None else 1
                    if period is not None and period < 0:
                        issues.append(f"{method} 不允许负 periods（会引入未来数据）")
                    if method == "shift" and "freq" in keyword_values:
                        issues.append("shift 不允许 freq（会改变时间标签并破坏因果边界）")
                if method == "rolling":
                    center = keyword_values.get("center")
                    if isinstance(center, ast.Constant) and center.value is True:
                        issues.append("rolling 不允许 center=True（会引入未来数据）")
                if method in {"fillna", "reindex", "asfreq", "pct_change"}:
                    fill_method = keyword_values.get("method") or keyword_values.get("fill_method")
                    if isinstance(fill_method, ast.Constant) and fill_method.value in {
                        "bfill",
                        "backfill",
                    }:
                        issues.append(f"{method} 不允许向后填充（会引入未来数据）")
                if method == "interpolate":
                    issues.append("生成策略不允许 interpolate（无法静态证明只使用过去数据）")
            else:
                issues.append("只允许直接函数调用或白名单方法调用")

    # 去重但保留发现顺序，避免同一属性节点产生多条重复报告。
    issues = list(dict.fromkeys(issues))
    return ValidationResult(ok=not issues, issues=issues, parsed=tree)


def check_function_signature(code: str, func_name: str) -> ValidationResult:
    """检查顶层函数定义及最小参数契约。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationResult(ok=False, error=f"语法错误: {exc}")

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            positional = [*node.args.posonlyargs, *node.args.args]
            if not positional:
                return ValidationResult(
                    ok=False,
                    error=f"函数 {func_name} 至少需要一个 DataFrame 参数",
                )
            return ValidationResult(ok=True, parsed=node)
    return ValidationResult(ok=False, error=f"未找到顶层函数 {func_name}")


def check_class_signature(code: str, class_name: str) -> ValidationResult:
    """检查顶层类定义和必要方法。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationResult(ok=False, error=f"语法错误: {exc}")

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            methods = {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
            if "__init__" not in methods:
                return ValidationResult(
                    ok=False,
                    error=f"类 {class_name} 缺少 __init__",
                )
            if "generate_target" not in methods:
                return ValidationResult(
                    ok=False,
                    error=f"类 {class_name} 缺少 generate_target 方法",
                )
            return ValidationResult(ok=True, parsed=node)
    return ValidationResult(ok=False, error=f"未找到顶层类 {class_name}")


def get_strategy_class_name(code: str) -> str:
    """返回第一个合法策略类名。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"语法错误: {exc}") from exc

    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        bases: list[str] = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                bases.append(base.id)
            elif isinstance(base, ast.Attribute):
                bases.append(base.attr)
        if (
            not bases or any(base in {"Strategy", "Signal"} for base in bases)
        ) and node.name not in {"Strategy", "Signal"}:
            return node.name
    raise ValueError("未找到策略类（应继承 Strategy/Signal 或无基类）")


# ============= 独立子进程执行器 =============

_WORKER_SOURCE = r"""
import builtins
import json
import math
import pickle
import sys
import types
try:
    import resource
except ImportError:
    resource = None

import numpy as np
import pandas as pd
try:
    import scipy
    import scipy.stats as scipy_stats
except ImportError:
    scipy = None
    scipy_stats = None

payload = pickle.loads(sys.stdin.buffer.read())
nonce = payload["nonce"]

if resource is not None and not payload.get("strict_os_confinement"):
    def lower_soft_limit(kind, requested):
        current_soft, current_hard = resource.getrlimit(kind)
        target = requested
        if current_hard != resource.RLIM_INFINITY:
            target = min(target, current_hard)
        resource.setrlimit(kind, (target, current_hard))

    try:
        lower_soft_limit(resource.RLIMIT_CPU, 30)
        # macOS 的 RLIMIT_DATA 会限制包括 Python 解释器自身 mmap 在内的
        # 虚拟内存，设太低会导致解释器启动即 SIGABRT。真正的隔离靠
        # sandbox-exec（网络/文件系统）和 CPU/FSIZE/NOFILE 限制，因此
        # macOS 上跳过 RLIMIT_DATA；Linux 上保留 1.5GB 限制。
        import sys as _sys
        if _sys.platform != "darwin":
            lower_soft_limit(resource.RLIMIT_DATA, 1_500_000_000)
        lower_soft_limit(resource.RLIMIT_FSIZE, 1_000_000)
        lower_soft_limit(resource.RLIMIT_NOFILE, 64)
    except (OSError, ValueError):
        pass

allowed_imports = {"pandas", "numpy", "scipy", "scipy.stats"}
real_import = builtins.__import__
trusted_import_objects = {}

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name not in allowed_imports:
        raise ImportError(f"import not allowed: {name}")
    module = real_import(name, globals, locals, fromlist, level)
    trusted_import_objects[id(module)] = module
    for member in fromlist or ():
        value = getattr(module, member)
        trusted_import_objects[id(value)] = value
    return module

safe_builtins = {
    "__build_class__": builtins.__build_class__,
    "__import__": guarded_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "Exception": Exception,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "object": object,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "RuntimeError": RuntimeError,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "zip": zip,
}

class Strategy:
    def generate_target(self, trade_date, current_holdings, history, cash):
        raise NotImplementedError

Signal = Strategy
namespace = {
    "__builtins__": safe_builtins,
    "__name__": "generated_strategy",
    "pd": pd,
    "np": np,
    "sp": scipy,
    "Strategy": Strategy,
    "Signal": Signal,
}
platform_namespace_names = set(namespace)

def encode_series(value):
    if not isinstance(value, pd.Series):
        raise TypeError(f"factor_func must return pd.Series, got {type(value).__name__}")
    if not isinstance(value.index, pd.MultiIndex) or value.index.nlevels != 2:
        raise TypeError("factor_func result index must be a two-level MultiIndex")
    expected_index = payload["history"].index
    if len(value) != len(expected_index) or not value.index.equals(expected_index):
        raise ValueError("factor_func result must use the same index as history")
    index = []
    values = []
    for key, item in value.items():
        when, instrument = key
        index.append([pd.Timestamp(when).isoformat(), str(instrument)])
        if pd.isna(item):
            values.append(None)
        else:
            number = float(item)
            if not math.isfinite(number):
                values.append(None)
            else:
                values.append(number)
    return {
        "kind": "series",
        "index": index,
        "index_names": list(value.index.names),
        "values": values,
        "name": value.name if isinstance(value.name, (str, int, float)) else None,
    }

def encode_target(value):
    if not isinstance(value, dict):
        raise TypeError(f"generate_target must return dict, got {type(value).__name__}")
    selection_limit = payload.get("selection_limit", 10)
    if type(selection_limit) is not int or selection_limit < 1:
        raise ValueError("explicit positive selection limit required")
    if sum(float(weight) > 0 for weight in value.values()) > selection_limit:
        raise ValueError("generate_target exceeds declared selection limit")
    target = {}
    total_weight = 0.0
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("target instrument keys must be strings")
        if len(key) > 64:
            raise ValueError("target instrument key exceeds 64 characters")
        if isinstance(item, bool):
            raise TypeError("target weights must be numeric")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"target weight for {key} is not finite")
        if number < 0.0 or number > 1.0:
            raise ValueError(f"target weight for {key} is outside [0, 1]")
        target[key] = number
        total_weight += number
    if total_weight > 1.0 + 1e-8:
        raise ValueError(f"target weight sum exceeds 1.0: {total_weight}")
    return {"kind": "target", "value": target}

def encode_state(value, depth=0, budget=None):
    if budget is None:
        budget = {"items": 0}
    budget["items"] += 1
    if budget["items"] > 10_000:
        raise ValueError("strategy state exceeds 10,000 items")
    if depth > 8:
        raise ValueError("strategy state nesting exceeds 8 levels")
    if isinstance(value, str):
        if len(value) > 100_000:
            raise ValueError("strategy state string exceeds 100,000 characters")
        return value
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("strategy state contains a non-finite number")
        return number
    if isinstance(value, pd.Timestamp):
        return {"$state_type": "timestamp", "value": value.isoformat()}
    if isinstance(value, list):
        return [encode_state(item, depth + 1, budget) for item in value]
    if isinstance(value, tuple):
        return {
            "$state_type": "tuple",
            "items": [encode_state(item, depth + 1, budget) for item in value],
        }
    if isinstance(value, set):
        return {
            "$state_type": "set",
            "items": [encode_state(item, depth + 1, budget) for item in value],
        }
    if isinstance(value, np.ndarray):
        if value.size > 10_000:
            raise ValueError("strategy ndarray state exceeds 10,000 elements")
        return {
            "$state_type": "ndarray",
            "dtype": str(value.dtype),
            "items": encode_state(value.tolist(), depth + 1, budget),
        }
    if isinstance(value, dict):
        encoded = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("strategy state dict keys must be strings")
            if len(key) > 256:
                raise ValueError("strategy state dict key exceeds 256 characters")
            encoded[key] = encode_state(item, depth + 1, budget)
        return encoded
    raise TypeError(
        f"unsupported strategy state type: {type(value).__name__}; "
        "use JSON-like public attributes"
    )

def decode_state(value, depth=0):
    if depth > 8:
        raise ValueError("strategy state nesting exceeds 8 levels")
    if isinstance(value, list):
        return [decode_state(item, depth + 1) for item in value]
    if isinstance(value, dict):
        state_type = value.get("$state_type")
        if state_type == "timestamp":
            return pd.Timestamp(value["value"])
        if state_type == "tuple":
            return tuple(decode_state(item, depth + 1) for item in value["items"])
        if state_type == "set":
            return set(decode_state(item, depth + 1) for item in value["items"])
        if state_type == "ndarray":
            return np.asarray(
                decode_state(value["items"], depth + 1),
                dtype=value["dtype"],
            )
        return {key: decode_state(item, depth + 1) for key, item in value.items()}
    return value

def encode_public_instance_state(strategy):
    state = {}
    for name, value in vars(strategy).items():
        if not isinstance(name, str) or name.startswith("_"):
            raise ValueError("strategy state fields must use public names")
        state[name] = encode_state(value)
    return state

def encode_function_state(function):
    return {
        "attributes": encode_state(vars(function)),
        "defaults": encode_state(function.__defaults__),
        "keyword_defaults": encode_state(function.__kwdefaults__),
        "closure": encode_state([
            cell.cell_contents for cell in (function.__closure__ or ())
        ]),
    }

def encode_user_namespace_state():
    result = {}
    for name, value in namespace.items():
        if name in platform_namespace_names:
            continue
        if id(value) in trusted_import_objects and trusted_import_objects[id(value)] is value:
            # Only identities actually returned by the guarded import qualify.
            # A rebound alias changes this snapshot; arbitrary callables do not
            # bypass state checking by merely being callable.
            result[name] = {"trusted_import_identity": id(value)}
            continue
        if isinstance(value, types.ModuleType):
            if value not in (pd, np, scipy, scipy_stats):
                raise ValueError("unsupported module binding in stateless execution")
            continue
        if isinstance(value, types.FunctionType):
            result[name] = {"function": encode_function_state(value)}
        elif isinstance(value, type):
            attributes = {}
            for key, item in vars(value).items():
                if key in ("__module__", "__dict__", "__weakref__", "__doc__"):
                    continue
                attributes[key] = (
                    {"function": encode_function_state(item)}
                    if isinstance(item, types.FunctionType) else encode_state(item)
                )
            result[name] = {"class": attributes}
        else:
            result[name] = encode_state(value)
    return result

try:
    compiled = compile(
        payload["code"],
        "<generated-strategy>",
        "exec",
        dont_inherit=True,
    )
    exec(compiled, namespace, namespace)
    namespace_state = (
        encode_user_namespace_state()
        if payload.get("state_contract") == "STATELESS_VERIFIED" else None
    )
    if payload["mode"] == "factor":
        factor_func = namespace.get(payload["target_name"])
        if not callable(factor_func):
            raise ValueError("factor_func was not defined")
        encoded = encode_series(factor_func(payload["history"]))
    elif payload["mode"] == "strategy":
        strategy_class = namespace.get(payload["target_name"])
        if not isinstance(strategy_class, type):
            raise ValueError("strategy class was not defined")
        strategy = strategy_class(**payload.get("constructor_params", {}))
        initial_state = encode_public_instance_state(strategy)
        if payload.get("state_contract") == "STATELESS_VERIFIED" and payload.get("state"):
            raise ValueError("stateless execution cannot accept restored strategy state")
        for name, value in payload.get("state", {}).items():
            if not isinstance(name, str) or name.startswith("_"):
                raise ValueError("strategy state fields must use public names")
            setattr(strategy, name, decode_state(value))
        encoded = encode_target(strategy.generate_target(
            trade_date=pd.Timestamp(payload["trade_date"]),
            current_holdings=dict(payload["current_holdings"]),
            history=payload["history"],
            cash=float(payload["cash"]),
        ))
        encoded["state"] = encode_public_instance_state(strategy)
        if payload.get("state_contract") == "STATELESS_VERIFIED":
            if encoded["state"] != initial_state:
                raise ValueError("strategy mutated persistent state under STATELESS_VERIFIED")
    elif payload["mode"] == "snippet":
        encoded = {"kind": "snippet"}
    else:
        raise ValueError(f"unknown execution mode: {payload['mode']}")
    if namespace_state is not None and encode_user_namespace_state() != namespace_state:
        raise ValueError("strategy mutated persistent class/function/module state under STATELESS_VERIFIED")
    response = {"nonce": nonce, "ok": True, "result": encoded}
except BaseException as exc:
    error = f"{type(exc).__name__}: {exc}"
    response = {
        "nonce": nonce,
        "ok": False,
        "error": error[:1_000],
    }

sys.stdout.write(json.dumps(response, ensure_ascii=False, allow_nan=False))
"""


def _sandbox_profile(temp_dir: Path) -> str:
    """构造 macOS Seatbelt profile；拒绝网络 + 限制文件写入到临时目录。

    文件读取不逐路径枚举——macOS 上 Python 启动时需要读取大量系统路径
    (dyld 缓存、locale、framework 等逐版本变化)，枚举不可维护且稍有遗漏
    就 SIGABRT。改为 ``allow file-read*`` 全放然后 ```
    deny file-read* (subpath ~/)``` 拦住用户家目录，保护 .env、密钥等敏感文件。
    """
    home = str(Path.home())
    # A clean replay venv may itself live below the user's home directory.  The
    # blanket home deny must therefore grant back only the active interpreter
    # and its base runtime; otherwise Seatbelt rejects execvp before our worker
    # starts.  This does not expose the repository or user configuration.
    runtime_roots = tuple(
        dict.fromkeys(
            str(Path(value).resolve())
            for value in (sys.prefix, sys.base_prefix)
            if isinstance(value, str) and value
        )
    )
    home_read_exclusions = (str(temp_dir), *runtime_roots)
    exclusion_filters = "\n        ".join(
        f"(require-not (subpath {json.dumps(root)}))" for root in home_read_exclusions
    )
    return f"""(version 1)
(deny default)
(allow process*)
(allow sysctl-read)
(allow mach-lookup)
(allow ipc-posix*)
(allow file-read*)
(deny file-read*
    (require-all
        (subpath {json.dumps(home)})
        {exclusion_filters}))
(allow file-read* (subpath {json.dumps(str(temp_dir))}))
(allow file-write*
    (subpath {json.dumps(str(temp_dir))})
    (literal "/dev/null"))
"""


def _sandbox_command(temp_dir: Path, source: str) -> list[str]:
    python_command = [sys.executable, "-I", "-c", source]
    sandbox_exec = Path("/usr/bin/sandbox-exec")
    if sys.platform == "darwin" and sandbox_exec.exists():
        return [
            str(sandbox_exec),
            "-p",
            _sandbox_profile(temp_dir),
            *python_command,
        ]
    return python_command


def _run_child(
    temp_dir: Path,
    source: str,
    *,
    input_bytes: bytes | None,
    timeout: int,
) -> subprocess.CompletedProcess[bytes]:
    """运行 worker；嵌套沙箱禁止 Seatbelt 时退回当前进程已继承的权限域。"""
    common = {
        "input": input_bytes,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": timeout,
        "cwd": temp_dir,
        "env": _child_environment(),
    }
    command = _sandbox_command(temp_dir, source)
    completed = subprocess.run(command, check=False, **common)
    stderr = completed.stderr.decode("utf-8", errors="replace")
    if (
        command[0] == "/usr/bin/sandbox-exec"
        and completed.returncode != 0
        and "sandbox_apply: Operation not permitted" in stderr
    ):
        # Codex 等宿主本身已处在 Seatbelt 中，macOS 不允许再套一层 profile。
        # 子进程仍继承宿主沙箱，并继续受 AST、builtins/import 白名单和超时限制。
        completed = subprocess.run(
            [sys.executable, "-I", "-c", source],
            check=False,
            **common,
        )
    return completed


def _child_environment() -> dict[str, str]:
    """不给生成代码继承密钥、代理或 Python 路径。"""
    environment = {
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    for name in ("LANG", "LC_ALL", "LC_CTYPE", "TZ"):
        value = os.environ.get(name)
        if value:
            environment[name] = value
    return environment


def _decode_worker_result(response: dict):
    import numpy as np
    import pandas as pd

    result = response["result"]
    if result["kind"] == "target":
        return result["value"], result.get("state", {})
    if result["kind"] == "snippet":
        return None
    if result["kind"] != "series":
        raise RestrictedExecutionError("受限执行器返回未知结果类型")

    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(when), instrument) for when, instrument in result["index"]],
        names=result["index_names"],
    )
    values = [np.nan if value is None else float(value) for value in result["values"]]
    return pd.Series(values, index=index, name=result["name"], dtype=float)


def _run_restricted(
    code: str,
    *,
    mode: str,
    target_name: str,
    payload: dict,
    timeout: int,
    strict_runtime_policy=None,
):
    if len(code) > 100_000:
        raise RestrictedExecutionError("生成代码超过 100,000 字符限制")
    check = ast_check(code, allow_strategy_class=(mode != "factor"))
    if not check.ok:
        raise RestrictedExecutionError("; ".join(check.issues))

    nonce = secrets.token_urlsafe(24)
    request = {
        **payload,
        "nonce": nonce,
        "code": code,
        "mode": mode,
        "target_name": target_name,
        "strict_os_confinement": strict_runtime_policy is not None,
    }
    serialized = pickle.dumps(request, protocol=pickle.HIGHEST_PROTOCOL)

    with tempfile.TemporaryDirectory(prefix="ai-strategy-") as directory:
        temp_dir = Path(directory).resolve()
        try:
            if strict_runtime_policy is None:
                completed = _run_child(
                    temp_dir, _WORKER_SOURCE, input_bytes=serialized, timeout=timeout
                )
            else:
                from .strict_runtime import StrictRuntimeError, run_strict_child

                try:
                    completed = run_strict_child(
                        temp_dir,
                        _WORKER_SOURCE,
                        input_bytes=serialized,
                        policy=strict_runtime_policy,
                    )
                except StrictRuntimeError as exc:
                    raise RestrictedExecutionError(str(exc)) from exc
        except subprocess.TimeoutExpired as exc:
            raise RestrictedExecutionError("受限执行超时") from exc
        except OSError as exc:
            raise RestrictedExecutionError(f"无法启动受限执行器: {exc}") from exc

    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace").strip()
    if completed.returncode != 0:
        detail = stderr or stdout.strip() or f"退出码 {completed.returncode}"
        raise RestrictedExecutionError(f"受限执行器失败: {detail[:1000]}")

    try:
        response = json.loads(stdout)
    except json.JSONDecodeError as exc:
        # 必须是唯一、完整的结构化响应；用户代码向 stdout 注入任何文字都会失败。
        raise RestrictedExecutionError("受限执行器响应无效") from exc
    if not isinstance(response, dict) or response.get("nonce") != nonce:
        raise RestrictedExecutionError("受限执行器响应认证失败")
    if response.get("ok") is not True:
        raise RestrictedExecutionError(str(response.get("error") or "生成策略执行失败")[:1000])
    return _decode_worker_result(response)


def execute_factor_code(code: str, history, timeout: int = 15, *, strict_runtime_policy=None):
    """在受限子进程运行因子函数并返回普通 ``pd.Series``。"""
    return _run_restricted(
        code,
        mode="factor",
        target_name="factor_func",
        payload={
            "history": history,
            "state_contract": "STATELESS_VERIFIED" if strict_runtime_policy is not None else None,
        },
        timeout=timeout,
        strict_runtime_policy=strict_runtime_policy,
    )


def execute_strategy_code(
    code: str,
    class_name: str,
    *,
    trade_date,
    current_holdings,
    history,
    cash: float,
    constructor_params: dict[str, object] | None = None,
    state: dict | None = None,
    return_state: bool = False,
    timeout: int = 20,
    strict_runtime_policy=None,
    state_contract: str | None = None,
    selection_limit: int = 10,
):
    """在受限子进程用显式构造参数实例化并运行完整策略类。"""
    if state_contract not in (None, "STATELESS_VERIFIED"):
        raise RestrictedExecutionError("unsupported strategy state contract")
    if state_contract is not None and strict_runtime_policy is None:
        raise RestrictedExecutionError("verified stateless contract requires strict OS isolation")
    if type(selection_limit) is not int or selection_limit < 1:
        raise RestrictedExecutionError("explicit positive selection limit required")
    normalized_params: dict[str, object] = {}
    for name, value in (constructor_params or {}).items():
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
            raise RestrictedExecutionError("策略构造参数名必须是公开 Python 标识符")
        if (
            value is None
            or isinstance(value, (str, bool, int))
            or (isinstance(value, float) and math.isfinite(value))
        ):
            normalized_params[name] = value
        else:
            raise RestrictedExecutionError("策略构造参数只允许有限 JSON 标量")
    target, updated_state = _run_restricted(
        code,
        mode="strategy",
        target_name=class_name,
        payload={
            "trade_date": trade_date,
            "current_holdings": current_holdings,
            "history": history,
            "cash": cash,
            "constructor_params": normalized_params,
            "state": state or {},
            "state_contract": state_contract,
            "selection_limit": selection_limit,
        },
        timeout=timeout,
        strict_runtime_policy=strict_runtime_policy,
    )
    if return_state:
        return target, updated_state
    return target


# ============= 兼容入口与完整校验流水线 =============


def sandbox_run(
    code: str,
    test_setup: str = "",
    test_call: str = "",
    timeout: int = 10,
) -> ValidationResult:
    """在正式最小权限 worker 中执行兼容冒烟测试。

    ``test_setup``、用户 ``code`` 和 ``test_call`` 被视为同一不可信代码单元：
    三者共同接受 AST/import/call 白名单，且只获得生产 worker 的最小 builtins。
    """
    source = "\n\n".join(
        textwrap.dedent(part).strip() for part in (test_setup, code, test_call) if part.strip()
    )
    if not source:
        return ValidationResult(ok=False, error="沙箱代码为空")
    try:
        _run_restricted(
            source,
            mode="snippet",
            target_name="",
            payload={},
            timeout=timeout,
        )
    except RestrictedExecutionError as exc:
        return ValidationResult(ok=False, error=str(exc))
    return ValidationResult(ok=True)


def _sample_history():
    import numpy as np
    import pandas as pd

    index = pd.MultiIndex.from_product(
        [
            pd.date_range("2024-01-01", periods=30),
            ["600519.SH", "000858.SZ", "600276.SH"],
        ],
        names=["datetime", "instrument"],
    )
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "$open": rng.random(90) * 100,
            "$high": rng.random(90) * 100,
            "$low": rng.random(90) * 100,
            "$close": rng.random(90) * 100,
            "$volume": rng.random(90) * 1e6,
            "$amount": rng.random(90) * 1e8,
            "$change": rng.random(90) * 0.1,
            "$factor": np.ones(90),
            "$turnover_rate": rng.random(90),
            "$pe": rng.random(90) * 20,
            "$pb": rng.random(90) * 5,
        },
        index=index,
    )


def validate_factor_func(code: str) -> ValidationResult:
    """校验并在正式受限执行器中试跑 Python 因子函数。"""
    ast_result = ast_check(code, allow_strategy_class=False)
    if not ast_result.ok:
        return ast_result

    signature = check_function_signature(code, "factor_func")
    if not signature.ok:
        return signature

    history = _sample_history()
    try:
        result = execute_factor_code(code, history, timeout=15)
    except RestrictedExecutionError as exc:
        return ValidationResult(ok=False, error=str(exc))
    if len(result) != len(history):
        return ValidationResult(
            ok=False,
            error=f"返回长度应为 {len(history)}，实际是 {len(result)}",
        )
    return ValidationResult(ok=True, parsed=signature.parsed)


def validate_full_strategy(code: str) -> ValidationResult:
    """校验并在正式受限执行器中试跑完整策略类。"""
    ast_result = ast_check(code, allow_strategy_class=True)
    if not ast_result.ok:
        return ast_result

    try:
        class_name = get_strategy_class_name(code)
    except ValueError as exc:
        return ValidationResult(ok=False, error=str(exc))

    signature = check_class_signature(code, class_name)
    if not signature.ok:
        return signature

    history = _sample_history()
    try:
        target = execute_strategy_code(
            code,
            class_name,
            trade_date=history.index.get_level_values("datetime").max(),
            current_holdings={},
            history=history,
            cash=1_000_000.0,
            timeout=20,
        )
    except RestrictedExecutionError as exc:
        return ValidationResult(ok=False, error=str(exc))

    total_weight = sum(target.values())
    if total_weight > 1.0 + 1e-6:
        return ValidationResult(
            ok=False,
            error=f"权重之和 {total_weight} 超过 1.0",
        )
    return ValidationResult(ok=True, parsed=class_name)
