"""Run the same whitelisted expression interpreter inside the strict OS worker."""

from __future__ import annotations

import ast
import inspect
import json
import pickle
import secrets
import tempfile
from pathlib import Path

from .strict_runtime import StrictRuntimeError, StrictRuntimePolicy, run_strict_child
from .validator import (
    _WORKER_SOURCE,
    QLIB_PLACEHOLDER_TO_FIELD,
    RestrictedExecutionError,
    _decode_worker_result,
    parse_qlib_expression,
)


def expression_worker_source() -> str:
    """Ship only trusted interpreter functions, never a readable checkout path."""
    from src.backtest import signals

    names = {
        "_window",
        "_first_observation",
        "_rank",
        "_if",
        "_call_qlib_operator",
        "_interpret_expression",
        "_eval_qlib_expression",
    }
    assignments = {"_BINARY_IMPL", "_UNARY_IMPL", "_COMPARE_IMPL"}
    source = inspect.getsource(signals)
    selected = []
    for node in ast.parse(source).body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in names
            or isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id in assignments for target in node.targets
            )
        ):
            selected.append(ast.get_source_segment(source, node))
    encoder = next(
        node
        for node in ast.parse(_WORKER_SOURCE).body
        if isinstance(node, ast.FunctionDef) and node.name == "encode_series"
    )
    selected.append(ast.get_source_segment(_WORKER_SOURCE, encoder))
    return (
        "import ast, json, math, operator, pickle, sys\n"
        "import numpy as np\nimport pandas as pd\n"
        "class StrategyExecutionError(RuntimeError): pass\n"
        f"QLIB_PLACEHOLDER_TO_FIELD = {QLIB_PLACEHOLDER_TO_FIELD!r}\n"
        "payload = pickle.loads(sys.stdin.buffer.read())\n"
        "def _parsed_expression(expression): return payload['tree']\n"
        + "\n\n".join(selected)
        + "\ntry:\n"
        "    value = _eval_qlib_expression(payload['expression'], payload['history'])\n"
        "    response = {'nonce': payload['nonce'], 'ok': True, 'result': encode_series(value)}\n"
        "except BaseException as exc:\n"
        "    response = {'nonce': payload['nonce'], 'ok': False, 'error': type(exc).__name__ + ': ' + str(exc)[:1000]}\n"
        "sys.stdout.write(json.dumps(response, allow_nan=False))\n"
    )


def execute_strict_expression(expression, history, *, policy: StrictRuntimePolicy):
    """Interpret only a parent-validated AST under identical resource and OS limits."""
    nonce = secrets.token_urlsafe(24)
    request = {
        "nonce": nonce,
        "expression": expression,
        "tree": parse_qlib_expression(expression),
        "history": history,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="ai-expression-") as folder:
            completed = run_strict_child(
                Path(folder).resolve(),
                expression_worker_source(),
                input_bytes=pickle.dumps(request, protocol=pickle.HIGHEST_PROTOCOL),
                policy=policy,
            )
    except (StrictRuntimeError, OSError) as exc:
        raise RestrictedExecutionError(str(exc)) from exc
    if completed.returncode:
        raise RestrictedExecutionError(
            "strict expression worker failed: " + completed.stderr.decode(errors="replace")[:1000]
        )
    try:
        response = json.loads(completed.stdout)
        if not isinstance(response, dict) or response.get("nonce") != nonce:
            raise ValueError("worker identity")
    except (ValueError, UnicodeError) as exc:
        raise RestrictedExecutionError("strict expression worker response is invalid") from exc
    if response.get("ok") is not True:
        raise RestrictedExecutionError(str(response.get("error"))[:1000])
    return _decode_worker_result(response)
