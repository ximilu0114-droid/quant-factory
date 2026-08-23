import builtins
import json
import subprocess
import sys
import venv
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.backtest.signals import ClassStrategy, StrategyExecutionError
from src.strategy_factory import validator as validator_module
from src.strategy_factory.generator import generate_strategy
from src.strategy_factory.validator import (
    ast_check,
    sandbox_run,
    validate_factor_func,
    validate_full_strategy,
)


def test_import_alias_cannot_bypass_file_io_block() -> None:
    code = """
from builtins import open as allowed_alias

def factor_func(df):
    allowed_alias(".env")
    return df["$close"]
"""

    result = validate_factor_func(code)

    assert not result.ok
    assert any("builtins" in issue for issue in result.issues)


def test_pandas_file_reader_is_not_an_allowed_callback() -> None:
    code = """
import pandas as pd

def factor_func(df):
    return df["$close"].map(pd.read_pickle)
"""

    result = ast_check(code, allow_strategy_class=False)

    assert not result.ok
    assert any("read_pickle" in issue for issue in result.issues)


def test_user_function_name_cannot_unlock_same_named_object_method(
    tmp_path,
) -> None:
    escaped_file = tmp_path / "escaped.csv"
    code = f"""
import pandas as pd

def to_csv(value):
    return value

def factor_func(df):
    pd.DataFrame({{"value": [1]}}).to_csv({str(escaped_file)!r})
    return df["$close"]
"""

    result = validate_factor_func(code)

    assert not result.ok
    assert any("to_csv" in issue for issue in result.issues)
    assert not escaped_file.exists()


def test_class_method_name_cannot_unlock_method_on_another_object(
    tmp_path,
) -> None:
    escaped_file = tmp_path / "escaped-from-class.csv"
    code = f"""
import pandas as pd

class UnsafeStrategy(Strategy):
    def __init__(self):
        self.weight = 1.0

    def to_csv(self, value):
        return value

    def generate_target(self, trade_date, current_holdings, history, cash):
        pd.DataFrame({{"value": [1]}}).to_csv({str(escaped_file)!r})
        return {{}}
"""

    result = validate_full_strategy(code)

    assert not result.ok
    assert any("to_csv" in issue for issue in result.issues)
    assert not escaped_file.exists()


def test_user_helpers_remain_limited_to_bare_or_own_self_calls() -> None:
    factor_code = """
def normalize(value):
    return value / value.abs().max()

def factor_func(df):
    return normalize(df["$close"])
"""
    strategy_code = """
class SafeStrategy(Strategy):
    def __init__(self):
        self.weight = 1.0

    def select(self, history):
        return str(history.index.get_level_values("instrument")[0])

    def generate_target(self, trade_date, current_holdings, history, cash):
        return {self.select(history): self.weight}
"""

    factor_result = validate_factor_func(factor_code)
    strategy_result = validate_full_strategy(strategy_code)

    assert factor_result.ok, factor_result.error or factor_result.issues
    assert strategy_result.ok, strategy_result.error or strategy_result.issues


def test_sandbox_success_marker_cannot_be_forged() -> None:
    result = sandbox_run(
        'print("SANDBOX_OK")',
        test_call='raise RuntimeError("validation must fail")',
    )

    assert not result.ok


@pytest.mark.parametrize(
    ("test_setup", "test_call"),
    [
        ("import os", "assert True"),
        ("from builtins import open as reader", 'reader(".env")'),
        ("", 'open(".env")'),
    ],
)
def test_sandbox_applies_same_policy_to_setup_and_call(
    test_setup: str,
    test_call: str,
) -> None:
    result = sandbox_run(
        "value = 1",
        test_setup=test_setup,
        test_call=test_call,
    )

    assert not result.ok


def test_sandbox_compatibility_path_allows_safe_numeric_setup() -> None:
    result = sandbox_run(
        "values = np.array([1.0, 2.0])",
        test_setup="import numpy as np",
        test_call="assert values.sum() == 3.0",
    )

    assert result.ok, result.error or result.issues


def test_sandbox_times_out_infinite_loop() -> None:
    result = sandbox_run("while True:\n    pass", timeout=1)

    assert not result.ok
    assert "超时" in result.error


@pytest.mark.skipif(
    sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(),
    reason="macOS Seatbelt regression",
)
def test_sandbox_can_launch_clean_venv_interpreter_below_home(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    isolated = tmp_path / "isolated-venv"
    venv.EnvBuilder(with_pip=False, symlinks=False).create(isolated)
    python = isolated / "bin/python"
    assert not python.is_symlink()
    worker = tmp_path / "worker"
    worker.mkdir()

    monkeypatch.setattr(validator_module.sys, "executable", str(python))
    monkeypatch.setattr(validator_module.sys, "prefix", str(isolated))
    command = validator_module._sandbox_command(worker, "print('CLEAN_VENV_OK')")
    assert command[0] == "/usr/bin/sandbox-exec"
    completed = subprocess.run(
        command,
        check=False,
        cwd=worker,
        env=validator_module._child_environment(),
        capture_output=True,
        timeout=10,
    )

    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    assert completed.stdout.strip() == b"CLEAN_VENV_OK"
    profile = validator_module._sandbox_profile(worker)
    assert f'(subpath "{Path.home()}")' in profile
    assert f'(require-not (subpath "{isolated.resolve()}"))' in profile


@pytest.mark.parametrize(
    "code",
    [
        "import socket\n\ndef factor_func(df):\n    return df['$close']",
        "def factor_func(df):\n    return df['$close'].shift(-1)",
        "def factor_func(df):\n    return df['$close'].fillna(method='bfill')",
        "def factor_func(df):\n    return df['$close'].interpolate()",
    ],
)
def test_generated_factor_rejects_network_and_future_lookahead(code: str) -> None:
    result = validate_factor_func(code)

    assert not result.ok


def test_strategy_base_is_injected_before_generated_class_definition() -> None:
    code = """
import pandas as pd

class SafeStrategy(Strategy):
    def __init__(self, top_n=1):
        self.top_n = top_n

    def generate_target(self, trade_date, current_holdings, history, cash):
        close = history["$close"].unstack(level="instrument")
        selected = close.iloc[-1].dropna().nlargest(self.top_n)
        return {str(code): 1.0 / len(selected) for code in selected.index}
"""

    result = validate_full_strategy(code)

    assert result.ok, result.error or result.issues
    assert result.parsed == "SafeStrategy"


def test_generator_never_executes_generated_class_in_main_process(
    monkeypatch,
) -> None:
    code = """
class SafeStrategy(Strategy):
    def __init__(self):
        self.weight = 1.0

    def generate_target(self, trade_date, current_holdings, history, cash):
        _ = history["$close"]
        instruments = history.index.get_level_values("instrument").unique()
        return {str(instruments[0]): self.weight}
"""

    response = json.dumps(
        {
            "schema_version": 1,
            "form": "class",
            "code": code,
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": 1,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 1,
                "max_holding_sessions": None,
                "selection_count": 1,
                "parameter_constraints": {},
            },
        }
    )

    class FakeClient:
        backend = "fake"
        model = "fake-1"

        def chat(self, *args, **kwargs):
            return SimpleNamespace(content=response, model=self.model)

    def forbidden_main_exec(*args, **kwargs):
        raise AssertionError("generated code was exec'd in the main process")

    monkeypatch.setattr(builtins, "exec", forbidden_main_exec)
    generated = generate_strategy(
        "安全测试",
        form="class",
        client=FakeClient(),
    )

    assert generated.validation.ok, generated.error
    assert generated.artifact is not None
    history = pd.DataFrame(
        {"$close": [10.0]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-01"), "A")],
            names=["datetime", "instrument"],
        ),
    )
    assert generated.strategy.generate_target(
        pd.Timestamp("2024-01-01"),
        {},
        history,
        1_000_000.0,
    ) == {"A": 1.0}


def test_generated_class_cannot_exceed_declared_selection_count() -> None:
    class TooMany:
        def generate_target(self, **kwargs):
            return {"A": 0.5, "B": 0.5}

    strategy = ClassStrategy(TooMany(), selection_count=1)

    with pytest.raises(StrategyExecutionError, match="selection_count"):
        strategy.generate_target(pd.Timestamp("2024-01-01"), {}, pd.DataFrame(), 1_000.0)


def test_generated_class_uses_explicit_validated_constructor_parameters() -> None:
    code = """
class ParameterStrategy(Strategy):
    def __init__(self, weight=0.1):
        self.weight = weight

    def generate_target(self, trade_date, current_holdings, history, cash):
        instrument = str(history.index.get_level_values("instrument")[0])
        return {instrument: self.weight}
"""
    history = pd.DataFrame(
        {"$close": [10.0]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-01"), "A")],
            names=["datetime", "instrument"],
        ),
    )
    strategy = ClassStrategy(
        code,
        constructor_params={"weight": 0.4},
        selection_count=1,
    )

    assert strategy.generate_target(pd.Timestamp("2024-01-01"), {}, history, 1_000.0) == {"A": 0.4}

    invalid = ClassStrategy(code, constructor_params={"_secret": "bad"})
    with pytest.raises(StrategyExecutionError, match="构造参数名"):
        invalid.generate_target(pd.Timestamp("2024-01-01"), {}, history, 1_000.0)
