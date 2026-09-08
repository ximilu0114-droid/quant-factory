"""Real OS denial probes, with synthetic data and explicit test-only limits."""

from __future__ import annotations

import json
import socket
import sys
from dataclasses import replace

import pandas as pd
import pytest

from src.strategy_factory import strict_runtime as runtime
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.strict_runtime import StrictRuntimeError, StrictRuntimePolicy
from src.strategy_factory.validator import RestrictedExecutionError, execute_factor_code
from tests.test_strategy_artifact_adapter import _artifact

MAC = pytest.mark.skipif(sys.platform != "darwin", reason="strict backend requires macOS Seatbelt")


@pytest.fixture
def policy():
    # Test fixture values are not suggested owner thresholds or production defaults.
    return StrictRuntimePolicy(15, 10, 1024**3, 1_000_000, 1_000_000, 64, 0)


@pytest.fixture
def history():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-02", periods=4), ["000001.SZ"]],
        names=["datetime", "instrument"],
    )
    return pd.DataFrame({"$close": [1.0, 2.0, 3.0, 4.0]}, index=index)


def test_dependency_path_outside_runtime_roots_blocks_before_launch(tmp_path, policy, monkeypatch):
    monkeypatch.setattr(runtime.sysconfig, "get_path", lambda *args, **kwargs: str(tmp_path))
    with pytest.raises(StrictRuntimeError, match="dependency path falls outside"):
        runtime._bootstrap("raise AssertionError('must not run')", policy)


@MAC
def test_real_os_denies_external_files_network_processes_and_environment(
    tmp_path, policy, monkeypatch
):
    marker = tmp_path / "private-marker.txt"
    marker.write_text("SYNTHETIC_OUTSIDE_ROOT", encoding="utf-8")
    alias_dir = tmp_path / "runtime"
    alias_dir.mkdir()
    # Resolve-based confinement must also deny a symlink inside the worker root.
    (alias_dir / "indirect").symlink_to(marker)
    monkeypatch.setenv("QUANTFACTORY_SYNTHETIC_SECRET", "must-not-inherit")
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        source = f"""
import json, os, socket, subprocess, sys
result = {{}}
for name, path in {{"external_file": {str(marker)!r}, "symlink": "indirect"}}.items():
    try:
        open(path, "rb").read()
    except PermissionError:
        result[name] = "denied"
    else:
        result[name] = "ALLOWED"
try:
    open({str(marker)!r}, "w").write("MUTATED")
except PermissionError:
    result["external_write"] = "denied"
try:
    socket.create_connection(("127.0.0.1", {port}), timeout=1)
except PermissionError:
    result["network"] = "denied"
try:
    subprocess.run([sys.executable, "-I", "-S", "-c", "print(1)"], check=True)
except PermissionError:
    result["process"] = "denied"
result["environment"] = os.environ.get("QUANTFACTORY_SYNTHETIC_SECRET")
result["site_loaded"] = "site" in sys.modules
print(json.dumps(result))
"""
        result = runtime.run_strict_child(alias_dir, source, input_bytes=None, policy=policy)
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(result.stdout) == {
        "external_file": "denied",
        "symlink": "denied",
        "external_write": "denied",
        "network": "denied",
        "process": "denied",
        "environment": None,
        "site_loaded": False,
    }
    assert marker.read_text(encoding="utf-8") == "SYNTHETIC_OUTSIDE_ROOT"


@MAC
def test_strict_factor_runs_with_real_numeric_dependencies(history, policy, monkeypatch):
    from src.strategy_factory import validator

    def no_fallback(*args, **kwargs):
        raise AssertionError("strict path used the legacy child")

    monkeypatch.setattr(validator, "_run_child", no_fallback)
    result = execute_factor_code(
        "def factor_func(history):\n    return history['$close'] * 2",
        history,
        strict_runtime_policy=policy,
    )
    pd.testing.assert_series_equal(result, history["$close"] * 2)


@MAC
@pytest.mark.parametrize("form", ["expr", "func", "class"])
def test_strict_artifact_adapter_executes_all_three_forms(form, history, policy, monkeypatch):
    from src.strategy_factory import adapter

    def no_sample_execution(*args, **kwargs):
        raise AssertionError("strict instantiation executed a legacy sample worker")

    monkeypatch.setattr(adapter, "validate_factor_func", no_sample_execution)
    monkeypatch.setattr(adapter, "validate_full_strategy", no_sample_execution)
    code = {
        "expr": "$close",
        "func": "def factor_func(history):\n    return history['$close']",
        "class": "class FrozenStrategy:\n"
        "    def __init__(self):\n        self.weight = 1.0\n"
        "    def generate_target(self, trade_date, current_holdings, history, cash):\n"
        "        prices = history['$close']\n"
        "        return {'000001.SZ': self.weight}\n",
    }[form]
    strategy = instantiate_strategy_artifact(
        _artifact(form, code, lookback=1, rebalance=1, selection_count=1),
        strict_runtime_policy=policy,
        state_contract="STATELESS_VERIFIED",
    )
    for day in history.index.get_level_values("datetime").unique()[2:]:
        assert strategy.generate_target(day, {}, history, 1000.0) == {"000001.SZ": 1.0}


@MAC
def test_strict_stateful_class_is_rejected_without_erasing_its_semantics(history, policy):
    from src.backtest.signals import StrategyExecutionError

    code = (
        "class FrozenStrategy:\n"
        "    def __init__(self):\n        self.memory = []\n"
        "    def generate_target(self, trade_date, current_holdings, history, cash):\n"
        "        prices = history['$close']\n"
        "        self.memory.append(cash)\n        return {}\n"
    )
    strategy = instantiate_strategy_artifact(
        _artifact("class", code), strict_runtime_policy=policy, state_contract="STATELESS_VERIFIED"
    )
    with pytest.raises(StrategyExecutionError, match="mutated persistent state"):
        strategy.generate_target(pd.Timestamp("2024-01-05"), {}, history, 1000.0)


@MAC
def test_class_level_mutable_memory_cannot_be_silently_reset_each_decision(history, policy):
    from src.backtest.signals import StrategyExecutionError

    code = (
        "class FrozenStrategy:\n"
        "    memory = []\n"
        "    def __init__(self):\n        pass\n"
        "    def generate_target(self, trade_date, current_holdings, history, cash):\n"
        "        prices = history['$close']\n"
        "        self.memory.append(cash)\n"
        "        return {'000001.SZ': len(self.memory) / 10}\n"
    )
    strategy = instantiate_strategy_artifact(
        _artifact("class", code), strict_runtime_policy=policy, state_contract="STATELESS_VERIFIED"
    )
    with pytest.raises(StrategyExecutionError, match="persistent class/function/module state"):
        strategy.generate_target(pd.Timestamp("2024-01-05"), {}, history, 1000.0)


def test_strict_expression_cannot_bypass_unsupported_os(history, policy, monkeypatch):
    from src.backtest.signals import StrategyExecutionError

    monkeypatch.setattr(runtime.sys, "platform", "unsupported-test-os")
    strategy = instantiate_strategy_artifact(
        _artifact("expr", "$close"),
        strict_runtime_policy=policy,
        state_contract="STATELESS_VERIFIED",
    )
    with pytest.raises(StrategyExecutionError, match="unavailable"):
        strategy.generate_target(pd.Timestamp("2024-01-05"), {}, history, 1000.0)


@MAC
def test_strict_factor_checks_module_level_memory(history, policy):
    source = (
        "memory = []\n"
        "def factor_func(history):\n"
        "    memory.append(1)\n"
        "    return history['$close'] * len(memory)\n"
    )
    with pytest.raises(RestrictedExecutionError, match="persistent class/function/module state"):
        execute_factor_code(source, history, strict_runtime_policy=policy)


@MAC
def test_strict_state_validation_accepts_guarded_numeric_imports(history, policy):
    result = execute_factor_code(
        "from numpy import mean\n"
        "def factor_func(history):\n"
        "    return history['$close'] / mean(history['$close'])\n",
        history,
        strict_runtime_policy=policy,
    )
    pd.testing.assert_series_equal(result, history["$close"] / history["$close"].mean())


@MAC
@pytest.mark.parametrize(
    ("source", "changes", "message"),
    [
        ("while True: pass", {"wall_seconds": 0.5}, "wall-clock"),
        ("print('X' * 100000)", {"output_bytes": 1024}, "output limit"),
        ("import time; x=bytearray(50000000); time.sleep(5)", {"memory_bytes": 20000000}, "memory"),
    ],
)
def test_strict_resource_breaches_kill_worker(tmp_path, policy, source, changes, message):
    with pytest.raises(StrictRuntimeError, match=message):
        runtime.run_strict_child(
            tmp_path, source, input_bytes=None, policy=replace(policy, **changes)
        )


def test_unsupported_os_cannot_fall_back_to_plain_python(tmp_path, policy, monkeypatch):
    monkeypatch.setattr(runtime.sys, "platform", "unsupported-test-os")
    with pytest.raises(StrictRuntimeError, match="unavailable"):
        runtime.run_strict_child(tmp_path, "print(1)", input_bytes=None, policy=policy)


def test_os_setup_denial_propagates_without_retry(history, policy, monkeypatch):
    calls = []

    def denied(*args, **kwargs):
        calls.append("strict")
        raise StrictRuntimeError("sandbox_apply: Operation not permitted")

    monkeypatch.setattr(runtime, "run_strict_child", denied)
    with pytest.raises(RestrictedExecutionError, match="Operation not permitted"):
        execute_factor_code(
            "def factor_func(history):\n    return history['$close']",
            history,
            strict_runtime_policy=policy,
        )
    assert calls == ["strict"]


@pytest.mark.parametrize("name", list(StrictRuntimePolicy.__dataclass_fields__))
@pytest.mark.parametrize("value", [None, True, 0, -1, float("nan"), float("inf")])
def test_policy_rejects_implicit_or_invalid_resource_limits(policy, name, value):
    if name == "hash_seed" and type(value) is int and value == 0:
        assert replace(policy, hash_seed=0).hash_seed == 0
        return
    with pytest.raises(StrictRuntimeError):
        replace(policy, **{name: value})


@MAC
def test_signed_hash_seed_is_repeatable_and_ambient_python_settings_are_ignored(
    tmp_path, policy, monkeypatch
):
    monkeypatch.setenv("PYTHONHASHSEED", "random")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "untrusted-python-path"))
    outputs = []
    for seed in (42, 42, 43):
        completed = runtime.run_strict_child(
            tmp_path,
            "import json, sys; print(json.dumps([hash('synthetic-replay'), sys.path]))",
            input_bytes=None,
            policy=replace(policy, hash_seed=seed),
        )
        assert completed.returncode == 0, completed.stderr
        hashed, paths = json.loads(completed.stdout)
        assert "" not in paths and str(tmp_path) not in paths
        assert str(tmp_path / "untrusted-python-path") not in paths
        outputs.append(hashed)
    assert outputs[0] == outputs[1]
    assert outputs[0] != outputs[2]
