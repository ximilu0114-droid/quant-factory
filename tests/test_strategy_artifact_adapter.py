from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from cli import backtest
from src.backtest import signals as signals_module
from src.backtest.signals import ClassStrategy, ExprStrategy, FuncStrategy, StrategyExecutionError
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.artifact import StrategyArtifactError, build_strategy_artifact


def _artifact(
    form: str,
    code: str,
    *,
    constraints=None,
    lookback: int = 20,
    rebalance: int = 7,
    selection_count: int = 3,
):
    response = json.dumps(
        {
            "schema_version": 1,
            "form": form,
            "code": code,
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": lookback,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": rebalance,
                "max_holding_sessions": 30,
                "selection_count": selection_count,
                "parameter_constraints": constraints or {},
            },
        }
    )
    return build_strategy_artifact(
        response,
        expected_form=form,
        backend="mock",
        model="fixture",
        prompt="adapter test",
        selection_limit=3,
    )


@pytest.mark.parametrize(
    ("form", "code", "expected_type"),
    [
        ("expr", "Mean($close, 5) / $close - 1", ExprStrategy),
        (
            "func",
            "def factor_func(history):\n    return history['$close'].groupby(level='instrument').pct_change(5)",
            FuncStrategy,
        ),
    ],
)
def test_adapter_uses_frozen_schedule_and_selection(form, code, expected_type) -> None:
    artifact = _artifact(form, code)

    strategy = instantiate_strategy_artifact(artifact)

    assert isinstance(strategy, expected_type)
    assert strategy.rebalance_every_sessions == 7
    assert strategy.top_n == 3
    assert strategy.strategy_artifact is artifact
    assert strategy.strategy_parameters == {}


def test_class_adapter_requires_exact_frozen_constructor_parameters() -> None:
    artifact = _artifact(
        "class",
        """class FrozenStrategy:
    def __init__(self, lookback=5):
        self.lookback = lookback
    def generate_target(self, trade_date, current_holdings, history, cash):
        latest = history['$close'].groupby(level='instrument').tail(1)
        return {str(latest.idxmax()[1]): 1.0}
""",
        constraints={"lookback": {"type": "integer", "minimum": 2, "maximum": 20}},
    )

    with pytest.raises(StrategyArtifactError, match="参数必须"):
        instantiate_strategy_artifact(artifact)
    with pytest.raises(StrategyArtifactError, match="越出边界"):
        instantiate_strategy_artifact(artifact, parameters={"lookback": 21})

    strategy = instantiate_strategy_artifact(artifact, parameters={"lookback": 10})
    assert isinstance(strategy, ClassStrategy)
    assert strategy.constructor_params == {"lookback": 10}
    assert strategy.rebalance_every_sessions == 7
    assert strategy.selection_count == 3


@pytest.mark.parametrize("form", ["expr", "func", "class"])
@pytest.mark.parametrize("entry", ["single", "m6_m7"])
def test_artifact_bounds_runtime_history_without_truncating_rebalance_calendar(
    form: str,
    entry: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = {
        "expr": "$close",
        "func": "def factor_func(history):\n    return history['$close']",
        "class": (
            "class FrozenStrategy:\n"
            "    def __init__(self):\n"
            "        pass\n"
            "    def generate_target(self, trade_date, current_holdings, history, cash):\n"
            "        latest = history['$close']\n"
            "        return {}\n"
        ),
    }[form]
    artifact = _artifact(form, code, lookback=2, rebalance=7)
    if entry == "single":
        strategy = instantiate_strategy_artifact(artifact)
    else:
        from src.optimization.m6 import build_artifact_candidates

        strategy = build_artifact_candidates([artifact])[0].strategy_factory()
    dates = pd.bdate_range("2024-01-02", periods=20)
    index = pd.MultiIndex.from_product(
        [dates, ["000001.SZ", "000002.SZ"]], names=["datetime", "instrument"]
    )
    history = pd.DataFrame({"$close": 10.0, "$volume": 1000.0, "$raw_close": 9.0}, index=index)
    history.attrs["unrestricted_metadata"] = "must not reach generated code"
    observed: list[pd.DataFrame] = []

    def factor_probe(code, history, **kwargs):
        observed.append(history.copy())
        return history["$close"]

    def class_probe(code, class_name, *, history, **kwargs):
        observed.append(history.copy())
        return {}, {}

    monkeypatch.setattr(signals_module, "_eval_qlib_expression", factor_probe)
    monkeypatch.setattr(signals_module, "execute_factor_code", factor_probe)
    monkeypatch.setattr(signals_module, "execute_strategy_code", class_probe)
    decisions = [
        strategy.generate_target(day, {}, history, 1000.0) is not None for day in dates[8:18]
    ]

    assert decisions == [True, False, False, False, False, False, False, True, False, False]
    assert len(observed) == 2
    for frame, position in zip(observed, (8, 15), strict=True):
        assert frame.index.get_level_values("datetime").unique().tolist() == list(
            dates[position - 2 : position + 1]
        )
        assert frame.columns.tolist() == ["$close"]
        assert frame.attrs == {}
    assert history.columns.tolist() == ["$close", "$volume", "$raw_close"]
    assert history.attrs == {"unrestricted_metadata": "must not reach generated code"}


def test_expanding_factor_cannot_change_signal_using_history_outside_declared_lookback() -> None:
    artifact = _artifact(
        "func",
        "def factor_func(history):\n"
        "    return history['$close'].groupby(level='instrument').transform(\n"
        "        lambda values: values.expanding().mean())\n",
        lookback=2,
        selection_count=1,
    )
    dates = pd.bdate_range("2024-01-02", periods=8)
    index = pd.MultiIndex.from_product(
        [dates, ["000001.SZ", "000002.SZ"]], names=["datetime", "instrument"]
    )
    baseline = pd.DataFrame({"$close": [1.0, 2.0] * len(dates)}, index=index)
    perturbed = baseline.copy()
    perturbed.loc[(dates[:5], "000001.SZ"), "$close"] = 1000.0
    targets = [
        instantiate_strategy_artifact(artifact).generate_target(dates[-1], {}, frame, 1000.0)
        for frame in (baseline, perturbed)
    ]

    assert targets == [{"000002.SZ": 1.0}, {"000002.SZ": 1.0}]


def test_artifact_history_includes_current_session_and_declared_prior_lag() -> None:
    strategy = instantiate_strategy_artifact(
        _artifact("expr", "Ref($close, 2)", lookback=2, selection_count=1)
    )
    dates = pd.bdate_range("2024-01-02", periods=3)
    index = pd.MultiIndex.from_product(
        [dates, ["000001.SZ", "000002.SZ"]], names=["datetime", "instrument"]
    )
    history = pd.DataFrame({"$close": [10.0, 20.0, 50.0, 15.0, 30.0, 10.0]}, index=index)

    assert strategy.generate_target(dates[-1], {}, history, 1000.0) == {"000002.SZ": 1.0}


def test_artifact_history_missing_declared_field_blocks_before_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy = instantiate_strategy_artifact(_artifact("expr", "$close"))
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-02"), "000001.SZ")], names=["datetime", "instrument"]
    )
    history = pd.DataFrame({"$volume": [10.0]}, index=index)
    calls = []
    monkeypatch.setattr(
        signals_module,
        "_eval_qlib_expression",
        lambda *args, **kwargs: calls.append("evaluated"),
    )

    with pytest.raises(StrategyExecutionError, match="required_fields"):
        strategy.generate_target(pd.Timestamp("2024-01-02"), {}, history, 1000.0)
    assert calls == []


def test_backtest_cli_resolves_wrapper_artifact_and_rejects_symlink(
    tmp_path: Path,
) -> None:
    artifact = _artifact("expr", "Mean($close, 5) / $close - 1")
    artifact_path = tmp_path / "artifact.json"
    artifact_path.write_text(
        json.dumps({"strategy_artifact": artifact.to_dict()}, sort_keys=True),
        encoding="utf-8",
    )
    args = SimpleNamespace(
        strategy_artifact=str(artifact_path),
        artifact_params_json=None,
        params="",
        strategy=None,
    )

    strategy, name, parameters, parsed = backtest._resolve_strategy(args)

    assert isinstance(strategy, ExprStrategy)
    assert name == f"artifact-{artifact.artifact_hash[:12]}"
    assert parameters == {}
    assert parsed == artifact

    link = tmp_path / "artifact-link.json"
    link.symlink_to(artifact_path)
    args.strategy_artifact = str(link)
    with pytest.raises(SystemExit, match=r"\[BLOCKED\].*无法安全解析"):
        backtest._resolve_strategy(args)
