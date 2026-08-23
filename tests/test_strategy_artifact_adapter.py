from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cli import backtest
from src.backtest.signals import ClassStrategy, ExprStrategy, FuncStrategy
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.artifact import StrategyArtifactError, build_strategy_artifact


def _artifact(form: str, code: str, *, constraints=None):
    response = json.dumps(
        {
            "schema_version": 1,
            "form": form,
            "code": code,
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": 20,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 7,
                "max_holding_sessions": 30,
                "selection_count": 3,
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
