from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from src.strategy_factory.artifact import (
    StrategyArtifactError,
    build_strategy_artifact,
    strategy_artifact_from_dict,
    validate_strategy_parameters,
)
from src.strategy_factory.generator import generate_strategy, save_strategy_artifact


def _response(**contract_overrides) -> str:
    contract = {
        "required_fields": ["$close"],
        "max_signal_lookback_sessions": 20,
        "signal_time": "close",
        "execution_time": "next_open",
        "rebalance_every_sessions": 5,
        "max_holding_sessions": None,
        "selection_count": 3,
        "parameter_constraints": {},
    }
    contract.update(contract_overrides)
    return json.dumps(
        {
            "schema_version": 1,
            "form": "func",
            "code": (
                "import pandas as pd\n\n"
                "def factor_func(df):\n"
                "    return df['$close'].groupby(level='instrument').pct_change(periods=20).fillna(0)\n"
            ),
            "contract": contract,
        },
        sort_keys=True,
    )


def _class_response(*, constraints: dict[str, object], max_lookback: int = 20) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "form": "class",
            "code": (
                "class ParameterStrategy(Strategy):\n"
                "    def __init__(self, lookback=20, top_n=3):\n"
                "        self.lookback = lookback\n"
                "        self.top_n = top_n\n"
                "    def generate_target(self, trade_date, current_holdings, history, cash):\n"
                "        close = history['$close'].unstack(level='instrument')\n"
                "        score = close.iloc[-1] / close.iloc[-1 - self.lookback]\n"
                "        picked = score.nlargest(self.top_n)\n"
                "        return {str(code): 1.0 / len(picked) for code in picked.index}\n"
            ),
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": max_lookback,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 5,
                "max_holding_sessions": None,
                "selection_count": 3,
                "parameter_constraints": constraints,
            },
        },
        sort_keys=True,
    )


def test_frozen_response_builds_same_artifact_identity() -> None:
    kwargs = {
        "expected_form": "func",
        "backend": "minimax",
        "model": "MiniMax-M3",
        "prompt": "frozen prompt",
        "selection_limit": 5,
    }

    first = build_strategy_artifact(_response(), **kwargs)
    second = build_strategy_artifact(_response(), **kwargs)

    assert first.artifact_hash == second.artifact_hash
    assert first.contract.rebalance_every_sessions == 5
    assert first.contract.max_holding_sessions is None
    assert first.credibility == "EXPERIMENTAL"


def test_minimax_generation_reserves_budget_for_reasoning_and_final_artifact():
    from src.strategy_factory.llm_client import LLMResponse

    calls = []

    class Client:
        backend = "minimax"
        model = "fixture"

        def chat(self, prompt, **kwargs):
            calls.append(kwargs)
            return LLMResponse(content=_response(), backend=self.backend, model=self.model)

    result = generate_strategy("简单动量", form="func", client=Client())
    assert result.validation.ok
    assert calls[0]["max_tokens"] == 8192


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"required_fields": []}, "required_fields"),
        ({"max_signal_lookback_sessions": 10}, "回看窗口"),
        ({"selection_count": 6}, "显式上限"),
        ({"rebalance_every_sessions": 0}, "正整数"),
        ({"signal_time": "open"}, "close 信号"),
    ],
)
def test_artifact_rejects_missing_or_false_strategy_contract(overrides, match) -> None:
    with pytest.raises(StrategyArtifactError, match=match):
        build_strategy_artifact(
            _response(**overrides),
            expected_form="func",
            backend="minimax",
            model="MiniMax-M3",
            prompt="prompt",
            selection_limit=5,
        )


def test_mock_generation_is_permanently_demo_and_contract_drives_adapter() -> None:
    result = generate_strategy("20日动量", form="func", backend="mock", top_n=4)

    assert result.validation.ok, result.error
    assert result.artifact is not None
    assert result.artifact.credibility == "DEMO"
    assert result.artifact.contract.selection_count == 4
    assert result.strategy.top_n == 4


def test_class_parameter_constraints_match_constructor_and_runtime_roles() -> None:
    valid = {
        "lookback": {"type": "integer", "minimum": 2, "maximum": 20},
        "top_n": {"type": "integer", "minimum": 1, "maximum": 3},
    }
    artifact = build_strategy_artifact(
        _class_response(constraints=valid),
        expected_form="class",
        backend="minimax",
        model="MiniMax-M3",
        prompt="prompt",
        selection_limit=5,
    )

    assert set(artifact.contract.parameter_constraints) == {"lookback", "top_n"}
    assert validate_strategy_parameters(artifact, {"lookback": 10, "top_n": 2}) == {
        "lookback": 10,
        "top_n": 2,
    }
    with pytest.raises(StrategyArtifactError, match="精确一致"):
        validate_strategy_parameters(artifact, {"lookback": 10})
    with pytest.raises(StrategyArtifactError, match="越出边界"):
        validate_strategy_parameters(artifact, {"lookback": 21, "top_n": 2})

    with pytest.raises(StrategyArtifactError, match="__init__ 参数精确一致"):
        build_strategy_artifact(
            _class_response(constraints={"lookback": valid["lookback"]}),
            expected_form="class",
            backend="minimax",
            model="MiniMax-M3",
            prompt="prompt",
            selection_limit=5,
        )

    invalid_lookback = {**valid, "lookback": {**valid["lookback"], "maximum": 21}}
    with pytest.raises(StrategyArtifactError, match="max_signal_lookback_sessions"):
        build_strategy_artifact(
            _class_response(constraints=invalid_lookback),
            expected_form="class",
            backend="minimax",
            model="MiniMax-M3",
            prompt="prompt",
            selection_limit=5,
        )

    invalid_selection = {**valid, "top_n": {**valid["top_n"], "maximum": 4}}
    with pytest.raises(StrategyArtifactError, match="selection_count"):
        build_strategy_artifact(
            _class_response(constraints=invalid_selection),
            expected_form="class",
            backend="minimax",
            model="MiniMax-M3",
            prompt="prompt",
            selection_limit=5,
        )


def test_strategy_artifact_persistence_is_idempotent_and_contains_no_raw_response(
    tmp_path,
) -> None:
    result = generate_strategy("20日动量", form="func", backend="mock", top_n=4)

    first = save_strategy_artifact(result, tmp_path / "artifacts")
    second = save_strategy_artifact(result, tmp_path / "artifacts")
    payload = json.loads((first / "strategy_artifact.json").read_text(encoding="utf-8"))

    assert first == second
    assert payload["strategy_artifact"]["artifact_hash"] == result.artifact.artifact_hash
    assert (
        payload["generation"]["user_request_hash"]
        == hashlib.sha256(result.user_request.encode("utf-8")).hexdigest()
    )
    assert "user_request" not in payload["generation"]
    assert "raw" not in json.dumps(payload).lower()
    restored = strategy_artifact_from_dict(payload["strategy_artifact"])
    assert restored == result.artifact

    payload["strategy_artifact"]["code"] += "\n# tampered"
    with pytest.raises(StrategyArtifactError, match="artifact_hash"):
        strategy_artifact_from_dict(payload["strategy_artifact"])


def test_generation_prompt_never_injects_environment_oos_context(monkeypatch) -> None:
    marker = "locked-oos-secret-metric-and-path"
    monkeypatch.setenv("LOCKED_OOS_RESULT", marker)
    captured: dict[str, str] = {}

    class FakeClient:
        backend = "fake"
        model = "fake-1"

        def chat(self, prompt, **kwargs):
            captured["prompt"] = prompt
            return SimpleNamespace(content=_response(), model=self.model)

    result = generate_strategy("20日动量", form="func", client=FakeClient())

    assert result.validation.ok, result.error
    assert marker not in captured["prompt"]


def test_generation_retries_once_with_validation_feedback() -> None:
    calls: list[dict[str, object]] = []
    responses = iter(["not-json", _response()])

    class RepairingClient:
        backend = "openai"
        model = "gpt-test"

        def chat(self, prompt, **kwargs):
            calls.append({"prompt": prompt, **kwargs})
            return SimpleNamespace(content=next(responses), model=self.model)

    result = generate_strategy(
        "20日动量",
        form="func",
        top_n=5,
        client=RepairingClient(),
    )

    assert result.validation.ok, result.error
    assert result.attempts == 2
    assert len(calls) == 2
    assert calls[0]["json_mode"] is True
    assert calls[1]["json_mode"] is True
    assert "上一次响应未通过 StrategyArtifact 校验" in str(calls[1]["prompt"])
    assert "not-json" not in str(calls[1]["prompt"])
