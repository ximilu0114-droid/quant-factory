"""AI 代码迭代的单元测试。

为避开真实回测，用 monkeypatch 替换 _backtest_once / _validate，
并构造一个行为可控的 MockClient。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.experiments import ExperimentRegistry, ExperimentStatus
from src.optimization.code_iter import (
    _build_prompt,
    iterate_strategy,
    save_iter_result,
    summarize,
)

# ============= 假回测结果 =============

_BASE_METRICS = {
    "total_return": 0.10,
    "annual_return": 0.12,
    "max_drawdown": -0.10,
    "sharpe": 1.0,
    "calmar": 1.2,
    "volatility": 0.18,
    "win_rate": 0.55,
    "profit_loss_ratio": 1.1,
    "turnover": 0.5,
    "max_consecutive_loss": 3,
    "beta": 0.9,
    "alpha": 0.02,
    "n_trades": 50,
    "n_days": 180,
}


def _build_fake_backtest(returns_sharpe: float = 1.0):
    """构造一个会修改 sharpe 值的假 _backtest_once。"""

    def fake(**kwargs):
        strategy = kwargs.get("strategy")
        sharpe = returns_sharpe
        if strategy.__class__.__name__ == "FuncStrategy":
            code = getattr(strategy, "code", "") or ""
            sharpe += 0.01 * len(code) / 100
        metrics = dict(_BASE_METRICS, sharpe=sharpe)
        return {"metrics": metrics, "trades": [], "orders": []}

    return fake


# ============= MockClient =============


class _ScriptedClient:
    """按队列返回 LLM 响应；backend/mock 行为可控。"""

    backend = "scripted"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat(self, prompt, system="", temperature=0.7, max_tokens=2048):
        from src.strategy_factory.llm_client import LLMResponse

        if not self._responses:
            raise RuntimeError("no more responses")
        content = self._responses.pop(0)
        self.calls += 1
        return LLMResponse(content=content, backend=self.backend, model="scripted-1")


# ============= 修补：让验证与回测可控 =============

_GOOD_FUNC_CODE = (
    "import pandas as pd\n"
    "import numpy as np\n\n"
    "def factor_func(df):\n"
    "    return (df['$close'] - df['$close'].shift(5)) / df['$close'].shift(5)\n"
)


_BAD_FUNC_CODE = "def factor_func(df):\n    import os\n    return os.listdir('/')"


@pytest.fixture
def patched(monkeypatch):
    from src.optimization import code_iter

    # _make_strategy 走真的，_validate / _backtest_once 走假的
    monkeypatch.setattr(code_iter, "_backtest_once", _build_fake_backtest(1.0))
    monkeypatch.setattr(code_iter, "validate_expr", lambda code: _fake_validate(code, form="expr"))
    monkeypatch.setattr(
        code_iter, "validate_factor_func", lambda code: _fake_validate(code, form="func")
    )
    monkeypatch.setattr(
        code_iter, "validate_full_strategy", lambda code: _fake_validate(code, form="class")
    )
    # MockClient 的 is_available / set_form 不需要但保持兼容
    return code_iter


def _fake_validate(code: str, form: str):
    from src.strategy_factory.validator import ValidationResult

    if "import os" in code or "exec(" in code or "eval(" in code:
        return ValidationResult(ok=False, error="contains_forbidden")
    if "factor_func" in code or code.strip().startswith("import"):
        return ValidationResult(ok=True, parsed=code)
    return ValidationResult(ok=True, parsed=code)


# ============= prompt 测试 =============


def test_build_prompt_contains_key_info():
    prompt = _build_prompt("func", "动量策略", _GOOD_FUNC_CODE, _BASE_METRICS)
    assert "动量策略" in prompt
    assert "form=func" in prompt
    assert "夏普" in prompt
    assert "factor_func" in prompt
    assert _GOOD_FUNC_CODE in prompt


def test_build_prompt_uses_correct_format_hint_per_form():
    expr_p = _build_prompt("expr", "x", "($close - Ref($close, 1))", _BASE_METRICS)
    class_p = _build_prompt("class", "x", "class S:\n    pass", _BASE_METRICS)
    assert "Qlib 算子表达式" in expr_p
    assert "完整 Python 类" in class_p


# ============= iterate_strategy 行为测试 =============


def test_iterate_rejects_empty_initial_code(patched):
    with pytest.raises(ValueError, match="initial_code"):
        iterate_strategy(
            "", "func", user_request="x", pool=["000001.SZ"], start="2024-01-02", end="2024-12-31"
        )


def test_iterate_rejects_zero_rounds(patched):
    with pytest.raises(ValueError, match="n_rounds"):
        iterate_strategy(
            _GOOD_FUNC_CODE,
            "func",
            user_request="x",
            pool=["000001.SZ"],
            start="2024-01-02",
            end="2024-12-31",
            n_rounds=0,
        )


def test_iterate_rejects_bad_criterion(patched):
    with pytest.raises(ValueError, match="accept_criterion"):
        iterate_strategy(
            _GOOD_FUNC_CODE,
            "func",
            user_request="x",
            pool=["000001.SZ"],
            start="2024-01-02",
            end="2024-12-31",
            accept_criterion="bogus",
        )


def test_iterate_stops_on_identical_code(patched):
    """LLM 返回与初版完全相同的代码：第 1 轮拒绝并立即停止。"""
    client = _ScriptedClient([_GOOD_FUNC_CODE])
    res = iterate_strategy(
        _GOOD_FUNC_CODE,
        "func",
        user_request="改进动量",
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        n_rounds=3,
        backend="mock",
        client=client,
    )
    assert res.n_rounds == 1
    assert res.rounds[0].accepted is False
    assert "llm_returned_identical_code" in res.rounds[0].validation_error
    assert res.final_code == _GOOD_FUNC_CODE


def test_iterate_records_validation_error(patched):
    """LLM 返回非法代码：记录 validation_error，不抛给上层。"""
    client = _ScriptedClient([_BAD_FUNC_CODE, _GOOD_FUNC_CODE])
    res = iterate_strategy(
        _GOOD_FUNC_CODE,
        "func",
        user_request="x",
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        n_rounds=3,
        backend="mock",
        client=client,
    )
    # 第一次：非法代码 → validation_error, 不被采纳
    # 第二次：与上一版（仍是 GOOD_FUNC_CODE）相同 → 立即停止
    assert res.n_rounds == 2
    assert res.rounds[0].validation_error == "contains_forbidden"
    assert res.rounds[1].validation_error == "llm_returned_identical_code"


def test_iterate_accepts_better_code(patched):
    """LLM 返回新代码、回测指标更好 → accepted=True，current 切换到新代码。"""
    # 让 _backtest_once 总是给基础 sharpe=1.0，但当 strategy.code 包含 "shift(3)"
    # 时给一个 sharpe=2.0（更好的版本）
    from src.optimization import code_iter

    def better_backtest(**kwargs):
        strategy = kwargs.get("strategy")
        sharpe = 1.0
        code = getattr(strategy, "code", "") or ""
        if "shift(3)" in code:
            sharpe = 2.0
        return {"metrics": dict(_BASE_METRICS, sharpe=sharpe), "trades": [], "orders": []}

    code_iter._backtest_once = better_backtest
    better_code = (
        "import pandas as pd\n"
        "import numpy as np\n\n"
        "def factor_func(df):\n"
        "    return (df['$close'] - df['$close'].shift(3)) / df['$close'].shift(3)\n"
    )
    client = _ScriptedClient([better_code])
    res = iterate_strategy(
        _GOOD_FUNC_CODE,
        "func",
        user_request="x",
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        n_rounds=1,
        backend="mock",
        client=client,
    )
    assert res.n_rounds == 1
    assert res.rounds[0].accepted is True
    assert res.final_code.strip() == better_code.strip()
    assert res.final_value > res.initial_value


def test_iterate_registry_counts_baseline_and_failed_candidate(
    patched,
    tmp_path,
):
    registry = ExperimentRegistry(tmp_path / "experiments.sqlite3")
    client = _ScriptedClient([_BAD_FUNC_CODE])

    result = iterate_strategy(
        _GOOD_FUNC_CODE,
        "func",
        user_request="x",
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        n_rounds=1,
        client=client,
        experiment_registry=registry,
        experiment_context={"run_id": "test", "snapshot_id": "sealed-1"},
    )

    assert result.family_id is not None
    attempts = registry.attempts(result.family_id)
    assert [event.status for event in attempts] == [
        ExperimentStatus.STARTED,
        ExperimentStatus.SUCCESS,
        ExperimentStatus.STARTED,
        ExperimentStatus.VALIDATION_ERROR,
    ]
    assert attempts[3].payload["raw_response"] == _BAD_FUNC_CODE
    assert attempts[3].payload["prompt"]


def test_iterate_forwards_same_point_in_time_universe_to_baseline_and_candidate(
    patched, monkeypatch
):
    from src.optimization import code_iter

    sentinel = object()
    observed = []

    def capturing_backtest(**kwargs):
        observed.append(kwargs["point_in_time_universe"])
        return {"metrics": dict(_BASE_METRICS), "trades": [], "orders": []}

    monkeypatch.setattr(code_iter, "_backtest_once", capturing_backtest)
    candidate = _GOOD_FUNC_CODE.replace("shift(5)", "shift(3)")
    client = _ScriptedClient([candidate])

    iterate_strategy(
        _GOOD_FUNC_CODE,
        "func",
        user_request="x",
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        n_rounds=1,
        client=client,
        point_in_time_universe=sentinel,
    )

    assert observed == [sentinel, sentinel]


def test_iterate_keeps_current_when_not_improved(patched):
    """新代码回测指标差（min_improvement=0.5），保留原代码。"""
    from src.optimization import code_iter

    def same_backtest(**kwargs):
        return {"metrics": dict(_BASE_METRICS, sharpe=1.0), "trades": [], "orders": []}

    code_iter._backtest_once = same_backtest
    slightly_better = (
        "import pandas as pd\n"
        "import numpy as np\n\n"
        "def factor_func(df):\n"
        "    return (df['$close'] - df['$close'].shift(7)) / df['$close'].shift(7)\n"
    )
    client = _ScriptedClient([slightly_better])
    res = iterate_strategy(
        _GOOD_FUNC_CODE,
        "func",
        user_request="x",
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        n_rounds=1,
        backend="mock",
        client=client,
        accept_criterion="sharpe",
        min_improvement=0.5,
    )
    assert res.rounds[0].accepted is False
    assert res.rounds[0].improvement == 0.0
    assert res.final_code == _GOOD_FUNC_CODE  # 保持原版


# ============= 保存与汇总 =============


def test_save_iter_result(tmp_path, patched):
    client = _ScriptedClient([_GOOD_FUNC_CODE])
    res = iterate_strategy(
        _GOOD_FUNC_CODE,
        "func",
        user_request="x",
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        n_rounds=1,
        backend="mock",
        client=client,
    )
    out = tmp_path / "iter.json"
    save_iter_result(res, out)
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["form"] == "func"
    assert payload["accept_criterion"] == "sharpe"
    assert payload["n_rounds"] == 1
    assert "rounds" in payload


def test_summarize_mentions_rounds(patched):
    client = _ScriptedClient([_BAD_FUNC_CODE])
    res = iterate_strategy(
        _GOOD_FUNC_CODE,
        "func",
        user_request="x",
        pool=["000001.SZ"],
        start="2024-01-02",
        end="2024-12-31",
        n_rounds=2,
        backend="mock",
        client=client,
    )
    text = summarize(res)
    assert "form: func" in text
    assert "接受标准: sharpe" in text
    assert "轮数:" in text
    assert "轮 1" in text
