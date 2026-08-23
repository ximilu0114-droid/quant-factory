import numpy as np
import pandas as pd
import pytest

from src.backtest.signals import (
    ExprStrategy,
    StrategyExecutionError,
    _eval_qlib_expression,
)
from src.strategy_factory.validator import validate_expr


def _history(periods: int = 4) -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=periods), ["A", "B"]],
        names=["datetime", "instrument"],
    )
    close = np.arange(1, len(index) + 1, dtype=float)
    return pd.DataFrame(
        {
            "$open": close,
            "$high": close,
            "$low": close,
            "$close": close,
            "$volume": close * 100,
        },
        index=index,
    )


def test_qlib_field_expression_is_parsed_and_evaluated() -> None:
    history = _history()

    result = _eval_qlib_expression(
        "($close - Ref($close, 1)) / Ref($close, 1)",
        history,
    )

    assert result.index.names == ["datetime", "instrument"]
    assert result.loc[(pd.Timestamp("2024-01-04"), "A")] == pytest.approx(2 / 5)
    assert result.loc[(pd.Timestamp("2024-01-04"), "B")] == pytest.approx(2 / 6)


def test_expression_supports_whitelisted_cross_section_and_rolling_operators() -> None:
    history = _history()
    strategy = ExprStrategy(
        "Rank($close - Mean($close, 2), 2)",
        top_n=1,
    )

    target = strategy.generate_target(
        trade_date=pd.Timestamp("2024-01-04"),
        current_holdings={},
        history=history,
        cash=1_000_000.0,
    )

    # 两只股票的窗口排名相同，稳定排序选择代码 A。
    assert target == {"A": 1.0}


def test_strategy_declared_rebalance_schedule_can_skip_sessions() -> None:
    history = _history()
    strategy = ExprStrategy("$close", top_n=1, rebalance_every_sessions=2)

    first = strategy.generate_target(
        pd.Timestamp("2024-01-01"),
        {},
        history.loc[(slice(None, "2024-01-01"), slice(None)), :],
        1_000_000.0,
    )
    skipped = strategy.generate_target(
        pd.Timestamp("2024-01-02"),
        {},
        history.loc[(slice(None, "2024-01-02"), slice(None)), :],
        1_000_000.0,
    )
    third = strategy.generate_target(
        pd.Timestamp("2024-01-03"),
        {},
        history.loc[(slice(None, "2024-01-03"), slice(None)), :],
        1_000_000.0,
    )

    assert first is not None
    assert skipped is None
    assert third is not None


@pytest.mark.parametrize(
    "expression",
    [
        '__import__("os").system("touch /tmp/pwned")',
        "$close.__class__",
        'open("/tmp/pwned")',
        "[x for x in (1, 2, 3)]",
        "Unknown($close)",
    ],
)
def test_expression_rejects_non_whitelisted_python(expression: str) -> None:
    result = validate_expr(expression)

    assert not result.ok


def test_negative_ref_window_is_rejected_as_future_data() -> None:
    history = _history()

    with pytest.raises(StrategyExecutionError, match="未来数据"):
        _eval_qlib_expression("Ref($close, -1)", history)


@pytest.mark.parametrize(
    "expression",
    [
        "Ref($close, 1 + 1)",
        "Delta($close, $volume)",
        "Mean($close, Ref($volume, 1))",
        "Corr($close, $volume, 2 * 2)",
        "Rank($close, Mean($volume, 5))",
        "Quantile($close, 5 - 1, 0.5)",
    ],
)
def test_expression_rejects_dynamic_windows(expression: str) -> None:
    result = validate_expr(expression)

    assert not result.ok
    assert "窗口必须是有限整数字面量" in result.error


@pytest.mark.parametrize(
    ("expression", "error"),
    [
        ("Mean($close, 0)", "必须大于 0"),
        ("Rank($close, 1.5)", "必须是整数"),
        ("Quantile($close, 3, -0.1)", "0 到 1"),
        ("Quantile($close, 3, 1.1)", "0 到 1"),
        ("Quantile($close, 3, $volume)", "有限数值字面量"),
        ("Rank($close)", "参数数量"),
        ("Quantile($close, 3)", "参数数量"),
    ],
)
def test_expression_enforces_qlib_operator_contract(
    expression: str,
    error: str,
) -> None:
    result = validate_expr(expression)

    assert not result.ok
    assert error in result.error


def test_rank_matches_qlib_time_series_window_semantics() -> None:
    history = _history(periods=3)
    history.loc[(slice(None), "A"), "$close"] = [3.0, 1.0, 2.0]
    history.loc[(slice(None), "B"), "$close"] = [10.0, 30.0, 20.0]

    result = _eval_qlib_expression("Rank($close, 3)", history)

    expected = pd.Series(
        [1.0, 1.0, 0.5, 1.0, 2 / 3, 2 / 3],
        index=history.index,
        name="signal",
    )
    pd.testing.assert_series_equal(result, expected)


def test_quantile_matches_qlib_window_and_qscore_semantics() -> None:
    history = _history(periods=3)
    history.loc[(slice(None), "A"), "$close"] = [1.0, 3.0, 5.0]
    history.loc[(slice(None), "B"), "$close"] = [2.0, 4.0, 8.0]

    result = _eval_qlib_expression("Quantile($close, 3, 0.25)", history)

    expected = (
        history["$close"]
        .unstack("instrument")
        .rolling(3, min_periods=1)
        .quantile(0.25)
        .stack()
        .rename("signal")
    )
    expected.index.names = ["datetime", "instrument"]
    pd.testing.assert_series_equal(result, expected)


def test_zero_ref_and_delta_match_qlib_first_observation_semantics() -> None:
    history = _history(periods=3)

    ref = _eval_qlib_expression("Ref($close, 0)", history)
    delta = _eval_qlib_expression("Delta($close, 0)", history)

    expected_ref = pd.Series(
        [1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        index=history.index,
        name="signal",
    )
    pd.testing.assert_series_equal(ref, expected_ref)
    pd.testing.assert_series_equal(
        delta,
        (history["$close"] - expected_ref).rename("signal"),
    )


def test_window_operator_results_match_installed_pyqlib() -> None:
    pytest.importorskip("qlib")
    from qlib.data.base import Expression
    from qlib.data.ops import Delta, Mean, Quantile, Rank, Ref

    values = pd.Series(
        [3.0, 1.0, 2.0, 5.0],
        index=pd.date_range("2024-01-01", periods=4, name="datetime"),
    )

    class SyntheticExpression(Expression):
        def load(self, *args, **kwargs):
            return values.copy()

        def _load_internal(self, *args, **kwargs):
            return values.copy()

        def get_longest_back_rolling(self):
            return 0

        def get_extended_window_size(self):
            return 0, 0

    feature = SyntheticExpression()
    history = pd.DataFrame(
        {"$close": values.to_numpy()},
        index=pd.MultiIndex.from_product(
            [values.index, ["A"]],
            names=["datetime", "instrument"],
        ),
    )
    cases = [
        ("Mean($close, 3)", Mean(feature, 3)),
        ("Rank($close, 3)", Rank(feature, 3)),
        ("Quantile($close, 3, 0.25)", Quantile(feature, 3, 0.25)),
        ("Ref($close, 0)", Ref(feature, 0)),
        ("Delta($close, 0)", Delta(feature, 0)),
    ]

    for expression, qlib_operator in cases:
        actual = _eval_qlib_expression(expression, history).xs(
            "A",
            level="instrument",
        )
        expected = qlib_operator._load_internal("A", 0, len(values) - 1)
        pd.testing.assert_series_equal(actual, expected, check_names=False)


@pytest.mark.parametrize(
    "expression",
    [
        "Where(Greater($close, 0), $close, 0)",
        "SignedPower($close, 2)",
        "$close % 2",
        "~Greater($close, 0)",
        "-$close",
    ],
)
def test_expression_rejects_constructs_not_supported_by_native_qlib(
    expression: str,
) -> None:
    assert not validate_expr(expression).ok
