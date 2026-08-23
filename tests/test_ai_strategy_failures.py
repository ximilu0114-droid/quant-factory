import pandas as pd
import pytest

from src.backtest.signals import (
    ClassStrategy,
    FuncStrategy,
    StrategyExecutionError,
)


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        {"$close": [10.0, 20.0]},
        index=pd.MultiIndex.from_tuples(
            [
                (pd.Timestamp("2024-01-01"), "A"),
                (pd.Timestamp("2024-01-01"), "B"),
            ],
            names=["datetime", "instrument"],
        ),
    )


def test_factor_exception_propagates_instead_of_becoming_empty_target() -> None:
    def broken_factor(history):
        raise ValueError("factor failed")

    strategy = FuncStrategy(broken_factor)

    with pytest.raises(ValueError, match="factor failed"):
        strategy.generate_target(
            pd.Timestamp("2024-01-01"),
            {"A": 100},
            _history(),
            1_000.0,
        )


def test_restricted_factor_exception_is_explicit() -> None:
    strategy = FuncStrategy("""
def factor_func(df):
    raise ValueError("generated factor failed")
""")

    with pytest.raises(StrategyExecutionError, match="generated factor failed"):
        strategy.generate_target(
            pd.Timestamp("2024-01-01"),
            {"A": 100},
            _history(),
            1_000.0,
        )


def test_empty_or_invalid_factor_is_not_treated_as_liquidation() -> None:
    empty = pd.Series(
        dtype=float,
        index=pd.MultiIndex.from_tuples(
            [],
            names=["datetime", "instrument"],
        ),
    )
    strategy = FuncStrategy(lambda history: empty)

    with pytest.raises(StrategyExecutionError, match="主动空仓"):
        strategy.generate_target(
            pd.Timestamp("2024-01-01"),
            {"A": 100},
            _history(),
            1_000.0,
        )


def test_class_exception_propagates_but_explicit_empty_dict_is_preserved() -> None:
    class Broken:
        def generate_target(self, **kwargs):
            raise RuntimeError("class failed")

    class Liquidate:
        def generate_target(self, **kwargs):
            return {}

    with pytest.raises(RuntimeError, match="class failed"):
        ClassStrategy(Broken()).generate_target(
            pd.Timestamp("2024-01-01"),
            {"A": 100},
            _history(),
            1_000.0,
        )

    assert (
        ClassStrategy(Liquidate()).generate_target(
            pd.Timestamp("2024-01-01"),
            {"A": 100},
            _history(),
            1_000.0,
        )
        == {}
    )


def test_generated_class_public_state_persists_across_trading_days() -> None:
    strategy = ClassStrategy(
        """
class StatefulStrategy(Strategy):
    def __init__(self):
        self.calls = 0

    def generate_target(self, trade_date, current_holdings, history, cash):
        self.calls += 1
        return {"A": self.calls / 10.0}
""",
        class_name="StatefulStrategy",
    )

    first = strategy.generate_target(
        pd.Timestamp("2024-01-01"),
        {},
        _history(),
        1_000.0,
    )
    second = strategy.generate_target(
        pd.Timestamp("2024-01-02"),
        {},
        _history(),
        1_000.0,
    )

    assert first == {"A": 0.1}
    assert second == {"A": 0.2}
    assert strategy.state == {"calls": 2}
