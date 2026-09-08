from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.backtest.a_share_rules import MarketDataState
from src.backtest.corporate_action_events import (
    CorporateActionInstructionError,
    ExplicitCorporateActionInstruction,
)
from src.backtest.costs import (
    CostConfig,
    apply_slippage,
    compute_buy_cost,
    compute_sell_cost,
    get_stamp_tax,
    get_transfer_fee,
)
from src.backtest.runner import (
    DailyBacktestRunner,
    PendingOrder,
    Strategy,
    frozen_close_decision_from_dict,
)
from src.data_layer.index_universe import (
    IndexConstituentSnapshot,
    PointInTimeIndexUniverse,
)


class FakeExchange:
    def __init__(self, quote_df: pd.DataFrame):
        self.quote_df = quote_df
        days = quote_df.index.get_level_values("datetime")
        self.start_time = days.min()
        self.end_time = days.max()


class DateTargets(Strategy):
    def __init__(
        self,
        targets: dict[str, dict[str, float] | None],
        default: dict[str, float] | None,
    ):
        self.targets = targets
        self.default = default

    def generate_target(self, trade_date, current_holdings, history, cash):
        return self.targets.get(pd.Timestamp(trade_date).strftime("%Y-%m-%d"), self.default)


def make_quotes(
    dates: list[str],
    *,
    opens: list[float],
    closes: list[float],
    volumes: list[float] | None = None,
    factors: list[float] | None = None,
    pre_closes: list[float] | None = None,
    suspended: list[bool] | None = None,
    limit_buy: list[bool] | None = None,
    limit_sell: list[bool] | None = None,
    market_states: list[MarketDataState] | None = None,
) -> pd.DataFrame:
    n = len(dates)
    volumes = volumes or [1_000.0] * n
    factors = factors or [1.0] * n
    suspended = suspended or [False] * n
    limit_buy = limit_buy or [False] * n
    limit_sell = limit_sell or [False] * n
    index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(dates), ["AAA"] * n],
        names=["datetime", "instrument"],
    )
    open_values = np.asarray(opens, dtype=float)
    close_values = np.asarray(closes, dtype=float)
    factor_values = np.asarray(factors, dtype=float)
    previous_close = (
        np.asarray(pre_closes, dtype=float)
        if pre_closes is not None
        else pd.Series(close_values).shift(1).to_numpy()
    )
    frame = pd.DataFrame(
        {
            "$open": open_values,
            "$high": np.fmax(open_values, close_values),
            "$low": np.fmin(open_values, close_values),
            "$close": close_values,
            "$pre_close": previous_close,
            "$volume": volumes,
            "$factor": factor_values,
            "$adj_open": open_values * factor_values,
            "$adj_high": np.fmax(open_values, close_values) * factor_values,
            "$adj_low": np.fmin(open_values, close_values) * factor_values,
            "$adj_close": close_values * factor_values,
            "$adj_pre_close": previous_close * factor_values,
            "suspended": suspended,
            "limit_buy": limit_buy,
            "limit_sell": limit_sell,
        },
        index=index,
    )
    if market_states is not None:
        frame["market_state_code"] = [int(state) for state in market_states]
    return frame


def make_multi_quotes(
    dates: list[str],
    codes: tuple[str, ...],
    *,
    opens: list[float],
    closes: list[float],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for code in codes:
        frame = make_quotes(dates, opens=opens, closes=closes)
        frame.index = pd.MultiIndex.from_arrays(
            [frame.index.get_level_values("datetime"), [code] * len(frame)],
            names=["datetime", "instrument"],
        )
        frames.append(frame)
    return pd.concat(frames).sort_index()


def make_index_universe(
    schedule: list[tuple[str, tuple[str, ...]]],
) -> PointInTimeIndexUniverse:
    snapshots = []
    for effective_date, members in schedule:
        weight = 100.0 / len(members)
        snapshots.append(
            IndexConstituentSnapshot(
                effective_date=pd.Timestamp(effective_date),
                weights={code: weight for code in members},
            )
        )
    return PointInTimeIndexUniverse("000300.SH", tuple(snapshots))


def zero_cost_config(**overrides) -> CostConfig:
    values = {
        "commission_rate": 0.0,
        "commission_min": 0.0,
        "stamp_tax_rate": 0.0,
        "transfer_fee_rate": 0.0,
        "slippage_rate": 0.0,
        "impact_rate": 0.0,
        "trade_unit": 1,
        "volume_participation": 1.0,
        "volume_reference": "previous_day",
        "volume_unit_multiplier": 1.0,
        "stamp_tax_mode": "fixed",
        "transfer_fee_mode": "fixed",
    }
    values.update(overrides)
    return CostConfig(**values)


def run_fake(
    quotes: pd.DataFrame,
    strategy: Strategy,
    *,
    cash: float = 1_000.0,
    cost_cfg: CostConfig | None = None,
    corporate_action_mode: str = "factor_cash",
    explicit_corporate_actions: tuple[ExplicitCorporateActionInstruction, ...] = (),
):
    return DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=strategy,
        init_cash=cash,
        cost_cfg=cost_cfg or zero_cost_config(),
        start_date=quotes.index.get_level_values("datetime").min(),
        end_date=quotes.index.get_level_values("datetime").max(),
        corporate_action_mode=corporate_action_mode,
        explicit_corporate_actions=explicit_corporate_actions,
    ).run()


def _sealed_exchange(quotes: pd.DataFrame, *, start: str, end: str) -> FakeExchange:
    exchange = FakeExchange(quotes)
    exchange.data_manifest = {
        "snapshot_id": "sealed-forward-test",
        "manifest_hash": "a" * 64,
        "authorized_window": {"start": start, "end": end},
    }
    return exchange


def _with_single_code(quotes: pd.DataFrame, code: str = "000001.SZ") -> pd.DataFrame:
    result = quotes.copy()
    result.index = pd.MultiIndex.from_arrays(
        [result.index.get_level_values("datetime"), [code] * len(result)],
        names=["datetime", "instrument"],
    )
    return result


def test_runner_replays_and_executes_its_frozen_close_decision() -> None:
    signal_day = "2024-01-02"
    execution_day = "2024-01-03"
    signal_quotes = _with_single_code(
        make_quotes(
            [signal_day],
            opens=[10.0],
            closes=[10.0],
        )
    )
    frozen_runner = DailyBacktestRunner(
        exchange=_sealed_exchange(signal_quotes, start=signal_day, end=signal_day),
        strategy=DateTargets({}, {"000001.SZ": 1.0}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        start_date=signal_day,
        end_date=signal_day,
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    )
    _, frozen = frozen_runner.run_to_close(
        execution_session=execution_day,
        strategy_artifact_hash="b" * 64,
    )
    parsed = frozen_close_decision_from_dict(frozen.to_dict())

    replay_quotes = _with_single_code(
        make_quotes(
            [signal_day, execution_day],
            opens=[10.0, 11.0],
            closes=[10.0, 11.5],
        )
    )
    replay_runner = DailyBacktestRunner(
        exchange=_sealed_exchange(replay_quotes, start=signal_day, end=execution_day),
        strategy=DateTargets({}, {"000001.SZ": 1.0}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        start_date=signal_day,
        end_date=execution_day,
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    )
    result, replay = replay_runner.run_forward_replay(parsed)

    assert replay.runner_close_decision_hash == frozen.decision_hash
    assert replay.predecision_ledger_hash == frozen.predecision_ledger_hash
    assert replay.m2_ledger == result.ledger_payload
    assert replay.to_dict()["replay_hash"] == replay.replay_hash
    assert len(replay.replay_hash) == 64
    assert result.orders[0].submitted_date == pd.Timestamp(signal_day)
    assert result.orders[0].date == pd.Timestamp(execution_day)
    assert result.orders[0].dealt_shares > 0


def test_runner_forward_replay_rejects_changed_strategy_output() -> None:
    signal_day = "2024-01-02"
    execution_day = "2024-01-03"
    signal_quotes = _with_single_code(make_quotes([signal_day], opens=[10.0], closes=[10.0]))
    frozen_runner = DailyBacktestRunner(
        exchange=_sealed_exchange(signal_quotes, start=signal_day, end=signal_day),
        strategy=DateTargets({}, {"000001.SZ": 1.0}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    )
    _, frozen = frozen_runner.run_to_close(
        execution_session=execution_day,
        strategy_artifact_hash="b" * 64,
    )
    replay_quotes = _with_single_code(
        make_quotes(
            [signal_day, execution_day],
            opens=[10.0, 11.0],
            closes=[10.0, 11.0],
        )
    )
    replay_runner = DailyBacktestRunner(
        exchange=_sealed_exchange(replay_quotes, start=signal_day, end=execution_day),
        strategy=DateTargets({}, {}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    )

    with pytest.raises(ValueError, match="目标权重"):
        replay_runner.run_forward_replay(frozen)


def test_signal_only_queues_order_until_next_open():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 11.0, 12.0],
        closes=[10.0, 11.5, 12.5],
    )
    result = run_fake(quotes, DateTargets({}, {"AAA": 0.5}))

    assert result.daily.iloc[0]["cash"] == pytest.approx(1_000.0)
    assert result.daily.iloc[0]["n_holdings"] == 0
    assert result.trades[0].date == pd.Timestamp("2024-01-03")
    assert result.trades[0].price == pytest.approx(11.0)
    assert result.orders[0].submitted_date == pd.Timestamp("2024-01-02")
    assert result.orders[0].status == "filled"
    buy_day = result.daily.loc[pd.Timestamp("2024-01-03")]
    next_day = result.daily.loc[pd.Timestamp("2024-01-04")]
    assert buy_day["total_position_shares"] == result.trades[0].shares
    assert buy_day["sellable_shares"] == 0
    assert buy_day["frozen_shares"] == result.trades[0].shares
    assert next_day["sellable_shares"] == next_day["total_position_shares"]
    assert next_day["frozen_shares"] == 0
    assert result.daily["settlement_invariant_passed"].all()


def test_close_only_mode_freezes_runner_orders_without_execution_day_quotes() -> None:
    quotes = make_quotes(
        ["2024-01-02"],
        opens=[10.0],
        closes=[10.0],
    )
    exchange = FakeExchange(quotes)
    exchange.data_manifest = {
        "snapshot_id": "sealed-signal-day",
        "manifest_hash": "a" * 64,
        "authorized_window": {"start": "2024-01-02", "end": "2024-01-02"},
    }
    runner = DailyBacktestRunner(
        exchange=exchange,
        strategy=DateTargets({}, {"AAA": 0.5}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
    )

    result, decision = runner.run_to_close(
        execution_session="2024-01-03",
        strategy_artifact_hash="b" * 64,
    )

    assert result.n_days == 1
    assert result.orders == []
    assert result.trades == []
    assert decision.signal_session == pd.Timestamp("2024-01-02")
    assert decision.execution_session == pd.Timestamp("2024-01-03")
    assert decision.strategy_artifact_hash == "b" * 64
    assert decision.strategy_action == "REBALANCE"
    assert dict(decision.target_weights) == {"AAA": 0.5}
    assert [item.to_dict() for item in decision.theoretical_orders] == [
        {"code": "AAA", "side": "buy", "desired_shares": 50}
    ]
    assert decision.predecision_ledger_hash == result.ledger_hash
    assert decision.sealed_data_bound is True
    assert decision.to_forward_payload()["signals"] == {
        "representation": "RUNNER_CLOSE_DECISION_V1",
        "runner_close_decision": decision.to_dict(),
    }

    duplicate_exchange = FakeExchange(quotes.copy())
    duplicate_exchange.data_manifest = dict(exchange.data_manifest)
    duplicate = DailyBacktestRunner(
        exchange=duplicate_exchange,
        strategy=DateTargets({}, {"AAA": 0.5}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
    )
    _, repeated = duplicate.run_to_close(
        execution_session="2024-01-03",
        strategy_artifact_hash="b" * 64,
    )
    assert repeated == decision


def test_close_only_mode_rejects_preloaded_future_quotes_and_bad_execution_day() -> None:
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 999.0],
        closes=[10.0, 999.0],
    )
    future_loaded = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {"AAA": 0.5}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        start_date="2024-01-02",
        end_date="2024-01-02",
        corporate_action_mode="none",
    )
    with pytest.raises(ValueError, match="信号日之后的行情"):
        future_loaded.run_to_close(
            execution_session="2024-01-03",
            strategy_artifact_hash="b" * 64,
        )

    same_day = DailyBacktestRunner(
        exchange=FakeExchange(quotes.loc[(pd.Timestamp("2024-01-02"), slice(None)), :]),
        strategy=DateTargets({}, {"AAA": 0.5}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
    )
    with pytest.raises(ValueError, match="必须晚于信号日"):
        same_day.run_to_close(
            execution_session="2024-01-02",
            strategy_artifact_hash="b" * 64,
        )

    missing_signal_day = DailyBacktestRunner(
        exchange=FakeExchange(
            quotes[quotes.index.get_level_values("datetime") == pd.Timestamp("2024-01-02")]
        ),
        strategy=DateTargets({}, {"AAA": 0.5}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        start_date="2024-01-02",
        end_date="2024-01-03",
        corporate_action_mode="none",
    )
    with pytest.raises(ValueError, match="end_date.*信号交易日"):
        missing_signal_day.run_to_close(
            execution_session="2024-01-04",
            strategy_artifact_hash="b" * 64,
        )


def test_close_only_mode_preserves_explicit_no_rebalance_decision() -> None:
    quotes = make_quotes(["2024-01-02"], opens=[10.0], closes=[10.0])
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, None),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
    )

    _, decision = runner.run_to_close(
        execution_session="2024-01-03",
        strategy_artifact_hash="b" * 64,
    )

    assert decision.strategy_action == "NO_REBALANCE"
    assert decision.target_weights == ()
    assert decision.theoretical_orders == ()


def test_runner_rejects_internal_same_day_sale_of_newly_bought_shares() -> None:
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    )
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {"AAA": 1.0}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
    )
    runner._get_trading_days()
    day = pd.Timestamp("2024-01-03")
    runner._settlement.begin_session(day)
    order = PendingOrder(
        submitted_date=pd.Timestamp("2024-01-02"),
        execution_date=day,
        code="AAA",
        side="buy",
        desired_shares=100,
    )
    runner._execute_buy(order)
    runner._execute_sell(
        PendingOrder(
            submitted_date=day,
            execution_date=day,
            code="AAA",
            side="sell",
            desired_shares=100,
        )
    )

    assert runner.holdings == {"AAA": 100}
    assert runner.orders[-1].status == "rejected"
    assert runner.orders[-1].reason == "t_plus_one_frozen"


def test_missing_same_day_close_does_not_cancel_a_valid_opening_order() -> None:
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, np.nan],
        market_states=[
            MarketDataState.ACTIVE,
            MarketDataState.INVALID_NO_CLOSE,
        ],
    )
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {"AAA": 1.0}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
    )

    with pytest.raises(RuntimeError, match="有效开盘价但缺少有效收盘价"):
        runner.run()

    assert len(runner.trades) == 1
    assert runner.trades[0].date == pd.Timestamp("2024-01-03")
    assert runner.trades[0].shares == 100
    assert runner.orders[0].status == "filled"


def test_suspended_holding_keeps_last_valid_mark():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, np.nan],
        closes=[10.0, 10.0, np.nan],
        suspended=[False, False, True],
    )
    result = run_fake(quotes, DateTargets({}, {"AAA": 1.0}))

    assert result.daily.loc[pd.Timestamp("2024-01-04"), "position_value"] == pytest.approx(1_000.0)
    assert result.daily.loc[pd.Timestamp("2024-01-04"), "nav"] == pytest.approx(1_000.0)


def test_opening_buy_is_rejected_at_limit_up():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
        limit_buy=[False, True, False],
    )

    result = run_fake(quotes, DateTargets({"2024-01-02": {"AAA": 1.0}}, None))

    assert result.trades == []
    assert result.orders[0].status == "rejected"
    assert result.orders[0].reason == "open_limit_up"


def test_opening_buy_is_rejected_when_explicitly_suspended_even_with_stale_price_fields():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
        suspended=[False, True, False],
    )
    quotes["open_suspended"] = [False, True, False]

    result = run_fake(quotes, DateTargets({"2024-01-02": {"AAA": 1.0}}, None))

    assert result.trades == []
    assert result.orders[0].status == "rejected"
    assert result.orders[0].reason == "suspended"


def test_opening_sell_is_rejected_at_limit_down_without_erasing_position():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 9.0],
        closes=[10.0, 10.0, 9.0],
        limit_sell=[False, False, True],
    )
    strategy = DateTargets(
        {"2024-01-02": {"AAA": 1.0}, "2024-01-03": {}},
        None,
    )

    result = run_fake(quotes, strategy)

    sell = next(order for order in result.orders if order.side == "sell")
    assert sell.status == "rejected"
    assert sell.reason == "open_limit_down"
    assert result.daily.iloc[-1]["total_position_shares"] == 100


def test_daily_accounting_identity_is_independently_checked_and_hashed() -> None:
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 11.0],
        closes=[10.0, 10.0, 11.0],
    )

    first = run_fake(quotes, DateTargets({}, {"AAA": 1.0}), corporate_action_mode="none")
    second = run_fake(quotes, DateTargets({}, {"AAA": 1.0}), corporate_action_mode="none")

    assert first.daily["accounting_invariant_passed"].all()
    assert (
        first.daily["accounting_residual"].abs().max() <= first.daily["accounting_tolerance"].max()
    )
    expected = (
        first.daily["cash"]
        + first.daily["position_value"]
        + first.daily["corporate_action_receivable"]
        + first.daily["other_assets"]
        - first.daily["liabilities"]
    )
    pd.testing.assert_series_equal(first.daily["nav"], expected, check_names=False)
    assert len(first.ledger_hash) == 64
    assert first.ledger_hash == second.ledger_hash


def test_runner_canonicalizes_equivalent_initial_cash_numeric_types() -> None:
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    )
    integer = run_fake(
        quotes,
        DateTargets({}, {"AAA": 1.0}),
        cash=1_000,
        corporate_action_mode="none",
    )
    floating = run_fake(
        quotes,
        DateTargets({}, {"AAA": 1.0}),
        cash=1_000.0,
        corporate_action_mode="none",
    )

    assert integer.ledger_hash == floating.ledger_hash
    assert isinstance(integer.init_cash, float)
    assert isinstance(integer.ledger_payload["init_cash"], float)
    assert isinstance(integer.ledger_payload["holdings"][0]["cash"], float)


def test_accounting_identity_mismatch_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    )
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {"AAA": 1.0}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
    )
    original_nav = runner._nav
    monkeypatch.setattr(runner, "_nav", lambda day=None: original_nav(day) + 1.0)

    with pytest.raises(RuntimeError, match="账户恒等式失败"):
        runner.run()


def test_long_missing_price_fails_instead_of_carrying_delisted_value_forever():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        opens=[10.0, 10.0, np.nan, np.nan],
        closes=[10.0, 10.0, np.nan, np.nan],
        suspended=[False, False, True, True],
    )
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {"AAA": 1.0}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
        max_stale_mark_sessions=1,
    )

    with pytest.raises(RuntimeError, match="无法继续按旧价格估值"):
        runner.run()


def test_unknown_no_quote_rejects_sell_explicitly_and_keeps_last_valid_mark():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        opens=[10.0, 10.0, np.nan, 10.0],
        closes=[10.0, 10.0, np.nan, 10.0],
        market_states=[
            MarketDataState.ACTIVE,
            MarketDataState.ACTIVE,
            MarketDataState.UNKNOWN_NO_QUOTE,
            MarketDataState.ACTIVE,
        ],
    )
    strategy = DateTargets({"2024-01-03": {}}, {"AAA": 1.0})

    result = run_fake(quotes, strategy)

    rejected = next(order for order in result.orders if order.side == "sell")
    assert rejected.date == pd.Timestamp("2024-01-04")
    assert rejected.status == "rejected"
    assert rejected.reason == "unknown_no_quote"
    assert result.daily.loc[pd.Timestamp("2024-01-04"), "position_value"] == pytest.approx(1_000.0)
    assert result.daily.loc[pd.Timestamp("2024-01-04"), "n_stale_mark_holdings"] == 1
    assert result.daily.loc[pd.Timestamp("2024-01-04"), "n_unknown_market_state_holdings"] == 1


def test_known_delisted_holding_requires_explicit_terminal_event_immediately():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, np.nan],
        closes=[10.0, 10.0, np.nan],
        market_states=[
            MarketDataState.ACTIVE,
            MarketDataState.ACTIVE,
            MarketDataState.DELISTED,
        ],
    )
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {"AAA": 1.0}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
    )

    with pytest.raises(RuntimeError, match="已退市.*禁止沿用旧价估值"):
        runner.run()


@pytest.mark.parametrize(
    ("state", "label"),
    [(MarketDataState.DELISTED, "已退市"), (MarketDataState.NOT_LISTED, "未上市")],
)
def test_lifecycle_holding_cannot_be_valued_using_residual_valid_close(state, label):
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
        market_states=[MarketDataState.ACTIVE, MarketDataState.ACTIVE, state],
    )

    with pytest.raises(RuntimeError, match=f"{label}.*禁止沿用旧价估值"):
        run_fake(quotes, DateTargets({}, {"AAA": 1.0}), corporate_action_mode="none")


def test_point_in_time_history_never_exposes_future_index_members() -> None:
    codes = ("000001.SZ", "000002.SZ")
    quotes = make_multi_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        codes,
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
    )
    universe = make_index_universe(
        [
            ("2024-01-01", ("000001.SZ",)),
            ("2024-01-04", ("000002.SZ",)),
        ]
    )
    observed: dict[str, set[str]] = {}

    class RecordingStrategy(Strategy):
        def generate_target(self, trade_date, current_holdings, history, cash):
            observed[pd.Timestamp(trade_date).strftime("%Y-%m-%d")] = set(
                history.index.get_level_values("instrument").astype(str)
            )
            return {}

    result = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=RecordingStrategy(),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
        point_in_time_universe=universe,
    ).run()

    assert observed == {
        "2024-01-02": {"000001.SZ"},
        "2024-01-03": {"000001.SZ"},
    }
    assert result.daily.loc[pd.Timestamp("2024-01-04"), "universe_size"] == 1
    assert result.universe_diagnostics["schedule_hash"] == universe.schedule_hash
    assert result.universe_diagnostics["historical_availability"] == "UNVERIFIED"


def test_index_boundary_cannot_be_disabled_with_general_target_validation() -> None:
    codes = ("000001.SZ", "000002.SZ")
    quotes = make_multi_quotes(
        ["2024-01-02", "2024-01-03"],
        codes,
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    )
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {"000002.SZ": 1.0}),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
        strict_target_validation=False,
        point_in_time_universe=make_index_universe([("2024-01-01", ("000001.SZ",))]),
    )

    with pytest.raises(ValueError, match="指数当日成分之外"):
        runner.run()


def test_opening_buy_uses_signal_day_membership_and_marks_execution_day_change() -> None:
    codes = ("000001.SZ", "000002.SZ")
    quotes = make_multi_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        codes,
        opens=[10.0, 20.0, 20.0],
        closes=[10.0, 20.0, 20.0],
    )
    universe = make_index_universe(
        [
            ("2024-01-01", codes),
            ("2024-01-03", ("000002.SZ",)),
        ]
    )
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets(
            {
                "2024-01-02": {"000001.SZ": 0.5, "000002.SZ": 0.5},
                "2024-01-03": {"000002.SZ": 0.5},
            },
            {},
        ),
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
        point_in_time_universe=universe,
    )
    result = runner.run()

    exited = next(order for order in result.orders if order.code == "000001.SZ")
    valid = next(order for order in result.orders if order.code == "000002.SZ")
    assert exited.status == "partial"
    assert exited.dealt_shares == 25
    assert "execution_day_outside_index_universe" in exited.reason
    assert valid.dealt_shares == 25
    assert result.universe_diagnostics["outside_universe_buy_rejections"] == 0
    assert result.universe_diagnostics["execution_day_membership_change_buys"] == 1


def test_member_that_exits_index_can_still_be_sold_and_is_diagnosed_while_held() -> None:
    codes = ("000001.SZ", "000002.SZ")
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    quotes = make_multi_quotes(
        dates,
        codes,
        opens=[10.0] * len(dates),
        closes=[10.0] * len(dates),
    )
    universe = make_index_universe(
        [
            ("2024-01-01", ("000001.SZ",)),
            ("2024-01-04", ("000002.SZ",)),
        ]
    )
    strategy = DateTargets(
        {
            "2024-01-02": {"000001.SZ": 1.0},
            "2024-01-03": {"000001.SZ": 1.0},
            "2024-01-04": {},
        },
        {},
    )
    result = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=strategy,
        init_cash=1_000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
        point_in_time_universe=universe,
    ).run()

    sell = next(order for order in result.orders if order.side == "sell")
    assert sell.date == pd.Timestamp("2024-01-05")
    assert sell.status == "filled"
    assert result.daily.loc[pd.Timestamp("2024-01-04"), "n_holdings_outside_universe"] == 1
    assert result.universe_diagnostics["max_holdings_outside_universe"] == 1


def test_sell_orders_use_causal_volume_cap_too():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
        volumes=[1_000.0, 20.0, 1_000.0],
    )
    strategy = DateTargets(
        {"2024-01-03": {}},
        {"AAA": 1.0},
    )
    result = run_fake(
        quotes,
        strategy,
        cost_cfg=zero_cost_config(volume_participation=0.5),
    )

    sell = next(trade for trade in result.trades if trade.side == "sell")
    sell_order = next(order for order in result.orders if order.side == "sell")
    assert sell.shares == 10
    assert sell_order.desired_shares == 100
    assert sell_order.status == "partial"
    assert sell_order.reason == "volume_capped"


def test_gap_up_buy_orders_share_cash_pro_rata_not_by_dict_order():
    frames = []
    for code in ("AAA", "BBB"):
        frame = make_quotes(
            ["2024-01-02", "2024-01-03", "2024-01-04"],
            opens=[10.0, 20.0, 20.0],
            closes=[10.0, 20.0, 20.0],
        )
        frames.append(frame.rename(index={"AAA": code}, level="instrument"))
    quotes = pd.concat(frames).sort_index()

    first = run_fake(
        quotes,
        DateTargets({}, {"AAA": 0.5, "BBB": 0.5}),
        corporate_action_mode="none",
    )
    reversed_order = run_fake(
        quotes,
        DateTargets({}, {"BBB": 0.5, "AAA": 0.5}),
        corporate_action_mode="none",
    )

    first_shares = {trade.code: trade.shares for trade in first.trades}
    reversed_shares = {trade.code: trade.shares for trade in reversed_order.trades}
    assert first_shares == {"AAA": 25, "BBB": 25}
    assert reversed_shares == first_shares
    assert all(order.reason == "cash_pro_rata" for order in first.orders)


def test_pro_rata_cash_is_redistributed_after_board_lot_rounding():
    frames = []
    for code in ("AAA", "BBB"):
        frame = make_quotes(
            ["2024-01-02", "2024-01-03"],
            opens=[5.0, 10.0],
            closes=[5.0, 10.0],
        )
        frames.append(frame.rename(index={"AAA": code}, level="instrument"))
    quotes = pd.concat(frames).sort_index()
    config = zero_cost_config(trade_unit=100)

    first = run_fake(
        quotes,
        DateTargets({}, {"AAA": 0.5, "BBB": 0.5}),
        cash=1_500.0,
        cost_cfg=config,
        corporate_action_mode="none",
    )
    reversed_order = run_fake(
        quotes,
        DateTargets({}, {"BBB": 0.5, "AAA": 0.5}),
        cash=1_500.0,
        cost_cfg=config,
        corporate_action_mode="none",
    )

    assert [(trade.code, trade.shares) for trade in first.trades] == [("AAA", 100)]
    assert [(trade.code, trade.shares) for trade in reversed_order.trades] == [("AAA", 100)]
    assert first.daily.iloc[-1]["cash"] == pytest.approx(500.0)
    assert [order.status for order in first.orders] == ["filled", "rejected"]


def test_star_market_buy_minimum_is_200_then_one_share_increments():
    frame = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    ).rename(index={"AAA": "688001.SH"}, level="instrument")

    result = run_fake(
        frame,
        DateTargets({}, {"688001.SH": 1.0}),
        cash=2_500.0,
        corporate_action_mode="none",
    )
    assert result.trades[0].shares == 250

    too_small = run_fake(
        frame,
        DateTargets({}, {"688001.SH": 1.0}),
        cash=1_500.0,
        corporate_action_mode="none",
    )
    assert too_small.trades == []


def test_star_market_cdr_uses_same_minimum_as_star_stock():
    frame = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    ).rename(index={"AAA": "689009.SH"}, level="instrument")

    result = run_fake(
        frame,
        DateTargets({}, {"689009.SH": 1.0}),
        cash=2_500.0,
        corporate_action_mode="none",
    )
    assert result.trades[0].shares == 250


def test_bse_minimum_is_100_then_one_share_increments():
    frame = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    ).rename(index={"AAA": "430001.BJ"}, level="instrument")

    result = run_fake(
        frame,
        DateTargets({}, {"430001.BJ": 1.0}),
        cash=1_010.0,
        corporate_action_mode="none",
    )
    assert result.trades[0].shares == 101


def test_main_market_sell_can_include_entire_odd_lot_remainder():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    )
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {}),
        cost_cfg=zero_cost_config(trade_unit=100),
        corporate_action_mode="none",
    )

    assert runner._adjust_sell_quantity("000001.SZ", 199, 299) == 199
    assert runner._adjust_sell_quantity("000001.SZ", 99, 299) == 99
    assert runner._adjust_sell_quantity("000001.SZ", 198, 299) == 100


def test_factor_change_is_booked_for_overnight_holder_without_close_lookahead():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 9.09],
        closes=[10.0, 10.0, 9.09],
        factors=[1.0, 1.0, 1.1],
        pre_closes=[np.nan, 10.0, 9.09],
    )
    result = run_fake(quotes, DateTargets({}, {"AAA": 1.0}))

    assert len(result.corporate_actions) == 1
    assert result.corporate_actions[0].derivation == "pre_close_adjustment"
    assert result.corporate_actions[0].cash_adjustment == 0.0
    assert result.corporate_actions[0].receivable_adjustment == pytest.approx(91.0)
    assert result.daily.loc[pd.Timestamp("2024-01-04"), "cash"] == 0.0
    assert result.daily.loc[
        pd.Timestamp("2024-01-04"), "corporate_action_receivable"
    ] == pytest.approx(91.0)
    assert result.daily.loc[pd.Timestamp("2024-01-04"), "nav"] == pytest.approx(1_000.0)


def test_tiny_factor_revision_without_pre_close_adjustment_is_not_cash_flow():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
        factors=[1.0, 1.0, 1.00005],
    )
    result = run_fake(quotes, DateTargets({}, {"AAA": 1.0}))

    assert result.corporate_actions == []
    assert result.total_corporate_action_cash == 0.0


def test_reliable_unchanged_pre_close_blocks_factor_ratio_fallback():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
        factors=[1.0, 1.0, 1.01],
        pre_closes=[np.nan, 10.0, 10.0],
    )
    result = run_fake(quotes, DateTargets({}, {"AAA": 1.0}))

    assert result.corporate_actions == []
    assert result.total_corporate_action_receivable == 0.0


def test_factor_fallback_uses_value_preserving_formula_without_pre_close():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0 / 1.1],
        closes=[10.0, 10.0, 10.0 / 1.1],
        factors=[1.0, 1.0, 1.1],
        pre_closes=[np.nan, 10.0, np.nan],
    )
    result = run_fake(quotes, DateTargets({}, {"AAA": 1.0}))

    assert result.corporate_actions[0].derivation == "factor_ratio_fallback"
    assert result.corporate_actions[0].receivable_adjustment == pytest.approx(
        100 * 10.0 * (1.0 - 1.0 / 1.1)
    )


def test_strict_corporate_action_mode_refuses_factor_only_approximation():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 9.09],
        closes=[10.0, 10.0, 9.09],
        factors=[1.0, 1.0, 1.1],
        pre_closes=[np.nan, 10.0, 9.09],
    )

    with pytest.raises(RuntimeError, match="无法区分现金分红、送转和配股"):
        run_fake(
            quotes,
            DateTargets({}, {"AAA": 1.0}),
            corporate_action_mode="strict",
        )


def test_strict_mode_blocks_small_factor_change_without_reference_evidence():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[100.0, 100.0, 99.95],
        closes=[100.0, 100.0, 99.95],
        factors=[1.0, 1.0, 1.0005],
        pre_closes=[np.nan, 100.0, np.nan],
    )

    with pytest.raises(RuntimeError, match="无法区分现金分红、送转和配股"):
        run_fake(
            quotes,
            DateTargets({}, {"AAA": 1.0}),
            corporate_action_mode="strict",
        )


def test_strict_mode_cannot_use_factor_derived_pre_close_to_disprove_action():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
        factors=[1.0, 1.0, 1.00005],
        pre_closes=[np.nan, 10.0, 10.0 / 1.00005],
    )
    quotes["pre_close_observed"] = [False, True, False]
    quotes["pre_close_derived"] = [False, False, True]

    with pytest.raises(RuntimeError, match="无法区分现金分红、送转和配股"):
        run_fake(
            quotes,
            DateTargets({}, {"AAA": 1.0}),
            corporate_action_mode="strict",
        )


def _explicit_action(**overrides) -> ExplicitCorporateActionInstruction:
    values = {
        "action_id": "action-2024-aaa",
        "code": "AAA",
        "record_date": pd.Timestamp("2024-01-03"),
        "ex_date": pd.Timestamp("2024-01-04"),
        "source_hash": "a" * 64,
        "net_cash_per_share": 1.0,
        "cash_available_session": pd.Timestamp("2024-01-05"),
    }
    values.update(overrides)
    return ExplicitCorporateActionInstruction(**values)


def test_explicit_cash_dividend_uses_record_close_and_only_finances_after_available_session():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        opens=[10.0, 10.0, 9.0, 9.0],
        closes=[10.0, 10.0, 9.0, 9.0],
        factors=[1.0, 1.0, 1.1, 1.1],
        pre_closes=[np.nan, 10.0, 9.0, 9.0],
    )
    result = run_fake(
        quotes,
        DateTargets({"2024-01-02": {"AAA": 1.0}}, None),
        corporate_action_mode="explicit",
        explicit_corporate_actions=(_explicit_action(),),
    )

    ex_day = result.daily.loc[pd.Timestamp("2024-01-04")]
    payment_day = result.daily.loc[pd.Timestamp("2024-01-05")]
    assert ex_day["cash"] == pytest.approx(0.0)
    assert ex_day["corporate_action_receivable"] == pytest.approx(100.0)
    assert ex_day["nav"] == pytest.approx(1_000.0)
    assert payment_day["cash"] == pytest.approx(100.0)
    assert payment_day["corporate_action_receivable"] == pytest.approx(0.0)
    assert [event.event_type for event in result.corporate_actions] == [
        "entitlement_recognized",
        "cash_paid",
    ]
    assert result.total_corporate_action_cash == pytest.approx(100.0)
    assert result.total_corporate_action_receivable == pytest.approx(0.0)
    assert len(result.corporate_action_schedule_hash) == 64
    assert result.ledger_payload["schema_version"] == 3
    assert result.ledger_payload["corporate_action_schedule_hash"] == (
        result.corporate_action_schedule_hash
    )


def test_explicit_stock_entitlement_is_other_asset_until_supplied_sellable_session():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        opens=[10.0, 10.0, 10.0 / 1.1, 10.0 / 1.1],
        closes=[10.0, 10.0, 10.0 / 1.1, 10.0 / 1.1],
        factors=[1.0, 1.0, 1.1, 1.1],
        pre_closes=[np.nan, 10.0, 10.0 / 1.1, 10.0 / 1.1],
    )
    action = _explicit_action(
        net_cash_per_share=0.0,
        cash_available_session=None,
        stock_ratio_per_share=0.1,
        stock_sellable_session=pd.Timestamp("2024-01-05"),
    )
    result = run_fake(
        quotes,
        DateTargets({"2024-01-02": {"AAA": 1.0}}, None),
        corporate_action_mode="explicit",
        explicit_corporate_actions=(action,),
    )

    ex_day = result.daily.loc[pd.Timestamp("2024-01-04")]
    delivery_day = result.daily.loc[pd.Timestamp("2024-01-05")]
    assert ex_day["total_position_shares"] == pytest.approx(100.0)
    assert ex_day["corporate_action_stock_receivable_shares"] == pytest.approx(10.0)
    assert ex_day["other_assets"] == pytest.approx(10.0 * (10.0 / 1.1))
    assert ex_day["nav"] == pytest.approx(1_000.0)
    assert delivery_day["total_position_shares"] == pytest.approx(110.0)
    assert delivery_day["sellable_shares"] == pytest.approx(110.0)
    assert delivery_day["corporate_action_stock_receivable_shares"] == 0.0
    assert delivery_day["other_assets"] == 0.0
    assert delivery_day["nav"] == pytest.approx(1_000.0)
    assert [event.event_type for event in result.corporate_actions] == [
        "entitlement_recognized",
        "stock_became_sellable",
    ]


def test_explicit_stock_receivable_cannot_use_invalid_close_after_original_holding_is_gone():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        opens=[10.0, 10.0, 10.0 / 1.1, 10.0 / 1.1],
        closes=[10.0, 10.0, 10.0 / 1.1, np.nan],
        factors=[1.0, 1.0, 1.1, 1.1],
        pre_closes=[np.nan, 10.0, 10.0 / 1.1, 10.0 / 1.1],
        market_states=[
            MarketDataState.ACTIVE,
            MarketDataState.ACTIVE,
            MarketDataState.ACTIVE,
            MarketDataState.INVALID_NO_CLOSE,
        ],
    )
    action = _explicit_action(
        net_cash_per_share=0.0,
        cash_available_session=None,
        stock_ratio_per_share=0.1,
        stock_sellable_session=pd.Timestamp("2024-01-08"),
    )

    with pytest.raises(RuntimeError, match="持仓/应收.*缺少有效收盘价"):
        run_fake(
            quotes,
            DateTargets(
                {
                    "2024-01-02": {"AAA": 1.0},
                    "2024-01-04": {"AAA": 0.0},
                },
                None,
            ),
            corporate_action_mode="explicit",
            explicit_corporate_actions=(action,),
        )


def test_explicit_action_rejects_declared_session_missing_from_loaded_calendar():
    quotes = make_quotes(
        ["2024-01-04", "2024-01-05", "2024-01-08"],
        opens=[10.0, 10.0, 9.0],
        closes=[10.0, 10.0, 9.0],
        factors=[1.0, 1.0, 1.1],
        pre_closes=[np.nan, 10.0, 9.0],
    )
    action = _explicit_action(
        record_date=pd.Timestamp("2024-01-05"),
        ex_date=pd.Timestamp("2024-01-06"),
        cash_available_session=pd.Timestamp("2024-01-08"),
    )

    with pytest.raises(RuntimeError, match="ex_date=2024-01-06.*不在已加载交易日历"):
        run_fake(
            quotes,
            DateTargets({}, None),
            corporate_action_mode="explicit",
            explicit_corporate_actions=(action,),
        )


def test_explicit_stock_action_blocks_fractional_delivery_without_supplied_resolution():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[9.9, 9.9, 9.0],
        closes=[9.9, 9.9, 9.0],
        factors=[1.0, 1.0, 1.1],
        pre_closes=[np.nan, 9.9, 9.0],
    )
    action = _explicit_action(
        net_cash_per_share=0.0,
        cash_available_session=None,
        stock_ratio_per_share=0.1,
        stock_sellable_session=pd.Timestamp("2024-01-04"),
    )

    with pytest.raises(RuntimeError, match="分数股.*已阻断"):
        run_fake(
            quotes,
            DateTargets({"2024-01-02": {"AAA": 1.0}}, None),
            cash=1_000.0,
            corporate_action_mode="explicit",
            explicit_corporate_actions=(action,),
        )


def test_explicit_mode_blocks_unmatched_factor_change_and_incomplete_terms():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 9.0],
        closes=[10.0, 10.0, 9.0],
        factors=[1.0, 1.0, 1.1],
        pre_closes=[np.nan, 10.0, 9.0],
    )
    with pytest.raises(RuntimeError, match="无对应事件"):
        run_fake(
            quotes,
            DateTargets({"2024-01-02": {"AAA": 1.0}}, None),
            corporate_action_mode="explicit",
        )

    with pytest.raises(CorporateActionInstructionError, match="cash_available_session"):
        _explicit_action(cash_available_session=None)


def test_explicit_action_entitlement_is_zero_when_stock_was_bought_after_record_close():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        opens=[10.0, 10.0, 9.0, 9.0],
        closes=[10.0, 10.0, 9.0, 9.0],
        factors=[1.0, 1.0, 1.1, 1.1],
        pre_closes=[np.nan, 10.0, 9.0, 9.0],
    )
    action = _explicit_action(record_date=pd.Timestamp("2024-01-02"))
    result = run_fake(
        quotes,
        DateTargets({"2024-01-02": {"AAA": 1.0}}, None),
        corporate_action_mode="explicit",
        explicit_corporate_actions=(action,),
    )

    assert result.total_corporate_action_cash == 0.0
    assert result.total_corporate_action_receivable == 0.0
    assert result.corporate_actions[0].shares == 0.0


def test_invalid_target_weights_fail_instead_of_becoming_order_dependent():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    )
    with pytest.raises(ValueError, match="权重超出"):
        run_fake(quotes, DateTargets({}, {"AAA": 1.1}))

    with pytest.raises(ValueError, match="行情池之外"):
        run_fake(quotes, DateTargets({}, {"TYPO": 0.5}))


def test_adjusted_prices_are_exposed_to_strategy_while_raw_prices_are_preserved():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 9.0],
        closes=[10.0, 9.0],
        factors=[1.0, 1.1],
    )
    runner = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {}),
        cost_cfg=zero_cost_config(),
    )
    history = runner._build_history_slice(pd.Timestamp("2024-01-03"))

    assert history.loc[(pd.Timestamp("2024-01-03"), "AAA"), "$close"] == pytest.approx(9.9)
    assert history.loc[(pd.Timestamp("2024-01-03"), "AAA"), "$raw_close"] == pytest.approx(9.0)


def test_missing_factor_source_fails_for_adjusted_or_corporate_action_modes():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03"],
        opens=[10.0, 10.0],
        closes=[10.0, 10.0],
    )
    quotes["factor_data_available"] = False

    with pytest.raises(ValueError, match="缺少复权因子"):
        run_fake(quotes, DateTargets({}, {}))

    result = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({}, {}),
        cost_cfg=zero_cost_config(),
        use_adjusted_signal_prices=False,
        corporate_action_mode="none",
    ).run()
    assert result.n_days == 2


def test_active_quote_with_unobserved_factor_fails_even_if_value_was_filled():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 9.0],
        closes=[10.0, 10.0, 9.0],
        factors=[1.0, 1.0, 1.1],
    )
    quotes["factor_source_available"] = True
    quotes["factor_observed"] = [True, False, True]

    with pytest.raises(ValueError, match="有效行情行缺少复权因子"):
        run_fake(quotes, DateTargets({}, {}))


def test_open_only_quote_still_requires_that_days_factor() -> None:
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 9.0, 9.0],
        closes=[10.0, np.nan, 9.0],
        factors=[1.0, 1.0, 1.1],
    )
    quotes["factor_source_available"] = True
    quotes["factor_observed"] = [True, False, True]

    with pytest.raises(ValueError, match="有效行情行缺少复权因子"):
        run_fake(quotes, DateTargets({}, {}))


def test_impact_and_historical_tax_side_are_applied():
    cfg = zero_cost_config(
        commission_side="sell_only",
        commission_rate=0.001,
        impact_rate=0.01,
        impact_exponent=1.0,
    )
    buy = compute_buy_cost(
        10.0,
        100,
        cfg,
        stamp_tax_rate=0.001,
        stamp_tax_side="both",
        participation_rate=0.2,
    )
    sell = compute_sell_cost(
        10.0,
        100,
        cfg,
        stamp_tax_rate=0.001,
        stamp_tax_side="both",
        participation_rate=0.2,
    )

    assert buy["commission"] == 0
    assert sell["commission"] > 0
    assert buy["stamp_tax"] == pytest.approx(1.0)
    assert buy["impact_cost"] == pytest.approx(2.0)
    assert sell["stamp_tax"] == pytest.approx(1.0)
    assert sell["impact_cost"] == pytest.approx(2.0)

    with pytest.raises(ValueError, match="commission_side"):
        zero_cost_config(commission_side="sometimes")


def test_minimum_commission_is_charged_per_order_on_both_sides():
    cfg = zero_cost_config(
        commission_rate=0.0001,
        commission_min=5.0,
        commission_side="both",
    )

    buy = compute_buy_cost(10.0, 100, cfg)
    sell = compute_sell_cost(10.0, 100, cfg)

    assert buy["commission"] == 5.0
    assert sell["commission"] == 5.0
    assert buy["total"] == 5.0
    assert sell["total"] == 5.0


def test_impact_uses_reference_volume_even_when_volume_cap_is_disabled():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
        volumes=[1_000.0, 1_000.0, 1_000.0],
    )
    result = run_fake(
        quotes,
        DateTargets({}, {"AAA": 0.5}),
        cost_cfg=zero_cost_config(volume_participation=0.0, impact_rate=0.01),
    )

    buy = next(trade for trade in result.trades if trade.side == "buy")
    assert buy.shares == 50
    assert buy.impact_cost == pytest.approx(0.25)

    with pytest.raises(ValueError, match="volume_reference"):
        run_fake(
            quotes,
            DateTargets({}, {"AAA": 0.5}),
            cost_cfg=zero_cost_config(
                volume_participation=0.0,
                impact_rate=0.01,
                volume_reference="none",
            ),
        )


def test_stamp_tax_mode_distinguishes_fixed_scenario_from_history():
    quotes = make_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
    )
    strategy = DateTargets({"2024-01-03": {}}, {"AAA": 1.0})

    fixed = run_fake(quotes, strategy)
    historical = run_fake(
        quotes,
        strategy,
        cost_cfg=zero_cost_config(stamp_tax_mode="historical"),
    )

    assert next(t for t in fixed.trades if t.side == "sell").stamp_tax == 0.0
    assert next(t for t in historical.trades if t.side == "sell").stamp_tax > 0.0


def test_historical_stamp_tax_uses_per_side_rate_and_safe_start_boundary():
    assert get_stamp_tax(date(2001, 11, 16)) == pytest.approx((0.002, "both"))
    assert get_stamp_tax(date(2005, 1, 24)) == pytest.approx((0.001, "both"))
    assert get_stamp_tax(date(2007, 5, 30)) == pytest.approx((0.003, "both"))
    assert get_stamp_tax(date(2008, 4, 24)) == pytest.approx((0.001, "both"))
    assert get_stamp_tax(date(2008, 9, 19)) == pytest.approx((0.001, "sell"))
    assert get_stamp_tax(date(2023, 8, 28)) == pytest.approx((0.0005, "sell"))

    with pytest.raises(ValueError, match="2001-11-16"):
        get_stamp_tax(date(2001, 11, 15))


def test_historical_transfer_fee_uses_safe_supported_boundary():
    assert get_transfer_fee(date(2015, 8, 1)) == pytest.approx((0.00002, "both"))
    assert get_transfer_fee(date(2022, 4, 29)) == pytest.approx((0.00001, "both"))

    with pytest.raises(ValueError, match="2015-08-01"):
        get_transfer_fee(date(2015, 7, 31))


def test_cost_config_rejects_optimistic_or_invalid_parameters():
    with pytest.raises(ValueError, match="slippage_rate"):
        zero_cost_config(slippage_rate=-0.001)
    with pytest.raises(ValueError, match="volume_participation"):
        zero_cost_config(volume_participation=-0.1)
    with pytest.raises(ValueError, match="volume_participation"):
        zero_cost_config(volume_participation=1.1)
    with pytest.raises(ValueError, match="impact_exponent"):
        zero_cost_config(impact_exponent=0)
    with pytest.raises(ValueError, match="trade_unit"):
        zero_cost_config(trade_unit=0)


def test_slippage_prices_are_rounded_to_a_share_tick_adversely():
    cfg = zero_cost_config(slippage_rate=0.001)
    assert apply_slippage(10.03, "buy", cfg) == pytest.approx(10.05)
    assert apply_slippage(10.03, "sell", cfg) == pytest.approx(10.01)

    no_slippage = zero_cost_config(slippage_rate=0.0)
    noisy_float32_price = float(np.float32(10.03))
    assert apply_slippage(noisy_float32_price, "buy", no_slippage) == pytest.approx(10.03)
