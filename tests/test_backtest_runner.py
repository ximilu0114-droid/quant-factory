from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.backtest.costs import (
    CostConfig,
    apply_slippage,
    compute_buy_cost,
    compute_sell_cost,
    get_stamp_tax,
    get_transfer_fee,
)
from src.backtest.runner import DailyBacktestRunner, Strategy


class FakeExchange:
    def __init__(self, quote_df: pd.DataFrame):
        self.quote_df = quote_df
        days = quote_df.index.get_level_values("datetime")
        self.start_time = days.min()
        self.end_time = days.max()


class DateTargets(Strategy):
    def __init__(self, targets: dict[str, dict[str, float]], default: dict[str, float]):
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
    return pd.DataFrame(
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
):
    return DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=strategy,
        init_cash=cash,
        cost_cfg=cost_cfg or zero_cost_config(),
        start_date=quotes.index.get_level_values("datetime").min(),
        end_date=quotes.index.get_level_values("datetime").max(),
        corporate_action_mode=corporate_action_mode,
    ).run()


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
    assert [(trade.code, trade.shares) for trade in reversed_order.trades] == [
        ("AAA", 100)
    ]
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
    assert apply_slippage(noisy_float32_price, "buy", no_slippage) == pytest.approx(
        10.03
    )
