from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import a_share_rules
from src.backtest.a_share_rules import (
    MarketDataState,
    calculate_limit_prices,
    compute_limit_flags,
    get_listing_session,
    get_price_limit,
    is_price_limit_down,
    is_price_limit_up,
)
from src.data_layer import tushare_fetcher
from src.data_layer.tushare_policy import TushareEndpointBlockedError


def _quotes(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    return frame.set_index(["datetime", "instrument"]).sort_index()


def test_open_flags_drive_execution_while_close_flags_remain_for_reporting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        a_share_rules,
        "_get_list_dates",
        lambda codes: {str(code): pd.Timestamp("2000-01-01") for code in codes},
    )
    day1 = pd.Timestamp("2024-01-02")
    day2 = pd.Timestamp("2024-01-03")
    quotes = _quotes(
        [
            {
                "datetime": day1,
                "instrument": "000001.SZ",
                "$open": 10.0,
                "$close": 10.0,
                "$pre_close": 10.0,
                "is_st": False,
            },
            {
                # 开盘涨停、收盘打开：买单应被拒，收盘报告不应标涨停。
                "datetime": day2,
                "instrument": "000001.SZ",
                "$open": 11.0,
                "$close": 10.5,
                "$pre_close": 10.0,
                "is_st": False,
            },
            {
                "datetime": day1,
                "instrument": "000002.SZ",
                "$open": 10.0,
                "$close": 10.0,
                "$pre_close": 10.0,
                "is_st": False,
            },
            {
                # 开盘未涨停、收盘涨停：开盘买单可成交，报告应标涨停。
                "datetime": day2,
                "instrument": "000002.SZ",
                "$open": 10.5,
                "$close": 11.0,
                "$pre_close": 10.0,
                "is_st": False,
            },
            {
                "datetime": day1,
                "instrument": "000003.SZ",
                "$open": 10.0,
                "$close": 10.0,
                "$pre_close": 10.0,
                "is_st": False,
            },
            {
                # 开盘跌停、收盘打开：卖单应被拒，收盘报告不应标跌停。
                "datetime": day2,
                "instrument": "000003.SZ",
                "$open": 9.0,
                "$close": 9.5,
                "$pre_close": 10.0,
                "is_st": False,
            },
        ]
    )

    result = compute_limit_flags(quotes, trading_calendar=[day1, day2])

    open_up = result.loc[(day2, "000001.SZ")]
    assert bool(open_up["open_limit_up"])
    assert bool(open_up["limit_buy"])
    assert not bool(open_up["limit_up"])

    close_up = result.loc[(day2, "000002.SZ")]
    assert not bool(close_up["open_limit_up"])
    assert not bool(close_up["limit_buy"])
    assert bool(close_up["limit_up"])

    open_down = result.loc[(day2, "000003.SZ")]
    assert bool(open_down["open_limit_down"])
    assert bool(open_down["limit_sell"])
    assert not bool(open_down["limit_down"])


def test_missing_close_does_not_retroactively_block_valid_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        a_share_rules,
        "_get_list_dates",
        lambda codes: {str(code): pd.Timestamp("2000-01-01") for code in codes},
    )
    day = pd.Timestamp("2024-01-02")
    quotes = _quotes(
        [
            {
                "datetime": day,
                "instrument": "000001.SZ",
                "$open": 10.0,
                "$close": np.nan,
                "$pre_close": 10.0,
                "is_st": False,
            }
        ]
    )

    result = compute_limit_flags(quotes, trading_calendar=[day])
    row = result.iloc[0]
    assert bool(row["close_unavailable"])
    assert not bool(row["open_suspended"])
    assert not bool(row["limit_buy"])
    assert not bool(row["limit_sell"])


def test_market_data_states_distinguish_lifecycle_from_unknown_missing_quote() -> None:
    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    quotes = _quotes(
        [
            {
                "datetime": day,
                "instrument": "000001.SZ",
                "$open": 10.0 if position == 1 else np.nan,
                "$close": 10.0 if position == 1 else np.nan,
                "$pre_close": 10.0,
            }
            for position, day in enumerate(days)
        ]
    )
    stock_basic = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "list_date": ["20240103"],
            "delist_date": ["20240105"],
        }
    )

    result = compute_limit_flags(
        quotes,
        stock_basic=stock_basic,
        trading_calendar=days,
    )

    assert result["market_state_code"].tolist() == [
        int(MarketDataState.NOT_LISTED),
        int(MarketDataState.ACTIVE),
        int(MarketDataState.UNKNOWN_NO_QUOTE),
        int(MarketDataState.DELISTED),
    ]
    assert result["market_state_known"].tolist() == [True, True, False, True]
    assert not result["suspension_status_known"].any()
    assert not bool(result.loc[(days[2], "000001.SZ"), "open_suspended"])
    assert bool(result.loc[(days[2], "000001.SZ"), "limit_buy"])


def test_lifecycle_boundaries_override_residual_valid_price_fields() -> None:
    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    quotes = _quotes(
        [
            {
                "datetime": day,
                "instrument": "000001.SZ",
                "$open": 10.0,
                "$close": 10.0,
                "$pre_close": 10.0,
                "$up_limit": 11.0,
                "$down_limit": 9.0,
            }
            for day in days
        ]
    )
    stock_basic = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "list_date": ["20240103"],
            "delist_date": ["20240104"],
        }
    )

    result = compute_limit_flags(quotes, stock_basic=stock_basic, trading_calendar=days)

    assert result["market_state_code"].tolist() == [
        int(MarketDataState.NOT_LISTED),
        int(MarketDataState.ACTIVE),
        int(MarketDataState.DELISTED),
    ]
    assert result["limit_buy"].tolist() == [True, False, True]
    assert result["limit_sell"].tolist() == [True, False, True]


def test_explicit_suspension_is_known_without_guessing_missing_rows() -> None:
    days = pd.to_datetime(["2024-01-02", "2024-01-03"])
    quotes = _quotes(
        [
            {
                "datetime": day,
                "instrument": "000001.SZ",
                "$open": 10.0 if position == 0 else np.nan,
                "$close": 10.0 if position == 0 else np.nan,
                "$pre_close": 10.0,
            }
            for position, day in enumerate(days)
        ]
    )
    status = pd.Series(
        [pd.NA, True],
        index=quotes.index,
        dtype="boolean",
    )

    result = compute_limit_flags(
        quotes,
        suspension_status=status,
        trading_calendar=days,
    )

    suspended = result.loc[(days[1], "000001.SZ")]
    assert suspended["market_state_code"] == int(MarketDataState.SUSPENDED)
    assert bool(suspended["market_state_known"])
    assert bool(suspended["suspension_status_known"])
    assert bool(suspended["suspension_event_observed"])
    assert bool(suspended["open_suspended"])


def test_limit_price_rounding_and_tolerance_are_explicit() -> None:
    upper, lower = calculate_limit_prices(10.03, 0.10)
    assert upper == pytest.approx(11.03)
    assert lower == pytest.approx(9.03)

    assert is_price_limit_up(11.03 - 5e-7, upper, tolerance=1e-6)
    assert not is_price_limit_up(11.03 - 5e-7, upper, tolerance=1e-8)
    assert is_price_limit_down(9.03 + 5e-7, lower, tolerance=1e-6)
    assert not is_price_limit_down(9.03 + 5e-7, lower, tolerance=1e-8)
    # Qlib bin 中的 float32 价格会把 83.67 读成约 83.669998。
    assert is_price_limit_up(83.669998, 83.67)
    assert not is_price_limit_up(83.66, 83.67)
    assert calculate_limit_prices(float(np.float32(10.15)), 0.10) == pytest.approx((11.17, 9.14))
    assert calculate_limit_prices(float(np.float32(20.05)), 0.10) == pytest.approx((22.06, 18.05))


def test_first_five_sessions_not_first_five_calendar_days_have_no_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    list_date = pd.Timestamp("2024-01-05")
    # 周末和 1 月 9 日（模拟休市）均不计入上市后的交易日序号。
    calendar = pd.to_datetime(
        [
            "2024-01-05",
            "2024-01-08",
            "2024-01-10",
            "2024-01-11",
            "2024-01-12",
            "2024-01-15",
        ]
    )
    monkeypatch.setattr(
        a_share_rules,
        "_get_list_dates",
        lambda codes: {
            str(code): list_date if str(code) == "300001.SZ" else None for code in codes
        },
    )
    quotes = _quotes(
        [
            {
                "datetime": day,
                "instrument": "300001.SZ",
                "$open": 12.0,
                "$close": 12.0,
                # 上市首日可以没有前收盘价；已知“不设限”时规则仍是完整的。
                "$pre_close": np.nan if day == calendar[0] else 10.0,
                "is_st": False,
            }
            for day in calendar
        ]
    )

    result = compute_limit_flags(quotes, trading_calendar=calendar)

    assert [get_listing_session(day, list_date, calendar) for day in calendar] == [1, 2, 3, 4, 5, 6]
    assert not result.iloc[:5]["open_limit_up"].any()
    assert result.iloc[:5]["price_limit_rate"].eq(0.0).all()
    assert result.iloc[:5]["limit_rule_known"].all()
    assert bool(result.iloc[5]["open_limit_up"])
    assert result.iloc[5]["price_limit_rate"] == pytest.approx(0.20)


def test_local_calendar_merges_partial_raw_and_complete_qlib(
    tmp_path,
) -> None:
    raw_dir = tmp_path / "data" / "raw"
    qlib_dir = tmp_path / "data" / "qlib"
    (raw_dir / "trade_cal").mkdir(parents=True)
    (qlib_dir / "calendars").mkdir(parents=True)
    pd.DataFrame({"cal_date": ["20240103"], "is_open": [1]}).to_parquet(
        raw_dir / "trade_cal" / "all.parquet", index=False
    )
    (qlib_dir / "calendars" / "day.txt").write_text(
        "2024-01-02\n2024-01-03\n2024-01-04\n",
        encoding="utf-8",
    )
    calendar = a_share_rules._load_trading_calendar(
        [raw_dir / "trade_cal" / "all.parquet"],
        qlib_dir / "calendars" / "day.txt",
    )

    assert calendar.tolist() == list(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))


def test_daily_st_status_is_injected_per_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        a_share_rules,
        "_get_list_dates",
        lambda codes: {str(code): pd.Timestamp("2000-01-01") for code in codes},
    )
    days = pd.to_datetime(["2024-01-02", "2024-01-03"])
    quotes = _quotes(
        [
            {
                "datetime": day,
                "instrument": "000001.SZ",
                "$open": 10.5,
                "$close": 10.5,
                "$pre_close": 10.0,
            }
            for day in days
        ]
    )
    st_status = {
        (days[0], "000001.SZ"): True,
        (days[1], "000001.SZ"): False,
    }

    result = compute_limit_flags(
        quotes,
        st_status=st_status,
        trading_calendar=days,
    )

    assert result["st_status_known"].all()
    assert result["limit_rule_known"].all()
    assert result["price_limit_rate"].tolist() == pytest.approx([0.05, 0.10])
    assert result["open_limit_up"].tolist() == [True, False]
    assert result["limit_buy"].tolist() == [True, False]


def test_board_specific_st_limits_and_registration_ipo_rules() -> None:
    assert get_price_limit(
        "301001.SZ",
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2021-01-01"),
    ) == pytest.approx((0.20, 0.20))
    assert get_price_limit(
        "300001.SZ",
        pd.Timestamp("2019-01-02"),
        pd.Timestamp("2010-01-01"),
        is_st=True,
    ) == pytest.approx((0.05, 0.05))
    assert get_price_limit(
        "300001.SZ",
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2010-01-01"),
        is_st=True,
    ) == pytest.approx((0.20, 0.20))
    assert get_price_limit(
        "688001.SH",
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2019-07-22"),
        is_st=True,
        listing_session=100,
    ) == pytest.approx((0.20, 0.20))
    assert get_price_limit(
        "689009.SH",
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2020-10-29"),
        listing_session=100,
    ) == pytest.approx((0.20, 0.20))
    assert get_price_limit(
        "000001.SZ",
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("1991-01-01"),
        is_st=True,
    ) == pytest.approx((0.05, 0.05))
    assert get_price_limit(
        "000001.SZ",
        pd.Timestamp("2026-07-06"),
        pd.Timestamp("1991-01-01"),
        is_st=True,
    ) == pytest.approx((0.10, 0.10))

    # 全面注册制后的主板 IPO 首五个交易日不限幅；改革前首日为 44%/36%。
    assert get_price_limit(
        "001001.SZ",
        pd.Timestamp("2023-04-10"),
        pd.Timestamp("2023-04-10"),
        listing_session=1,
    ) == pytest.approx((0.0, 0.0))
    assert get_price_limit(
        "001001.SZ",
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-01-02"),
        listing_session=1,
    ) == pytest.approx((0.44, 0.36))
    assert get_price_limit(
        "300001.SZ",
        pd.Timestamp("2018-01-02"),
        pd.Timestamp("2018-01-02"),
        listing_session=1,
    ) == pytest.approx((0.44, 0.36))
    assert get_price_limit(
        "300001.SZ",
        pd.Timestamp("2018-01-03"),
        pd.Timestamp("2018-01-02"),
        listing_session=2,
    ) == pytest.approx((0.10, 0.10))
    assert get_price_limit(
        "600001.SH",
        pd.Timestamp("2022-01-04"),
        pd.Timestamp("2022-01-04"),
        listing_session=1,
    ) == pytest.approx((0.44, 0.36))
    assert get_price_limit(
        "430001.BJ",
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-02"),
        listing_session=1,
    ) == pytest.approx((0.0, 0.0))
    assert get_price_limit(
        "430001.BJ",
        pd.Timestamp("2024-01-03"),
        pd.Timestamp("2024-01-02"),
        listing_session=2,
    ) == pytest.approx((0.30, 0.30))


def test_old_gem_is_known_even_when_calendar_starts_after_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    day = pd.Timestamp("2024-01-02")
    monkeypatch.setattr(
        a_share_rules,
        "_get_list_dates",
        lambda codes: {str(code): pd.Timestamp("2018-06-11") for code in codes},
    )
    quotes = _quotes(
        [
            {
                "datetime": day,
                "instrument": "300750.SZ",
                "$open": 10.0,
                "$close": 10.0,
                "$pre_close": 10.0,
                "is_st": False,
            }
        ]
    )

    result = compute_limit_flags(
        quotes,
        trading_calendar=[day],
        unknown_st_policy="block",
    )

    assert bool(result.iloc[0]["limit_rule_known"])
    assert not bool(result.iloc[0]["limit_buy"])
    assert not bool(result.iloc[0]["limit_sell"])


def test_missing_historical_st_status_is_explicit_and_never_uses_current_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        a_share_rules,
        "_get_list_dates",
        lambda codes: {str(code): None for code in codes},
    )
    monkeypatch.setattr(
        a_share_rules,
        "is_st_stock",
        lambda _code: pytest.fail("历史计算不应读取当前 ST 名称"),
    )
    day = pd.Timestamp("2024-01-02")
    quotes = _quotes(
        [
            {
                "datetime": day,
                "instrument": "000001.SZ",
                "$open": 10.0,
                "$close": 10.0,
                "$pre_close": 10.0,
            }
        ]
    )

    result = compute_limit_flags(quotes, trading_calendar=[day])

    assert pd.isna(result.iloc[0]["is_st"])
    assert not bool(result.iloc[0]["st_status_known"])
    assert not bool(result.iloc[0]["limit_rule_known"])
    # 默认仅作“非 ST”假设以保持回测可运行，但未知状态不会伪装成准确。
    assert result.iloc[0]["price_limit_rate"] == pytest.approx(0.10)

    blocked = compute_limit_flags(
        quotes,
        trading_calendar=[day],
        unknown_st_policy="block",
    )
    assert bool(blocked.iloc[0]["limit_buy"])
    assert bool(blocked.iloc[0]["limit_sell"])

    with pytest.raises(ValueError, match="逐日 ST"):
        compute_limit_flags(
            quotes,
            trading_calendar=[day],
            unknown_st_policy="raise",
        )


def test_official_pre_close_wins_and_missing_open_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        a_share_rules,
        "_get_list_dates",
        lambda codes: {str(code): None for code in codes},
    )
    days = pd.to_datetime(["2024-01-02", "2024-01-03"])
    quotes = _quotes(
        [
            {
                "datetime": days[0],
                "instrument": "000001.SZ",
                "$open": 8.0,
                "$close": 8.0,
                "$pre_close": 8.0,
                "is_st": False,
            },
            {
                # 上一行 close 是 8，但官方前收是 10（例如除权口径）。
                "datetime": days[1],
                "instrument": "000001.SZ",
                "$open": np.nan,
                "$close": 10.0,
                "$pre_close": 10.0,
                "is_st": False,
            },
        ]
    )

    result = compute_limit_flags(quotes, trading_calendar=days)

    assert result.loc[(days[1], "000001.SZ"), "limit_up_price"] == pytest.approx(11.0)
    assert bool(result.loc[(days[1], "000001.SZ"), "limit_buy"])
    assert bool(result.loc[(days[1], "000001.SZ"), "limit_sell"])


def test_official_limit_prices_override_unknown_st_and_derived_board_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        a_share_rules,
        "_get_list_dates",
        lambda codes: {str(code): None for code in codes},
    )
    day = pd.Timestamp("2024-01-02")
    quotes = _quotes(
        [
            {
                "datetime": day,
                "instrument": "000001.SZ",
                "$open": 10.8,
                "$close": 10.4,
                "$pre_close": 10.0,
                "$up_limit": 10.8,
                "$down_limit": 9.2,
            }
        ]
    )

    result = compute_limit_flags(
        quotes,
        trading_calendar=[day],
        unknown_st_policy="block",
    )
    row = result.iloc[0]

    assert bool(row["official_limit_available"])
    assert bool(row["limit_rule_known"])
    assert row["limit_up_price"] == pytest.approx(10.8)
    assert row["limit_down_price"] == pytest.approx(9.2)
    assert bool(row["open_limit_up"])
    assert bool(row["limit_buy"])
    assert not bool(row["limit_sell"])


def test_stock_basic_includes_delisted_and_labels_current_st_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    class FakePro:
        def __init__(self) -> None:
            self.statuses: list[str] = []

        def stock_basic(self, *, list_status: str, fields: str) -> pd.DataFrame:
            self.statuses.append(list_status)
            rows = {
                "L": [
                    {
                        "ts_code": "000001.SZ",
                        "name": "平安银行",
                        "list_status": "L",
                    }
                ],
                "D": [
                    {
                        "ts_code": "000002.SZ",
                        "name": "*ST退市",
                        "list_status": "D",
                    }
                ],
                "P": [],
            }
            return pd.DataFrame(rows[list_status])

    pro = FakePro()
    # Exercise the retained M1 normalization algorithm; the public M0 gate is
    # covered separately in test_tushare_policy.py.
    monkeypatch.setattr(
        tushare_fetcher,
        "assert_mutable_ingest_available",
        lambda: None,
    )
    monkeypatch.setattr(tushare_fetcher, "get_pro", lambda: pro)
    monkeypatch.setattr(
        tushare_fetcher,
        "_save_parquet",
        lambda _df, _table: tmp_path / "all.parquet",
    )

    result = tushare_fetcher.fetch_stock_basic()

    assert pro.statuses == ["L", "D", "P"]
    assert set(result["ts_code"]) == {"000001.SZ", "000002.SZ"}
    assert result.set_index("ts_code")["is_st_current"].to_dict() == {
        "000001.SZ": False,
        "000002.SZ": True,
    }


def test_fetch_st_status_is_blocked_before_client_or_cache_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*_args, **_kwargs):
        raise AssertionError("stock_st refusal must happen before client/cache I/O")

    monkeypatch.setattr(tushare_fetcher, "get_pro", forbidden)
    monkeypatch.setattr(tushare_fetcher, "_load_existing", forbidden)
    monkeypatch.setattr(tushare_fetcher, "_save_parquet", forbidden)

    with pytest.raises(
        TushareEndpointBlockedError,
        match=r"\[BLOCKED\].*stock_st.*3000",
    ):
        tushare_fetcher.fetch_st_status(
            ["000001.SZ", "000002.SZ"],
            "2024-01-02",
            "2024-01-03",
        )
