from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.backtest.a_share_rules import MarketDataState
from src.data_access import DateWindow, DevDataSession
from src.data_layer.corporate_actions import DividendEventCandidate, DividendEventLedger
from src.evaluation.corporate_action_reconciliation import (
    CorporateActionReconciliationError,
    reconcile_dividend_market_data,
)

SHA = "a" * 64
WINDOW = DateWindow("2024-01-03", "2024-01-04")
AUTHORIZED = DateWindow("2024-01-02", "2024-01-31")
AVAILABLE_AT = datetime(2026, 8, 11, tzinfo=UTC)
EVENT_ONE = "1" * 64
EVENT_TWO = "2" * 64
DAILY_FIELDS = "ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount"
FACTOR_FIELDS = "ts_code,trade_date,adj_factor"


class _FakeSealedSession(DevDataSession):
    def to_manifest_dict(self) -> dict[str, object]:
        return _identity()

    def read_sealed_raw_parquet_table(self, table: str):
        assert isinstance(self._sealed_raw_entries, dict)
        return self._sealed_raw_entries.get(table, ())


def _event(
    *,
    event_id: str = EVENT_ONE,
    code: str = "000001.SZ",
    ex_date: date = date(2024, 1, 3),
    record_date: date = date(2024, 1, 2),
    cash: float | None = 0.1,
    stock: float | None = 0.0,
    bonus: float | None = 0.0,
    transfer: float | None = 0.0,
    anomalies: tuple[str, ...] = (),
) -> DividendEventCandidate:
    return DividendEventCandidate(
        event_id=event_id,
        code=code,
        end_date=date(2023, 12, 31),
        announcement_date=date(2023, 12, 1),
        implementation_announcement_date=date(2023, 12, 25),
        record_date=record_date,
        ex_date=ex_date,
        pay_date=ex_date,
        stock_list_date=ex_date if stock else None,
        base_date=date(2023, 12, 31),
        stock_dividend_rate=stock,
        stock_bonus_rate=bonus,
        capital_transfer_rate=transfer,
        cash_after_tax_per_share=(cash * 0.8 if cash is not None else None),
        cash_before_tax_per_share=cash,
        base_share_ten_thousand=10_000.0,
        available_at=AVAILABLE_AT,
        source_relative_path="dividend/request-000001.parquet",
        source_row_ordinal=0,
        anomalies=anomalies,
    )


def _ledger(
    events: tuple[DividendEventCandidate, ...] = (),
    *,
    codes: tuple[str, ...] = ("000001.SZ",),
) -> DividendEventLedger:
    return DividendEventLedger(
        snapshot_id="sealed-snapshot",
        manifest_hash=SHA,
        authorized_window=AUTHORIZED,
        requested_securities=codes,
        candidates=events,
        row_count=len(events),
        process_counts={"实施": len(events)} if events else {},
        ambiguous_implementation_groups=(),
        row_fingerprints=tuple(sorted(event.event_id for event in events)),
        observation_started_at=AVAILABLE_AT,
        observation_completed_at=AVAILABLE_AT,
        ledger_hash="b" * 64,
    )


def _identity() -> dict[str, object]:
    return {
        "snapshot_id": "sealed-snapshot",
        "manifest_hash": SHA,
        "authorized_window": AUTHORIZED.to_dict(),
    }


def _quotes(
    *,
    code: str = "000001.SZ",
    pre_close: float = 9.9,
    current_factor: float | None = None,
    current_factor_observed: bool = True,
    pre_close_observed: bool = True,
    pre_close_derived: bool = False,
    include_seed: bool = True,
    seed_factor_observed: bool = True,
    closes_override: list[float] | None = None,
) -> pd.DataFrame:
    current_factor = current_factor if current_factor is not None else 10.0 / pre_close
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    closes = closes_override or [10.0, 10.0, 10.0]
    pre_closes = [10.0, pre_close, 10.0]
    factors = [1.0, current_factor, current_factor]
    factor_observed = [seed_factor_observed, current_factor_observed, True]
    observed = [True, pre_close_observed, True]
    derived = [False, pre_close_derived, False]
    if not include_seed:
        dates = dates[1:]
        closes = closes[1:]
        pre_closes = pre_closes[1:]
        factors = factors[1:]
        factor_observed = factor_observed[1:]
        observed = observed[1:]
        derived = derived[1:]
    index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(dates), [code] * len(dates)],
        names=["datetime", "instrument"],
    )
    raw_factors = list(factors)
    qlib_factors = [float(np.float32(value)) for value in factors]
    frame = pd.DataFrame(
        {
            "$close": closes,
            "$pre_close": pre_closes,
            "$factor": qlib_factors,
            "factor_source_available": [True] * len(dates),
            "factor_observed": factor_observed,
            "pre_close_source_available": [True] * len(dates),
            "pre_close_observed": observed,
            "pre_close_derived": derived,
            "market_state_code": [
                (
                    int(MarketDataState.ACTIVE)
                    if np.isfinite(close)
                    else int(MarketDataState.UNKNOWN_NO_QUOTE)
                )
                for close in closes
            ],
        },
        index=index,
    )
    frame.attrs["raw_daily"] = [
        (code, trade_date, close, raw_pre_close)
        for trade_date, close, raw_pre_close in zip(dates, closes, pre_closes, strict=True)
        if np.isfinite(close)
    ]
    frame.attrs["raw_factors"] = [
        (code, trade_date, factor)
        for trade_date, factor, is_observed in zip(
            dates,
            raw_factors,
            factor_observed,
            strict=True,
        )
        if is_observed
    ]
    return frame


def _exchange(frame: pd.DataFrame, *, identity: dict[str, object] | None = None):
    session = object.__new__(_FakeSealedSession)
    object.__setattr__(session, "window", AUTHORIZED)
    object.__setattr__(
        session,
        "_sealed_raw_entries",
        {
            "daily": (_raw_shard("daily", frame),),
            "adj_factor": (_raw_shard("adj_factor", frame),),
        },
    )
    return SimpleNamespace(
        data_manifest=identity if identity is not None else _identity(),
        _quote_df_raw=frame,
        data_session=session,
    )


def _raw_shard(endpoint: str, quote_frame: pd.DataFrame):
    if endpoint == "daily":
        rows = []
        for code, trade_date, close, pre_close in quote_frame.attrs["raw_daily"]:
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": trade_date.replace("-", ""),
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "pre_close": pre_close,
                    "change": close - pre_close,
                    "pct_chg": (close / pre_close - 1.0) * 100.0,
                    "vol": 1_000.0,
                    "amount": close * 1_000.0,
                }
            )
        fields = DAILY_FIELDS
        columns = fields.split(",")
    else:
        rows = [
            {
                "ts_code": code,
                "trade_date": trade_date.replace("-", ""),
                "adj_factor": factor,
            }
            for code, trade_date, factor in quote_frame.attrs["raw_factors"]
        ]
        fields = FACTOR_FIELDS
        columns = fields.split(",")
    params = {
        "ts_code": str(quote_frame.index.get_level_values("instrument")[0]),
        "start_date": "20240102",
        "end_date": "20240131",
        "fields": fields,
    }
    path = f"{endpoint}/request-000001.parquet"
    payload = [
        {
            "endpoint": endpoint,
            "sequence": 1,
            "params": params,
            "relative_path": path,
        }
    ]
    endpoint_hash = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return SimpleNamespace(
        source=f"tushare.{endpoint}",
        relative_path=path,
        content_hash=("c" if endpoint == "daily" else "d") * 64,
        row_count=len(rows),
        request={
            "endpoint": endpoint,
            "params": params,
            "capture_format": "tushare-dataframe-parquet-v1",
            "endpoint_plan_hash": endpoint_hash,
            "endpoint_request_count": 1,
            "endpoint_sequence": 1,
        },
        frame=pd.DataFrame(rows, columns=columns),
    )


def test_explains_pure_cash_and_keeps_research_blockers() -> None:
    report = reconcile_dividend_market_data(
        _exchange(_quotes()),
        _ledger((_event(),)),
        window=WINDOW,
    )

    assert report.status_counts == {
        "NO_ACTION": 1,
        "PRICE_RELATION_MATCHED_UNVERIFIED_SCOPE": 1,
    }
    assert report.observations[0].status == "PRICE_RELATION_MATCHED_UNVERIFIED_SCOPE"
    assert report.observations[0].expected_event_pre_close == pytest.approx(9.9)
    assert report.reconciliation_passed is False
    assert report.research_ready is False
    assert "provider_history_completeness_unverified" in report.research_blockers
    assert "account_specific_dividend_tax_lots_not_modeled" in report.research_blockers
    with pytest.raises(CorporateActionReconciliationError, match="DEMO/UNVERIFIED"):
        report.assert_research_ready()


def test_explains_cash_plus_stock_using_total_rate_once() -> None:
    expected = (10.0 - 1.0) / 1.1
    event = _event(cash=1.0, stock=0.1, bonus=0.04, transfer=0.06)
    report = reconcile_dividend_market_data(
        _exchange(_quotes(pre_close=8.18, current_factor=10.0 / expected)),
        _ledger((event,)),
        window=WINDOW,
    )

    assert report.observations[0].status == "PRICE_RELATION_MATCHED_UNVERIFIED_SCOPE"
    assert report.observations[0].expected_event_pre_close == pytest.approx(expected)


@pytest.mark.parametrize("cash", [0.004, 0.005])
def test_sub_tick_and_half_tick_events_use_decimal_half_up(cash: float) -> None:
    theoretical = 10.0 - cash
    report = reconcile_dividend_market_data(
        _exchange(_quotes(pre_close=10.0, current_factor=10.0 / theoretical)),
        _ledger((_event(cash=cash),)),
        window=WINDOW,
    )

    assert report.observations[0].status == "ZERO_TICK_RELATION_MATCHED_UNVERIFIED_SCOPE"


def test_unexplained_reference_or_factor_transition_is_unknown_action() -> None:
    reference = reconcile_dividend_market_data(
        _exchange(_quotes()),
        _ledger(),
        window=WINDOW,
    )
    assert reference.observations[0].status == "UNKNOWN_ACTION"
    assert "reference_price_changed_without_unique_event" in reference.observations[0].reasons

    factor_only = reconcile_dividend_market_data(
        _exchange(_quotes(pre_close=10.0, current_factor=1.0001)),
        _ledger(),
        window=WINDOW,
    )
    assert factor_only.observations[0].status == "UNKNOWN_ACTION"
    assert "factor_transition_without_unique_event" in factor_only.observations[0].reasons


def test_event_price_or_factor_mismatch_blocks() -> None:
    price_mismatch = reconcile_dividend_market_data(
        _exchange(_quotes(pre_close=9.8, current_factor=10.0 / 9.9)),
        _ledger((_event(),)),
        window=WINDOW,
    )
    assert price_mismatch.observations[0].status == "EVENT_MISMATCH"
    assert price_mismatch.reconciliation_passed is False

    factor_mismatch = reconcile_dividend_market_data(
        _exchange(_quotes(pre_close=9.9, current_factor=1.0)),
        _ledger((_event(),)),
        window=WINDOW,
    )
    assert factor_mismatch.observations[0].status == "EVENT_MISMATCH"
    assert "factor_implied_price_does_not_match_event_formula" in (
        factor_mismatch.observations[0].reasons
    )


@pytest.mark.parametrize(
    ("frame", "reason"),
    [
        (_quotes(current_factor_observed=False), "current_raw_factor_not_observed"),
        (_quotes(include_seed=False), "missing_observed_pre_window_seed"),
        (_quotes(seed_factor_observed=False), "missing_observed_pre_window_seed"),
    ],
)
def test_missing_raw_factor_or_immediate_seed_is_unverifiable(
    frame: pd.DataFrame,
    reason: str,
) -> None:
    report = reconcile_dividend_market_data(
        _exchange(frame),
        _ledger((_event(),)),
        window=WINDOW,
    )

    assert report.observations[0].status == "UNVERIFIABLE"
    assert reason in report.observations[0].reasons


def test_factor_derived_pre_close_cannot_be_used_as_independent_evidence() -> None:
    with pytest.raises(CorporateActionReconciliationError, match="独立观测身份"):
        reconcile_dividend_market_data(
            _exchange(_quotes(pre_close_observed=False, pre_close_derived=True)),
            _ledger((_event(),)),
            window=WINDOW,
        )


def test_ambiguous_anomalous_or_inconsistent_event_is_unverifiable() -> None:
    multiple = reconcile_dividend_market_data(
        _exchange(_quotes()),
        _ledger((_event(), _event(event_id=EVENT_TWO))),
        window=WINDOW,
    )
    assert "multiple_implemented_events_on_same_ex_date" in multiple.observations[0].reasons

    anomalous = reconcile_dividend_market_data(
        _exchange(_quotes()),
        _ledger((_event(anomalies=("missing_pay_date",)),)),
        window=WINDOW,
    )
    assert "implemented_event_has_anomalies" in anomalous.observations[0].reasons

    inconsistent = reconcile_dividend_market_data(
        _exchange(_quotes()),
        _ledger((_event(stock=0.1, bonus=0.03, transfer=0.06),)),
        window=WINDOW,
    )
    assert "stock_total_does_not_equal_bonus_plus_transfer" in (
        inconsistent.observations[0].reasons
    )


def test_bse_event_remains_unverifiable_until_rule_is_certified() -> None:
    code = "430001.BJ"
    report = reconcile_dividend_market_data(
        _exchange(_quotes(code=code)),
        _ledger((_event(code=code),), codes=(code,)),
        window=WINDOW,
    )

    assert report.observations[0].status == "UNVERIFIABLE"
    assert "bse_ex_right_rule_not_certified" in report.observations[0].reasons


def test_empty_quote_window_cannot_report_a_pass() -> None:
    frame = _quotes().iloc[[0]].copy()
    with pytest.raises(CorporateActionReconciliationError, match="对账窗口内缺少"):
        reconcile_dividend_market_data(
            _exchange(frame),
            _ledger(),
            window=WINDOW,
        )


def test_factor_transition_on_no_close_row_is_not_skipped() -> None:
    report = reconcile_dividend_market_data(
        _exchange(
            _quotes(
                current_factor=1.1,
                closes_override=[10.0, np.nan, 10.0],
            )
        ),
        _ledger(),
        window=WINDOW,
    )

    assert report.checked_calendar_rows == 2
    assert report.observations[0].status == "UNKNOWN_ACTION"
    assert "factor_transition_on_no_close_row" in report.observations[0].reasons
    assert report.reconciliation_passed is False


def test_stale_record_date_cannot_enter_the_standard_formula() -> None:
    report = reconcile_dividend_market_data(
        _exchange(_quotes()),
        _ledger((_event(record_date=date(2023, 1, 1)),)),
        window=WINDOW,
    )

    assert report.observations[0].status == "UNVERIFIABLE"
    assert "record_date_is_not_previous_exchange_trading_day" in (report.observations[0].reasons)


def test_raw_factor_avoids_qlib_float32_half_tick_flip() -> None:
    cash = 0.015
    theoretical = 10.0 - cash
    frame = _quotes(pre_close=9.99, current_factor=10.0 / theoretical)
    assert frame.loc[(pd.Timestamp("2024-01-03"), "000001.SZ"), "$factor"] == float(
        np.float32(10.0 / theoretical)
    )

    report = reconcile_dividend_market_data(
        _exchange(frame),
        _ledger((_event(cash=cash),)),
        window=WINDOW,
    )

    assert report.observations[0].status == "PRICE_RELATION_MATCHED_UNVERIFIED_SCOPE"
    assert "factor_implied_price_does_not_match_event_formula" not in (
        report.observations[0].reasons
    )


def test_identity_window_pool_and_duplicate_quote_contracts_fail_closed() -> None:
    bad_identity = _identity()
    bad_identity["manifest_hash"] = "c" * 64
    with pytest.raises(CorporateActionReconciliationError, match="不是同一"):
        reconcile_dividend_market_data(
            _exchange(_quotes(), identity=bad_identity),
            _ledger(),
            window=WINDOW,
        )

    with pytest.raises(CorporateActionReconciliationError, match="授权范围"):
        reconcile_dividend_market_data(
            _exchange(_quotes()),
            _ledger(),
            window=DateWindow("2024-02-01", "2024-02-02"),
        )

    with pytest.raises(CorporateActionReconciliationError, match="股票池完全一致"):
        reconcile_dividend_market_data(
            _exchange(_quotes()),
            _ledger(codes=("000001.SZ", "600000.SH")),
            window=WINDOW,
        )

    duplicate = pd.concat([_quotes(), _quotes().iloc[[0]]])
    with pytest.raises(CorporateActionReconciliationError, match="重复"):
        reconcile_dividend_market_data(
            _exchange(duplicate),
            _ledger(),
            window=WINDOW,
        )


def test_report_hash_is_independent_of_quote_row_order() -> None:
    frame = _quotes()
    first = reconcile_dividend_market_data(
        _exchange(frame),
        _ledger((_event(),)),
        window=WINDOW,
    )
    second = reconcile_dividend_market_data(
        _exchange(frame.sample(frac=1.0, random_state=7)),
        _ledger((_event(),)),
        window=WINDOW,
    )

    assert first.scan_hash == second.scan_hash
    assert first.report_hash == second.report_hash
    assert first.observations == second.observations
