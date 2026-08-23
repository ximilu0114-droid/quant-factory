from __future__ import annotations

import pandas as pd
import pytest

from src.backtest.settlement import (
    AShareEquityT1SettlementModel,
    SettlementStateError,
)


def test_same_session_buy_is_frozen_and_cannot_be_sold() -> None:
    model = AShareEquityT1SettlementModel()
    model.begin_session(pd.Timestamp("2025-01-02"))
    model.record_buy("000001.SZ", 100, session=pd.Timestamp("2025-01-02"))

    snapshot = model.snapshot({"000001.SZ": 100})

    assert snapshot.total_shares == 100
    assert snapshot.sellable_shares == 0
    assert snapshot.frozen_shares == 100
    with pytest.raises(SettlementStateError, match=r"T\+1"):
        model.record_sell("000001.SZ", 1, session=pd.Timestamp("2025-01-02"))


def test_prior_session_buy_is_released_before_next_open() -> None:
    model = AShareEquityT1SettlementModel()
    model.begin_session(pd.Timestamp("2025-01-02"))
    model.record_buy("000001.SZ", 100, session=pd.Timestamp("2025-01-02"))

    model.begin_session(pd.Timestamp("2025-01-03"))
    assert model.sellable_shares("000001.SZ") == 100
    model.record_sell("000001.SZ", 40, session=pd.Timestamp("2025-01-03"))

    snapshot = model.snapshot({"000001.SZ": 60})
    assert snapshot.sellable_shares == 60
    assert snapshot.frozen_shares == 0


def test_new_buy_does_not_freeze_preexisting_sellable_position() -> None:
    model = AShareEquityT1SettlementModel()
    model.begin_session(pd.Timestamp("2025-01-02"))
    model.record_buy("000001.SZ", 100, session=pd.Timestamp("2025-01-02"))
    model.begin_session(pd.Timestamp("2025-01-03"))
    model.record_buy("000001.SZ", 30, session=pd.Timestamp("2025-01-03"))

    snapshot = model.snapshot({"000001.SZ": 130})
    assert snapshot.sellable_shares == 100
    assert snapshot.frozen_shares == 30
    model.record_sell("000001.SZ", 100, session=pd.Timestamp("2025-01-03"))
    after_sell = model.snapshot({"000001.SZ": 30})
    assert after_sell.sellable_shares == 0
    assert after_sell.frozen_shares == 30


def test_settlement_state_and_portfolio_mismatch_fails_closed() -> None:
    model = AShareEquityT1SettlementModel()
    model.begin_session(pd.Timestamp("2025-01-02"))
    model.record_buy("000001.SZ", 100, session=pd.Timestamp("2025-01-02"))

    with pytest.raises(SettlementStateError, match="total_shares"):
        model.snapshot({"000001.SZ": 99})
    with pytest.raises(SettlementStateError, match="严格递增"):
        model.begin_session(pd.Timestamp("2025-01-02"))
