"""New synthetic accounts never inherit dividends or stock from earlier ownership."""

from __future__ import annotations

import io
from dataclasses import asdict, replace

import pandas as pd
import pytest

from src.backtest.corporate_action_events import (
    CorporateActionInstructionError,
    ExplicitCorporateActionInstruction,
    FreshAccountCorporateActionInitialization,
    hash_explicit_corporate_action_schedule,
)
from src.backtest.runner import DailyBacktestRunner, hash_backtest_ledger_payload
from tests.test_backtest_runner import DateTargets, FakeExchange, make_quotes, zero_cost_config


def _action(**overrides):
    return ExplicitCorporateActionInstruction(
        **{
            "action_id": "synthetic-cash-stock",
            "code": "AAA",
            "record_date": pd.Timestamp("2024-01-03"),
            "ex_date": pd.Timestamp("2024-01-04"),
            "source_hash": "a" * 64,
            "net_cash_per_share": 1.0,
            "cash_available_session": pd.Timestamp("2024-01-08"),
            "stock_ratio_per_share": 0.1,
            "stock_sellable_session": pd.Timestamp("2024-01-09"),
            **overrides,
        }
    )


def _runner(*, actions=None, start="2024-01-05", explicit=True, target=None):
    actions = (_action(),) if actions is None else actions
    days = pd.bdate_range("2024-01-02", "2024-01-10")
    quotes = make_quotes(
        [day.date().isoformat() for day in days],
        opens=[10.0] * len(days),
        closes=[10.0] * len(days),
    )
    return DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=DateTargets({start: {"AAA": 1.0}} if target is None else target, None),
        init_cash=1000.0,
        start_date=start,
        end_date=days[-1],
        cost_cfg=zero_cost_config(),
        corporate_action_mode="explicit",
        explicit_corporate_actions=actions,
        explicit_account_initialization=(
            FreshAccountCorporateActionInitialization(
                account_start=pd.Timestamp(start),
                initial_cash=1000,
                corporate_action_schedule_hash=hash_explicit_corporate_action_schedule(actions),
            )
            if explicit
            else None
        ),
    )


@pytest.mark.parametrize(
    "start", ["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10"]
)
def test_new_account_keeps_complete_schedule_but_owns_zero_prestart_cash_and_stock(start):
    runner = _runner(start=start)
    result = runner.run()
    action = runner.explicit_corporate_actions[0]
    assert result.corporate_action_schedule_hash == hash_explicit_corporate_action_schedule(
        (action,)
    )
    assert result.ledger_payload["schema_version"] == 3
    assert result.total_corporate_action_cash == 0
    assert result.total_corporate_action_receivable == 0
    assert result.daily["corporate_action_stock_receivable_shares"].eq(0).all()
    assert result.daily["other_assets"].eq(0).all()
    assert result.daily["nav"].eq(1000).all()
    marker = result.corporate_actions[0]
    assert marker.event_type == "prestart_zero_entitlement"
    assert marker.date == pd.Timestamp(start)
    assert marker.action_id == action.action_id and marker.source_hash == action.source_hash
    assert marker.derivation == runner.explicit_account_initialization.ledger_derivation
    assert all(event.shares == 0 for event in result.corporate_actions)
    for event in result.corporate_actions:
        for field in (
            "cash_adjustment",
            "receivable_adjustment",
            "stock_receivable_adjustment",
            "stock_delivery_adjustment",
        ):
            assert getattr(event, field) == 0
    types = {event.event_type for event in result.corporate_actions}
    assert ("entitlement_recognized" in types) == (action.ex_date >= pd.Timestamp(start))
    assert ("cash_paid" in types) == (action.cash_available_session >= pd.Timestamp(start))
    assert ("stock_became_sellable" in types) == (
        action.stock_sellable_session >= pd.Timestamp(start)
    )
    assert hash_backtest_ledger_payload(result.ledger_payload) == result.ledger_hash


def test_later_purchase_before_old_ex_date_does_not_obtain_earlier_record_entitlements():
    action = _action(ex_date=pd.Timestamp("2024-01-08"))
    result = _runner(actions=(action,), start="2024-01-04").run()
    assert result.trades[0].date == pd.Timestamp("2024-01-05")
    assert result.trades[0].date < action.ex_date
    assert result.holdings[-1]["shares_AAA"] == 100
    assert all(event.shares == 0 for event in result.corporate_actions)
    assert result.daily["nav"].eq(1000).all()


@pytest.mark.parametrize("start", ["2024-01-04", "2024-01-05", "2024-01-08"])
def test_default_runner_still_rejects_unobserved_prior_record_date(start):
    with pytest.raises(RuntimeError, match="record-date 收盘权益快照"):
        _runner(start=start, explicit=False).run()


def test_real_in_window_record_is_observed_without_prestart_zero_override():
    old = _action()
    new = _action(
        action_id="synthetic-real-ownership",
        source_hash="b" * 64,
        record_date=pd.Timestamp("2024-01-08"),
        ex_date=pd.Timestamp("2024-01-09"),
        cash_available_session=pd.Timestamp("2024-01-09"),
        stock_sellable_session=pd.Timestamp("2024-01-10"),
    )
    result = _runner(actions=(old, new), start="2024-01-05").run()
    old_events = [item for item in result.corporate_actions if item.action_id == old.action_id]
    new_events = [item for item in result.corporate_actions if item.action_id == new.action_id]
    assert all(item.shares == 0 for item in old_events)
    assert all(item.shares == 100 for item in new_events)
    assert all(item.event_type != "prestart_zero_entitlement" for item in new_events)
    assert result.total_corporate_action_cash == 100
    assert result.holdings[-1]["shares_AAA"] == 110
    assert result.daily.iloc[-1]["corporate_action_receivable"] == 0
    assert result.daily.iloc[-1]["corporate_action_stock_receivable_shares"] == 0


def test_record_on_first_session_uses_actual_new_account_closing_holdings():
    action = _action(record_date=pd.Timestamp("2024-01-05"), ex_date=pd.Timestamp("2024-01-08"))
    result = _runner(actions=(action,), start="2024-01-05").run()
    assert result.corporate_actions[0].event_type == "entitlement_recognized"
    assert all(event.shares == 0 for event in result.corporate_actions)
    assert result.holdings[-1]["shares_AAA"] == 100


def test_initialization_is_bound_to_cash_start_date_and_unmodified_full_schedule():
    valid = _runner().explicit_account_initialization
    assert valid is not None
    for changed in (
        replace(valid, initial_cash=1001),
        replace(valid, account_start=pd.Timestamp("2024-01-08")),
        replace(valid, corporate_action_schedule_hash="f" * 64),
    ):
        runner = _runner()
        with pytest.raises(ValueError, match="初始化与起始日/现金/完整公司行动日程"):
            DailyBacktestRunner(
                exchange=runner.exchange,
                strategy=runner.strategy,
                init_cash=1000,
                start_date="2024-01-05",
                end_date="2024-01-10",
                corporate_action_mode="explicit",
                explicit_corporate_actions=runner.explicit_corporate_actions,
                explicit_account_initialization=changed,
            )


@pytest.mark.parametrize(
    "date",
    [pd.NaT, None, True, 0, "not-a-date", "2024-01-05T10:00:00", "2024-01-05T00:00:00+08:00"],
)
def test_initialization_rejects_ambiguous_or_intraday_start(date):
    with pytest.raises(CorporateActionInstructionError):
        FreshAccountCorporateActionInitialization(date, 1000, "a" * 64)


@pytest.mark.parametrize("cash", [True, None, -1, 0, float("nan"), float("inf"), "1000"])
def test_initialization_rejects_nonpositive_or_nonnumeric_cash(cash):
    with pytest.raises(CorporateActionInstructionError):
        FreshAccountCorporateActionInitialization(pd.Timestamp("2024-01-05"), cash, "a" * 64)


def test_explicit_new_account_start_must_be_an_actual_execution_session():
    with pytest.raises(RuntimeError, match="实际首个执行会话"):
        _runner(start="2024-01-06").run()


@pytest.mark.parametrize(
    "attribute,value",
    [("holdings", {"AAA": 100}), ("cash", 999), ("corporate_action_receivable", 1.0)],
)
def test_zero_initialization_cannot_be_applied_to_an_existing_account(attribute, value):
    runner = _runner()
    setattr(runner, attribute, value)
    with pytest.raises(RuntimeError, match="未运行的新建空仓账户"):
        runner.run()


def test_versioned_zero_entitlement_audit_is_bound_into_unchanged_ledger_schema():
    runner = _runner()
    result = runner.run()
    initialization = runner.explicit_account_initialization
    assert initialization is not None
    inferred = FreshAccountCorporateActionInitialization(
        pd.Timestamp(result.ledger_payload["start_date"]),
        result.ledger_payload["init_cash"],
        result.ledger_payload["corporate_action_schedule_hash"],
    )
    assert inferred.contract_hash == initialization.contract_hash
    assert result.ledger_payload["corporate_actions"][0]["derivation"] == inferred.ledger_derivation
    modified = dict(result.ledger_payload)
    modified["corporate_actions"] = modified["corporate_actions"][1:]
    assert hash_backtest_ledger_payload(modified) != result.ledger_hash


def test_reconstruction_action_reader_round_trips_zero_initialization_record(monkeypatch):
    from src.evaluation import reconstruction

    runner = _runner()
    result = runner.run()
    frame = pd.DataFrame([asdict(item) for item in result.corporate_actions])
    rows = pd.read_csv(io.StringIO(frame.to_csv(index=False)), keep_default_na=False)
    monkeypatch.setattr(reconstruction, "_read_csv", lambda *_args: rows)
    reconstructed = reconstruction._actions(object())
    assert reconstructed[0].event_type == "prestart_zero_entitlement"
    assert reconstructed[0].derivation == runner.explicit_account_initialization.ledger_derivation
    assert all(item.shares == 0 for item in reconstructed)


def test_explicit_initialization_with_no_prior_event_preserves_existing_ledger_hash():
    action = _action(
        record_date=pd.Timestamp("2024-01-08"),
        ex_date=pd.Timestamp("2024-01-09"),
        cash_available_session=pd.Timestamp("2024-01-09"),
    )
    initialized = _runner(actions=(action,), start="2024-01-05").run()
    original = _runner(actions=(action,), start="2024-01-05", explicit=False).run()
    assert initialized.ledger_hash == original.ledger_hash
    assert initialized.ledger_payload == original.ledger_payload
