from __future__ import annotations

import os
import sqlite3
from datetime import UTC, date, datetime
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.backtest.costs import CostConfig
from src.backtest.runner import DailyBacktestRunner, Strategy
from src.backtest.settlement import A_SHARE_EQUITY_T1_MODEL_ID
from src.data_access import DateWindow, DevDataSession
from src.forward_validation import (
    ForwardObservationError,
    ForwardObservationLedger,
    ForwardReviewAction,
)
from src.forward_validation import ledger as ledger_module

SHA = "a" * 64
STRATEGY_HASH = "b" * 64


def _campaign(ledger: ForwardObservationLedger, *, mode: str = "LIVE_FORWARD"):
    return ledger.register_campaign(
        actor="owner",
        label="candidate-forward",
        candidate_hash="1" * 64,
        strategy_artifact_hash=STRATEGY_HASH,
        execution_contract_hash="2" * 64,
        simulator_hash="3" * 64,
        cost_config_hash="4" * 64,
        universe_contract_hash="5" * 64,
        benchmark_contract_hash="6" * 64,
        protocol_hash="7" * 64,
        mode=mode,
    )


def _session(
    session_day: date,
    *,
    available_at: datetime,
    manifest_hash: str | None = SHA,
) -> DevDataSession:
    session = object.__new__(DevDataSession)
    object.__setattr__(
        session,
        "raw_permit",
        SimpleNamespace(snapshot_manifest_hash=manifest_hash),
    )
    object.__setattr__(
        session,
        "qlib_permit",
        SimpleNamespace(snapshot_manifest_hash=manifest_hash),
    )
    object.__setattr__(
        session,
        "context",
        SimpleNamespace(snapshot_id=f"forward-{session_day.isoformat()}"),
    )
    object.__setattr__(
        session,
        "window",
        DateWindow(session_day, session_day),
    )
    entries = {
        "daily/request-000001.parquet": SimpleNamespace(
            source="tushare.daily",
            event_time=DateWindow(session_day, session_day),
            available_at=available_at,
            fetched_at=available_at,
            as_of=session_day,
            information_date=session_day,
        ),
        "trade_cal/request-000001.parquet": SimpleNamespace(
            source="tushare.trade_cal",
            event_time=DateWindow(session_day, session_day),
            available_at=available_at,
            fetched_at=available_at,
            as_of=session_day,
            information_date=session_day,
        ),
    }
    object.__setattr__(session, "_sealed_raw_entries", entries)
    return session


def _orders() -> list[dict[str, object]]:
    return [{"code": "000001.SZ", "side": "buy", "desired_shares": 100}]


def _runner_signals(signal_day: date, execution_day: date) -> dict[str, object]:
    proof = {
        "schema_version": "quantfactory.runner-close-decision.v1",
        "signal_session": signal_day.isoformat(),
        "execution_session": execution_day.isoformat(),
        "strategy_artifact_hash": STRATEGY_HASH,
        "strategy_action": "REBALANCE",
        "target_weights": {"000001.SZ": 0.5},
        "theoretical_orders": _orders(),
        "predecision_ledger_hash": "f" * 64,
        "data_snapshot": {
            "snapshot_id": f"forward-{signal_day.isoformat()}",
            "manifest_hash": SHA,
            "authorized_window": {
                "start": signal_day.isoformat(),
                "end": signal_day.isoformat(),
            },
            "sealed_data_bound": True,
        },
    }
    proof["decision_hash"] = ledger_module._hash(proof)
    return {
        "representation": "RUNNER_CLOSE_DECISION_V1",
        "runner_close_decision": proof,
    }


def _ledger_payload(signal_day: date, execution_day: date, *, shares: int = 100):
    m2_ledger = {
        "schema_version": 2,
        "init_cash": 1_000_000.0,
        "start_date": signal_day.isoformat(),
        "end_date": execution_day.isoformat(),
        "cost_config": {"commission_rate": 0.00015},
        "corporate_action_mode": "none",
        "use_adjusted_signal_prices": False,
        "settlement_model": A_SHARE_EQUITY_T1_MODEL_ID,
        "daily": [
            {
                "date": signal_day.isoformat(),
                "nav": 1_000_000.0,
                "accounting_invariant_passed": True,
                "settlement_invariant_passed": True,
            },
            {
                "date": execution_day.isoformat(),
                "nav": 1_000_100.0,
                "accounting_invariant_passed": True,
                "settlement_invariant_passed": True,
            },
        ],
        "holdings": [],
        "trades": [],
        "orders": [
            {
                "date": execution_day.isoformat(),
                "submitted_date": signal_day.isoformat(),
                "code": "000001.SZ",
                "side": "buy",
                "desired_shares": shares,
                "dealt_shares": shares,
                "status": "filled",
            }
        ],
        "corporate_actions": [],
    }
    proof = _runner_signals(signal_day, execution_day)["runner_close_decision"]
    envelope = {
        "schema_version": "quantfactory.runner-forward-replay.v1",
        "runner_close_decision_hash": proof["decision_hash"],
        "signal_session": signal_day.isoformat(),
        "execution_session": execution_day.isoformat(),
        "predecision_ledger_hash": proof["predecision_ledger_hash"],
        "data_snapshot": {
            "snapshot_id": f"forward-{execution_day.isoformat()}",
            "manifest_hash": SHA,
            "authorized_window": {
                "start": execution_day.isoformat(),
                "end": execution_day.isoformat(),
            },
            "sealed_data_bound": True,
        },
        "m2_ledger": m2_ledger,
    }
    envelope["replay_hash"] = ledger_module._hash(envelope)
    return envelope


def _monitoring() -> dict[str, object]:
    return {
        "data_latency_seconds": 120.0,
        "signal_drift_l1": 0.0,
        "rejected_order_count": 0,
        "max_volume_participation": 0.01,
        "modeled_slippage_bps": 10.0,
        "turnover_rate": 0.1,
        "nav_difference": 0.0,
    }


def _calendar(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(_session, *, start, end):
        return SimpleNamespace(
            sessions=(date.fromisoformat(str(start)), date.fromisoformat(str(end))),
            calendar_hash="c" * 64,
        )

    monkeypatch.setattr(ledger_module, "load_sealed_market_calendar", load)


def _record_decision(
    ledger: ForwardObservationLedger,
    campaign_id: str,
    signal_day: date,
    execution_day: date,
):
    return ledger.record_decision(
        campaign_id=campaign_id,
        actor="owner",
        data_session=_session(
            signal_day,
            available_at=datetime.combine(signal_day, datetime.min.time(), tzinfo=UTC).replace(
                hour=9
            ),
        ),
        signal_session=signal_day,
        execution_session=execution_day,
        strategy_artifact_hash=STRATEGY_HASH,
        signals=_runner_signals(signal_day, execution_day),
        target_weights={"000001.SZ": 0.5},
        theoretical_orders=_orders(),
    )


def _record_replay(
    ledger: ForwardObservationLedger,
    campaign_id: str,
    decision_hash: str,
    signal_day: date,
    execution_day: date,
    *,
    anomaly_codes: tuple[str, ...] = (),
    unexplained: tuple[str, ...] = (),
):
    return ledger.record_replay(
        campaign_id=campaign_id,
        decision_hash=decision_hash,
        actor="owner",
        data_session=_session(
            execution_day,
            available_at=datetime.combine(
                execution_day,
                datetime.min.time(),
                tzinfo=UTC,
            ).replace(hour=9),
        ),
        m2_ledger_payload=_ledger_payload(signal_day, execution_day),
        monitoring=_monitoring(),
        anomaly_codes=anomaly_codes,
        unexplained_ledger_difference_codes=unexplained,
    )


def test_campaign_is_deterministic_private_and_nested_immutable(tmp_path: Path) -> None:
    path = tmp_path / "forward.sqlite3"
    ledger = ForwardObservationLedger(path)

    first = _campaign(ledger)
    second = _campaign(ledger)

    assert first == second
    assert first.definition["broker_connection"] == "NONE"
    assert first.definition["order_submission"] == "FORBIDDEN"
    with pytest.raises(TypeError):
        first.definition["mode"] = "HISTORICAL_DRILL"
    assert os.stat(path, follow_symlinks=False).st_mode & 0o777 == 0o600
    assert ledger.verify() == 1
    timeline = ledger.events(first.campaign_id)
    assert len(timeline) == 1
    assert timeline[0]["event_type"] == "campaign"
    assert timeline[0]["object_hash"] == first.object_hash


def test_historical_drill_is_replayable_but_never_counts_as_forward(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _calendar(monkeypatch)
    now = datetime(2026, 8, 13, 10, tzinfo=UTC)
    monkeypatch.setattr(ledger_module, "_utc_now", lambda: now)
    ledger = ForwardObservationLedger(tmp_path / "forward.sqlite3")
    campaign = _campaign(ledger, mode="HISTORICAL_DRILL")
    signal_day = date(2024, 1, 2)
    execution_day = date(2024, 1, 3)

    decision = _record_decision(ledger, campaign.campaign_id, signal_day, execution_day)
    assert ledger.decision(campaign.campaign_id, decision.decision_hash) == decision
    replay = _record_replay(
        ledger,
        campaign.campaign_id,
        decision.decision_hash,
        signal_day,
        execution_day,
    )
    report = ledger.report(campaign.campaign_id)

    assert decision.record_mode == "HISTORICAL_DRILL"
    assert replay.observation_status == "HISTORICAL_DRILL"
    assert report.historical_drill_replay_count == 1
    assert report.forward_eligible_replay_count == 0
    assert report.current_consecutive_clean_sessions == 0
    assert report.engineering_20_status == "OBSERVING"


def test_live_decision_freezes_before_next_data_and_retries_idempotently_next_day(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _calendar(monkeypatch)
    clock = {"now": datetime(2026, 8, 12, 10, tzinfo=UTC)}
    monkeypatch.setattr(ledger_module, "_utc_now", lambda: clock["now"])
    ledger = ForwardObservationLedger(tmp_path / "forward.sqlite3")
    campaign = _campaign(ledger)
    signal_day = date(2026, 8, 12)
    execution_day = date(2026, 8, 13)

    decision = _record_decision(ledger, campaign.campaign_id, signal_day, execution_day)
    clock["now"] = datetime(2026, 8, 13, 10, tzinfo=UTC)
    retry = _record_decision(ledger, campaign.campaign_id, signal_day, execution_day)
    replay = _record_replay(
        ledger,
        campaign.campaign_id,
        decision.decision_hash,
        signal_day,
        execution_day,
    )

    assert retry == decision
    assert decision.recorded_at < datetime.fromisoformat(
        replay.execution_data["daily_session_earliest_available_at"]
    )
    assert replay.observation_status == "FORWARD_ELIGIBLE"
    assert replay.submitted_orders_hash == decision.theoretical_orders_hash
    assert ledger.report(campaign.campaign_id).forward_eligible_replay_count == 1
    assert ledger.verify() == 3


def test_live_backfill_legacy_data_and_post_signal_information_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        ledger_module,
        "_utc_now",
        lambda: datetime(2026, 8, 13, 10, tzinfo=UTC),
    )
    ledger = ForwardObservationLedger(tmp_path / "forward.sqlite3")
    campaign = _campaign(ledger)

    with pytest.raises(ForwardObservationError, match="当日首次固化"):
        _record_decision(
            ledger,
            campaign.campaign_id,
            date(2026, 8, 12),
            date(2026, 8, 13),
        )

    with pytest.raises(ForwardObservationError, match="legacy/unsealed"):
        ledger.record_decision(
            campaign_id=campaign.campaign_id,
            actor="owner",
            data_session=_session(
                date(2026, 8, 13),
                available_at=datetime(2026, 8, 13, 9, tzinfo=UTC),
                manifest_hash=None,
            ),
            signal_session="2026-08-13",
            execution_session="2026-08-14",
            strategy_artifact_hash=STRATEGY_HASH,
            signals={},
            target_weights={},
            theoretical_orders=[],
        )

    future_session = _session(
        date(2026, 8, 13),
        available_at=datetime(2026, 8, 13, 11, tzinfo=UTC),
    )
    with pytest.raises(ForwardObservationError, match="recorded_at 之后"):
        ledger.record_decision(
            campaign_id=campaign.campaign_id,
            actor="owner",
            data_session=future_session,
            signal_session="2026-08-13",
            execution_session="2026-08-14",
            strategy_artifact_hash=STRATEGY_HASH,
            signals={},
            target_weights={},
            theoretical_orders=[],
        )


def test_live_decision_requires_untampered_runner_close_proof(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    signal_day = date(2026, 8, 13)
    execution_day = date(2026, 8, 14)
    monkeypatch.setattr(
        ledger_module,
        "_utc_now",
        lambda: datetime(2026, 8, 13, 10, tzinfo=UTC),
    )
    ledger = ForwardObservationLedger(tmp_path / "forward.sqlite3")
    campaign = _campaign(ledger)
    session = _session(
        signal_day,
        available_at=datetime(2026, 8, 13, 9, tzinfo=UTC),
    )

    with pytest.raises(ForwardObservationError, match="Runner 收盘冻结"):
        ledger.record_decision(
            campaign_id=campaign.campaign_id,
            actor="owner",
            data_session=session,
            signal_session=signal_day,
            execution_session=execution_day,
            strategy_artifact_hash=STRATEGY_HASH,
            signals={"000001.SZ": 1.0},
            target_weights={"000001.SZ": 0.5},
            theoretical_orders=_orders(),
        )

    tampered = _runner_signals(signal_day, execution_day)
    tampered["runner_close_decision"]["target_weights"] = {"000001.SZ": 0.4}
    with pytest.raises(ForwardObservationError, match="权重/订单"):
        ledger.record_decision(
            campaign_id=campaign.campaign_id,
            actor="owner",
            data_session=session,
            signal_session=signal_day,
            execution_session=execution_day,
            strategy_artifact_hash=STRATEGY_HASH,
            signals=tampered,
            target_weights={"000001.SZ": 0.5},
            theoretical_orders=_orders(),
        )

    assert ledger.verify() == 1


def test_live_decision_accepts_proof_emitted_by_same_runner_kernel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    signal_day = date(2026, 8, 13)
    execution_day = date(2026, 8, 14)
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(signal_day), "000001.SZ")],
        names=["datetime", "instrument"],
    )
    quotes = pd.DataFrame(
        {
            "$open": [10.0],
            "$high": [10.0],
            "$low": [10.0],
            "$close": [10.0],
            "$pre_close": [10.0],
            "$volume": [10_000.0],
            "$factor": [1.0],
            "$adj_open": [10.0],
            "$adj_high": [10.0],
            "$adj_low": [10.0],
            "$adj_close": [10.0],
            "$adj_pre_close": [10.0],
            "suspended": [False],
            "limit_buy": [False],
            "limit_sell": [False],
        },
        index=index,
    )

    class TargetStrategy(Strategy):
        def generate_target(self, trade_date, current_holdings, history, cash):
            return {"000001.SZ": 0.5}

    exchange = SimpleNamespace(
        quote_df=quotes,
        start_time=pd.Timestamp(signal_day),
        end_time=pd.Timestamp(signal_day),
        data_manifest={
            "snapshot_id": f"forward-{signal_day.isoformat()}",
            "manifest_hash": SHA,
            "authorized_window": {
                "start": signal_day.isoformat(),
                "end": signal_day.isoformat(),
            },
        },
    )
    runner = DailyBacktestRunner(
        exchange=exchange,
        strategy=TargetStrategy(),
        init_cash=10_000.0,
        cost_cfg=CostConfig(
            commission_rate=0.0,
            commission_min=0.0,
            stamp_tax_rate=0.0,
            transfer_fee_rate=0.0,
            slippage_rate=0.0,
            trade_unit=100,
            volume_participation=1.0,
            volume_reference="none",
            stamp_tax_mode="fixed",
            transfer_fee_mode="fixed",
        ),
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    )
    _, frozen = runner.run_to_close(
        execution_session=execution_day.isoformat(),
        strategy_artifact_hash=STRATEGY_HASH,
    )

    monkeypatch.setattr(
        ledger_module,
        "_utc_now",
        lambda: datetime(2026, 8, 13, 10, tzinfo=UTC),
    )
    ledger = ForwardObservationLedger(tmp_path / "forward.sqlite3")
    campaign = _campaign(ledger)
    payload = frozen.to_forward_payload()
    recorded = ledger.record_decision(
        campaign_id=campaign.campaign_id,
        actor="owner",
        data_session=_session(
            signal_day,
            available_at=datetime(2026, 8, 13, 9, tzinfo=UTC),
        ),
        signal_session=signal_day,
        execution_session=execution_day,
        strategy_artifact_hash=STRATEGY_HASH,
        signals=payload["signals"],
        target_weights=payload["target_weights"],
        theoretical_orders=payload["theoretical_orders"],
    )

    assert recorded.signals["runner_close_decision"]["decision_hash"] == (frozen.decision_hash)
    assert recorded.theoretical_orders[0]["desired_shares"] == 500


def test_live_runner_decision_replays_through_same_kernel_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    signal_day = date(2026, 8, 13)
    execution_day = date(2026, 8, 14)

    def quotes(dates: tuple[date, ...]) -> pd.DataFrame:
        index = pd.MultiIndex.from_tuples(
            [(pd.Timestamp(day), "000001.SZ") for day in dates],
            names=["datetime", "instrument"],
        )
        values = [10.0 + position for position in range(len(dates))]
        return pd.DataFrame(
            {
                "$open": values,
                "$high": values,
                "$low": values,
                "$close": values,
                "$pre_close": values,
                "$volume": [10_000.0] * len(dates),
                "$factor": [1.0] * len(dates),
                "$adj_open": values,
                "$adj_high": values,
                "$adj_low": values,
                "$adj_close": values,
                "$adj_pre_close": values,
                "suspended": [False] * len(dates),
                "limit_buy": [False] * len(dates),
                "limit_sell": [False] * len(dates),
            },
            index=index,
        )

    class TargetStrategy(Strategy):
        def generate_target(self, trade_date, current_holdings, history, cash):
            return {"000001.SZ": 0.5}

    cost = CostConfig(
        commission_rate=0.0,
        commission_min=0.0,
        stamp_tax_rate=0.0,
        transfer_fee_rate=0.0,
        slippage_rate=0.0,
        trade_unit=100,
        volume_participation=1.0,
        volume_reference="none",
        stamp_tax_mode="fixed",
        transfer_fee_mode="fixed",
    )
    frozen_exchange = SimpleNamespace(
        quote_df=quotes((signal_day,)),
        start_time=pd.Timestamp(signal_day),
        end_time=pd.Timestamp(signal_day),
        data_manifest={
            "snapshot_id": f"forward-{signal_day.isoformat()}",
            "manifest_hash": SHA,
            "authorized_window": {
                "start": signal_day.isoformat(),
                "end": signal_day.isoformat(),
            },
        },
    )
    frozen_runner = DailyBacktestRunner(
        exchange=frozen_exchange,
        strategy=TargetStrategy(),
        init_cash=10_000.0,
        cost_cfg=cost,
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    )
    _, frozen = frozen_runner.run_to_close(
        execution_session=execution_day.isoformat(),
        strategy_artifact_hash=STRATEGY_HASH,
    )

    clock = {"now": datetime(2026, 8, 13, 10, tzinfo=UTC)}
    monkeypatch.setattr(ledger_module, "_utc_now", lambda: clock["now"])
    ledger = ForwardObservationLedger(tmp_path / "forward.sqlite3")
    campaign = _campaign(ledger)
    signal_session = _session(
        signal_day,
        available_at=datetime(2026, 8, 13, 9, tzinfo=UTC),
    )
    decision_payload = frozen.to_forward_payload()
    recorded = ledger.record_decision(
        campaign_id=campaign.campaign_id,
        actor="owner",
        data_session=signal_session,
        signal_session=signal_day,
        execution_session=execution_day,
        strategy_artifact_hash=STRATEGY_HASH,
        signals=decision_payload["signals"],
        target_weights=decision_payload["target_weights"],
        theoretical_orders=decision_payload["theoretical_orders"],
    )

    replay_exchange = SimpleNamespace(
        quote_df=quotes((signal_day, execution_day)),
        start_time=pd.Timestamp(signal_day),
        end_time=pd.Timestamp(execution_day),
        data_manifest={
            "snapshot_id": f"forward-{execution_day.isoformat()}",
            "manifest_hash": "d" * 64,
            "authorized_window": {
                "start": signal_day.isoformat(),
                "end": execution_day.isoformat(),
            },
        },
    )
    replay_runner = DailyBacktestRunner(
        exchange=replay_exchange,
        strategy=TargetStrategy(),
        init_cash=10_000.0,
        cost_cfg=cost,
        corporate_action_mode="none",
        use_adjusted_signal_prices=False,
    )
    _, runner_replay = replay_runner.run_forward_replay(frozen)

    clock["now"] = datetime(2026, 8, 14, 10, tzinfo=UTC)
    execution_session = _session(
        execution_day,
        available_at=datetime(2026, 8, 14, 9, tzinfo=UTC),
        manifest_hash="d" * 64,
    )
    object.__setattr__(execution_session, "window", DateWindow(signal_day, execution_day))
    for entry in execution_session._sealed_raw_entries.values():
        entry.event_time = DateWindow(signal_day, execution_day)
    _calendar(monkeypatch)

    replay = ledger.record_replay(
        campaign_id=campaign.campaign_id,
        decision_hash=recorded.decision_hash,
        actor="owner",
        data_session=execution_session,
        m2_ledger_payload=runner_replay.to_dict(),
        monitoring=_monitoring(),
    )

    assert replay.observation_status == "FORWARD_ELIGIBLE"
    assert replay.submitted_orders_hash == recorded.theoretical_orders_hash
    assert replay.orders[0]["dealt_shares"] == 500
    assert ledger.verify() == 3


def test_live_replay_rejects_handwritten_m2_ledger(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    signal_day = date(2026, 8, 12)
    execution_day = date(2026, 8, 13)
    clock = {"now": datetime(2026, 8, 12, 10, tzinfo=UTC)}
    monkeypatch.setattr(ledger_module, "_utc_now", lambda: clock["now"])
    ledger = ForwardObservationLedger(tmp_path / "forward.sqlite3")
    campaign = _campaign(ledger)
    decision = _record_decision(
        ledger,
        campaign.campaign_id,
        signal_day,
        execution_day,
    )
    clock["now"] = datetime(2026, 8, 13, 10, tzinfo=UTC)
    _calendar(monkeypatch)
    envelope = _ledger_payload(signal_day, execution_day)

    with pytest.raises(ForwardObservationError, match="Runner 原生回放"):
        ledger.record_replay(
            campaign_id=campaign.campaign_id,
            decision_hash=decision.decision_hash,
            actor="owner",
            data_session=_session(
                execution_day,
                available_at=datetime(2026, 8, 13, 9, tzinfo=UTC),
            ),
            m2_ledger_payload=envelope["m2_ledger"],
            monitoring=_monitoring(),
        )


def test_replay_rejects_changed_orders_nonadjacent_calendar_and_bad_m2_invariants(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clock = {"now": datetime(2026, 8, 12, 10, tzinfo=UTC)}
    monkeypatch.setattr(ledger_module, "_utc_now", lambda: clock["now"])
    ledger = ForwardObservationLedger(tmp_path / "forward.sqlite3")
    campaign = _campaign(ledger)
    decision = _record_decision(
        ledger,
        campaign.campaign_id,
        date(2026, 8, 12),
        date(2026, 8, 13),
    )
    clock["now"] = datetime(2026, 8, 13, 10, tzinfo=UTC)
    _calendar(monkeypatch)

    with pytest.raises(ForwardObservationError, match="理论订单集合"):
        ledger.record_replay(
            campaign_id=campaign.campaign_id,
            decision_hash=decision.decision_hash,
            actor="owner",
            data_session=_session(
                date(2026, 8, 13),
                available_at=datetime(2026, 8, 13, 9, tzinfo=UTC),
            ),
            m2_ledger_payload=_ledger_payload(
                date(2026, 8, 12),
                date(2026, 8, 13),
                shares=200,
            ),
            monitoring=_monitoring(),
        )

    bad = _ledger_payload(date(2026, 8, 12), date(2026, 8, 13))
    bad["m2_ledger"]["daily"][1]["settlement_invariant_passed"] = False
    bad["replay_hash"] = ledger_module._hash(
        {key: value for key, value in bad.items() if key != "replay_hash"}
    )
    replay = ledger.record_replay(
        campaign_id=campaign.campaign_id,
        decision_hash=decision.decision_hash,
        actor="owner",
        data_session=_session(
            date(2026, 8, 13),
            available_at=datetime(2026, 8, 13, 9, tzinfo=UTC),
        ),
        m2_ledger_payload=bad,
        monitoring=_monitoring(),
    )
    assert "M2_SETTLEMENT_INVARIANT_NOT_PROVEN" in (replay.unexplained_ledger_difference_codes)

    second = ForwardObservationLedger(tmp_path / "second.sqlite3")
    second_campaign = _campaign(second)
    clock["now"] = datetime(2026, 8, 12, 10, tzinfo=UTC)
    second_decision = _record_decision(
        second,
        second_campaign.campaign_id,
        date(2026, 8, 12),
        date(2026, 8, 13),
    )
    clock["now"] = datetime(2026, 8, 13, 10, tzinfo=UTC)
    monkeypatch.setattr(
        ledger_module,
        "load_sealed_market_calendar",
        lambda *_args, **_kwargs: SimpleNamespace(
            sessions=(date(2026, 8, 12), date(2026, 8, 12), date(2026, 8, 13)),
            calendar_hash="c" * 64,
        ),
    )
    with pytest.raises(ForwardObservationError, match="相邻 SSE"):
        _record_replay(
            second,
            second_campaign.campaign_id,
            second_decision.decision_hash,
            date(2026, 8, 12),
            date(2026, 8, 13),
        )


def test_sixty_forward_sessions_require_anomaly_explanation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _calendar(monkeypatch)
    sessions = [item.date() for item in pd.bdate_range("2026-01-05", periods=61)]
    clock = {"now": datetime.combine(sessions[0], datetime.min.time(), tzinfo=UTC)}
    monkeypatch.setattr(ledger_module, "_utc_now", lambda: clock["now"])
    ledger = ForwardObservationLedger(tmp_path / "forward.sqlite3")
    campaign = _campaign(ledger)
    anomaly_replay = None

    for index, (signal_day, execution_day) in enumerate(pairwise(sessions)):
        clock["now"] = datetime.combine(signal_day, datetime.min.time(), tzinfo=UTC).replace(
            hour=10
        )
        decision = _record_decision(
            ledger,
            campaign.campaign_id,
            signal_day,
            execution_day,
        )
        clock["now"] = datetime.combine(
            execution_day,
            datetime.min.time(),
            tzinfo=UTC,
        ).replace(hour=10)
        replay = _record_replay(
            ledger,
            campaign.campaign_id,
            decision.decision_hash,
            signal_day,
            execution_day,
            anomaly_codes=("DATA_DELAY_EXPLAINED_LATER",) if index == 0 else (),
        )
        anomaly_replay = anomaly_replay or replay

    blocked = ledger.report(campaign.campaign_id)
    assert blocked.current_consecutive_clean_sessions == 60
    assert blocked.engineering_20_status == "PASSED"
    assert blocked.behavior_60_status == "BLOCKED_UNEXPLAINED_ANOMALIES"
    assert blocked.research_ready is False

    ledger.record_review(
        campaign_id=campaign.campaign_id,
        target_hash=anomaly_replay.replay_hash,
        action=ForwardReviewAction.EXPLAIN,
        actor="owner",
        reason="供应商在计划维护窗口内延迟，已核对原始接收时间与完整点位",
        anomaly_code="DATA_DELAY_EXPLAINED_LATER",
    )
    observed = ledger.report(campaign.campaign_id)
    assert observed.behavior_60_status == "OBSERVED"
    assert observed.unresolved_anomalies == ()
    assert observed.current_consecutive_clean_sessions == 60
    assert observed.research_ready is False


def test_hash_chain_and_sql_triggers_detect_tamper(tmp_path: Path) -> None:
    path = tmp_path / "forward.sqlite3"
    ledger = ForwardObservationLedger(path)
    _campaign(ledger)

    connection = sqlite3.connect(path)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        connection.execute("UPDATE forward_events SET object_json = '{}' WHERE sequence = 1")
    connection.execute("DROP TRIGGER forward_events_no_update")
    connection.execute("UPDATE forward_events SET object_json = '{}' WHERE sequence = 1")
    connection.commit()
    connection.close()

    with pytest.raises(ForwardObservationError, match="object_hash"):
        ledger.verify()


def test_symlink_database_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target.sqlite3"
    target.write_bytes(b"")
    link = tmp_path / "link.sqlite3"
    link.symlink_to(target)

    with pytest.raises((ValueError, ForwardObservationError), match="symlink|唯一私有"):
        ForwardObservationLedger(link)


def test_ledger_never_recreates_a_deleted_database(tmp_path: Path) -> None:
    path = tmp_path / "forward.sqlite3"
    ledger = ForwardObservationLedger(path)
    path.unlink()

    with pytest.raises(ForwardObservationError, match="数据库缺失"):
        ledger.verify()
    assert not path.exists()
