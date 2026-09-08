from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data_access import DateWindow
from src.data_access.types import AccessPurpose, DataPlane
from src.data_layer import corporate_action_readiness as readiness
from src.data_layer.corporate_action_references import ReviewedCorporateReference
from src.data_layer.index_universe import IndexConstituentSnapshot, PointInTimeIndexUniverse
from tests.test_corporate_action_reconciliation import (
    AUTHORIZED,
    _event,
    _exchange,
    _ledger,
    _quotes,
)

SESSIONS = (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))
WINDOW = DateWindow("2024-01-03", "2024-01-04")


def _inputs(monkeypatch, *, events=None, quotes=None):
    frame = _quotes() if quotes is None else quotes
    session = _exchange(frame).data_session
    monkeypatch.setattr(
        "src.backtest.quote_provider.FileQuoteProvider",
        lambda **_: SimpleNamespace(build_quote_df=lambda: frame),
    )
    object.__setattr__(
        session, "context", SimpleNamespace(plane=DataPlane.DEV, purpose=AccessPurpose.DEMO)
    )
    ledger = _ledger(events if events is not None else (_event(bonus=None, transfer=None),))
    monkeypatch.setattr(readiness, "load_dividend_event_ledger", lambda _: ledger)
    monkeypatch.setattr(
        readiness, "validate_sealed_trade_calendar_shards", lambda *_, **__: SESSIONS
    )
    monkeypatch.setattr(
        readiness,
        "_load_lifecycle",
        lambda *_, **__: ({"000001.SZ": (date(2000, 1, 1), None, "L")}, []),
    )
    universe = PointInTimeIndexUniverse(
        "000300.SH", (IndexConstituentSnapshot("2024-01-02", {"000001.SZ": 100.0}),), AUTHORIZED
    )
    monkeypatch.setattr(readiness, "load_point_in_time_index_universe", lambda *_: universe)
    return session


def _prepare(
    monkeypatch,
    *,
    events=None,
    quotes=None,
    cash_policy=readiness.DEV_PROVIDER_REPORTED_NET,
    reviewed_references=(),
    reviewed_corrections=(),
    account_class=None,
):
    session = _inputs(monkeypatch, events=events, quotes=quotes)
    return readiness.prepare_dev_corporate_actions(
        session,
        window=WINDOW,
        index_code="000300.SH",
        cash_policy=cash_policy,
        reviewed_references=reviewed_references,
        reviewed_corrections=reviewed_corrections,
        account_class=account_class,
    )


def test_cash_only_zero_total_does_not_fill_null_components_or_historical_availability(monkeypatch):
    prepared = _prepare(monkeypatch)
    (instruction,) = prepared.require_complete_instructions()
    assert instruction.net_cash_per_share == pytest.approx(0.08)
    assert instruction.cash_available_session.date() == date(2024, 1, 3)
    report = prepared.to_dict()
    event = report["events"][0]
    assert event["event"]["stock_bonus_rate"] is None
    assert event["event"]["capital_transfer_rate"] is None
    assert event["event"]["available_at"].startswith("2026-")
    assert event["price_checks"]["record_date_matches_previous_session"] is True
    assert instruction.source_hash == event["instruction_source_hash"]
    assert instruction.source_hash == readiness._hash(
        report["event_groups"][0]["instruction_source_provenance"]
    )
    assert report["research_ready"] is False
    assert report["personal_account_final_after_tax"] is False
    event["event"]["cash_after_tax_per_share"] = 999
    assert prepared.to_dict()["events"][0]["event"]["cash_after_tax_per_share"] != 999


def test_account_cash_policy_is_explicit_and_unresolved_never_yields_cash(monkeypatch):
    prepared = _prepare(monkeypatch, cash_policy="UNRESOLVED")
    assert not prepared.instructions
    with pytest.raises(readiness.CorporateActionReadinessError, match="account_cash_policy"):
        prepared.require_complete_instructions()


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"pay_date": None}, "pay_date_not_in_authorized_source_calendar"),
        ({"record_date": date(2024, 1, 1)}, "record_date_not_previous_source_session"),
        ({"cash_after_tax_per_share": None}, "explicit_cash_fields_missing_or_inconsistent"),
        (
            {
                "stock_dividend_rate": 0.3,
                "stock_bonus_rate": None,
                "capital_transfer_rate": 0.4,
                "stock_list_date": date(2024, 1, 3),
            },
            "known_stock_component_exceeds_total",
        ),
        (
            {
                "stock_dividend_rate": 0.3,
                "stock_bonus_rate": 0.1,
                "capital_transfer_rate": 0.3,
                "stock_list_date": date(2024, 1, 3),
            },
            "stock_components_do_not_sum_exactly",
        ),
        ({"stock_bonus_rate": 0.1}, "zero_total_stock_conflicts_with_component"),
    ],
)
def test_missing_or_conflicting_terms_block_before_execution(monkeypatch, changes, expected):
    prepared = _prepare(monkeypatch, events=(replace(_event(), **changes),))
    assert not prepared.instructions
    assert expected in prepared.to_dict()["events"][0]["blockers"]
    with pytest.raises(readiness.CorporateActionReadinessError):
        prepared.require_complete_instructions()


def test_factor_cannot_supply_cash_or_override_official_pre_close(monkeypatch):
    prepared = _prepare(monkeypatch, quotes=_quotes(pre_close=9.8))
    assert not prepared.instructions
    assert (
        "event_formula_disagrees_with_official_pre_close"
        in prepared.to_dict()["event_blocker_counts"]
    )


def test_nonidentical_same_date_events_never_double_credit(monkeypatch):
    prepared = _prepare(
        monkeypatch,
        events=(_event(), replace(_event(event_id="3" * 64), cash_after_tax_per_share=0.09)),
    )
    assert not prepared.instructions
    assert prepared.to_dict()["event_blocker_counts"]["event_group_not_uniquely_resolved"] == 2


def test_unique_economic_match_rejects_mismatched_row_without_summing(monkeypatch):
    prepared = _prepare(monkeypatch, events=(_event(), _event(event_id="3" * 64, cash=0.2)))
    (instruction,) = prepared.require_complete_instructions()
    assert instruction.net_cash_per_share == pytest.approx(0.08)
    rows = prepared.to_dict()["events"]
    assert len(rows) == 2
    assert rows[1]["resolution"] == "REJECTED_BY_INDEPENDENT_MARKET_REFERENCES"
    assert rows[1]["row_check_reasons"] == ["event_formula_disagrees_with_official_pre_close"]


def test_equivalent_economics_across_distinct_fiscal_rows_only_one_instruction(monkeypatch):
    prepared = _prepare(
        monkeypatch,
        events=(_event(), replace(_event(event_id="3" * 64), end_date=date(2023, 6, 30))),
    )
    assert len(prepared.require_complete_instructions()) == 1
    assert len(prepared.to_dict()["event_groups"][0]["equivalent_row_hashes"]) == 2


def test_total_stock_ratio_used_without_inventing_tax_classification(monkeypatch):
    event = _event(stock=0.1, bonus=None, transfer=0.1)
    prepared = _prepare(monkeypatch, events=(event,), quotes=_quotes(pre_close=9.0))
    (instruction,) = prepared.require_complete_instructions()
    assert instruction.stock_ratio_per_share == 0.1
    assert prepared.to_dict()["events"][0]["event"]["stock_bonus_rate"] is None


def test_exact_duplicate_source_marker_kept_without_duplicate_entitlement(monkeypatch):
    prepared = _prepare(monkeypatch, events=(_event(anomalies=("provider_exact_duplicate_row",)),))
    assert len(prepared.require_complete_instructions()) == 1
    assert prepared.to_dict()["events"][0]["event"]["anomalies"] == ["provider_exact_duplicate_row"]


def test_missing_ex_date_in_window_cannot_disappear_from_preflight(monkeypatch):
    prepared = _prepare(
        monkeypatch, events=(replace(_event(), ex_date=None),), quotes=_quotes(pre_close=10.0)
    )
    report = prepared.to_dict()
    assert len(report["unlocated_events"]) == 1
    assert "implemented_event_in_window_missing_ex_date" in report["execution_blockers"]


def test_source_factor_revision_remains_evidence_not_fabricated_dividend(monkeypatch):
    prepared = _prepare(
        monkeypatch, events=(), quotes=_quotes(pre_close=10.0, current_factor=1.0001)
    )
    assert not prepared.instructions
    assert (
        prepared.to_dict()["market_transition_gaps"][0]["classification"]
        == "SOURCE_FACTOR_PRECISION_OR_VERSION_CHANGE"
    )
    assert prepared.require_complete_instructions() == ()
    assert len(prepared.revisions) == 1
    assert prepared.revisions[0].previous_close == prepared.revisions[0].official_pre_close


def test_revision_requires_actual_observed_quote_conversion(monkeypatch):
    frame = _quotes(pre_close=10.0, current_factor=1.0001)
    frame.loc[(frame.index.levels[0][1], "000001.SZ"), "pre_close_observed"] = False
    with pytest.raises(readiness.CorporateActionReadinessError, match="Qlib float32"):
        _prepare(monkeypatch, events=(), quotes=frame)


def test_economic_reference_change_without_event_cannot_be_zero_effect_revision(monkeypatch):
    prepared = _prepare(monkeypatch, events=(), quotes=_quotes(pre_close=9.9))
    assert not prepared.instructions
    assert not prepared.revisions
    with pytest.raises(readiness.CorporateActionReadinessError, match="market_transitions"):
        prepared.require_complete_instructions()


def test_factor_reference_rounding_does_not_replace_observed_cash_entitlement(monkeypatch):
    prepared = _prepare(monkeypatch, quotes=_quotes(current_factor=10.0 / 9.91))
    (instruction,) = prepared.require_complete_instructions()
    assert instruction.net_cash_per_share == pytest.approx(0.08)
    assert (
        prepared.to_dict()["events"][0]["price_checks"]["factor_reference_price_tick_match"]
        is False
    )


def test_research_session_and_window_expansion_rejected_before_source_read(monkeypatch):
    session = _inputs(monkeypatch)
    with pytest.raises(readiness.CorporateActionReadinessError, match="越出"):
        readiness.prepare_dev_corporate_actions(
            session,
            window=DateWindow("2023-01-01", "2024-01-04"),
            index_code="000300.SH",
            cash_policy=readiness.DEV_PROVIDER_REPORTED_NET,
        )
    object.__setattr__(
        session, "context", SimpleNamespace(plane=DataPlane.DEV, purpose=AccessPurpose.RESEARCH)
    )
    with pytest.raises(readiness.CorporateActionReadinessError, match="未认证 DEV"):
        readiness.prepare_dev_corporate_actions(
            session,
            window=WINDOW,
            index_code="000300.SH",
            cash_policy=readiness.DEV_PROVIDER_REPORTED_NET,
        )


def _reviewed_reference(**changes):
    payload = {
        "code": "000001.SZ",
        "record_date": "2024-01-02",
        "ex_date": "2024-01-03",
        "pay_date": "2024-01-03",
        "gross_cash_per_share": "0.1",
        "stock_ratio_per_share": "0",
        "reference_cash_per_share": "0.09",
        "reference_stock_ratio_per_share": "0",
        "source_sha256": "e" * 64,
        "authority": "OPERATOR_REVIEWED_PUBLIC_NOTICE_DEV_ONLY",
        "research_ready": False,
    }
    payload.update(changes)
    return ReviewedCorporateReference(json.dumps(payload, sort_keys=True))


def test_reviewed_notice_changes_only_reference_cash_never_entitlement(monkeypatch):
    notice = _reviewed_reference()
    prepared = _prepare(monkeypatch, quotes=_quotes(pre_close=9.91), reviewed_references=(notice,))
    (instruction,) = prepared.require_complete_instructions()
    assert instruction.net_cash_per_share == pytest.approx(0.08)
    row = prepared.to_dict()["events"][0]
    assert row["price_checks"]["standard_event_pre_close"] == "9.9"
    assert row["price_checks"]["reconciled_reference_pre_close"] == "9.91"
    assert row["reviewed_notice_hash"] == notice.source_hash


def test_notice_for_other_terms_cannot_fix_mismatched_event(monkeypatch):
    notice = _reviewed_reference(gross_cash_per_share="0.2")
    prepared = _prepare(monkeypatch, quotes=_quotes(pre_close=9.91), reviewed_references=(notice,))
    assert not prepared.instructions
    assert prepared.to_dict()["events"][0]["reviewed_public_notice"] is None


def test_multiple_matching_reviewed_notices_fail_closed(monkeypatch):
    notice = _reviewed_reference()
    prepared = _prepare(monkeypatch, reviewed_references=(notice, notice))
    assert not prepared.instructions
    assert "multiple_reviewed_notices_match_event" in prepared.to_dict()["event_blocker_counts"]


@pytest.mark.parametrize("reverse", [False, True])
def test_notice_match_is_bound_independently_to_each_candidate(monkeypatch, reverse):
    notice = _reviewed_reference()
    events = (_event(), _event(event_id="3" * 64, cash=0.2))
    prepared = _prepare(
        monkeypatch,
        events=events[::-1] if reverse else events,
        quotes=_quotes(pre_close=9.91),
        reviewed_references=(notice,),
    )
    (instruction,) = prepared.require_complete_instructions()
    assert instruction.net_cash_per_share == pytest.approx(0.08)
    rows = prepared.to_dict()["events"]
    for row in rows:
        matches = row["event"]["cash_before_tax_per_share"] == 0.1
        assert (row["reviewed_public_notice"] is not None) == matches
        assert (row["price_checks"]["reference_basis"] == "REVIEWED_PUBLIC_NOTICE") == matches


@pytest.mark.parametrize(
    "account_class, succeeds", [(None, False), ("OTHER", False), ("RETAIL", True)]
)
def test_account_class_specific_notice_requires_explicit_matching_scenario(
    monkeypatch, account_class, succeeds
):
    prepared = _prepare(
        monkeypatch,
        quotes=_quotes(pre_close=9.91),
        account_class=account_class,
        reviewed_references=(_reviewed_reference(required_account_class="RETAIL"),),
    )
    assert prepared.to_dict()["complete_dev_schedule"] is succeeds
    assert prepared.to_dict()["account_class"] == account_class


def test_official_correction_preserves_provider_parent_and_receipt_timestamp(monkeypatch, tmp_path):
    from src.data_layer.corporate_action_corrections import (
        CASH_POLICY,
        SCHEMA,
        TAX_TREATMENT,
        load_reviewed_corporate_corrections,
    )

    event = replace(_event(), cash_after_tax_per_share=0.1)
    pdf = b"%PDF-1.7 synthetic test notice"
    (tmp_path / "notice.pdf").write_bytes(pdf)
    entry = {
        "code": event.code,
        "notice_date": "2024-01-01",
        "record_date": "2024-01-02",
        "ex_date": "2024-01-03",
        "pay_date": "2024-01-03",
        "provider_event_id": event.event_id,
        "provider_source_relative_path": event.source_relative_path,
        "provider_source_row_ordinal": event.source_row_ordinal,
        "provider_gross_cash_per_share": "0.1",
        "provider_net_cash_per_share": "0.1",
        "provider_stock_ratio_per_share": "0",
        "gross_cash_per_share": "0.3",
        "constituent_cash_per_share": ["0.2", "0.1"],
        "stock_ratio_per_share": "0",
        "cash_policy": CASH_POLICY,
        "tax_treatment": TAX_TREATMENT,
        "source_url": "https://static.cninfo.com.cn/finalpage/2024-01-01/notice.PDF",
        "source_sha256": hashlib.sha256(pdf).hexdigest(),
        "source_file": "notice.pdf",
        "evidence_pages": [1],
        "extraction_note": "Synthetic correction test only.",
    }
    (tmp_path / "corrections.json").write_text(
        json.dumps({"schema_version": SCHEMA, "entries": [entry]})
    )
    corrections = load_reviewed_corporate_corrections(tmp_path)
    prepared = _prepare(
        monkeypatch,
        events=(event,),
        quotes=_quotes(pre_close=9.7),
        reviewed_corrections=corrections,
    )
    (action,) = prepared.require_complete_instructions()
    assert action.net_cash_per_share == 0.3
    row = prepared.to_dict()["events"][0]
    assert row["event"] == readiness._event_dict(event)
    assert row["event"]["available_at"].startswith("2026-")
    assert row["reviewed_official_correction"]["provider_parent_count"] == 1
    assert row["price_checks"]["standard_event_pre_close"] == "9.9"
    assert row["price_checks"]["reconciled_reference_pre_close"] == "9.7"


def _suspended_fixture(monkeypatch, *, missing_proof=False, unknown_quote=False):
    from src.backtest.a_share_rules import MarketDataState

    frame = _quotes()
    frame["$open"] = 10.0
    frame["$volume"] = 1000.0
    frame["market_state_known"] = True
    frame["suspended"] = False
    key = (pd.Timestamp(SESSIONS[1]), "000001.SZ")
    frame.loc[key, ["$close", "$open", "$volume"]] = np.nan
    frame.loc[key, "market_state_code"] = int(
        MarketDataState.UNKNOWN_NO_QUOTE if unknown_quote else MarketDataState.SUSPENDED
    )
    frame.loc[key, "suspended"] = True
    session = _inputs(monkeypatch, quotes=frame)
    monkeypatch.setattr(readiness, "_execution_quote_states", lambda _, quotes, **__: quotes)
    market = SimpleNamespace(daily={("000001.SZ", SESSIONS[0]): SimpleNamespace(close=10.0)})
    proof = {
        "code": "000001.SZ",
        "date": str(SESSIONS[1]),
        "source_rows": [{"row": {"suspend_type": "S"}, "source_sha256": "d" * 64}],
    }
    proofs = {} if missing_proof else {("000001.SZ", SESSIONS[1]): proof}
    event = _event()
    report = {
        "supported_dev_instruction": None,
        "row_check_reasons": [],
        "source_hash": "a" * 64,
        "price_checks": {
            "execution_net_cash_per_share": "0.08",
            "execution_gross_cash_per_share": "0.1",
        },
        "reviewed_public_notice": _reviewed_reference().to_dict(),
        "reviewed_notice_hash": "e" * 64,
    }
    actions, _ = readiness._resolve_event_groups((event,), [report])
    return session, market, proofs, report, actions


def test_source_suspension_reference_binds_true_last_trade_and_actual_quote(monkeypatch):
    session, market, proofs, report, actions = _suspended_fixture(monkeypatch)
    refs, details = readiness._prepare_suspended_references(
        session,
        [report],
        actions,
        sessions=SESSIONS,
        market=market,
        suspension_proofs=proofs,
    )
    assert len(refs) == 1
    assert not details["unsupported_actions"]
    assert refs[0].previous_close == 10
    assert refs[0].last_trade_session.date() == SESSIONS[0]
    assert refs[0].suspension_sessions == (pd.Timestamp(SESSIONS[1]),)
    assert refs[0].matches_action(actions[0])
    assert (
        details["source_evidence"][0]["quote_view_check"]["no_traded_bar_on_suspended_sessions"]
        is True
    )
    assert ("000001.SZ", SESSIONS[1]) not in market.daily


def test_suspension_reference_missing_source_day_is_blocked(monkeypatch):
    session, market, proofs, report, actions = _suspended_fixture(monkeypatch, missing_proof=True)
    refs, details = readiness._prepare_suspended_references(
        session,
        [report],
        actions,
        sessions=SESSIONS,
        market=market,
        suspension_proofs=proofs,
    )
    assert not refs
    assert details["unsupported_actions"]


def test_source_suspension_cannot_override_unknown_execution_quote(monkeypatch):
    session, market, proofs, report, actions = _suspended_fixture(monkeypatch, unknown_quote=True)
    with pytest.raises(readiness.CorporateActionReadinessError, match="execution quote"):
        readiness._prepare_suspended_references(
            session,
            [report],
            actions,
            sessions=SESSIONS,
            market=market,
            suspension_proofs=proofs,
        )


def test_missing_factor_still_blocks_even_when_source_proves_price_suspension():
    terms, reasons = readiness._check_event(
        _event(),
        sessions=SESSIONS,
        previous_session=SESSIONS[0],
        previous_close=10.0,
        official_pre_close=None,
        previous_factor=1.0,
        current_factor=None,
        cash_policy=readiness.DEV_PROVIDER_REPORTED_NET,
        suspension_evidence=[{"date": str(SESSIONS[1])}],
    )
    assert terms["missing_prices_explained_by_source_suspension"] is True
    assert "adjacent_source_daily_or_factor_missing" in reasons


@pytest.mark.parametrize(
    "timing,kinds,accepted",
    [
        (None, {"S"}, True),
        ("全天", {"S"}, True),
        ("09:30-10:30", {"S"}, False),
        (None, {"S", "R"}, False),
        (None, {"R"}, False),
    ],
)
def test_only_exact_full_day_s_source_rows_explain_missing_daily(
    monkeypatch, timing, kinds, accepted
):
    from datetime import datetime

    shard = SimpleNamespace(
        frame=pd.DataFrame(
            [
                {
                    "ts_code": "000001.SZ",
                    "trade_date": "20240103",
                    "suspend_timing": timing,
                    "suspend_type": "S",
                }
            ]
        ),
        source="tushare.suspend_d",
        relative_path="suspend_d/request-000001.parquet",
        content_hash="f" * 64,
        available_at=datetime(2026, 9, 6, tzinfo=UTC),
    )
    session = SimpleNamespace(read_sealed_raw_parquet_table=lambda _: (shard,))
    monkeypatch.setattr(
        readiness,
        "load_sealed_suspension_schedule",
        lambda *_, **__: SimpleNamespace(events={("000001.SZ", SESSIONS[1]): frozenset(kinds)}),
    )
    market = SimpleNamespace(daily={("000001.SZ", SESSIONS[0]): SimpleNamespace(close=10.0)})
    proofs = readiness._suspension_price_proofs(
        session, (_event(),), {SESSIONS[1]: SESSIONS[0]}, market
    )
    assert bool(proofs) is accepted
    if accepted:
        assert proofs[("000001.SZ", SESSIONS[1])]["source_rows"][0]["available_at"].startswith(
            "2026-"
        )


def test_manifest_suspended_schedule_cannot_be_detached_from_returned_references(monkeypatch):
    prepared = _prepare(monkeypatch)
    manifest = prepared.to_dict()
    manifest["suspended_action_reference_preparation"]["references"] = [{"tampered": True}]
    manifest["suspended_action_reference_preparation"]["schedule_hash"] = "f" * 64
    detached = replace(prepared, _manifest_json=json.dumps(manifest))
    with pytest.raises(
        readiness.CorporateActionReadinessError, match="suspended reference schedule"
    ):
        detached.require_complete_instructions()


def test_execution_market_states_are_assembled_from_sources_not_expected_in_provider(monkeypatch):
    from src.backtest import a_share_rules

    frame = _quotes()
    frame.drop(columns=["market_state_code"], inplace=True)
    frame["$open"] = 10.0
    frame["$volume"] = 1000.0
    frame.loc[(pd.Timestamp(SESSIONS[1]), "000001.SZ"), ["$open", "$close", "$volume"]] = np.nan
    basic = pd.DataFrame([{"ts_code": "000001.SZ", "list_date": "20000101", "delist_date": None}])
    monkeypatch.setattr(a_share_rules, "_load_stock_basic", lambda _: basic)
    monkeypatch.setattr(
        a_share_rules, "_load_trading_calendar", lambda *_: pd.to_datetime(SESSIONS)
    )
    monkeypatch.setattr(
        readiness,
        "load_sealed_suspension_schedule",
        lambda *_, **__: SimpleNamespace(
            status_for_index=lambda index: pd.Series(
                [pd.NA, True, pd.NA], index=index, dtype="boolean"
            )
        ),
    )
    session = SimpleNamespace(raw_table_parts=lambda _: (), qlib_resource=lambda path: path)
    actual = readiness._execution_quote_states(session, frame, code="000001.SZ")
    assert "market_state_code" not in frame
    assert list(actual["market_state_code"]) == [1, 7, 1]
    assert list(actual["market_state_known"]) == [True, True, True]
