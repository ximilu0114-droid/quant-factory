"""Real kernel integration using invented source facts, never production authority.

Only the private execution-scope assertion is replaced: synthetic certificates
cannot receive that production capability. Publication, certificates, approval
signatures, file reads, OS workers, accounting and risk measurement remain real.
All numerical choices below belong solely to this synthetic test scenario.
"""

from __future__ import annotations

import copy
import hashlib
import math
import struct
import sys
from dataclasses import asdict, replace

import pandas as pd
import pytest

from src.backtest.costs import CostConfig
from src.data_access import (
    AccessPurpose,
    AuditLedger,
    DataPlane,
    DateWindow,
    RunDataContext,
    open_sealed_dev_session,
)
from src.data_access.snapshot import ImmutableDevSnapshotStore, SnapshotObjectProvenance
from src.research_certification import verify_research_data_certification
from src.research_protocol import OOSWindow, RunAuthorization, assign_version
from src.research_protocol.execution import _execute_verified_kernel
from src.research_protocol.execution_contract import (
    execution_contract_hash,
    sign_research_execution_request,
    verify_signed_research_execution_request,
)
from tests.test_research_corporate_action_certification import (
    refresh_v2,
    synthetic_action_certification_fixture,
)
from tests.test_research_data_certification import (
    canonical,
    rebind_snapshot_object,
    refresh_evidence,
    synthetic_certification_fixture,
)
from tests.test_research_execution_contract import execution_contract_fixture
from tests.test_strategy_artifact_adapter import _artifact

MAC = pytest.mark.skipif(
    sys.platform != "darwin", reason="real strict backend requires macOS Seatbelt"
)


def _full_source(tmp_path, *, corporate_action):
    bundle = (
        synthetic_action_certification_fixture(tmp_path)
        if corporate_action
        else synthetic_certification_fixture(tmp_path)
    )
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    cutoffs = {day: f"{day}T15:00:00+08:00" for day in days}
    code = "000001.SZ"
    closes = [10.0, 10.0, 4.0 if corporate_action else 10.0]
    factors = [1.0, 1.0, 2.5 if corporate_action else 1.0]
    values = {name: closes[:] for name in ("$open", "$high", "$low", "$close", "$pre_close")}
    values.update({"$factor": factors, "$volume": [10000.0] * 3, "$amount": [100000.0] * 3})
    values["$up_limit"] = [11.0, 11.0, 4.4 if corporate_action else 11.0]
    values["$down_limit"] = [9.0, 9.0, 3.6 if corporate_action else 9.0]
    bundle["scope"].update(
        window={"start": days[0], "end": days[-1]}, fields=sorted(values), session_cutoffs=cutoffs
    )
    bundle["facts"]["daily_completeness.v1"] = {
        "calendar": [{"date": day, "is_open": True} for day in days],
        "observations": [
            {"date": day, "security": code, "field": field, "value": series[index]}
            for field, series in values.items()
            for index, day in enumerate(days)
        ],
    }
    bundle["facts"]["availability_revision_journal.v1"] = [
        {
            "date": row["date"],
            "security": code,
            "field": row["field"],
            "revisions": [
                {"revision": 0, "published_at": cutoffs[row["date"]], "value": row["value"]}
            ],
        }
        for row in bundle["facts"]["daily_completeness.v1"]["observations"]
    ]
    bundle["facts"]["daily_market_state.v1"] = [
        {
            "date": day,
            "security": code,
            "state": "ACTIVE",
            "suspension_events": [],
            "available_at": cutoffs[day],
        }
        for day in days
    ]
    bundle["facts"]["daily_universe.v1"] = [
        {"date": day, "members": [code], "weights": {code: 100.0}, "available_at": cutoffs[day]}
        for day in days
    ]
    bundle["facts"]["daily_benchmark.v1"] = [
        {
            "date": day,
            "index_code": "000300.SH",
            "return_basis": "PRICE_INDEX",
            "close": 3000.0 + index,
            "available_at": cutoffs[day],
        }
        for index, day in enumerate(days)
    ]
    action_kind = "daily_corporate_actions.v2" if corporate_action else "daily_corporate_actions.v1"
    event = (
        copy.deepcopy(bundle["facts"][action_kind][1]["events"][0]) if corporate_action else None
    )
    bundle["facts"][action_kind] = [
        {"date": day, "security": code, "events": [], "available_at": cutoffs[day]} for day in days
    ]
    if event is not None:
        event["source_row"].update(
            record_date="20240103", ex_date="20240104", pay_date="20240104", div_listdate="20240104"
        )
        event["source_row_hash"] = hashlib.sha256(canonical(event["source_row"])).hexdigest()
        event["revisions"][0]["source_row"] = copy.deepcopy(event["source_row"])
        event["accounting"].update(
            cash_available_session="2024-01-04", stock_sellable_session="2024-01-04"
        )
        bundle["facts"][action_kind][-1]["events"] = [event]

    compact = [day.replace("-", "") for day in days]
    tables = {
        "daily": pd.DataFrame(
            {
                "ts_code": [code] * 3,
                "trade_date": compact,
                **{
                    field[1:]: series
                    for field, series in values.items()
                    if field in {"$open", "$high", "$low", "$close", "$pre_close", "$amount"}
                },
                "vol": values["$volume"],
            }
        ),
        "adj_factor": pd.DataFrame(
            {"ts_code": [code] * 3, "trade_date": compact, "adj_factor": factors}
        ),
        "stk_limit": pd.DataFrame(
            {
                "ts_code": [code] * 3,
                "trade_date": compact,
                "up_limit": values["$up_limit"],
                "down_limit": values["$down_limit"],
            }
        ),
        "trade_cal": pd.DataFrame(
            {"exchange": ["SSE"] * 3, "cal_date": compact, "is_open": [1] * 3}
        ),
        "index_weight": pd.DataFrame(
            {
                "index_code": ["000300.SH"] * 3,
                "con_code": [code] * 3,
                "trade_date": compact,
                "weight": [100.0] * 3,
            }
        ),
        "index_daily": pd.DataFrame(
            {"ts_code": ["000300.SH"] * 3, "trade_date": compact, "close": [3000.0, 3001.0, 3002.0]}
        ),
        "suspend_d": pd.DataFrame(
            columns=["ts_code", "trade_date", "suspend_timing", "suspend_type"]
        ),
    }
    if event is not None:
        tables["dividend"] = pd.DataFrame([event["source_row"]])
    for name, frame in tables.items():
        request = {"endpoint": name, "params": {}}
        if name == "index_weight":
            request["params"] = {
                "index_code": "000300.SH",
                "start_date": "20240101",
                "end_date": "20240104",
            }
        elif name == "suspend_d":
            request["params"] = {
                "ts_code": code,
                "start_date": compact[0],
                "end_date": compact[-1],
                "fields": "ts_code,trade_date,suspend_timing,suspend_type",
            }
            request["suspension_semantics"] = {
                "request_completeness": "UNVERIFIED_NO_DOCUMENTED_ROW_CAP",
                "trust": "ACCOUNT_CAPABILITY_VERIFIED_COMPLETENESS_UNVERIFIED",
            }
        elif name == "dividend":
            request["params"] = {"ts_code": code}
        rebind_snapshot_object(
            bundle,
            "raw",
            f"{name}/part.parquet",
            frame.to_parquet(index=False),
            row_count=len(frame),
            request=request,
        )
    rebind_snapshot_object(
        bundle, "qlib", "calendars/day.txt", ("\n".join(days) + "\n").encode(), row_count=3
    )
    rebind_snapshot_object(
        bundle,
        "qlib",
        "instruments/all.txt",
        f"{code}\t{days[0]}\t{days[-1]}\n".encode(),
        row_count=1,
    )
    for field, series in values.items():
        rebind_snapshot_object(
            bundle,
            "qlib",
            f"features/000001.sz/{field[1:]}.day.bin",
            struct.pack("<4f", 0.0, *series),
            row_count=3,
        )
    # Rewrite provenance for this wholly separate invented source snapshot.
    bundle["manifest"] = replace(
        bundle["manifest"],
        coverage=DateWindow(days[0], days[-1]),
        max_event_date=days[-1],
        entries=tuple(
            replace(
                entry,
                source=(
                    f"tushare.{entry.relative_path.split('/')[0]}"
                    if entry.root_id == "raw"
                    else "qlib.convert"
                ),
                event_time=(
                    DateWindow("2020-01-01", days[-1])
                    if entry.root_id == "raw"
                    else DateWindow(days[0], days[-1])
                ),
                available_at=cutoffs[days[-1]],
                fetched_at=cutoffs[days[-1]],
                as_of=days[-1],
            )
            for entry in bundle["manifest"].entries
        ),
    )
    return bundle


def _kernel_inputs(
    tmp_path, *, form, corporate_action, include_verification_bindings=False, train_end=None
):
    original, bindings, private_key = execution_contract_fixture(tmp_path / "contract-template")
    protocol = assign_version(
        replace(
            bindings["protocol"],
            content_hash="",
            created_at="",
            version="0.0.0",
            gross_exposure_cap=1.0,
            single_name_weight_cap=1.0,
            turnover_cap=replace(bindings["protocol"].turnover_cap, daily_max=1.0, annual_max=20.0),
            locked_oos_window=OOSWindow(
                train_start="2024-01-01",
                train_end=train_end or "2024-01-02",
                valid_end="2024-01-04",
                locked_oos_start="2024-01-05",
                locked_oos_end="2024-01-06",
                min_effective_n=2,
            ),
        ),
        author="synthetic-owner",
    )
    source = _full_source(tmp_path / "source", corporate_action=corporate_action)
    store = ImmutableDevSnapshotStore(
        tmp_path / "published", audit=AuditLedger(tmp_path / "data-audit.sqlite3")
    )
    provenance = tuple(
        SnapshotObjectProvenance(
            root_id=entry.root_id,
            relative_path=entry.relative_path,
            source=entry.source,
            event_time=entry.event_time,
            available_at=entry.available_at,
            fetched_at=entry.fetched_at,
            as_of=entry.as_of,
            request=entry.request,
        )
        for entry in source["manifest"].entries
    )
    publication = store.publish(
        context=RunDataContext(
            run_id="synthetic-source-publication",
            actor="synthetic-owner",
            protocol_hash=protocol.content_hash,
            snapshot_id=source["manifest"].snapshot_id,
            plane=DataPlane.DEV,
            purpose=AccessPurpose.INGEST,
        ),
        source_roots=source["roots"],
        provenance=provenance,
    )
    source["roots"], source["manifest"] = publication.roots, publication.manifest
    source["scope"].update(
        manifest_hash=publication.manifest_hash, protocol_hash=protocol.content_hash
    )
    source["policy_payload"]["protocol_hash"] = protocol.content_hash
    source["policy_payload"]["scope_hash"] = hashlib.sha256(canonical(source["scope"])).hexdigest()
    (refresh_v2 if corporate_action else refresh_evidence)(source)
    certificate = verify_research_data_certification(source["request"], **source["kwargs"])
    code = (
        "def factor_func(history):\n    return history['$close']"
        if form == "func"
        else "class FrozenStrategy:\n    def __init__(self):\n        self.weight = 1.0\n    def generate_target(self, trade_date, current_holdings, history, cash):\n        prices = history['$close']\n        return {'000001.SZ': self.weight}\n"
    )
    artifact = _artifact(form, code, lookback=1, rebalance=1, selection_count=1)
    costs = CostConfig(
        volume_participation=protocol.liquidity_floor.max_participation_rate,
        volume_lookback_sessions=1,
    )
    request = replace(
        original.request,
        protocol_hash=protocol.content_hash,
        certificate_hash=certificate.certificate_hash,
        snapshot_id=certificate.snapshot_id,
        manifest_hash=certificate.manifest_hash,
        artifact_hash=artifact.artifact_hash,
        parameters={},
        cost_config=asdict(costs),
        risk_policy={
            **dict(original.request.risk_policy),
            "gross_exposure_cap": 1.0,
            "single_name_weight_cap": 1.0,
            "daily_turnover_cap": 1.0,
        },
        warmup_window=None,
        score_window=source["scope"]["window"],
        runtime_policy={
            **dict(original.request.runtime_policy),
            "wall_seconds": 15.0,
            "cpu_seconds": 10,
            "memory_bytes": 1024**3,
            "open_files": 64,
        },
        decision_cutoffs_hash=execution_contract_hash(source["scope"]["session_cutoffs"]),
        corporate_action_contract_hash=certificate.corporate_action_contract_hash,
        corporate_action_schedule_hash=certificate.corporate_action_schedule_hash,
    )
    signed = sign_research_execution_request(
        request, key_id=original.key_id, private_key=private_key
    )
    contract = verify_signed_research_execution_request(
        signed, **{**bindings, "certificate": certificate, "protocol": protocol}
    )
    authorization = RunAuthorization(
        run_id=request.run_id,
        label="DEMO",
        protocol_name=protocol.name,
        protocol_version=protocol.version,
        protocol_hash=protocol.content_hash,
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
        protocol_provenance_hash=protocol.content_hash,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=certificate.snapshot_id,
        start=certificate.window.start,
        end=certificate.window.end,
        actor=request.actor,
    )
    result = (session, certificate, contract, artifact)
    if include_verification_bindings:
        return (
            *result,
            {**bindings, "certificate": certificate, "protocol": protocol},
            private_key,
        )
    return result


@MAC
@pytest.mark.parametrize(
    ("form", "corporate_action"), [("func", False), ("class", False), ("class", True)]
)
def test_real_certified_source_kernel_uses_strict_worker_and_reconciles_filled_ledger(
    tmp_path, monkeypatch, form, corporate_action
):
    from src.research_protocol import execution

    session, certificate, contract, artifact = _kernel_inputs(
        tmp_path, form=form, corporate_action=corporate_action
    )
    assert certificate.evidence_class == "SYNTHETIC_TEST_ONLY"
    assert not contract.production_eligible and not contract.to_dict()["executable"]
    seen = []

    def synthetic_scope_only(candidate_session):
        assert candidate_session is session
        seen.append(candidate_session)

    monkeypatch.setattr(execution, "assert_execution_session_scope", synthetic_scope_only)
    result, risk = _execute_verified_kernel(
        session=session, certificate=certificate, contract=contract, artifact=artifact
    )
    assert seen, "real strategy decisions must traverse the closed kernel scope check"
    assert len(result.trades) > 0
    assert risk.to_dict()["ledger_hash"] == result.ledger_hash
    assert result.corporate_action_schedule_hash == certificate.corporate_action_schedule_hash
    assert all(
        trade.date > pd.Timestamp(contract.request.score_window["start"]) for trade in result.trades
    )
    final_cash = result.ledger_payload["daily"][-1]["cash"]
    reconstructed_cash = math.fsum(
        [
            contract.request.init_cash,
            *(
                trade.amount * (-1 if trade.side == "buy" else 1) - trade.total_cost
                for trade in result.trades
            ),
            *(item.cash_adjustment for item in result.corporate_actions),
        ]
    )
    assert abs(final_cash - reconstructed_cash) <= 16 * math.ulp(
        max(abs(final_cash), abs(reconstructed_cash), 1.0)
    )
    if corporate_action:
        assert result.corporate_actions
        (instruction,) = certificate.corporate_action_instructions
        entitled = sum(
            trade.shares * (1 if trade.side == "buy" else -1)
            for trade in result.trades
            if trade.date <= instruction.record_date
        )
        assert entitled > 0
        assert (
            sum(item.cash_adjustment for item in result.corporate_actions)
            == entitled * instruction.net_cash_per_share
        )
        assert (
            sum(item.stock_delivery_adjustment for item in result.corporate_actions)
            == entitled * instruction.stock_ratio_per_share
        )
        assert {item.source_hash for item in result.corporate_actions} == {instruction.source_hash}
        assert all(item.date == instruction.ex_date for item in result.corporate_actions)
    else:
        assert not result.corporate_actions


@MAC
def test_certified_window_after_record_date_keeps_full_source_schedule_with_zero_ownership(
    tmp_path, monkeypatch
):
    from src.backtest.corporate_action_events import FreshAccountCorporateActionInitialization
    from src.research_protocol import execution

    session, certificate, original, artifact, bindings, key = _kernel_inputs(
        tmp_path, form="class", corporate_action=True, include_verification_bindings=True
    )
    original_certificate = certificate.to_dict()
    request = replace(
        original.request,
        score_window={"start": "2024-01-04", "end": "2024-01-04"},
        warmup_window={"start": "2024-01-02", "end": "2024-01-03"},
    )
    signed = sign_research_execution_request(request, key_id="test-owner", private_key=key)
    contract = verify_signed_research_execution_request(signed, **bindings)
    monkeypatch.setattr(
        execution, "assert_execution_session_scope", lambda actual: actual is session
    )
    result, risk = _execute_verified_kernel(
        session=session, certificate=certificate, contract=contract, artifact=artifact
    )
    assert certificate.to_dict() == original_certificate
    assert certificate.evidence_class == "SYNTHETIC_TEST_ONLY"
    assert result.corporate_action_schedule_hash == certificate.corporate_action_schedule_hash
    assert len(certificate.corporate_action_instructions) == 1
    assert [item.event_type for item in result.corporate_actions] == [
        "prestart_zero_entitlement",
        "entitlement_recognized",
        "cash_paid",
        "stock_became_sellable",
    ]
    assert all(item.shares == 0 for item in result.corporate_actions)
    assert result.total_corporate_action_cash == 0
    assert result.total_corporate_action_receivable == 0
    assert result.daily.iloc[-1]["nav"] == request.init_cash
    assert result.daily.iloc[-1]["total_position_shares"] == 0
    assert result.daily.iloc[-1]["corporate_action_stock_receivable_shares"] == 0
    assert risk.to_dict()["ledger_hash"] == result.ledger_hash
    initialization = FreshAccountCorporateActionInitialization(
        pd.Timestamp("2024-01-04"), request.init_cash, certificate.corporate_action_schedule_hash
    )
    assert result.corporate_actions[0].derivation == initialization.ledger_derivation
