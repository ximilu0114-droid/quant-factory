from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data_access import DateWindow, DevDataSession
from src.data_layer.corporate_actions import (
    CorporateActionDataError,
    compare_dividend_ledger_snapshots,
    load_dividend_event_ledger,
)

SHA = "a" * 64
AVAILABLE_AT = datetime(2026, 8, 11, 9, 30, tzinfo=UTC)
FIELDS = (
    "ts_code,end_date,ann_date,div_proc,stk_div,stk_bo_rate,stk_co_rate,"
    "cash_div,cash_div_tax,record_date,ex_date,pay_date,div_listdate,"
    "imp_ann_date,base_date,base_share"
)
COLUMNS = tuple(FIELDS.split(","))


def _row(**updates) -> dict[str, object]:
    row: dict[str, object] = {
        "ts_code": "000001.SZ",
        "end_date": "20231231",
        "ann_date": "20231201",
        "div_proc": "实施",
        "stk_div": 0.0,
        "stk_bo_rate": 0.0,
        "stk_co_rate": 0.0,
        "cash_div": 0.08,
        "cash_div_tax": 0.1,
        "record_date": "20240102",
        "ex_date": "20240103",
        "pay_date": "20240103",
        "div_listdate": "",
        "imp_ann_date": "20231225",
        "base_date": "20231231",
        "base_share": 10000.0,
    }
    row.update(updates)
    return row


def _shard(
    rows: list[dict[str, object]],
    *,
    code: str = "000001.SZ",
    sequence: int = 1,
    available_at: datetime = AVAILABLE_AT,
):
    frame = pd.DataFrame(rows, columns=COLUMNS)

    def window(columns: tuple[str, ...]):
        values = [
            str(value)
            for column in columns
            for value in frame[column].tolist()
            if value is not None and str(value).strip()
        ]
        if not values:
            return None
        parsed = [pd.to_datetime(value, format="%Y%m%d").date() for value in values]
        return {"start": min(parsed).isoformat(), "end": max(parsed).isoformat()}

    duplicate_mask = frame.duplicated(keep=False)

    return SimpleNamespace(
        relative_path=f"dividend/request-{sequence:06d}.parquet",
        source="tushare.dividend",
        available_at=available_at,
        request={
            "endpoint": "dividend",
            "params": {"ts_code": code, "fields": FIELDS},
            "capture_format": "tushare-dataframe-parquet-v1",
            "plan_hash": SHA,
            "plan_request_count": 1,
            "endpoint_plan_hash": SHA,
            "endpoint_request_count": 1,
            "endpoint_sequence": sequence,
            "response_semantics": {
                "scope": "provider_documented_all_history_by_ts_code",
                "completeness": "UNVERIFIED",
                "truncation": "INDETERMINATE_NO_DOCUMENTED_CAP_OR_PAGINATION",
                "trust": "DEMO_UNVERIFIED",
                "empty_response": "EMPTY_OBSERVED_AT_FETCH" if frame.empty else None,
                "exact_duplicate_row_count": int(duplicate_mask.sum()),
                "exact_duplicate_excess_count": int(len(frame) - len(frame.drop_duplicates())),
                "exact_duplicate_pattern_count": int(
                    frame.loc[duplicate_mask].drop_duplicates().shape[0]
                ),
                "exact_duplicate_policy": ("PRESERVE_RAW_AND_BLOCK_AMBIGUOUS_CONSUMPTION"),
                "knowledge_window": window(("ann_date", "imp_ann_date")),
                "operational_window": window(
                    ("record_date", "ex_date", "pay_date", "div_listdate")
                ),
                "reference_window": window(("end_date", "base_date")),
            },
        },
        frame=frame,
    )


def _session(
    monkeypatch: pytest.MonkeyPatch,
    shards: tuple[object, ...],
    *,
    snapshot_id: str = "sealed-dividend",
    manifest_hash: str = SHA,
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
    object.__setattr__(session, "context", SimpleNamespace(snapshot_id=snapshot_id))
    object.__setattr__(session, "window", DateWindow("2024-01-02", "2024-01-31"))
    monkeypatch.setattr(
        DevDataSession,
        "read_sealed_raw_parquet_table",
        lambda _self, table: shards if table == "dividend" else (),
    )
    return session


def test_loader_builds_manifest_bound_diagnostic_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proposal = _row(div_proc="预案", record_date="", ex_date="", pay_date="")
    ledger = load_dividend_event_ledger(_session(monkeypatch, (_shard([proposal, _row()]),)))

    assert ledger.snapshot_id == "sealed-dividend"
    assert ledger.manifest_hash == SHA
    assert ledger.requested_securities == ("000001.SZ",)
    assert ledger.row_count == 2
    assert len(ledger.row_fingerprints) == 2
    assert ledger.observation_started_at == AVAILABLE_AT
    assert ledger.observation_completed_at == AVAILABLE_AT
    assert ledger.process_counts == {"实施": 1, "预案": 1}
    assert len(ledger.candidates) == 1
    event = ledger.candidates[0]
    assert event.record_date.isoformat() == "2024-01-02"
    assert event.ex_date.isoformat() == "2024-01-03"
    assert event.cash_before_tax_per_share == pytest.approx(0.1)
    assert event.available_at == AVAILABLE_AT
    assert event.anomalies == ()
    assert ledger.implemented_between("2024-01-02", "2024-01-03") == (event,)
    ledger.assert_same_data_identity(
        {
            "snapshot_id": "sealed-dividend",
            "manifest_hash": SHA,
            "authorized_window": {"start": "2024-01-02", "end": "2024-01-31"},
        }
    )
    diagnostics = ledger.diagnostics()
    assert diagnostics["trust"] == "DEMO_UNVERIFIED"
    assert diagnostics["observation_completed_at"] == AVAILABLE_AT.isoformat()
    assert diagnostics["research_ready"] is False
    assert "provider_history_completeness_unverified" in diagnostics["research_blockers"]
    with pytest.raises(CorporateActionDataError, match="DEMO/UNVERIFIED"):
        ledger.assert_research_ready()
    with pytest.raises(CorporateActionDataError, match="不是同一 data session"):
        ledger.assert_same_data_identity(
            {
                "snapshot_id": "other",
                "manifest_hash": SHA,
                "authorized_window": {"start": "2024-01-02", "end": "2024-01-31"},
            }
        )


def test_ledger_hash_is_independent_of_provider_row_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(), _row(end_date="20220630", ex_date="20220702", record_date="20220701")]
    first = load_dividend_event_ledger(_session(monkeypatch, (_shard(rows),)))
    second = load_dividend_event_ledger(_session(monkeypatch, (_shard(list(reversed(rows))),)))

    assert first.ledger_hash == second.ledger_hash
    assert [event.event_id for event in first.candidates] == [
        event.event_id for event in second.candidates
    ]


def test_empty_response_remains_observation_not_proof_of_no_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard = _shard([])
    ledger = load_dividend_event_ledger(_session(monkeypatch, (shard,)))

    assert ledger.row_count == 0
    assert ledger.candidates == ()
    assert ledger.row_fingerprints == ()
    assert ledger.observation_started_at == AVAILABLE_AT
    assert ledger.diagnostics()["completeness"] == "UNVERIFIED"
    assert "provider_history_completeness_unverified" in ledger.research_blockers


def test_conflicting_implemented_rows_are_not_latest_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(cash_div_tax=0.1), _row(cash_div_tax=0.2, imp_ann_date="20231226")]
    ledger = load_dividend_event_ledger(_session(monkeypatch, (_shard(rows),)))

    assert ledger.ambiguous_implementation_groups == (("000001.SZ", "2023-12-31"),)
    assert "ambiguous_implemented_revisions" in ledger.research_blockers
    assert len(ledger.candidates) == 2


def test_incomplete_implemented_dates_remain_explicit_anomalies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (
                _shard(
                    [
                        _row(
                            imp_ann_date="",
                            record_date="20240104",
                            ex_date="20240103",
                            pay_date="20240102",
                        )
                    ]
                ),
            ),
        )
    )

    assert ledger.candidates[0].anomalies == (
        "missing_implementation_announcement_date",
        "pay_date_before_ex_date",
        "record_date_after_ex_date",
    )
    assert "implemented_event_anomalies" in ledger.research_blockers


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda shard: setattr(shard, "frame", shard.frame.drop(columns=["base_share"])), "schema"),
        (
            lambda shard: shard.request["params"].update(ts_code="000002.SZ"),
            "ts_code 与 request 不一致",
        ),
        (
            lambda shard: shard.request["response_semantics"].update(completeness="COMPLETE"),
            "完整性/信任标签",
        ),
    ],
)
def test_loader_rejects_invalid_shard_contract(
    monkeypatch: pytest.MonkeyPatch,
    mutate,
    match: str,
) -> None:
    shard = _shard([_row()])
    mutate(shard)

    with pytest.raises(CorporateActionDataError, match=match):
        load_dividend_event_ledger(_session(monkeypatch, (shard,)))


def test_loader_rejects_legacy_session_and_missing_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _session(monkeypatch, ())
    with pytest.raises(CorporateActionDataError, match="不含 dividend"):
        load_dividend_event_ledger(session)

    object.__setattr__(session, "raw_permit", SimpleNamespace(snapshot_manifest_hash=None))
    with pytest.raises(CorporateActionDataError, match="sealed DEV snapshot"):
        load_dividend_event_ledger(session)


def test_ledger_query_cannot_escape_authorized_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = load_dividend_event_ledger(_session(monkeypatch, (_shard([_row()]),)))

    with pytest.raises(CorporateActionDataError, match="超出 data session"):
        ledger.implemented_between("2023-01-01", "2024-01-03")


def test_exact_duplicate_provider_rows_preserve_multiplicity_and_block_consumption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = load_dividend_event_ledger(_session(monkeypatch, (_shard([_row(), _row()]),)))

    assert ledger.row_count == 2
    assert len(ledger.row_fingerprints) == 2
    assert ledger.row_fingerprints[0] == ledger.row_fingerprints[1]
    assert len(ledger.candidates) == 1
    assert ledger.candidates[0].anomalies == ("provider_exact_duplicate_row",)
    assert ledger.exact_duplicate_row_count == 2
    assert ledger.exact_duplicate_excess_count == 1
    assert ledger.exact_duplicate_pattern_count == 1
    assert "provider_exact_duplicate_rows" in ledger.reconciliation_blockers
    assert "implemented_event_anomalies" in ledger.reconciliation_blockers
    diagnostics = ledger.diagnostics()
    assert diagnostics["exact_duplicate_excess_count"] == 1
    assert diagnostics["exact_duplicate_policy"] == ("PRESERVE_RAW_AND_BLOCK_AMBIGUOUS_CONSUMPTION")


def test_snapshot_diff_is_order_independent_and_does_not_invent_revision_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(), _row(end_date="20220630", ex_date="20220702", record_date="20220701")]
    baseline = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (_shard(rows),),
            snapshot_id="baseline",
            manifest_hash="b" * 64,
        )
    )
    current = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (_shard(list(reversed(rows)), available_at=AVAILABLE_AT + timedelta(days=1)),),
            snapshot_id="current",
            manifest_hash="c" * 64,
        )
    )

    diff = compare_dividend_ledger_snapshots(baseline, current)

    assert diff.row_set_changed is False
    assert diff.added_row_fingerprints == ()
    assert diff.disappeared_row_fingerprints == ()
    assert diff.research_ready is False
    assert "provider_business_key_unavailable" in diff.interpretation_blockers
    assert diff.diagnostics()["mode"] == ("sealed_dividend_full_row_fingerprint_multiset_diff")
    with pytest.raises(CorporateActionDataError, match="DEMO/UNVERIFIED"):
        diff.assert_research_ready()


def test_snapshot_diff_detects_only_duplicate_multiplicity_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (_shard([_row()]),),
            snapshot_id="baseline",
            manifest_hash="b" * 64,
        )
    )
    current = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (
                _shard(
                    [_row(), _row()],
                    available_at=AVAILABLE_AT + timedelta(days=1),
                ),
            ),
            snapshot_id="current",
            manifest_hash="c" * 64,
        )
    )

    diff = compare_dividend_ledger_snapshots(baseline, current)

    assert diff.row_set_changed is True
    assert len(diff.added_row_fingerprints) == 1
    assert diff.added_row_fingerprints[0] == baseline.row_fingerprints[0]
    assert diff.disappeared_row_fingerprints == ()


def test_duplicate_semantics_must_match_sealed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard = _shard([_row(), _row()])
    shard.request["response_semantics"]["exact_duplicate_excess_count"] = 0

    with pytest.raises(CorporateActionDataError, match="exact_duplicate_excess_count"):
        load_dividend_event_ledger(_session(monkeypatch, (shard,)))


def test_snapshot_diff_reports_added_and_disappeared_full_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = _row()
    removed = _row(end_date="20220630", ex_date="20220702", record_date="20220701")
    added = _row(end_date="20240630", ex_date="20240702", record_date="20240701")
    baseline = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (_shard([shared, removed]),),
            snapshot_id="baseline",
            manifest_hash="b" * 64,
        )
    )
    current = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (_shard([added, shared], available_at=AVAILABLE_AT + timedelta(days=1)),),
            snapshot_id="current",
            manifest_hash="c" * 64,
        )
    )

    diff = compare_dividend_ledger_snapshots(baseline, current)

    assert diff.row_set_changed is True
    assert len(diff.added_row_fingerprints) == 1
    assert len(diff.disappeared_row_fingerprints) == 1
    assert set(diff.added_row_fingerprints).isdisjoint(diff.disappeared_row_fingerprints)
    diagnostics = diff.diagnostics()
    assert diagnostics["added_row_count"] == 1
    assert diagnostics["disappeared_row_count"] == 1
    assert diagnostics["row_set_changed"] is True
    assert "row_disappearance_is_not_cancellation_proof" in diagnostics["interpretation_blockers"]


def test_snapshot_diff_preserves_null_versus_empty_provider_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (_shard([_row(div_listdate="")]),),
            snapshot_id="baseline",
            manifest_hash="b" * 64,
        )
    )
    current = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (
                _shard(
                    [_row(div_listdate=None)],
                    available_at=AVAILABLE_AT + timedelta(days=1),
                ),
            ),
            snapshot_id="current",
            manifest_hash="c" * 64,
        )
    )

    diff = compare_dividend_ledger_snapshots(baseline, current)

    assert diff.row_set_changed is True
    assert len(diff.added_row_fingerprints) == 1
    assert len(diff.disappeared_row_fingerprints) == 1


def test_snapshot_diff_rejects_pool_mismatch_and_reverse_observation_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (_shard([_row()]),),
            snapshot_id="baseline",
            manifest_hash="b" * 64,
        )
    )
    wrong_pool = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (
                _shard(
                    [_row(ts_code="000002.SZ")],
                    code="000002.SZ",
                    available_at=AVAILABLE_AT + timedelta(days=1),
                ),
            ),
            snapshot_id="wrong-pool",
            manifest_hash="c" * 64,
        )
    )
    with pytest.raises(CorporateActionDataError, match="请求证券集合"):
        compare_dividend_ledger_snapshots(baseline, wrong_pool)

    older = load_dividend_event_ledger(
        _session(
            monkeypatch,
            (_shard([_row()], available_at=AVAILABLE_AT - timedelta(days=1)),),
            snapshot_id="older",
            manifest_hash="d" * 64,
        )
    )
    with pytest.raises(CorporateActionDataError, match="baseline 观测完成后"):
        compare_dividend_ledger_snapshots(baseline, older)
