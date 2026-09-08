"""Synthetic source evidence proves the supported company-action accounting path."""

from __future__ import annotations

import copy
import hashlib
import struct
from dataclasses import replace

import pandas as pd
import pytest

from src.backtest.corporate_action_events import hash_explicit_corporate_action_schedule
from src.research_certification import (
    CORPORATE_ACTION_EVIDENCE_KINDS,
    CORPORATE_ACTION_VERIFIER_VERSION,
    ResearchDataCertificationError,
    verify_research_data_certification,
)
from src.research_certification.corporate_action_evidence import ACCOUNT_POLICY, DIVIDEND_COLUMNS
from tests.test_research_data_certification import (
    canonical,
    rebind_snapshot_object,
    refresh_evidence,
    synthetic_certification_fixture,
)


def refresh_v2(bundle):
    bundle["policy_payload"]["scope_hash"] = hashlib.sha256(canonical(bundle["scope"])).hexdigest()
    refresh_evidence(bundle)
    bundle["request"]["verifier_version"] = CORPORATE_ACTION_VERIFIER_VERSION


def _write_field(bundle, field, values):
    days = sorted(bundle["scope"]["session_cutoffs"])
    code = bundle["scope"]["securities"][0]
    completeness = bundle["facts"]["daily_completeness.v1"]
    completeness["observations"] = [
        row for row in completeness["observations"] if row["field"] != field
    ]
    journal = bundle["facts"]["availability_revision_journal.v1"]
    bundle["facts"]["availability_revision_journal.v1"] = [
        row for row in journal if row["field"] != field
    ]
    for day, value in zip(days, values, strict=True):
        completeness["observations"].append(
            {"date": day, "security": code, "field": field, "value": value}
        )
        bundle["facts"]["availability_revision_journal.v1"].append(
            {
                "date": day,
                "security": code,
                "field": field,
                "revisions": [
                    {
                        "revision": 0,
                        "published_at": bundle["scope"]["session_cutoffs"][day],
                        "value": value,
                    }
                ],
            }
        )
    rebind_snapshot_object(
        bundle,
        "qlib",
        f"features/000001.sz/{field[1:]}.day.bin",
        struct.pack("<3f", 0.0, *values),
        row_count=2,
    )


def synthetic_action_certification_fixture(tmp_path, *, cash=True, stock=True):
    bundle = synthetic_certification_fixture(tmp_path)
    bundle["scope"]["corporate_action_account_policy"] = dict(ACCOUNT_POLICY)
    bundle["scope"]["fields"] = ["$close", "$factor", "$pre_close"]
    bundle["facts"]["daily_corporate_actions.v2"] = bundle["facts"].pop(
        "daily_corporate_actions.v1"
    )
    bundle["policy_payload"]["sources"][0]["kinds"] = sorted(CORPORATE_ACTION_EVIDENCE_KINDS)
    gross, net, tax, ratio = (2.0, 1.5, 0.5, float(stock)) if cash else (0.0, 0.0, 0.0, 1.0)
    reference = (10.0 - gross) / (1.0 + ratio)
    factor = 10.0 / reference
    source = {
        "ts_code": "000001.SZ",
        "end_date": "20231231",
        "ann_date": "20240102",
        "div_proc": "实施",
        "stk_div": ratio,
        "stk_bo_rate": ratio,
        "stk_co_rate": 0.0,
        "cash_div": net,
        "cash_div_tax": gross,
        "record_date": "20240102",
        "ex_date": "20240103",
        "pay_date": "20240103" if cash else None,
        "div_listdate": "20240103" if stock else None,
        "imp_ann_date": "20240102",
        "base_date": "20231231",
        "base_share": 10000.0,
    }
    event = {
        "action_id": "synthetic-source-event-1",
        "source_row": source,
        "source_row_hash": hashlib.sha256(canonical(source)).hexdigest(),
        "revisions": [
            {
                "revision": 0,
                "available_at": "2024-01-02T10:00:00+08:00",
                "source_row": copy.deepcopy(source),
            }
        ],
        "available_at": "2024-01-02T10:00:00+08:00",
        "announcement_at": "2024-01-02T09:00:00+08:00",
        "implementation_announcement_at": "2024-01-02T09:30:00+08:00",
        "accounting": {
            "net_cash_per_share": net,
            "gross_cash_per_share": gross,
            "tax_per_share": tax,
            "tax_policy": ACCOUNT_POLICY["cash_tax_policy"],
            "subsequent_tax_policy": "NONE_SOURCE_CERTIFIED",
            "cash_available_session": "2024-01-03" if cash else None,
            "stock_ratio_per_share": ratio,
            "stock_sellable_session": "2024-01-03" if stock else None,
            "fractional_share_policy": ACCOUNT_POLICY["fractional_share_policy"],
        },
        "reference_rule": "STANDARD_CASH_STOCK_EX_RIGHTS_ROUND_HALF_UP",
    }
    bundle["facts"]["daily_corporate_actions.v2"][1]["events"] = [event]
    _write_field(bundle, "$close", [10.0, reference])
    _write_field(bundle, "$pre_close", [10.0, reference])
    _write_field(bundle, "$factor", [1.0, factor])
    daily = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 2,
            "trade_date": ["20240102", "20240103"],
            "close": [10.0, reference],
            "pre_close": [10.0, reference],
        }
    )
    rebind_snapshot_object(
        bundle, "raw", "daily/part.parquet", daily.to_parquet(index=False), row_count=2
    )
    factors = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 2,
            "trade_date": ["20240102", "20240103"],
            "adj_factor": [1.0, factor],
        }
    )
    rebind_snapshot_object(
        bundle, "raw", "adj_factor/part.parquet", factors.to_parquet(index=False), row_count=2
    )
    # The generic helper can only reuse an existing manifest entry's source name.
    entries = tuple(
        (
            replace(entry, source="tushare.adj_factor")
            if entry.relative_path == "adj_factor/part.parquet"
            else entry
        )
        for entry in bundle["manifest"].entries
    )
    bundle["manifest"] = replace(bundle["manifest"], entries=entries)
    bundle["scope"]["manifest_hash"] = bundle["manifest"].manifest_hash
    rebind_snapshot_object(
        bundle,
        "raw",
        "dividend/part.parquet",
        pd.DataFrame([source], columns=sorted(DIVIDEND_COLUMNS)).to_parquet(index=False),
        row_count=1,
    )
    refresh_v2(bundle)
    return bundle


def _event(bundle):
    return bundle["facts"]["daily_corporate_actions.v2"][1]["events"][0]


@pytest.mark.parametrize(("cash", "stock"), [(True, True), (True, False), (False, True)])
def test_source_resolved_cash_stock_schedule_is_certified_but_remains_synthetic(
    tmp_path, cash, stock
):
    bundle = synthetic_action_certification_fixture(tmp_path, cash=cash, stock=stock)
    certificate = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    assert certificate.evidence_class == "SYNTHETIC_TEST_ONLY"
    assert certificate.verifier_version == CORPORATE_ACTION_VERIFIER_VERSION
    (instruction,) = certificate.corporate_action_instructions
    assert instruction.net_cash_per_share == (1.5 if cash else 0.0)
    assert instruction.stock_ratio_per_share == float(stock)
    assert instruction.source_hash == hashlib.sha256(canonical(_event(bundle))).hexdigest()
    assert certificate.corporate_action_schedule_hash == hash_explicit_corporate_action_schedule(
        (instruction,)
    )
    assert (
        certificate.to_dict()["corporate_action_contract_hash"]
        == certificate.corporate_action_contract_hash
    )
    assert certificate.corporate_action_contract["account_policy"] == ACCOUNT_POLICY
    repeated = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    assert repeated.certificate_hash == certificate.certificate_hash


def test_legacy_action_free_certificate_preserves_empty_execution_schedule(tmp_path):
    bundle = synthetic_certification_fixture(tmp_path)
    certificate = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    assert certificate.corporate_action_instructions == ()
    assert certificate.corporate_action_schedule_hash == hash_explicit_corporate_action_schedule(())
    assert "corporate_action_contract" not in certificate.to_dict()


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("tax_policy", "HOLDING_PERIOD_DEPENDENT", "dynamic_tax"),
        ("subsequent_tax_policy", "DEDUCT_WHEN_SOLD", "dynamic_tax"),
        ("fractional_share_policy", "ROUND_DOWN", "fractional_share"),
        ("tax_per_share", 0.4, "net_gross_tax"),
        ("net_cash_per_share", None, "finite_numeric"),
        ("cash_available_session", None, "payment_or_delivery"),
        ("cash_available_session", "2024-01-04", "payment_or_delivery"),
        ("stock_sellable_session", "2024-01-02", "payment_or_delivery"),
        ("stock_ratio_per_share", True, "finite_numeric"),
    ],
)
def test_missing_or_unsupported_account_terms_never_receive_inferred_defaults(
    tmp_path, key, value, match
):
    bundle = synthetic_action_certification_fixture(tmp_path)
    _event(bundle)["accounting"][key] = value
    refresh_v2(bundle)
    with pytest.raises(ResearchDataCertificationError, match=match):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("available_at", "2024-01-03T09:00:00+08:00", "not_visible"),
        ("announcement_at", "2024-01-01T09:00:00+08:00", "announcement_timestamp"),
        ("implementation_announcement_at", "2024-01-02T16:00:00+08:00", "not_visible"),
        ("reference_rule", "DIFFERENTIAL_DIVIDEND", "unsupported_reference"),
        ("source_row_hash", "f" * 64, "source_row_hash"),
    ],
)
def test_event_announcement_scope_and_source_identity_are_bound(tmp_path, field, value, match):
    bundle = synthetic_action_certification_fixture(tmp_path)
    _event(bundle)[field] = value
    refresh_v2(bundle)
    with pytest.raises(ResearchDataCertificationError, match=match):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_source_cannot_certify_one_provider_row_and_execute_another(tmp_path):
    bundle = synthetic_action_certification_fixture(tmp_path)
    raw_path = bundle["roots"]["raw"] / "dividend/part.parquet"
    frame = pd.read_parquet(raw_path)
    frame.loc[0, "base_share"] = 20000.0
    rebind_snapshot_object(bundle, "raw", "dividend/part.parquet", frame.to_parquet(index=False))
    refresh_v2(bundle)
    with pytest.raises(ResearchDataCertificationError, match="missing_extra_or_changed"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_provider_duplicate_event_is_not_silently_deduplicated(tmp_path):
    bundle = synthetic_action_certification_fixture(tmp_path)
    frame = pd.read_parquet(bundle["roots"]["raw"] / "dividend/part.parquet")
    frame = pd.concat([frame, frame], ignore_index=True)
    rebind_snapshot_object(
        bundle, "raw", "dividend/part.parquet", frame.to_parquet(index=False), row_count=2
    )
    refresh_v2(bundle)
    with pytest.raises(ResearchDataCertificationError, match="missing_extra_or_changed"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_declared_event_must_explain_independently_observed_factor_transition(tmp_path):
    bundle = synthetic_action_certification_fixture(tmp_path)
    _write_field(bundle, "$factor", [1.0, 1.0])
    frame = pd.read_parquet(bundle["roots"]["raw"] / "adj_factor/part.parquet")
    frame["adj_factor"] = [1.0, 1.0]
    rebind_snapshot_object(bundle, "raw", "adj_factor/part.parquet", frame.to_parquet(index=False))
    refresh_v2(bundle)
    with pytest.raises(ResearchDataCertificationError, match="reference_and_factor_disagree"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_unexplained_factor_change_blocks_even_if_all_daily_action_lists_are_empty(tmp_path):
    bundle = synthetic_action_certification_fixture(tmp_path)
    bundle["facts"]["daily_corporate_actions.v2"][1]["events"] = []
    frame = pd.DataFrame(columns=sorted(DIVIDEND_COLUMNS))
    rebind_snapshot_object(
        bundle, "raw", "dividend/part.parquet", frame.to_parquet(index=False), row_count=0
    )
    refresh_v2(bundle)
    with pytest.raises(ResearchDataCertificationError, match="unexplained_reference_or_factor"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])


def test_certificate_action_properties_authenticate_the_enclosing_evidence(tmp_path):
    bundle = synthetic_action_certification_fixture(tmp_path)
    certificate = verify_research_data_certification(bundle["request"], **bundle["kwargs"])
    changed = certificate.to_dict()
    changed.pop("certificate_hash")
    changed["corporate_action_contract"]["instructions"][0]["net_cash_per_share"] = 900.0
    object.__setattr__(certificate, "_body", changed)
    with pytest.raises(ResearchDataCertificationError, match="tampered"):
        _ = certificate.corporate_action_instructions


def test_account_policy_is_part_of_independently_owner_pinned_scope(tmp_path):
    bundle = synthetic_action_certification_fixture(tmp_path)
    request = copy.deepcopy(bundle["request"])
    request["scope"]["corporate_action_account_policy"]["cash_tax_policy"] = "USE_PROVIDER_GROSS"
    with pytest.raises(ResearchDataCertificationError, match="unsupported_account_tax"):
        verify_research_data_certification(request, **bundle["kwargs"])


@pytest.mark.parametrize("mutation", ["missing", "skipped", "late", "changed"])
def test_event_revision_evidence_is_complete_visible_and_matches_execution(tmp_path, mutation):
    bundle = synthetic_action_certification_fixture(tmp_path)
    revisions = _event(bundle)["revisions"]
    if mutation == "missing":
        revisions.clear()
    elif mutation == "skipped":
        revisions[0]["revision"] = 1
    elif mutation == "late":
        revisions[0]["available_at"] = "2024-01-03T10:00:00+08:00"
    else:
        revisions[0]["source_row"]["cash_div"] = 999.0
    refresh_v2(bundle)
    with pytest.raises(ResearchDataCertificationError, match="revision"):
        verify_research_data_certification(bundle["request"], **bundle["kwargs"])
