"""Official aggregate cash is separate from the single original provider parent."""

import hashlib
import json
from dataclasses import FrozenInstanceError
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from src.data_layer.corporate_action_corrections import (
    CASH_POLICY,
    SCHEMA,
    TAX_TREATMENT,
    CorporateCorrectionError,
    ReviewedCorporateCorrection,
    load_reviewed_corporate_corrections,
)
from src.research_protocol.operator_io import ResearchOperatorInputError


@pytest.fixture
def correction(tmp_path):
    source = tmp_path / "notice.pdf"
    source.write_bytes(b"%PDF-1.7\nsynthetic cash notice; no real research authority")
    entry = {
        "code": "601898.SH",
        "notice_date": "2024-08-13",
        "record_date": "2024-08-19",
        "ex_date": "2024-08-20",
        "pay_date": "2024-08-20",
        "provider_event_id": "e" * 64,
        "provider_source_relative_path": "dividend/request-000420.parquet",
        "provider_source_row_ordinal": 13,
        "provider_gross_cash_per_share": "0.113",
        "provider_net_cash_per_share": "0.113",
        "provider_stock_ratio_per_share": "0",
        "gross_cash_per_share": "0.555",
        "constituent_cash_per_share": ["0.442", "0.113"],
        "stock_ratio_per_share": "0",
        "cash_policy": CASH_POLICY,
        "tax_treatment": TAX_TREATMENT,
        "source_url": "https://static.cninfo.com.cn/finalpage/2024-08-13/notice.PDF",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_file": "notice.pdf",
        "evidence_pages": [1, 2],
        "extraction_note": "Synthetic terms for tests only; preserves one provider parent.",
    }

    def write(**updates):
        (tmp_path / "corrections.json").write_text(
            json.dumps({"schema_version": SCHEMA, "entries": [{**entry, **updates}]})
        )

    event = SimpleNamespace(
        code="601898.SH",
        event_id="e" * 64,
        source_relative_path="dividend/request-000420.parquet",
        source_row_ordinal=13,
        record_date=date(2024, 8, 19),
        ex_date=date(2024, 8, 20),
        pay_date=date(2024, 8, 20),
        cash_before_tax_per_share=0.113,
        cash_after_tax_per_share=0.113,
        stock_dividend_rate=0,
        stock_bonus_rate=None,
        capital_transfer_rate=None,
    )
    write()
    return SimpleNamespace(root=tmp_path, entry=entry, event=event, write=write)


def test_official_total_does_not_create_a_second_provider_parent_or_final_tax(correction):
    (reviewed,) = load_reviewed_corporate_corrections(correction.root)
    original = vars(correction.event).copy()
    assert reviewed.matches_event(correction.event)
    assert reviewed.gross_cash_per_share == reviewed.cash_per_share == Decimal("0.555")
    assert reviewed.reference_pre_close(13.52) == Decimal("12.965")
    receipt = reviewed.to_dict()
    assert receipt["provider_gross_cash_per_share"] == "0.113"
    assert receipt["provider_net_cash_per_share"] == "0.113"
    assert receipt["provider_event_id"] == correction.event.event_id
    assert receipt["provider_parent_count"] == 1
    assert receipt["research_ready"] is receipt["personal_account_final_after_tax"] is False
    assert receipt["tax_treatment"] == TAX_TREATMENT
    assert vars(correction.event) == original
    before = reviewed.source_hash
    receipt["gross_cash_per_share"] = "999"
    assert reviewed.gross_cash_per_share == Decimal("0.555")
    assert reviewed.source_hash == before
    with pytest.raises(FrozenInstanceError):
        reviewed._json = "{}"
    with pytest.raises(TypeError, match="must be loaded"):
        ReviewedCorporateCorrection()


@pytest.mark.parametrize(
    "field,value",
    [
        ("event_id", "f" * 64),
        ("source_relative_path", "dividend/request-000421.parquet"),
        ("source_row_ordinal", 14),
        ("source_row_ordinal", True),
        ("code", "601899.SH"),
        ("record_date", date(2024, 8, 18)),
        ("ex_date", date(2024, 8, 21)),
        ("pay_date", date(2024, 8, 21)),
        ("cash_before_tax_per_share", 0.555),
        ("cash_after_tax_per_share", 0.1),
        ("cash_after_tax_per_share", None),
        ("stock_dividend_rate", 0.1),
        ("stock_bonus_rate", 0.1),
        ("capital_transfer_rate", 0.1),
    ],
)
def test_correction_requires_exact_unchanged_provider_event(correction, field, value):
    (reviewed,) = load_reviewed_corporate_corrections(correction.root)
    setattr(correction.event, field, value)
    assert not reviewed.matches_event(correction.event)


@pytest.mark.parametrize(
    "change",
    [
        {"gross_cash_per_share": "0.556"},
        {"gross_cash_per_share": "0.113"},
        {"constituent_cash_per_share": ["0.555"]},
        {"constituent_cash_per_share": ["0.4", "0.155"]},
        {"constituent_cash_per_share": ["0.442", "0.113", "0"]},
        {"provider_net_cash_per_share": "0.09"},
        {"provider_net_cash_per_share": 0.113},
        {"provider_net_cash_per_share": "NaN"},
        {"stock_ratio_per_share": "0.1"},
        {"provider_stock_ratio_per_share": "0.1"},
        {"provider_event_id": "not-a-hash"},
        {"provider_source_relative_path": "dividend/../substitute.parquet"},
        {"provider_source_row_ordinal": True},
        {"notice_date": "2024-08-21"},
        {"cash_policy": "AFTER_TAX_FINAL"},
        {"tax_treatment": "FINAL_PERSONAL_TAX"},
        {"source_file": "../notice.pdf"},
        {"source_url": "https://example.com/notice.pdf"},
        {"evidence_pages": [True]},
        {"provider_parent_count": 2},
        {"research_ready": True},
    ],
)
def test_unsupported_or_incomplete_corrections_fail_closed(correction, change):
    correction.write(**change)
    with pytest.raises(CorporateCorrectionError):
        load_reviewed_corporate_corrections(correction.root)


def test_pdf_hash_and_correction_source_hash_bind_exact_original_terms(correction):
    (before,) = load_reviewed_corporate_corrections(correction.root)
    correction.write(provider_source_row_ordinal=14)
    (after,) = load_reviewed_corporate_corrections(correction.root)
    assert after.source_hash != before.source_hash
    (correction.root / "notice.pdf").write_bytes(b"%PDF-1.7\nchanged bytes")
    with pytest.raises(CorporateCorrectionError, match="hash mismatch"):
        load_reviewed_corporate_corrections(correction.root)


def test_duplicate_corrections_and_unbounded_lists_fail_closed(correction):
    filename = correction.root / "corrections.json"
    for size, message in ((2, "multiple corrections"), (1001, "bounded correction")):
        filename.write_text(
            json.dumps({"schema_version": SCHEMA, "entries": [correction.entry] * size})
        )
        with pytest.raises(CorporateCorrectionError, match=message):
            load_reviewed_corporate_corrections(correction.root)


def test_duplicate_json_and_symlink_manifest_are_not_trusted(correction):
    filename = correction.root / "corrections.json"
    filename.write_text('{"entries":[],"entries":[],"schema_version":"' + SCHEMA + '"}')
    with pytest.raises(ResearchOperatorInputError):
        load_reviewed_corporate_corrections(correction.root)
    correction.write()
    alternate = correction.root / "alternate.json"
    filename.rename(alternate)
    filename.symlink_to(alternate)
    with pytest.raises(ResearchOperatorInputError):
        load_reviewed_corporate_corrections(correction.root)


@pytest.mark.parametrize("previous", [0, -1, "NaN", "Infinity", "invalid", Decimal("0.5")])
def test_invalid_reference_prices_are_rejected(correction, previous):
    (reviewed,) = load_reviewed_corporate_corrections(correction.root)
    with pytest.raises(CorporateCorrectionError):
        reviewed.reference_pre_close(previous)
