"""Shareholder cash and an announced differential reference price stay separate."""

import hashlib
import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from src.data_layer.corporate_action_references import (
    SCHEMA,
    CorporateReferenceError,
    load_reviewed_corporate_references,
)


@pytest.fixture
def notice(tmp_path):
    source = tmp_path / "notice.pdf"
    source.write_bytes(b"%PDF-1.7\nsynthetic file used only for integrity tests")
    entry = {
        "code": "000651.SZ",
        "notice_date": "2024-08-22",
        "record_date": "2024-08-27",
        "ex_date": "2024-08-28",
        "pay_date": "2024-08-28",
        "gross_cash_per_share": "2.38",
        "stock_ratio_per_share": "0",
        "reference_cash_per_share": "2.3337380",
        "reference_stock_ratio_per_share": "0",
        "source_url": "https://static.cninfo.com.cn/finalpage/2024-08-22/1220939473.PDF",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_file": source.name,
        "evidence_pages": [1, 3],
        "extraction_note": "Synthetic test fixture; not an authentic research notice.",
    }

    def write(**updates):
        payload = {**entry, **updates}
        (tmp_path / "references.json").write_text(
            json.dumps({"schema_version": SCHEMA, "entries": [payload]})
        )

    write()
    return tmp_path, entry, write


def test_reference_deduction_does_not_replace_the_shareholders_cash(notice):
    directory, entry, _ = notice
    (reference,) = load_reviewed_corporate_references(directory)
    event = SimpleNamespace(
        code=entry["code"],
        record_date=date(2024, 8, 27),
        ex_date=date(2024, 8, 28),
        pay_date=date(2024, 8, 28),
        cash_before_tax_per_share=2.38,
        stock_dividend_rate=0,
    )
    assert reference.matches_event(event)
    assert reference.reference_pre_close(41.77) == Decimal("39.4362620")
    assert Decimal(reference.to_dict()["gross_cash_per_share"]) == Decimal("2.38")
    assert reference.to_dict()["research_ready"] is False
    event.cash_before_tax_per_share = 2.333738
    assert not reference.matches_event(event)


@pytest.mark.parametrize(
    "field,value",
    [
        ("record_date", date(2024, 8, 26)),
        ("ex_date", date(2024, 8, 29)),
        ("pay_date", date(2024, 8, 29)),
        ("code", "000333.SZ"),
        ("stock_dividend_rate", 0.1),
    ],
)
def test_notice_does_not_authorize_another_security_or_ownership_date(notice, field, value):
    directory, _, _ = notice
    (reference,) = load_reviewed_corporate_references(directory)
    event = SimpleNamespace(
        code="000651.SZ",
        record_date=date(2024, 8, 27),
        ex_date=date(2024, 8, 28),
        pay_date=date(2024, 8, 28),
        cash_before_tax_per_share=2.38,
        stock_dividend_rate=0,
    )
    setattr(event, field, value)
    assert not reference.matches_event(event)


@pytest.mark.parametrize(
    "change",
    [
        {"reference_cash_per_share": "2.39"},
        {"gross_cash_per_share": 2.38},
        {"reference_cash_per_share": "NaN"},
        {"stock_ratio_per_share": "0.1"},
        {"source_file": "../notice.pdf"},
        {"source_url": "http://static.cninfo.com.cn/a.pdf"},
        {"source_url": "https://example.com/notice.pdf"},
        {"pay_date": "2024-08-27"},
        {"evidence_pages": [0]},
        {"evidence_pages": [True]},
    ],
)
def test_incomplete_or_unsupported_notice_readings_are_rejected(notice, change):
    directory, _, write = notice
    write(**change)
    with pytest.raises(CorporateReferenceError):
        load_reviewed_corporate_references(directory)


def test_changed_source_bytes_cannot_keep_the_reviewed_identity(notice):
    directory, _, _ = notice
    (directory / "notice.pdf").write_bytes(b"%PDF-1.7\nsubstituted announcement")
    with pytest.raises(CorporateReferenceError, match="hash mismatch"):
        load_reviewed_corporate_references(directory)


def test_stock_reference_quantity_does_not_replace_delivered_shares(notice):
    directory, _, write = notice
    write(
        gross_cash_per_share="0.965",
        stock_ratio_per_share="0.4",
        reference_cash_per_share="0.9552535",
        reference_stock_ratio_per_share="0.3959600",
    )
    (reference,) = load_reviewed_corporate_references(directory)
    assert reference.reference_pre_close(100) == Decimal("99.0447465") / Decimal("1.3959600")
    assert reference.to_dict()["stock_ratio_per_share"] == "0.4"


def test_stock_reference_quantity_cannot_exceed_announced_rights(notice):
    directory, _, write = notice
    write(stock_ratio_per_share="0.4", reference_stock_ratio_per_share="0.41")
    with pytest.raises(CorporateReferenceError, match="economic/reference"):
        load_reviewed_corporate_references(directory)


def test_class_specific_notice_requires_the_explicit_matching_account_class(notice):
    directory, entry, write = notice
    write(required_account_class="DEV_RETAIL_PUBLIC_MARKET_NATURAL_PERSON")
    (reference,) = load_reviewed_corporate_references(directory)
    event = SimpleNamespace(
        code=entry["code"],
        record_date=date(2024, 8, 27),
        ex_date=date(2024, 8, 28),
        pay_date=date(2024, 8, 28),
        cash_before_tax_per_share=2.38,
        stock_dividend_rate=0,
    )
    assert not reference.matches_event(event)
    assert not reference.matches_event(event, account_class="LARGE_SHAREHOLDER")
    assert reference.matches_event(event, account_class="DEV_RETAIL_PUBLIC_MARKET_NATURAL_PERSON")


def test_ambiguous_same_event_notice_readings_are_not_silently_selected(notice):
    directory, entry, _ = notice
    (directory / "references.json").write_text(
        json.dumps({"schema_version": SCHEMA, "entries": [entry, entry]})
    )
    with pytest.raises(CorporateReferenceError, match="multiple notice"):
        load_reviewed_corporate_references(directory)


def test_correction_chain_binds_both_original_and_correcting_pdf(notice):
    directory, _, write = notice
    correction = directory / "correction.pdf"
    correction.write_bytes(b"%PDF-1.7\nsynthetic correcting notice")
    supplement = {
        "notice_date": "2024-08-23",
        "source_url": "https://static.cninfo.com.cn/finalpage/2024-08-23/correction.PDF",
        "source_sha256": hashlib.sha256(correction.read_bytes()).hexdigest(),
        "source_file": correction.name,
        "evidence_pages": [1],
    }
    write(supplemental_sources=[supplement])
    (reviewed,) = load_reviewed_corporate_references(directory)
    assert reviewed.to_dict()["supplemental_sources"] == [supplement]
    correction.write_bytes(b"%PDF-1.7\nchanged correction")
    with pytest.raises(CorporateReferenceError, match="hash mismatch"):
        load_reviewed_corporate_references(directory)


def test_future_correction_cannot_be_used_as_pre_record_notice(notice):
    directory, _, write = notice
    write(
        supplemental_sources=[
            {
                "notice_date": "2024-08-29",
                "source_url": "https://static.cninfo.com.cn/late.PDF",
                "source_sha256": "a" * 64,
                "source_file": "late.pdf",
                "evidence_pages": [1],
            }
        ]
    )
    with pytest.raises(CorporateReferenceError, match="precede"):
        load_reviewed_corporate_references(directory)
