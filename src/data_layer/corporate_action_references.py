"""File-backed operator readings of public implementation notices for DEV checks.

The original PDF hash and every extracted value remain inspectable. This is not
provider authentication, proof of historical availability, or research authority.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

from src.data_access.fs_safety import assert_trusted_creation_boundary
from src.research_protocol.operator_io import read_operator_json

SCHEMA = "quantfactory.reviewed-corporate-reference-notices.v1"
_FIELDS = frozenset(
    {
        "code",
        "notice_date",
        "record_date",
        "ex_date",
        "pay_date",
        "gross_cash_per_share",
        "stock_ratio_per_share",
        "reference_cash_per_share",
        "reference_stock_ratio_per_share",
        "source_url",
        "source_sha256",
        "source_file",
        "evidence_pages",
        "extraction_note",
    }
)
_NUMBER_FIELDS = (
    "gross_cash_per_share",
    "stock_ratio_per_share",
    "reference_cash_per_share",
    "reference_stock_ratio_per_share",
)


class CorporateReferenceError(ValueError):
    """A notice reading is incomplete, inconsistent, or detached from its source file."""


@dataclass(frozen=True, slots=True)
class ReviewedCorporateReference:
    """Immutable extracted terms, separately identifying ownership and reference price."""

    _json: str

    def to_dict(self) -> dict:
        return json.loads(self._json)

    @property
    def source_hash(self) -> str:
        return hashlib.sha256(self._json.encode()).hexdigest()

    def matches_event(self, event, *, account_class: str | None = None) -> bool:
        item = self.to_dict()
        return (
            item.get("required_account_class") in {None, account_class}
            and event.code == item["code"]
            and str(event.record_date) == item["record_date"]
            and str(event.ex_date) == item["ex_date"]
            and str(event.pay_date) == item["pay_date"]
            and event.cash_before_tax_per_share is not None
            and event.stock_dividend_rate is not None
            and Decimal(str(event.cash_before_tax_per_share))
            == Decimal(item["gross_cash_per_share"])
            and Decimal(str(event.stock_dividend_rate)) == Decimal(item["stock_ratio_per_share"])
        )

    def reference_pre_close(self, previous_close: float) -> Decimal:
        item = self.to_dict()
        previous = Decimal(str(previous_close))
        if not previous.is_finite() or previous <= 0:
            raise CorporateReferenceError("reference price requires a finite positive close")
        result = (previous - Decimal(item["reference_cash_per_share"])) / (
            1 + Decimal(item["reference_stock_ratio_per_share"])
        )
        if result <= 0:
            raise CorporateReferenceError("notice terms imply nonpositive reference price")
        return result


def _read_pdf_hash(path: Path) -> str:
    assert_trusted_creation_boundary(path.parent, label="public notice source")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 1 <= before.st_size <= 32 * 1024 * 1024
        ):
            raise CorporateReferenceError("notice source must be a bounded ordinary PDF file")
        raw = bytearray()
        while len(raw) <= before.st_size:
            chunk = os.read(descriptor, min(65536, before.st_size + 1 - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
        after = os.fstat(descriptor)
        if (
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            or len(raw) != before.st_size
            or not raw.startswith(b"%PDF-")
        ):
            raise CorporateReferenceError("notice source changed or is not a PDF")
        return hashlib.sha256(raw).hexdigest()
    finally:
        os.close(descriptor)


def _check_source(root: Path, item: dict) -> None:
    url = urlsplit(item["source_url"])
    if (
        url.scheme != "https"
        or url.hostname
        not in {"static.cninfo.com.cn", "www.sse.com.cn", "reportdocs.static.szse.cn"}
        or url.username
        or url.password
        or url.query
        or url.fragment
        or url.port not in {None, 443}
        or not url.path.lower().endswith(".pdf")
    ):
        raise CorporateReferenceError("official public HTTPS PDF URL required")
    filename = item["source_file"]
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or not filename.lower().endswith(".pdf")
    ):
        raise CorporateReferenceError("local PDF filename required")
    if _read_pdf_hash(root / filename) != item["source_sha256"]:
        raise CorporateReferenceError("notice source file hash mismatch")
    pages = item["evidence_pages"]
    if (
        not isinstance(pages, list)
        or not pages
        or any(type(page) is not int or page < 1 for page in pages)
        or pages != sorted(set(pages))
    ):
        raise CorporateReferenceError("explicit ascending one-based evidence pages required")


def load_reviewed_corporate_references(
    directory: str | Path, *, manifest_name: str = "references.json"
) -> tuple[ReviewedCorporateReference, ...]:
    """Load explicit reviewed values while verifying their unchanged source files.

    Semantic extraction is an operator assertion, expressly retained as such.
    No reference cash amount is ever substituted for shareholder cash proceeds.
    """
    root = Path(directory).expanduser().absolute()
    assert_trusted_creation_boundary(root, label="public notice directory")
    if Path(manifest_name).name != manifest_name or not manifest_name.endswith(".json"):
        raise CorporateReferenceError("local notice manifest filename required")
    document = read_operator_json(root / manifest_name, label="reviewed public notices")
    if set(document) != {"schema_version", "entries"} or document["schema_version"] != SCHEMA:
        raise CorporateReferenceError("unsupported reviewed notice manifest")
    if not isinstance(document["entries"], list) or len(document["entries"]) > 1000:
        raise CorporateReferenceError("bounded notice entry list required")
    result, keys = [], set()
    for item in document["entries"]:
        if (
            not isinstance(item, dict)
            or not _FIELDS.issubset(item)
            or set(item) - (_FIELDS | {"supplemental_sources", "required_account_class"})
        ):
            raise CorporateReferenceError("reviewed notice has missing or unknown fields")
        if "required_account_class" in item and item["required_account_class"] != (
            "DEV_RETAIL_PUBLIC_MARKET_NATURAL_PERSON"
        ):
            raise CorporateReferenceError("unsupported explicit shareholder class")
        if not isinstance(item["code"], str) or not re.fullmatch(r"\d{6}\.(SZ|SH)", item["code"]):
            raise CorporateReferenceError("exact A-share security code required")
        days = []
        for name in ("notice_date", "record_date", "ex_date", "pay_date"):
            try:
                value = date.fromisoformat(item[name])
            except (ValueError, TypeError) as exc:
                raise CorporateReferenceError(
                    "exact notice/record/ex/payment dates required"
                ) from exc
            if value.isoformat() != item[name]:
                raise CorporateReferenceError("dates must use canonical ISO format")
            days.append(value)
        if not days[0] <= days[1] < days[2] <= days[3]:
            raise CorporateReferenceError("notice/record/ex/payment chronology is inconsistent")
        for name in _NUMBER_FIELDS:
            raw = item[name]
            if not isinstance(raw, str) or len(raw) > 40 or not re.fullmatch(r"\d+(\.\d+)?", raw):
                raise CorporateReferenceError("notice economic terms require decimal strings")
            try:
                value = Decimal(raw)
            except InvalidOperation as exc:
                raise CorporateReferenceError("invalid notice decimal") from exc
            if not value.is_finite() or value < 0:
                raise CorporateReferenceError("notice economic terms must be finite/nonnegative")
        # Announced reference adjustments may differ from actual shareholder
        # rights when treasury shares do not participate. Keep both quantities.
        if (
            (
                Decimal(item["gross_cash_per_share"]) == 0
                and Decimal(item["stock_ratio_per_share"]) == 0
            )
            or Decimal(item["reference_cash_per_share"]) > Decimal(item["gross_cash_per_share"])
            or Decimal(item["reference_stock_ratio_per_share"])
            > Decimal(item["stock_ratio_per_share"])
            or (
                Decimal(item["stock_ratio_per_share"]) > 0
                and Decimal(item["reference_stock_ratio_per_share"]) == 0
            )
        ):
            raise CorporateReferenceError("unsupported notice economic/reference terms")
        _check_source(root, item)
        supplements = item.get("supplemental_sources", [])
        if not isinstance(supplements, list) or len(supplements) > 10:
            raise CorporateReferenceError("bounded notice correction list required")
        supplemental_fields = {
            "notice_date",
            "source_url",
            "source_sha256",
            "source_file",
            "evidence_pages",
        }
        seen_sources = {item["source_file"]}
        for supplement in supplements:
            if not isinstance(supplement, dict) or set(supplement) != supplemental_fields:
                raise CorporateReferenceError("notice correction has incomplete source fields")
            try:
                published = date.fromisoformat(supplement["notice_date"])
            except (TypeError, ValueError) as exc:
                raise CorporateReferenceError("notice correction requires an exact date") from exc
            if (
                published.isoformat() != supplement["notice_date"]
                or not days[0] <= published <= days[1]
            ):
                raise CorporateReferenceError(
                    "notice correction must precede the ownership record date"
                )
            _check_source(root, supplement)
            if supplement["source_file"] in seen_sources:
                raise CorporateReferenceError("notice correction source is duplicated")
            seen_sources.add(supplement["source_file"])
        if not isinstance(item["extraction_note"], str) or not item["extraction_note"].strip():
            raise CorporateReferenceError("operator extraction note required")
        key = item["code"], item["ex_date"]
        if key in keys:
            raise CorporateReferenceError("multiple notice readings for one security/ex-date")
        keys.add(key)
        result.append(
            ReviewedCorporateReference(
                json.dumps(
                    {
                        **item,
                        "authority": "OPERATOR_REVIEWED_PUBLIC_NOTICE_DEV_ONLY",
                        "research_ready": False,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
        )
    return tuple(result)
