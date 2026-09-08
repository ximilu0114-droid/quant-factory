"""Reviewed official cash-only corrections to one unchanged provider row, DEV only.

These operator readings are local provenance, not historical availability proof,
provider authentication, final personal tax accounting, or research authority.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path

from src.data_access.fs_safety import assert_trusted_creation_boundary
from src.data_layer.corporate_action_references import CorporateReferenceError, _check_source
from src.research_protocol.operator_io import read_operator_json

SCHEMA = "quantfactory.reviewed-corporate-corrections.v1"
CASH_POLICY = "DEV_PROVIDER_REPORTED_NET"
TAX_TREATMENT = "NO_IMMEDIATE_WITHHOLDING_NOT_FINAL_PERSONAL_TAX"
_FIELDS = frozenset(
    {
        "code",
        "notice_date",
        "record_date",
        "ex_date",
        "pay_date",
        "provider_event_id",
        "provider_source_relative_path",
        "provider_source_row_ordinal",
        "provider_gross_cash_per_share",
        "provider_net_cash_per_share",
        "provider_stock_ratio_per_share",
        "gross_cash_per_share",
        "constituent_cash_per_share",
        "stock_ratio_per_share",
        "cash_policy",
        "tax_treatment",
        "source_url",
        "source_sha256",
        "source_file",
        "evidence_pages",
        "extraction_note",
    }
)


class CorporateCorrectionError(ValueError):
    """A correction is unsupported, ambiguous, or detached from its source."""


@dataclass(frozen=True, slots=True, init=False)
class ReviewedCorporateCorrection:
    """Immutable loader-produced cash terms with exactly one provider parent."""

    _json: str

    def __init__(self) -> None:
        raise TypeError("reviewed corrections must be loaded from verified local source files")

    def to_dict(self) -> dict:
        return json.loads(self._json)

    @property
    def source_hash(self) -> str:
        return hashlib.sha256(self._json.encode()).hexdigest()

    @property
    def gross_cash_per_share(self) -> Decimal:
        return Decimal(self.to_dict()["gross_cash_per_share"])

    @property
    def cash_per_share(self) -> Decimal:
        """DEV cash at payment without immediate withholding; final tax is unresolved."""
        return self.gross_cash_per_share

    def matches_event(self, event) -> bool:
        """Require the unchanged provider row identity and its original cash amounts."""
        item = self.to_dict()
        identity = {
            "code": "code",
            "event_id": "provider_event_id",
            "source_relative_path": "provider_source_relative_path",
            "source_row_ordinal": "provider_source_row_ordinal",
        }
        if any(getattr(event, field, None) != item[key] for field, key in identity.items()):
            return False
        if type(getattr(event, "source_row_ordinal", None)) is not int:
            return False
        for field in ("record_date", "ex_date", "pay_date"):
            if str(getattr(event, field, None)) != item[field]:
                return False
        for field, key in (
            ("cash_before_tax_per_share", "provider_gross_cash_per_share"),
            ("cash_after_tax_per_share", "provider_net_cash_per_share"),
            ("stock_dividend_rate", "provider_stock_ratio_per_share"),
        ):
            try:
                value = Decimal(str(getattr(event, field)))
            except (AttributeError, ArithmeticError, ValueError):
                return False
            if not value.is_finite() or value != Decimal(item[key]):
                return False
        # A cash-only correction cannot conceal a stock component in another field.
        for field in ("stock_bonus_rate", "capital_transfer_rate"):
            value = getattr(event, field, None)
            if value is not None:
                try:
                    if Decimal(str(value)) != 0:
                        return False
                except (ArithmeticError, ValueError):
                    return False
        return True

    def reference_pre_close(self, previous_close: float | Decimal) -> Decimal:
        try:
            previous = Decimal(str(previous_close))
        except (ArithmeticError, ValueError) as exc:
            raise CorporateCorrectionError("finite positive previous close required") from exc
        if not previous.is_finite() or previous <= 0:
            raise CorporateCorrectionError("finite positive previous close required")
        with localcontext() as context:
            context.prec = max(100, len(previous.as_tuple().digits) + 50)
            result = previous - self.gross_cash_per_share
        if result <= 0:
            raise CorporateCorrectionError("official terms imply nonpositive reference price")
        return result


def _decimal(raw: object) -> Decimal:
    if not isinstance(raw, str) or len(raw) > 40 or not re.fullmatch(r"\d+(\.\d+)?", raw):
        raise CorporateCorrectionError("cash correction requires bounded decimal strings")
    return Decimal(raw)


def _validate_item(root: Path, item: dict) -> None:
    if set(item) != _FIELDS:
        raise CorporateCorrectionError("correction has missing or unknown fields")
    if not isinstance(item["code"], str) or not re.fullmatch(r"\d{6}\.(SZ|SH)", item["code"]):
        raise CorporateCorrectionError("exact A-share security code required")
    days = []
    for field in ("notice_date", "record_date", "ex_date", "pay_date"):
        try:
            day = date.fromisoformat(item[field])
        except (TypeError, ValueError) as exc:
            raise CorporateCorrectionError("exact notice/record/ex/payment dates required") from exc
        if day.isoformat() != item[field]:
            raise CorporateCorrectionError("canonical ISO dates required")
        days.append(day)
    if not days[0] <= days[1] < days[2] <= days[3]:
        raise CorporateCorrectionError("notice/record/ex/payment chronology is inconsistent")
    for field in ("provider_event_id", "source_sha256"):
        if not isinstance(item[field], str) or not re.fullmatch(r"[0-9a-f]{64}", item[field]):
            raise CorporateCorrectionError("exact source SHA256 identities required")
    path = item["provider_source_relative_path"]
    if (
        not isinstance(path, str)
        or not path.startswith("dividend/")
        or not path.endswith(".parquet")
        or len(path) > 256
        or "\\" in path
        or any(part in {"", ".", ".."} for part in path.split("/"))
    ):
        raise CorporateCorrectionError("exact relative dividend provider source path required")
    ordinal = item["provider_source_row_ordinal"]
    if type(ordinal) is not int or not 0 <= ordinal < 10**9:
        raise CorporateCorrectionError("bounded provider row ordinal required")
    old_gross = _decimal(item["provider_gross_cash_per_share"])
    old_net = _decimal(item["provider_net_cash_per_share"])
    gross = _decimal(item["gross_cash_per_share"])
    if (
        not 0 < old_net == old_gross < gross
        or _decimal(item["provider_stock_ratio_per_share"]) != 0
        or _decimal(item["stock_ratio_per_share"]) != 0
        or item["cash_policy"] != CASH_POLICY
        or item["tax_treatment"] != TAX_TREATMENT
    ):
        raise CorporateCorrectionError("unsupported cash-only DEV correction or tax treatment")
    parts = item["constituent_cash_per_share"]
    if not isinstance(parts, list) or not 2 <= len(parts) <= 20:
        raise CorporateCorrectionError("bounded official cash component list required")
    amounts = [_decimal(part) for part in parts]
    with localcontext() as context:
        context.prec = 100
        if (
            any(value <= 0 for value in amounts)
            or sum(amounts) != gross
            or old_gross not in amounts
        ):
            raise CorporateCorrectionError(
                "official total must equal components including provider cash"
            )
    note = item["extraction_note"]
    if not isinstance(note, str) or not note.strip() or len(note.encode()) > 4096:
        raise CorporateCorrectionError("bounded operator extraction note required")
    if not isinstance(item["source_url"], str):
        raise CorporateCorrectionError("official public PDF URL required")
    try:
        _check_source(root, item)
    except (CorporateReferenceError, ValueError, OSError) as exc:
        raise CorporateCorrectionError(str(exc)) from exc


def load_reviewed_corporate_corrections(
    directory: str | Path, *, manifest_name: str = "corrections.json"
) -> tuple[ReviewedCorporateCorrection, ...]:
    """Read bounded explicit DEV corrections and verify every underlying PDF hash.

    The original provider row is never replaced. Official components are not
    additional provider rows, and none of these facts grants research permission.
    """
    root = Path(directory).expanduser().absolute()
    assert_trusted_creation_boundary(root, label="public correction directory")
    if Path(manifest_name).name != manifest_name or not manifest_name.endswith(".json"):
        raise CorporateCorrectionError("local correction manifest filename required")
    document = read_operator_json(root / manifest_name, label="reviewed corporate corrections")
    if set(document) != {"schema_version", "entries"} or document["schema_version"] != SCHEMA:
        raise CorporateCorrectionError("unsupported reviewed correction manifest")
    entries = document["entries"]
    if not isinstance(entries, list) or len(entries) > 1000:
        raise CorporateCorrectionError("bounded correction entry list required")
    result, keys, parents = [], set(), set()
    for item in entries:
        if not isinstance(item, dict):
            raise CorporateCorrectionError("correction entry must be an object")
        _validate_item(root, item)
        key = item["code"], item["ex_date"]
        if key in keys or item["provider_event_id"] in parents:
            raise CorporateCorrectionError("multiple corrections for one event/provider parent")
        keys.add(key)
        parents.add(item["provider_event_id"])
        receipt = {
            **item,
            "authority": "OPERATOR_REVIEWED_OFFICIAL_CASH_CORRECTION_DEV_ONLY",
            "research_ready": False,
            "personal_account_final_after_tax": False,
            "provider_parent_count": 1,
            "cash_per_share": item["gross_cash_per_share"],
        }
        reviewed = object.__new__(ReviewedCorporateCorrection)
        object.__setattr__(
            reviewed,
            "_json",
            json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        )
        result.append(reviewed)
    return tuple(result)
