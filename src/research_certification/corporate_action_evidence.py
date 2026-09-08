"""Verify source-resolved cash/stock actions without supplying accounting assumptions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from zoneinfo import ZoneInfo

import pandas as pd

from src.backtest.a_share_rules import DEFAULT_PRICE_TICK
from src.backtest.corporate_action_events import (
    CorporateActionInstructionError,
    ExplicitCorporateActionInstruction,
    hash_explicit_corporate_action_schedule,
)

CORPORATE_ACTION_EVIDENCE_KIND = "daily_corporate_actions.v2"
CORPORATE_ACTION_CONTRACT_VERSION = "quantfactory.certified-corporate-actions.v1"
ACCOUNT_POLICY = {
    "cash_tax_policy": "SOURCE_CERTIFIED_FIXED_NET_AT_ENTITLEMENT",
    "fractional_share_policy": "REJECT_NON_INTEGRAL",
}
DIVIDEND_COLUMNS = frozenset(
    {
        "ts_code",
        "end_date",
        "ann_date",
        "div_proc",
        "stk_div",
        "stk_bo_rate",
        "stk_co_rate",
        "cash_div",
        "cash_div_tax",
        "record_date",
        "ex_date",
        "pay_date",
        "div_listdate",
        "imp_ann_date",
        "base_date",
        "base_share",
    }
)


def verify_account_policy(value: Mapping) -> None:
    """Accept only the accounting policy actually implemented by the daily runner."""
    from .contracts import _exact, _fail

    _exact(value, set(ACCOUNT_POLICY), "corporate_action_account_policy")
    if dict(value) != ACCOUNT_POLICY:
        _fail("corporate_actions: unsupported_account_tax_or_fractional_share_policy")


def _raw_row(row: Mapping) -> dict:
    """Normalize pandas scalar nulls, retaining every provider field and value."""
    return {key: None if value is None or pd.isna(value) else value for key, value in row.items()}


def _ticks(value: Decimal) -> int:
    return int(
        (value / Decimal(str(DEFAULT_PRICE_TICK))).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    )


def _instruction_from_event(event: Mapping, *, day: str, code: str, scope: Mapping):
    from .contracts import _day, _digest, _exact, _fail, _hash, _number, _raw_day, _text, _time

    _exact(
        event,
        {
            "action_id",
            "source_row",
            "source_row_hash",
            "revisions",
            "available_at",
            "announcement_at",
            "implementation_announcement_at",
            "accounting",
            "reference_rule",
        },
        "corporate_action_event",
    )
    _text(event["action_id"], "corporate_action.action_id")
    source = _exact(event["source_row"], set(DIVIDEND_COLUMNS), "corporate_action.source_row")
    if _digest(event["source_row_hash"], "corporate_action.source_row_hash") != _hash(source):
        _fail("corporate_actions: source_row_hash_mismatch")
    if source["ts_code"] != code or source["div_proc"] != "实施":
        _fail("corporate_actions: unsupported_or_wrong_security_provider_event")
    if event["reference_rule"] != "STANDARD_CASH_STOCK_EX_RIGHTS_ROUND_HALF_UP":
        _fail("corporate_actions: unsupported_reference_price_rule")
    record = _raw_day(source["record_date"], "corporate_action.record_date")
    ex_date = _raw_day(source["ex_date"], "corporate_action.ex_date")
    sessions = sorted(scope["session_cutoffs"])
    if day != ex_date or record not in sessions or day not in sessions:
        _fail("corporate_actions: event_dates_outside_complete_certified_scope")
    if sessions.index(day) == 0 or sessions[sessions.index(day) - 1] != record:
        _fail("corporate_actions: record_date_not_previous_certified_session")
    announced = _time(event["announcement_at"], "corporate_action.announcement_at")
    implemented = _time(
        event["implementation_announcement_at"], "corporate_action.implementation_announcement_at"
    )
    available = _time(event["available_at"], "corporate_action.available_at")
    if (
        not announced
        <= implemented
        <= available
        <= _time(scope["session_cutoffs"][record], "record_cutoff")
    ):
        _fail("corporate_actions: event_not_visible_before_entitlement_capture")
    revisions = event["revisions"]
    if not isinstance(revisions, list) or not revisions:
        _fail("corporate_actions: complete_source_revision_sequence_required")
    revision_times = []
    for sequence, revision in enumerate(revisions):
        _exact(revision, {"revision", "available_at", "source_row"}, "corporate_action.revision")
        if type(revision["revision"]) is not int or revision["revision"] != sequence:
            _fail("corporate_actions: missing_or_reordered_source_revision")
        prior_source = _exact(
            revision["source_row"], set(DIVIDEND_COLUMNS), "corporate_action.revision.source_row"
        )
        if prior_source["ts_code"] != code:
            _fail("corporate_actions: revision_security_changed")
        timestamp = _time(revision["available_at"], "corporate_action.revision.available_at")
        if timestamp > available:
            _fail("corporate_actions: future_source_revision")
        if prior_source["div_proc"] not in ("预案", "股东大会通过", "实施", "不分配"):
            _fail("corporate_actions: unsupported_source_revision_process")
        for field in (
            "end_date",
            "ann_date",
            "record_date",
            "ex_date",
            "pay_date",
            "div_listdate",
            "imp_ann_date",
            "base_date",
        ):
            date_value = _raw_day(
                prior_source[field], f"corporate_action.revision.{field}", optional=True
            )
            if (
                date_value is not None
                and field in {"end_date", "ann_date", "imp_ann_date", "base_date"}
                and _day(date_value, field) > timestamp.astimezone(ZoneInfo("Asia/Shanghai")).date()
            ):
                _fail("corporate_actions: future_source_revision_metadata")
        for field in (
            "stk_div",
            "stk_bo_rate",
            "stk_co_rate",
            "cash_div",
            "cash_div_tax",
            "base_share",
        ):
            if (
                prior_source[field] is not None
                and _number(prior_source[field], f"corporate_action.revision.{field}") < 0
            ):
                _fail("corporate_actions: negative_source_revision_value")
        revision_times.append(timestamp)
    if revision_times != sorted(set(revision_times)):
        _fail("corporate_actions: source_revisions_not_strictly_chronological")
    if _hash(revisions[-1]["source_row"]) != _hash(source) or revision_times[-1] != available:
        _fail("corporate_actions: final_source_revision_differs_from_visible_event")

    for field, timestamp in (("ann_date", announced), ("imp_ann_date", implemented)):
        if (
            _raw_day(source[field], f"corporate_action.{field}")
            != timestamp.astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat()
        ):
            _fail("corporate_actions: announcement_timestamp_conflicts_with_raw_date")
    for field in ("end_date", "base_date"):
        value = _raw_day(source[field], f"corporate_action.{field}", optional=True)
        if (
            value is not None
            and _day(value, field) > available.astimezone(ZoneInfo("Asia/Shanghai")).date()
        ):
            _fail("corporate_actions: future_provider_metadata")
    if source["base_share"] is not None and _number(source["base_share"], "base_share") < 0:
        _fail("corporate_actions: negative_base_shares")
    accounting = _exact(
        event["accounting"],
        {
            "net_cash_per_share",
            "gross_cash_per_share",
            "tax_per_share",
            "tax_policy",
            "subsequent_tax_policy",
            "cash_available_session",
            "stock_ratio_per_share",
            "stock_sellable_session",
            "fractional_share_policy",
        },
        "corporate_action.accounting",
    )
    if (
        accounting["tax_policy"] != ACCOUNT_POLICY["cash_tax_policy"]
        or accounting["subsequent_tax_policy"] != "NONE_SOURCE_CERTIFIED"
        or accounting["fractional_share_policy"] != ACCOUNT_POLICY["fractional_share_policy"]
    ):
        _fail("corporate_actions: dynamic_tax_or_fractional_share_accounting_not_supported")
    numbers = {}
    for field in (
        "net_cash_per_share",
        "gross_cash_per_share",
        "tax_per_share",
        "stock_ratio_per_share",
    ):
        value = _number(accounting[field], f"corporate_action.{field}")
        if value < 0:
            _fail("corporate_actions: negative_entitlement_or_tax")
        numbers[field] = Decimal(str(value))
    if numbers["gross_cash_per_share"] - numbers["tax_per_share"] != numbers["net_cash_per_share"]:
        _fail("corporate_actions: net_gross_tax_do_not_reconcile")
    for raw_name, name in (
        ("cash_div", "net_cash_per_share"),
        ("cash_div_tax", "gross_cash_per_share"),
        ("stk_div", "stock_ratio_per_share"),
    ):
        if Decimal(str(_number(source[raw_name], raw_name))) != numbers[name]:
            _fail("corporate_actions: provider_and_accounting_terms_disagree")
    bonus = _number(source["stk_bo_rate"], "stk_bo_rate")
    transfer = _number(source["stk_co_rate"], "stk_co_rate")
    if (
        bonus < 0
        or transfer < 0
        or Decimal(str(bonus)) + Decimal(str(transfer)) != numbers["stock_ratio_per_share"]
    ):
        _fail("corporate_actions: stock_components_do_not_reconcile")
    for name, raw_name, amount in (
        ("cash_available_session", "pay_date", numbers["net_cash_per_share"]),
        ("stock_sellable_session", "div_listdate", numbers["stock_ratio_per_share"]),
    ):
        raw_value = _raw_day(source[raw_name], raw_name, optional=True)
        value = accounting[name]
        if amount > 0:
            if (
                not isinstance(value, str)
                or value not in sessions
                or value != raw_value
                or value < day
            ):
                _fail("corporate_actions: payment_or_delivery_session_unresolved")
        elif value is not None or raw_value is not None:
            _fail("corporate_actions: zero_entitlement_has_unexplained_delivery")
    try:
        return ExplicitCorporateActionInstruction(
            action_id=event["action_id"],
            code=code,
            record_date=record,
            ex_date=day,
            source_hash=_hash(event),
            net_cash_per_share=accounting["net_cash_per_share"],
            cash_available_session=accounting["cash_available_session"],
            stock_ratio_per_share=accounting["stock_ratio_per_share"],
            stock_sellable_session=accounting["stock_sellable_session"],
        )
    except CorporateActionInstructionError as exc:
        _fail(f"corporate_actions: invalid_explicit_instruction:{exc}")


def verify_corporate_action_facts(scope: Mapping, facts: list) -> dict:
    """Validate complete daily assertions and produce an immutable schedule contract."""
    from .contracts import _fail, _hash, _keyed, _rows, _time, _visible

    verify_account_policy(scope["corporate_action_account_policy"])
    sessions = sorted(scope["session_cutoffs"])
    pairs = {(day, code) for day in sessions for code in scope["securities"]}
    rows = _keyed(
        _rows(facts, {"date", "security", "events", "available_at"}, "corporate_actions"),
        ("date", "security"),
        pairs,
        "corporate_actions",
    )
    instructions, events = [], []
    identifiers, source_rows = set(), set()
    for (day, code), row in sorted(rows.items()):
        _visible(
            row["available_at"],
            _time(scope["session_cutoffs"][day], "cutoff"),
            "corporate_actions.available_at",
        )
        if not isinstance(row["events"], list) or len(row["events"]) > 1:
            _fail("corporate_actions: multiple_or_noncanonical_same_day_events")
        for event in row["events"]:
            instruction = _instruction_from_event(event, day=day, code=code, scope=scope)
            if _time(event["available_at"], "event.available_at") > _time(
                row["available_at"], "daily.available_at"
            ):
                _fail("corporate_actions: daily_assertion_precedes_its_event")
            if instruction.action_id in identifiers or event["source_row_hash"] in source_rows:
                _fail("corporate_actions: duplicate_event_or_source_row")
            identifiers.add(instruction.action_id)
            source_rows.add(event["source_row_hash"])
            instructions.append(instruction)
            events.append(event)
    instructions = tuple(sorted(instructions, key=lambda item: item.action_id))
    return {
        "schema_version": CORPORATE_ACTION_CONTRACT_VERSION,
        "support": "EXPLICIT_SOURCE_RESOLVED_CASH_AND_STOCK",
        "reference_price_tick": DEFAULT_PRICE_TICK,
        "reference_price_rounding": "ROUND_HALF_UP",
        "account_policy": dict(scope["corporate_action_account_policy"]),
        "source_facts_hash": _hash(facts),
        "source_events": sorted(events, key=lambda item: item["action_id"]),
        "instructions": [item.canonical_dict() for item in instructions],
        "schedule_hash": hash_explicit_corporate_action_schedule(instructions),
    }


def verify_corporate_action_market_data(*, scope, contract, dividend, daily, factors) -> None:
    """Reconcile every provider row and every adjacent observed factor/reference price."""
    from .contracts import _fail, _hash

    if set(dividend.columns) != DIVIDEND_COLUMNS:
        _fail("corporate_actions: full_raw_provider_schema_required")
    actual = Counter(_hash(_raw_row(row)) for row in dividend.to_dict("records"))
    expected = Counter(event["source_row_hash"] for event in contract["source_events"])
    if actual != expected:
        _fail("corporate_actions: raw_history_has_missing_extra_or_changed_events")
    events = {
        (instruction["ex_date"], instruction["code"]): event
        for instruction, event in zip(
            contract["instructions"], contract["source_events"], strict=True
        )
    }
    sessions = sorted(scope["session_cutoffs"])
    for code in scope["securities"]:
        for previous, day in pairwise(sessions):
            key, previous_key = (day, code), (previous, code)
            event = events.get(key)
            prior_factor = factors.get(previous_key, {}).get("adj_factor")
            factor = factors.get(key, {}).get("adj_factor")
            if prior_factor is None or factor is None:
                _fail("corporate_actions: adjacent_observed_factors_required")
            changed = Decimal(str(prior_factor)) != Decimal(str(factor))
            if key not in daily or previous_key not in daily:
                if event or changed:
                    _fail("corporate_actions: event_or_factor_change_without_adjacent_quotes")
                continue
            previous_close = Decimal(str(daily[previous_key]["close"]))
            pre_close = Decimal(str(daily[key]["pre_close"]))
            implied = previous_close * Decimal(str(prior_factor)) / Decimal(str(factor))
            if event is None:
                if (
                    changed
                    or _ticks(previous_close) != _ticks(pre_close)
                    or _ticks(implied) != _ticks(pre_close)
                ):
                    _fail("corporate_actions: unexplained_reference_or_factor_transition")
                continue
            terms = event["accounting"]
            expected_price = (previous_close - Decimal(str(terms["gross_cash_per_share"]))) / (
                Decimal(1) + Decimal(str(terms["stock_ratio_per_share"]))
            )
            if (
                expected_price <= 0
                or _ticks(expected_price) != _ticks(pre_close)
                or _ticks(implied) != _ticks(pre_close)
            ):
                _fail("corporate_actions: source_event_reference_and_factor_disagree")


def instructions_from_contract(contract: Mapping) -> tuple[ExplicitCorporateActionInstruction, ...]:
    """Recreate instructions only after the enclosing certificate has been authenticated."""
    return tuple(
        ExplicitCorporateActionInstruction(**dict(item)) for item in contract["instructions"]
    )
