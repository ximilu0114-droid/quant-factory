"""Read-only source checks and an explicit, uncertified DEV cash scenario.

``DEV_PROVIDER_REPORTED_NET`` consumes the provider's ``cash_div`` literally.
It does not model a retail account's eventual holding-period dividend tax and
never grants research authority. Factors only reconcile prices, never cash.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.backtest.corporate_action_events import (
    ExplicitCorporateActionInstruction,
    hash_explicit_corporate_action_schedule,
)
from src.data_access import DataAccessDenied, DateWindow, DevDataSession
from src.data_access.types import AccessPurpose, DataPlane
from src.data_layer.benchmark import validate_sealed_trade_calendar_shards
from src.data_layer.corporate_action_references import ReviewedCorporateReference
from src.data_layer.corporate_actions import DividendEventCandidate, load_dividend_event_ledger
from src.data_layer.data_quality import _load_lifecycle
from src.data_layer.index_universe import load_point_in_time_index_universe
from src.data_layer.suspensions import load_sealed_suspension_schedule
from src.evaluation.corporate_action_reconciliation import _load_sealed_market_evidence

if TYPE_CHECKING:
    from src.backtest.factor_revisions import FactorRevisionInstruction
    from src.backtest.suspended_action_references import DevSuspendedActionReference
    from src.data_layer.corporate_action_corrections import ReviewedCorporateCorrection

DEV_PROVIDER_REPORTED_NET = "DEV_PROVIDER_REPORTED_NET"
_POLICIES = {"UNRESOLVED", DEV_PROVIDER_REPORTED_NET}
_SOURCE_URL = "https://tushare.pro/document/2?doc_id=103"
_TAX_URL = "https://www.chinatax.gov.cn/n810341/n810755/c1797427/content.html"


class CorporateActionReadinessError(DataAccessDenied):
    """A complete supported DEV schedule cannot be constructed."""


@dataclass(frozen=True, slots=True)
class DevCorporateActionPreparation:
    """Supported instructions plus the complete, immutable diagnostic manifest.

    Partial instructions are inspectable but ``require_complete_instructions``
    refuses any unresolved event or unexplained market transition. This object
    is not a certificate or an execution capability.
    """

    instructions: tuple[ExplicitCorporateActionInstruction, ...]
    _manifest_json: str
    revisions: tuple[FactorRevisionInstruction, ...] = ()
    suspended_references: tuple[DevSuspendedActionReference, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return json.loads(self._manifest_json)

    def require_complete_instructions(self) -> tuple[ExplicitCorporateActionInstruction, ...]:
        manifest = self.to_dict()
        if not manifest["complete_dev_schedule"]:
            raise CorporateActionReadinessError(
                "DEV 公司行动预检未完成: " + ", ".join(manifest["execution_blockers"])
            )
        if manifest["schedule_hash"] != hash_explicit_corporate_action_schedule(self.instructions):
            raise CorporateActionReadinessError("DEV instruction schedule hash 不一致")
        revision_report = manifest["factor_revision_preparation"]
        if self.revisions or revision_report["instructions"]:
            from src.backtest.factor_revisions import hash_factor_revision_schedule

            if revision_report["revision_schedule_hash"] != hash_factor_revision_schedule(
                self.revisions
            ):
                raise CorporateActionReadinessError("DEV factor revision schedule hash 不一致")
        suspended_report = manifest["suspended_action_reference_preparation"]
        if self.suspended_references or suspended_report["references"]:
            from src.backtest.suspended_action_references import (
                hash_suspended_action_reference_schedule,
            )

            if suspended_report["schedule_hash"] != hash_suspended_action_reference_schedule(
                self.suspended_references
            ):
                raise CorporateActionReadinessError("DEV suspended reference schedule hash 不一致")
        return self.instructions


def prepare_dev_corporate_actions(
    data_session: DevDataSession,
    *,
    window: DateWindow,
    index_code: str | None,
    cash_policy: str,
    reviewed_references: tuple[ReviewedCorporateReference, ...] = (),
    reviewed_corrections: tuple[ReviewedCorporateCorrection, ...] = (),
    account_class: str | None = None,
) -> DevCorporateActionPreparation:
    """Check every event in the fixed index-window union before any strategy runs.

    No positions, trades, scores, API client, credentials or tax rate are inputs.
    Every original row remains in the source ledger. Same-day rows can resolve
    only to one economic instruction when its terms match official reference
    prices. Factor price differences remain separately reported diagnostics.
    This is an explicit DEV inference, never a claim about provider revisions.
    """
    if cash_policy not in _POLICIES:
        raise CorporateActionReadinessError(
            "cash_policy 必须明确为 UNRESOLVED 或 DEV_PROVIDER_REPORTED_NET"
        )
    if account_class is not None and (
        not isinstance(account_class, str)
        or not account_class
        or account_class != account_class.strip()
    ):
        raise CorporateActionReadinessError("account_class 必须为空或显式非空标识")
    if type(reviewed_references) is not tuple or any(
        type(item) is not ReviewedCorporateReference for item in reviewed_references
    ):
        raise CorporateActionReadinessError("reviewed_references 必须为公告读取器返回的 tuple")
    if reviewed_corrections:
        from src.data_layer.corporate_action_corrections import ReviewedCorporateCorrection

        if type(reviewed_corrections) is not tuple or any(
            type(item) is not ReviewedCorporateCorrection for item in reviewed_corrections
        ):
            raise CorporateActionReadinessError(
                "reviewed_corrections 必须为纠正凭据读取器返回的 tuple"
            )
    elif type(reviewed_corrections) is not tuple:
        raise CorporateActionReadinessError("reviewed_corrections 必须为 tuple")
    if not isinstance(data_session, DevDataSession) or (
        data_session.context.plane is not DataPlane.DEV
        or data_session.context.purpose is AccessPurpose.RESEARCH
    ):
        raise CorporateActionReadinessError("提供商现金字段情景仅限未认证 DEV session")
    if not isinstance(window, DateWindow) or not data_session.window.contains(window):
        raise CorporateActionReadinessError("事件窗口越出 DEV session")
    ledger = load_dividend_event_ledger(data_session)
    identity = data_session.to_manifest_dict()
    ledger.assert_same_data_identity(identity)
    if index_code is None:
        from src.data_layer.market_universe import load_point_in_time_market_universe

        universe = load_point_in_time_market_universe(data_session)
    else:
        universe = load_point_in_time_index_universe(data_session, index_code)
    codes = tuple(sorted(universe.members_between(str(window.start), str(window.end))))
    if not set(codes) <= set(ledger.requested_securities):
        raise CorporateActionReadinessError(
            "股票池窗口证券集缺少 dividend 请求，当前数据未覆盖全部股票"
        )
    calendar_shards = data_session.read_sealed_raw_parquet_table("trade_cal")
    sessions = validate_sealed_trade_calendar_shards(calendar_shards, window=data_session.window)
    previous = dict(zip(sessions[1:], sessions[:-1], strict=True))
    market = _load_sealed_market_evidence(data_session, ledger.requested_securities)
    lifecycle_shards = data_session.read_sealed_raw_parquet_table("stock_basic")
    for shard in lifecycle_shards:
        if shard.source != "tushare.stock_basic" or shard.request.get("endpoint") != "stock_basic":
            raise CorporateActionReadinessError("生命周期来源身份错误")
    lifecycle, lifecycle_anomalies = _load_lifecycle(lifecycle_shards, requested_codes=codes)
    selected = tuple(
        event
        for event in ledger.implemented_between(window.start, window.end)
        if event.code in codes
    )
    unlocated_events = [
        _event_dict(event)
        for event in ledger.candidates
        if event.code in codes
        and event.ex_date is None
        and any(
            day is not None and window.start <= day <= window.end
            for day in (event.record_date, event.pay_date, event.stock_list_date)
        )
    ]
    by_day: dict[tuple[str, date], list[DividendEventCandidate]] = defaultdict(list)
    for event in selected:
        by_day[(event.code, event.ex_date)].append(event)
    suspension_proofs = _suspension_price_proofs(data_session, selected, previous, market)
    event_reports = []
    for event in selected:
        references = [
            item
            for item in reviewed_references
            if item.matches_event(event, account_class=account_class)
        ]
        reviewed_reference = references[0] if len(references) == 1 else None
        corrections = [item for item in reviewed_corrections if item.matches_event(event)]
        reviewed_correction = corrections[0] if len(corrections) == 1 else None
        before = previous.get(event.ex_date)
        prior = market.daily.get((event.code, before))
        current = market.daily.get((event.code, event.ex_date))
        terms, reasons = _check_event(
            event,
            sessions=sessions,
            previous_session=before,
            previous_close=prior.close if prior else None,
            official_pre_close=current.pre_close if current else None,
            previous_factor=market.factors.get((event.code, before)),
            current_factor=market.factors.get((event.code, event.ex_date)),
            cash_policy=cash_policy,
            reviewed_reference=reviewed_reference,
            reviewed_correction=reviewed_correction,
            suspension_evidence=[
                suspension_proofs[(event.code, day)]
                for day in (before, event.ex_date)
                if (event.code, day) in suspension_proofs
            ],
        )
        if len(references) > 1:
            reasons.append("multiple_reviewed_notices_match_event")
        if len(corrections) > 1:
            reasons.append("multiple_reviewed_corrections_match_event")
        if reviewed_correction is not None and reviewed_reference is not None:
            reasons.append("reviewed_correction_conflicts_with_original_terms_reference")
        life = lifecycle.get(event.code)
        if life is None or life[0] is None:
            reasons.append("source_lifecycle_missing")
        elif event.record_date is not None and (
            event.record_date < life[0] or (life[1] is not None and event.ex_date >= life[1])
        ):
            reasons.append("event_outside_source_listing_lifecycle")
        provenance = {
            "data_identity": identity,
            "ledger_hash": ledger.ledger_hash,
            "event": _event_dict(event),
            "cash_policy": cash_policy,
            "account_class": account_class,
            "market_evidence_hash": market.evidence_hash,
            "calendar_hash": _hash([str(day) for day in sessions]),
            "price_checks": terms,
            "reviewed_public_notice": reviewed_reference.to_dict() if reviewed_reference else None,
            "reviewed_notice_hash": reviewed_reference.source_hash if reviewed_reference else None,
            "reviewed_official_correction": (
                reviewed_correction.to_dict() if reviewed_correction else None
            ),
            "reviewed_correction_hash": (
                reviewed_correction.source_hash if reviewed_correction else None
            ),
        }
        event_reports.append(
            {
                **provenance,
                "source_hash": _hash(provenance),
                "supported_dev_instruction": None,
                "row_check_reasons": sorted(set(reasons)),
                "blockers": sorted(set(reasons)),
            }
        )
    instructions, group_reports = _resolve_event_groups(selected, event_reports)
    suspended_references, suspended_report = _prepare_suspended_references(
        data_session,
        event_reports,
        instructions,
        sessions=sessions,
        market=market,
        suspension_proofs=suspension_proofs,
    )
    market_gaps = _market_transition_gaps(
        codes=codes, sessions=sessions, window=window, market=market, by_day=by_day
    )
    revisions, revision_report = _prepare_factor_revisions(
        data_session,
        market_gaps,
        market_evidence_hash=market.evidence_hash,
        calendar_hash=_hash([str(day) for day in sessions]),
    )
    blockers = []
    if cash_policy == "UNRESOLVED":
        blockers.append("account_cash_policy_unresolved")
    if any(item["blockers"] for item in event_reports):
        blockers.append("unsupported_dividend_events")
    if unlocated_events:
        blockers.append("implemented_event_in_window_missing_ex_date")
    if revision_report["unsupported_transitions"]:
        blockers.append("market_transitions_without_supported_event")
    if lifecycle_anomalies:
        blockers.append("lifecycle_anomalies")
    if suspended_report["unsupported_actions"]:
        blockers.append("suspended_action_reference_unresolved")
    instructions_tuple = tuple(instructions)
    manifest = {
        "schema_version": "quantfactory.dev-corporate-action-readiness.v1",
        "trust": "DEMO_UNVERIFIED",
        "research_ready": False,
        "cash_policy": cash_policy,
        "account_class": account_class,
        "personal_account_final_after_tax": False,
        "retail_tax_model": "NOT_IMPLEMENTED",
        "fractional_entitlements": "RUNNER_REJECTS_NON_INTEGRAL_NO_ROUNDING",
        "source_hash_semantics": "LOCAL_SEALED_ROW_AND_CHECK_HASH_NOT_PROVIDER_SIGNATURE",
        "data_identity": identity,
        "window": window.to_dict(),
        "universe": universe.diagnostics(),
        "securities": list(codes),
        "security_selection": "FULL_FIXED_INDEX_WINDOW_UNION_NO_STRATEGY_INPUT",
        "ledger": ledger.diagnostics(),
        "calendar": {
            "session_count": len(sessions),
            "calendar_hash": _hash([str(day) for day in sessions]),
            "sources": _inventory(calendar_shards),
        },
        "lifecycle": {
            "sources": _inventory(lifecycle_shards),
            "rows": {
                code: [
                    str(value) if value is not None else None for value in lifecycle.get(code, ())
                ]
                for code in codes
            },
            "anomalies": lifecycle_anomalies,
            "historical_available_at_verified": False,
        },
        "market_evidence_hash": market.evidence_hash,
        "event_count": len(selected),
        "unlocated_events": unlocated_events,
        "supported_instruction_count": len(instructions),
        "event_blocker_counts": dict(
            sorted(Counter(reason for item in event_reports for reason in item["blockers"]).items())
        ),
        "events": event_reports,
        "event_groups": group_reports,
        "row_resolution_policy": "UNIQUE_ECONOMIC_TERMS_MATCH_OFFICIAL_REFERENCE_FACTOR_DIAGNOSTIC_DEV_INFERENCE",
        "reviewed_notice_inventory": [item.to_dict() for item in reviewed_references],
        "reviewed_correction_inventory": [item.to_dict() for item in reviewed_corrections],
        "market_transition_gaps": market_gaps,
        "factor_revision_preparation": revision_report,
        "suspended_action_reference_preparation": suspended_report,
        "execution_blockers": blockers,
        "complete_dev_schedule": not blockers,
        "schedule_hash": hash_explicit_corporate_action_schedule(instructions_tuple),
        "research_blockers": [
            *ledger.research_blockers,
            *universe.research_blockers,
            "stock_basic_historical_available_at_unverified",
            "provider_net_is_not_account_final_tax",
            "special_or_differential_distribution_scope_unverified",
        ],
        "official_references": {
            "provider_dividend_fields": _SOURCE_URL,
            "retail_delayed_tax": _TAX_URL,
        },
        "retail_tax_required_facts": [
            "account_and_security_tax_eligibility",
            "acquisition_and_disposal_lots_with_calendar_dates",
            "record_date_entitlement_lots_and_transfers",
            "cash_and_taxable_bonus_share_tax_bases",
            "applicable_effective_dated_tax_rules",
            "settlement_debit_date_and_insufficient_cash_treatment",
        ],
    }
    manifest["report_hash"] = _hash(manifest)
    return DevCorporateActionPreparation(
        instructions_tuple, _json(manifest), revisions, suspended_references
    )


def _check_event(
    event: DividendEventCandidate,
    *,
    sessions: tuple[date, ...],
    previous_session: date | None,
    previous_close: float | None,
    official_pre_close: float | None,
    previous_factor: float | None,
    current_factor: float | None,
    cash_policy: str,
    reviewed_reference: ReviewedCorporateReference | None = None,
    reviewed_correction: ReviewedCorporateCorrection | None = None,
    suspension_evidence: list[dict[str, object]] | None = None,
) -> tuple[dict[str, object], list[str]]:
    reasons = [reason for reason in event.anomalies if reason != "provider_exact_duplicate_row"]
    if event.record_date is None or event.ex_date is None or event.record_date >= event.ex_date:
        reasons.append("record_and_ex_dates_missing_or_unordered")
    if previous_session is None or event.record_date != previous_session:
        reasons.append("record_date_not_previous_source_session")
    if event.ex_date not in sessions:
        reasons.append("ex_date_not_in_authorized_source_calendar")
    if event.has_cash and event.pay_date not in sessions:
        reasons.append("pay_date_not_in_authorized_source_calendar")
    if event.has_stock and event.stock_list_date not in sessions:
        reasons.append("stock_list_date_not_in_authorized_source_calendar")
    if event.has_cash and cash_policy != DEV_PROVIDER_REPORTED_NET:
        reasons.append("account_cash_policy_unresolved")
    gross = event.cash_before_tax_per_share
    net = event.cash_after_tax_per_share
    if reviewed_correction is not None:
        gross = reviewed_correction.gross_cash_per_share
        net = reviewed_correction.cash_per_share
    stock = event.stock_dividend_rate
    if gross is None or net is None or net > gross:
        reasons.append("explicit_cash_fields_missing_or_inconsistent")
    if stock is None:
        reasons.append("total_stock_ratio_missing")
    elif stock > 0:
        components = (event.stock_bonus_rate, event.capital_transfer_rate)
        if all(value is not None for value in components) and Decimal(str(stock)) != sum(
            Decimal(str(value)) for value in components
        ):
            reasons.append("stock_components_do_not_sum_exactly")
        elif any(value is not None and value > stock for value in components):
            reasons.append("known_stock_component_exceeds_total")
    elif any(
        value is not None and value != 0
        for value in (event.stock_bonus_rate, event.capital_transfer_rate)
    ):
        reasons.append("zero_total_stock_conflicts_with_component")
    if net == 0 and stock == 0:
        reasons.append("scenario_has_no_postable_entitlement")
    missing_price_days = [
        str(day)
        for day, value in ((previous_session, previous_close), (event.ex_date, official_pre_close))
        if value is None
    ]
    proofs = suspension_evidence or []
    proved_days = {proof["date"] for proof in proofs}
    suspension_explains_prices = bool(missing_price_days) and set(missing_price_days) <= proved_days
    if (
        previous_factor is None
        or current_factor is None
        or (missing_price_days and not suspension_explains_prices)
    ):
        reasons.append("adjacent_source_daily_or_factor_missing")
    if previous_close is None and official_pre_close is not None:
        reasons.append("resumed_ex_date_reference_requires_separate_reconciliation")
    expected = implied = standard_expected = None
    if gross is not None and stock is not None and previous_close is not None:
        expected = (Decimal(str(previous_close)) - Decimal(str(gross))) / (1 + Decimal(str(stock)))
        standard_expected = expected
        if event.cash_before_tax_per_share is not None:
            standard_expected = (
                Decimal(str(previous_close)) - Decimal(str(event.cash_before_tax_per_share))
            ) / (1 + Decimal(str(stock)))
        if expected <= 0:
            reasons.append("standard_event_reference_price_nonpositive")
        if reviewed_reference is not None:
            expected = reviewed_reference.reference_pre_close(previous_close)
        elif reviewed_correction is not None:
            expected = reviewed_correction.reference_pre_close(previous_close)
    if previous_close is not None and previous_factor is not None and current_factor is not None:
        implied = (
            Decimal(str(previous_close))
            * Decimal(str(previous_factor))
            / Decimal(str(current_factor))
        )
    factor_reference_match = None
    if expected is not None and official_pre_close is not None:
        observed = Decimal(str(official_pre_close))
        if _tick(expected) != _tick(observed):
            reasons.append("event_formula_disagrees_with_official_pre_close")
        if implied is not None:
            factor_reference_match = _tick(implied) == _tick(observed)
    return {
        "previous_source_session": str(previous_session) if previous_session else None,
        "record_date_matches_previous_session": previous_session is not None
        and event.record_date == previous_session,
        "previous_close": previous_close,
        "official_pre_close": official_pre_close,
        "previous_factor": previous_factor,
        "current_factor": current_factor,
        "standard_event_pre_close": (
            str(standard_expected) if standard_expected is not None else None
        ),
        "reconciled_reference_pre_close": str(expected) if expected is not None else None,
        "reference_basis": (
            "REVIEWED_OFFICIAL_CORRECTION"
            if reviewed_correction is not None
            else (
                "REVIEWED_PUBLIC_NOTICE"
                if reviewed_reference is not None
                else "STANDARD_SOURCE_ENTITLEMENT_FORMULA"
            )
        ),
        "factor_implied_pre_close": str(implied) if implied is not None else None,
        "factor_reference_price_tick_match": factor_reference_match,
        "factor_role": "SIGNAL_ADJUSTMENT_DIAGNOSTIC_NEVER_ACCOUNT_ENTITLEMENT",
        "cash_only_null_stock_components": stock == 0
        and (event.stock_bonus_rate is None or event.capital_transfer_rate is None),
        "stock_component_tax_classification_consumed": False,
        "execution_net_cash_per_share": str(net) if net is not None else None,
        "execution_gross_cash_per_share": str(gross) if gross is not None else None,
        "provider_row_rewritten": False,
        "price_comparison_performed": previous_close is not None and official_pre_close is not None,
        "missing_prices_explained_by_source_suspension": suspension_explains_prices,
        "source_suspension_evidence": proofs,
    }, reasons


def _resolve_event_groups(events, reports):
    """Retain all rows while resolving independently identifiable DEV terms.

    Unknown/missing terms never lose to a convenient candidate. Only a numeric
    formula mismatch against the observed official reference can reject a row.
    Factor rounding never supplies missing shareholder entitlements.
    """
    buckets = defaultdict(list)
    for event, report in zip(events, reports, strict=True):
        buckets[(event.code, event.ex_date)].append((event, report))
    instructions = []
    groups = []
    for (code, day), bucket in sorted(buckets.items()):
        matching = defaultdict(list)
        unresolved = []
        for event, report in bucket:
            reasons = set(report["row_check_reasons"])
            if not reasons:
                matching[_economic_terms(event, report)].append((event, report))
            elif reasons != {"event_formula_disagrees_with_official_pre_close"}:
                unresolved.append(event.event_id)
        resolution = {
            "code": code,
            "ex_date": str(day),
            "all_source_row_hashes": [event.event_id for event, _ in bucket],
            "matching_economic_term_count": len(matching),
            "unresolved_source_rows": unresolved,
            "source_rows_deleted": False,
            "provider_revision_identity_claimed": False,
        }
        if len(matching) == 1 and not unresolved:
            equivalents = next(iter(matching.values()))
            chosen, chosen_report = min(equivalents, key=lambda pair: pair[0].event_id)
            execution_cash = float(chosen_report["price_checks"]["execution_net_cash_per_share"])
            resolution["chosen_representative_row_hash"] = chosen.event_id
            resolution["equivalent_row_hashes"] = [event.event_id for event, _ in equivalents]
            resolution["status"] = "UNIQUE_MATCHING_DEV_ECONOMIC_TERMS"
            instruction_provenance = {
                "resolution": dict(resolution),
                "source_check_hashes": [report["source_hash"] for _, report in bucket],
            }
            source_hash = _hash(instruction_provenance)
            resolution["instruction_source_provenance"] = instruction_provenance
            instruction = ExplicitCorporateActionInstruction(
                action_id="dev-dividend-" + chosen.event_id,
                code=chosen.code,
                record_date=chosen.record_date,
                ex_date=chosen.ex_date,
                source_hash=source_hash,
                net_cash_per_share=execution_cash,
                cash_available_session=(chosen.pay_date if execution_cash > 0 else None),
                stock_ratio_per_share=chosen.stock_dividend_rate,
                stock_sellable_session=chosen.stock_list_date if chosen.has_stock else None,
            )
            instructions.append(instruction)
            resolution["instruction"] = instruction.canonical_dict()
            for event, report in bucket:
                report["blockers"] = []
                report["resolution"] = (
                    "SELECTED_REPRESENTATIVE"
                    if event.event_id == chosen.event_id
                    else (
                        "EQUIVALENT_ECONOMIC_TERMS"
                        if not report["row_check_reasons"]
                        else "REJECTED_BY_INDEPENDENT_MARKET_REFERENCES"
                    )
                )
                report["instruction_source_hash"] = source_hash
                if event.event_id == chosen.event_id:
                    report["supported_dev_instruction"] = instruction.canonical_dict()
        else:
            resolution["status"] = "BLOCKED_UNRESOLVED_ECONOMIC_TERMS"
            for _, report in bucket:
                report["resolution"] = "BLOCKED_UNRESOLVED_ECONOMIC_TERMS"
                report["blockers"] = sorted(
                    set(report["blockers"]) | {"event_group_not_uniquely_resolved"}
                )
        groups.append(resolution)
    return instructions, groups


def _economic_terms(event, report):
    net = Decimal(report["price_checks"]["execution_net_cash_per_share"])
    gross = Decimal(report["price_checks"]["execution_gross_cash_per_share"])
    return (
        event.record_date,
        event.ex_date,
        net,
        gross,
        event.pay_date if net > 0 else None,
        event.stock_dividend_rate,
        event.stock_list_date if event.has_stock else None,
    )


def _market_transition_gaps(*, codes, sessions, window, market, by_day) -> list[dict[str, object]]:
    gaps = []
    for code in codes:
        for before, day in pairwise(sessions):
            if not window.start <= day <= window.end or (code, day) in by_day:
                continue
            prior = market.daily.get((code, before))
            current = market.daily.get((code, day))
            old_factor = market.factors.get((code, before))
            new_factor = market.factors.get((code, day))
            changed_factor = (
                old_factor is not None and new_factor is not None and old_factor != new_factor
            )
            changed_reference = (
                prior is not None
                and current is not None
                and _tick(Decimal(str(prior.close))) != _tick(Decimal(str(current.pre_close)))
            )
            if changed_factor or changed_reference:
                no_economic_change = (
                    changed_factor
                    and prior is not None
                    and current is not None
                    and not changed_reference
                    and _tick(
                        Decimal(str(prior.close))
                        * Decimal(str(old_factor))
                        / Decimal(str(new_factor))
                    )
                    == _tick(Decimal(str(current.pre_close)))
                )
                gaps.append(
                    {
                        "code": code,
                        "date": str(day),
                        "previous_session": str(before),
                        "previous_close": prior.close if prior else None,
                        "official_pre_close": current.pre_close if current else None,
                        "previous_factor": old_factor,
                        "current_factor": new_factor,
                        "reason": "source_transition_without_implemented_dividend_event",
                        "classification": (
                            "SOURCE_FACTOR_PRECISION_OR_VERSION_CHANGE"
                            if prior is not None
                            and current is not None
                            and prior.close == current.pre_close
                            else "UNEXPLAINED_ECONOMIC_TRANSITION"
                        ),
                        "factor_implied_pre_close_equals_official_tick": no_economic_change,
                        "historical_revision_visibility": "UNVERIFIED",
                        "same_factor_after_3dp_rounding": (
                            Decimal(str(old_factor)).quantize(
                                Decimal("0.001"), rounding=ROUND_HALF_UP
                            )
                            == Decimal(str(new_factor)).quantize(
                                Decimal("0.001"), rounding=ROUND_HALF_UP
                            )
                            if old_factor is not None and new_factor is not None
                            else None
                        ),
                    }
                )
    return gaps


def _event_dict(event: DividendEventCandidate) -> dict[str, object]:
    return json.loads(json.dumps(asdict(event), default=str))


def _suspension_price_proofs(data_session, events, previous, market):
    requested = {
        (event.code, day)
        for event in events
        for day in (previous.get(event.ex_date), event.ex_date)
        if day is not None and (event.code, day) not in market.daily
    }
    if not requested:
        return {}
    for event in events:
        if (event.code, event.ex_date) in market.daily:
            continue
        last = _last_raw_trade(event.code, event.ex_date, previous, market)
        if last is not None:
            requested.update((event.code, day) for day in previous if last < day <= event.ex_date)
    schedule = load_sealed_suspension_schedule(
        data_session, codes=sorted({code for code, _ in requested})
    )
    sources = defaultdict(list)
    for shard in data_session.read_sealed_raw_parquet_table("suspend_d"):
        for ordinal, row in enumerate(shard.frame.to_dict("records")):
            code = str(row["ts_code"])
            day = pd.to_datetime(str(row["trade_date"]), format="%Y%m%d").date()
            key = code, day
            if key not in requested:
                continue
            clean = {name: None if pd.isna(value) else value for name, value in row.items()}
            sources[key].append(
                {
                    "source": shard.source,
                    "source_path": shard.relative_path,
                    "source_sha256": shard.content_hash,
                    "source_row_ordinal": ordinal,
                    "available_at": shard.available_at.isoformat(),
                    "row": clean,
                }
            )
    return {
        key: {
            "code": key[0],
            "date": str(key[1]),
            "evidence_kind": "EXACT_SOURCE_SUSPENSION_EVENT",
            "source_rows": sources[key],
            "daily_row_invented": False,
        }
        for key in requested
        if schedule.events.get(key) == frozenset({"S"})
        and len(sources[key]) == 1
        and sources[key][0]["row"]["suspend_timing"] in {None, "", "全天"}
    }


def _last_raw_trade(code, before_day, previous, market):
    days = sorted({*previous, *previous.values()}, reverse=True)
    return next((day for day in days if day < before_day and (code, day) in market.daily), None)


def _prepare_suspended_references(
    data_session, reports, instructions, *, sessions, market, suspension_proofs
):
    pending = []
    sources = []
    references = []
    by_action = {item.action_id: item for item in instructions}
    identity = data_session.to_manifest_dict()
    previous = dict(zip(sessions[1:], sessions[:-1], strict=True))
    for report in reports:
        instruction_dict = report["supported_dev_instruction"]
        if instruction_dict is None:
            continue
        action = by_action[instruction_dict["action_id"]]
        ex_date = action.ex_date.date()
        if (action.code, ex_date) in market.daily:
            continue
        last = _last_raw_trade(action.code, ex_date, previous, market)
        notice = report["reviewed_public_notice"]
        span = tuple(day for day in sessions if last is not None and last < day <= ex_date)
        if (
            last is None
            or notice is None
            or action.stock_ratio_per_share != 0
            or not span
            or any((action.code, day) not in suspension_proofs for day in span)
        ):
            pending.append(
                {
                    "action_id": action.action_id,
                    "code": action.code,
                    "ex_date": str(ex_date),
                    "reason": "cash_only_reviewed_reference_and_complete_source_suspension_span_required",
                }
            )
            continue
        from src.backtest.suspended_action_references import (
            DevSuspendedActionReference,
            hash_suspended_reference_action,
        )

        body = {
            "data_identity": identity,
            "action": action.canonical_dict(),
            "notice": notice,
            "last_trade_session": str(last),
            "last_trade_close": market.daily[(action.code, last)].close,
            "suspension_evidence": [suspension_proofs[(action.code, day)] for day in span],
            "calendar_span": [str(day) for day in span],
            "daily_rows_invented": False,
        }
        body["quote_view_check"] = _suspended_quote_check(
            data_session,
            code=action.code,
            last=last,
            span=span,
            previous_close=market.daily[(action.code, last)].close,
        )
        diagnostic_hash = _hash(body)
        source_hash = _hash(
            {
                "diagnostic_hash": diagnostic_hash,
                "action_source_hash": action.source_hash,
                "notice_hash": report["reviewed_notice_hash"],
            }
        )
        reference = DevSuspendedActionReference(
            action_id=action.action_id,
            action_hash=hash_suspended_reference_action(action),
            code=action.code,
            ex_date=ex_date,
            last_trade_session=last,
            previous_close=market.daily[(action.code, last)].close,
            gross_cash_per_share=notice["gross_cash_per_share"],
            reference_cash_per_share=notice["reference_cash_per_share"],
            reference_stock_ratio_per_share=notice["reference_stock_ratio_per_share"],
            suspension_sessions=span,
            snapshot_id=identity["snapshot_id"],
            manifest_hash=identity["manifest_hash"],
            diagnostic_hash=diagnostic_hash,
            source_hash=source_hash,
        )
        references.append(reference)
        sources.append({**body, "diagnostic_hash": diagnostic_hash, "source_hash": source_hash})
    schedule_hash = None
    if references:
        from src.backtest.suspended_action_references import (
            hash_suspended_action_reference_schedule,
        )

        schedule_hash = hash_suspended_action_reference_schedule(tuple(references))
    return tuple(references), {
        "unsupported_actions": pending,
        "source_evidence": sources,
        "references": [item.to_dict() for item in references],
        "schedule_hash": schedule_hash,
    }


def _suspended_quote_check(data_session, *, code, last, span, previous_close):
    """Verify source suspension against the exact execution quote surface."""
    from src.backtest.a_share_rules import MarketDataState
    from src.backtest.quote_provider import FileQuoteProvider

    quotes = FileQuoteProvider(
        codes=[code], start_time=str(last), end_time=str(span[-1]), data_session=data_session
    ).build_quote_df()
    quotes = _execution_quote_states(data_session, quotes, code=code)
    before = quotes.loc[(pd.Timestamp(last), code)]

    def positive(value):
        return (
            isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(value)
            and value > 0
        )

    def true(value):
        return isinstance(value, (bool, np.bool_)) and bool(value)

    if (
        before.get("market_state_code") != int(MarketDataState.ACTIVE)
        or not positive(before.get("$open"))
        or not positive(before.get("$volume"))
        or before.get("$close") != float(np.float32(previous_close))
    ):
        raise CorporateActionReadinessError("停牌前真实行情与 source last trade 不一致")
    checked = []
    for day in span:
        row = quotes.loc[(pd.Timestamp(day), code)]
        if (
            row.get("market_state_code") != int(MarketDataState.SUSPENDED)
            or not true(row.get("market_state_known"))
            or not true(row.get("suspended"))
            or any(
                positive(row.get(field))
                for field in ("$open", "$high", "$low", "$close", "$volume")
            )
        ):
            raise CorporateActionReadinessError("source 全天停牌与实际 execution quote 不一致")
        checked.append(str(day))
    return {
        "code": code,
        "last_trade_session": str(last),
        "last_trade_close": float(before["$close"]),
        "encoding": "EXACT_FLOAT32_FROM_SEALED_RAW",
        "verified_source_suspended_sessions": checked,
        "no_traded_bar_on_suspended_sessions": True,
    }


def _execution_quote_states(data_session, quotes, *, code):
    """Apply the same source-bound market-state assembly as FileFeatureExchange."""
    from pathlib import Path

    from src.backtest.a_share_rules import (
        _load_stock_basic,
        _load_trading_calendar,
        compute_limit_flags,
    )

    stock_basic = _load_stock_basic(data_session.raw_table_parts("stock_basic"))
    calendar = _load_trading_calendar(
        data_session.raw_table_parts("trade_cal"),
        data_session.qlib_resource(Path("calendars") / "day.txt"),
    )
    suspension = load_sealed_suspension_schedule(data_session, codes=[code])
    return compute_limit_flags(
        quotes,
        stock_basic=stock_basic,
        trading_calendar=calendar,
        suspension_status=suspension.status_for_index(quotes.index),
        unknown_st_policy="block",
    )


def _prepare_factor_revisions(data_session, transitions, *, market_evidence_hash, calendar_hash):
    eligible = [
        item
        for item in transitions
        if item["previous_close"] is not None
        and item["previous_close"] == item["official_pre_close"]
        and item["previous_factor"] is not None
        and item["current_factor"] is not None
        and item["previous_factor"] != item["current_factor"]
    ]
    body = {
        "data_identity": data_session.to_manifest_dict(),
        "market_evidence_hash": market_evidence_hash,
        "calendar_hash": calendar_hash,
        "source_transitions": transitions,
        "meaning": "SOURCE_PRECISION_OR_VERSION_CHANGE_HISTORICAL_VISIBILITY_UNKNOWN",
        "economic_entitlement": "NONE",
    }
    diagnostic_hash = _hash(body)
    report = {
        **body,
        "diagnostic_hash": diagnostic_hash,
        "instructions": [],
        "unsupported_transitions": [item for item in transitions if item not in eligible],
        "quote_view_checks": [],
        "revision_schedule_hash": None,
    }
    if not eligible:
        return (), report
    from src.backtest.factor_revisions import (
        FactorRevisionInstruction,
        hash_factor_revision_schedule,
    )

    checks = _revision_quote_checks(data_session, eligible)
    revisions = []
    identity = data_session.to_manifest_dict()
    for item, check in zip(eligible, checks, strict=True):
        provenance = {
            "diagnostic_hash": diagnostic_hash,
            "source_transition": item,
            "quote_view_check": check,
        }
        revision = FactorRevisionInstruction(
            code=item["code"],
            previous_session=item["previous_session"],
            session=item["date"],
            previous_factor=item["previous_factor"],
            current_factor=item["current_factor"],
            previous_close=item["previous_close"],
            official_pre_close=item["official_pre_close"],
            snapshot_id=identity["snapshot_id"],
            manifest_hash=identity["manifest_hash"],
            diagnostic_hash=diagnostic_hash,
            source_hash=_hash(provenance),
        )
        revisions.append(revision)
        report["quote_view_checks"].append(provenance)
        report["instructions"].append(revision.to_dict())
    report["revision_schedule_hash"] = hash_factor_revision_schedule(tuple(revisions))
    return tuple(revisions), report


def _revision_quote_checks(data_session, transitions):
    """Verify the actual sealed Qlib view before emitting zero-entitlement inputs."""
    from src.backtest.quote_provider import FileQuoteProvider

    quotes = FileQuoteProvider(
        codes=sorted({item["code"] for item in transitions}),
        start_time=min(item["previous_session"] for item in transitions),
        end_time=max(item["date"] for item in transitions),
        data_session=data_session,
    ).build_quote_df()
    checks = []
    for item in transitions:
        before_key = (pd.Timestamp(item["previous_session"]), item["code"])
        current_key = (pd.Timestamp(item["date"]), item["code"])
        before = quotes.loc[before_key]
        current = quotes.loc[current_key]
        observed = (
            isinstance(before["factor_observed"], (bool, np.bool_))
            and bool(before["factor_observed"])
            and isinstance(current["factor_observed"], (bool, np.bool_))
            and bool(current["factor_observed"])
            and isinstance(current["pre_close_observed"], (bool, np.bool_))
            and bool(current["pre_close_observed"])
            and isinstance(current["pre_close_derived"], (bool, np.bool_))
            and not bool(current["pre_close_derived"])
        )
        observed = observed and all(
            isinstance(row[field], (bool, np.bool_)) and bool(row[field])
            for row, field in (
                (before, "factor_source_available"),
                (current, "factor_source_available"),
                (current, "pre_close_source_available"),
            )
        )
        fields = {
            "previous_close": float(before["$close"]),
            "official_pre_close": float(current["$pre_close"]),
            "previous_factor": float(before["$factor"]),
            "current_factor": float(current["$factor"]),
        }
        if not observed or any(
            value != float(np.float32(item[field])) for field, value in fields.items()
        ):
            raise CorporateActionReadinessError(
                "源 factor 修订与实际 observed Qlib float32 view 不一致"
            )
        checks.append(
            {
                "code": item["code"],
                "date": item["date"],
                "encoding": "EXACT_FLOAT32_FROM_SEALED_RAW",
                "observed_not_derived": True,
                **fields,
            }
        )
    return checks


def _inventory(shards) -> list[dict[str, object]]:
    return [
        {
            "path": shard.relative_path,
            "sha256": shard.content_hash,
            "rows": shard.row_count,
            "available_at": shard.available_at.isoformat(),
            "source": shard.source,
        }
        for shard in shards
    ]


def _tick(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _hash(value: object) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()
