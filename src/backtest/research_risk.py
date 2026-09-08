"""Explicit, reproducible risk measurements; these utilities grant no run authority.

The caller must supply the authenticated execution contract, complete runner ledger,
and certified causal market data. Hash checks bind measurements to those inputs;
they do not establish source authenticity or owner approval by themselves.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from numbers import Real
from typing import NoReturn

import pandas as pd

from .costs import CostConfig

MEASUREMENT_SCHEMA = "quantfactory.research-risk-measurement.v1"
_MODES = {
    "schema_version": {MEASUREMENT_SCHEMA},
    "target_exposure": {"SUBMITTED_LONG_ONLY_TARGET_WEIGHTS"},
    "daily_turnover": {"TWO_SIDED_TRADED_VALUE_OVER_PRETRADE_NAV"},
    "annual_turnover": {"CALENDAR_YEAR_SUM_OF_DAILY_TWO_SIDED_RATIOS"},
    "nav_basis": {"PREVIOUS_SESSION_CLOSE_NAV_OR_INITIAL_CASH"},
    "liquidity_average": {"FULL_PREVIOUS_N_MARKET_SESSIONS_ARITHMETIC_MEAN"},
    "liquidity_amount_unit": {"TUSHARE_THOUSAND_CNY"},
    "liquidity_scope": {"EACH_EXECUTED_SECURITY_DAY"},
    "participation": {
        "PER_FILL_SHARES_OVER_CAUSAL_REFERENCE_VOLUME",
        "DAILY_TWO_SIDED_SHARES_OVER_CAUSAL_REFERENCE_VOLUME",
    },
}


class ResearchRiskBlockedError(ValueError):
    """A risk rule is violated or lacks the evidence required to evaluate it."""

    label = "BLOCKED"

    def __init__(self, reason: str):
        self.blockers = (reason,)
        super().__init__(f"research risk BLOCKED: {reason}")


def _fail(reason: str) -> NoReturn:
    raise ResearchRiskBlockedError(reason)


def _number(value, label: str, *, positive: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        _fail(f"{label}: finite {'positive' if positive else 'nonnegative'} number required")
    return float(value)


def _canonical_hash(value: Mapping) -> str:
    try:
        encoded = json.dumps(
            dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    except (ValueError, TypeError, OverflowError) as exc:
        raise ResearchRiskBlockedError("canonical_measurement_input_required") from exc
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class RiskMeasurementContract:
    """All measurement conventions must be explicit in the owner's signed request."""

    schema_version: str
    target_exposure: str
    daily_turnover: str
    annual_turnover: str
    nav_basis: str
    liquidity_average: str
    liquidity_amount_unit: str
    liquidity_scope: str
    participation: str

    def __post_init__(self) -> None:
        for name, accepted in _MODES.items():
            value = getattr(self, name)
            if not isinstance(value, str) or value not in accepted:
                _fail(f"unsupported_measurement_{name}")

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def content_hash(self) -> str:
        return _canonical_hash(self.to_dict())


def risk_measurement_contract_from_dict(value: Mapping) -> RiskMeasurementContract:
    """Reject missing/unknown fields and unsupported conventions without defaults."""
    if not isinstance(value, Mapping) or set(value) != set(_MODES):
        _fail("risk_measurement_contract fields must be explicit and exact")
    return RiskMeasurementContract(**dict(value))


@dataclass(frozen=True, slots=True)
class ResearchRiskPolicy:
    """The six protocol limits, with no numerical or semantic fallback."""

    gross_exposure_cap: float
    single_name_weight_cap: float
    daily_turnover_cap: float
    annual_turnover_cap: float
    min_avg_daily_amount: float
    max_participation_rate: float

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            # Owner JSON values must not silently coerce booleans or TBD strings.
            if type(value) not in (int, float):
                _fail(f"risk_policy.{item.name}: explicit JSON number required")
            _number(
                value,
                f"risk_policy.{item.name}",
                positive=item.name not in {"daily_turnover_cap", "annual_turnover_cap"},
            )
            if item.name not in {"min_avg_daily_amount", "annual_turnover_cap"} and value > 1:
                _fail(f"risk_policy.{item.name}: protocol fraction must be within [0, 1]")

    @classmethod
    def from_protocol(cls, protocol) -> ResearchRiskPolicy:
        """Extract decided protocol values; this does not validate protocol signatures."""
        try:
            return cls(
                gross_exposure_cap=protocol.gross_exposure_cap,
                single_name_weight_cap=protocol.single_name_weight_cap,
                daily_turnover_cap=protocol.turnover_cap.daily_max,
                annual_turnover_cap=protocol.turnover_cap.annual_max,
                min_avg_daily_amount=protocol.liquidity_floor.min_avg_daily_amount,
                max_participation_rate=protocol.liquidity_floor.max_participation_rate,
            )
        except AttributeError as exc:
            raise ResearchRiskBlockedError("explicit_protocol_risk_policy_required") from exc

    def to_dict(self) -> dict:
        return asdict(self)


def research_risk_policy_from_dict(value: Mapping) -> ResearchRiskPolicy:
    """Parse the exact six owner/protocol-bound limits."""
    if not isinstance(value, Mapping) or set(value) != {
        item.name for item in fields(ResearchRiskPolicy)
    }:
        _fail("risk_policy fields must be explicit and exact")
    return ResearchRiskPolicy(**dict(value))


def _contracts(policy, measurement_contract) -> None:
    if not isinstance(policy, ResearchRiskPolicy):
        _fail("protocol_risk_policy_required")
    if not isinstance(measurement_contract, RiskMeasurementContract):
        _fail("measurement_contract_required")
    # Recheck values at point of use; Python dataclass construction isn't approval.
    research_risk_policy_from_dict(policy.to_dict())
    risk_measurement_contract_from_dict(measurement_contract.to_dict())


def validate_research_target_weights(
    target_weights: Mapping[str, float],
    *,
    policy: ResearchRiskPolicy,
    measurement_contract: RiskMeasurementContract,
    allowed_codes: Collection[str],
) -> None:
    """Reject submitted long-only target violations without altering strategy output.

    This measures targets at the decision point. It does not certify continuously
    marked holdings against caps after market moves or corporate actions.
    """
    _contracts(policy, measurement_contract)
    if not isinstance(target_weights, Mapping):
        _fail("target_weights_mapping_required")
    if not isinstance(allowed_codes, Collection) or isinstance(allowed_codes, (str, bytes)):
        _fail("explicit_allowed_target_securities_required")
    values = []
    for code, value in target_weights.items():
        if not isinstance(code, str) or code not in allowed_codes:
            _fail("unknown_target_security")
        weight = _number(value, f"target_weight[{code}]")
        if weight > policy.single_name_weight_cap:
            _fail(f"single_name_weight_cap:{code}")
        values.append(weight)
    if math.fsum(values) > policy.gross_exposure_cap:
        _fail("gross_exposure_cap")


@dataclass(frozen=True, slots=True)
class ResearchRiskMeasurementReport:
    """Immutable arithmetic evidence; never a promotion or execution capability."""

    ledger_hash: str
    measurement_contract_hash: str
    policy_hash: str
    # JSON storage makes the frozen report transitively immutable, unlike dicts.
    _measurements_json: str

    def to_dict(self) -> dict:
        return {
            "schema_version": "quantfactory.research-risk-measurements.v1",
            "ledger_hash": self.ledger_hash,
            "measurement_contract_hash": self.measurement_contract_hash,
            "policy_hash": self.policy_hash,
            **json.loads(self._measurements_json),
        }


def _session(value, label: str) -> pd.Timestamp:
    try:
        day = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ResearchRiskBlockedError(f"{label}: canonical session date required") from exc
    if pd.isna(day) or day.tzinfo is not None or day != day.normalize():
        _fail(f"{label}: timezone-free midnight session required")
    return day


def _market_evidence(
    quote_df: pd.DataFrame, market_sessions: Sequence
) -> tuple[pd.DataFrame, list]:
    if not isinstance(quote_df, pd.DataFrame) or not isinstance(quote_df.index, pd.MultiIndex):
        _fail("canonical_market_history_required")
    if quote_df.index.names != ["datetime", "instrument"] or not quote_df.index.is_unique:
        _fail("canonical_unique_market_history_required")
    if not quote_df.columns.is_unique:
        _fail("canonical_unique_market_fields_required")
    if isinstance(market_sessions, (str, bytes)):
        _fail("market_calendar_required")
    try:
        days = [_session(value, "market_calendar") for value in market_sessions]
    except TypeError as exc:
        raise ResearchRiskBlockedError("market_calendar_required") from exc
    if not days or days != sorted(set(days)):
        _fail("market_calendar_must_be_complete_ordered_unique")
    observed = {
        _session(day, "market_history") for day in quote_df.index.get_level_values("datetime")
    }
    if not observed or not observed <= set(days):
        _fail("market_calendar_history_mismatch")
    # A full certificate calendar can be wider than the materialized execution
    # window. Inside the quote range it must remain gap-free; historical rows
    # required by each actual fill are checked individually below.
    in_quote_range = {day for day in days if min(observed) <= day <= max(observed)}
    if observed != in_quote_range:
        _fail("market_calendar_history_mismatch")
    if not {"$volume", "$amount"}.issubset(quote_df.columns):
        _fail("liquidity_and_volume_fields_required")
    # Freeze this call's data against accidental concurrent caller mutation.
    return quote_df.copy(deep=True), days


def _ledger(ledger_payload: Mapping, expected_ledger_hash: str, cost_config: CostConfig) -> dict:
    # Local import avoids a runner -> controlled runtime -> risk import cycle.
    from .runner import hash_backtest_ledger_payload

    if not isinstance(ledger_payload, Mapping):
        _fail("complete_runner_ledger_required")
    if (
        not isinstance(expected_ledger_hash, str)
        or re.fullmatch("[0-9a-f]{64}", expected_ledger_hash) is None
    ):
        _fail("expected_ledger_hash_required")
    try:
        payload = json.loads(json.dumps(dict(ledger_payload), allow_nan=False))
        if hash_backtest_ledger_payload(payload) != expected_ledger_hash:
            _fail("ledger_hash_mismatch")
    except (ValueError, TypeError, OverflowError) as exc:
        if isinstance(exc, ResearchRiskBlockedError):
            raise
        raise ResearchRiskBlockedError("canonical_complete_runner_ledger_required") from exc
    required = {
        "schema_version",
        "init_cash",
        "start_date",
        "end_date",
        "cost_config",
        "corporate_action_mode",
        "use_adjusted_signal_prices",
        "settlement_model",
        "daily",
        "holdings",
        "trades",
        "orders",
        "corporate_actions",
    }
    version = payload.get("schema_version")
    if type(version) is not int or version not in (2, 3):
        _fail("unsupported_runner_ledger_schema")
    if version == 3:
        required.add("corporate_action_schedule_hash")
    if set(payload) != required:
        _fail("complete_runner_ledger_fields_required")
    if payload["cost_config"] != asdict(cost_config):
        _fail("ledger_cost_config_mismatch")
    for name in ("daily", "holdings", "trades", "orders", "corporate_actions"):
        if not isinstance(payload[name], list) or any(
            not isinstance(row, dict) for row in payload[name]
        ):
            _fail(f"complete_runner_ledger_{name}_required")
    return payload


def _daily_nav(payload: dict, days: list) -> tuple[list, dict]:
    start = _session(payload["start_date"], "ledger.start_date")
    end = _session(payload["end_date"], "ledger.end_date")
    expected = [day for day in days if start <= day <= end]
    rows = payload["daily"]
    observed = [_session(row.get("date"), "daily.date") for row in rows]
    if not expected or observed != expected:
        _fail("daily_calendar_incomplete")
    navs = {}
    for day, row in zip(observed, rows, strict=True):
        nav = _number(row.get("nav"), "daily.nav", positive=True)
        # These are the same components and IEEE-754 allowance as _day_record.
        # A stored 'passed' flag alone does not make a corrupted NAV acceptable.
        components = [
            _number(row.get(name), f"daily.{name}")
            for name in ("cash", "position_value", "corporate_action_receivable", "other_assets")
        ]
        liabilities = _number(row.get("liabilities"), "daily.liabilities")
        expected_nav = math.fsum([*components, -liabilities])
        tolerance = 16.0 * math.ulp(max(abs(nav), abs(expected_nav), 1.0))
        if (
            row.get("accounting_invariant_passed") is not True
            or row.get("settlement_invariant_passed") is not True
            or abs(nav - expected_nav) > tolerance
            or row.get("accounting_expected_nav") != expected_nav
            or row.get("accounting_tolerance") != tolerance
            or row.get("accounting_residual") != nav - expected_nav
        ):
            _fail("daily_accounting_evidence_mismatch")
        total = _number(row.get("total_position_shares"), "daily.total_position_shares")
        sellable = _number(row.get("sellable_shares"), "daily.sellable_shares")
        frozen = _number(row.get("frozen_shares"), "daily.frozen_shares")
        if total != sellable + frozen:
            _fail("daily_settlement_evidence_mismatch")
        navs[day] = nav
    return observed, navs


def _fills(payload: dict, daily_days: list) -> list:
    from .runner import OrderRecord, TradeRecord

    fills = []
    trade_fields = {item.name for item in fields(TradeRecord)}
    order_fields = {item.name for item in fields(OrderRecord)}
    for row in payload["trades"]:
        if set(row) != trade_fields:
            _fail("complete_trade_record_required")
        day = _session(row["date"], "trade.date")
        if day not in daily_days:
            _fail("trade_outside_complete_daily_calendar")
        if (
            not isinstance(row["code"], str)
            or not row["code"]
            or row["side"] not in ("buy", "sell")
        ):
            _fail("canonical_trade_identity_required")
        shares = row["shares"]
        if type(shares) is not int or shares <= 0:
            _fail("positive_integer_executed_shares_required")
        price = _number(row["price"], "trade.price", positive=True)
        amount = _number(row["amount"], "trade.amount", positive=True)
        if amount != price * shares:
            _fail("fill_amount_mismatch")
        fills.append((day, row))
    if [day for day, _ in fills] != sorted(day for day, _ in fills):
        _fail("chronological_complete_fills_required")
    order_counts = Counter()
    for row in payload["orders"]:
        if set(row) != order_fields:
            _fail("complete_order_record_required")
        day = _session(row["date"], "order.date")
        if day not in daily_days:
            _fail("order_outside_complete_daily_calendar")
        quantity = row["dealt_shares"]
        if (
            type(quantity) is not int
            or quantity < 0
            or row["status"] not in ("filled", "partial", "rejected")
        ):
            _fail("canonical_order_execution_required")
        if quantity:
            if row["status"] == "rejected":
                _fail("rejected_order_has_fill")
            order_counts[(day, row["code"], row["side"], quantity, row["price"])] += 1
    fill_counts = Counter(
        (day, row["code"], row["side"], row["shares"], row["price"]) for day, row in fills
    )
    if fill_counts != order_counts:
        _fail("complete_order_fill_reconciliation_failed")
    return fills


def validate_research_executed_fills(
    *,
    ledger_payload: Mapping,
    expected_ledger_hash: str,
    policy: ResearchRiskPolicy,
    cost_config: CostConfig,
    measurement_contract: RiskMeasurementContract,
    quote_df: pd.DataFrame,
    market_sessions: Sequence,
    execution_participation_cap: float | None = None,
) -> ResearchRiskMeasurementReport:
    """Recompute turnover, liquidity and participation from a complete sealed run.

    ``market_sessions`` must come from the authenticated market calendar, including
    warmup, rather than being inferred from a possibly incomplete quote table.
    The complete fresh simulation's daily ledger is required, including zero-fill
    days; a scoring slice cannot reset annual turnover or the NAV denominator.
    No signature, source authenticity or execution authority is inferred here.
    """
    _contracts(policy, measurement_contract)
    if not isinstance(cost_config, CostConfig):
        _fail("explicit_execution_cost_config_required")
    # CostConfig is mutable; validate and copy before computing any evidence.
    try:
        costs = CostConfig(**asdict(cost_config))
    except (TypeError, ValueError) as exc:
        raise ResearchRiskBlockedError("invalid_execution_cost_config") from exc
    if execution_participation_cap is None:
        if costs.volume_participation != policy.max_participation_rate:
            _fail("cost_participation_protocol_mismatch")
    elif (
        _number(execution_participation_cap, "execution_participation_cap", positive=True)
        != costs.volume_participation
        or execution_participation_cap > policy.max_participation_rate
    ):
        _fail("stress execution cap may only tighten the unchanged protocol risk cap")
    if costs.volume_reference != "previous_day":
        _fail("participation_reference_not_certified: v1 requires previous_day")
    if costs.volume_unit_multiplier != 100.0:
        _fail("tushare_volume_unit_mismatch: certified raw daily.vol is in hands")
    payload = _ledger(ledger_payload, expected_ledger_hash, costs)
    quotes, days = _market_evidence(quote_df, market_sessions)
    daily_days, navs = _daily_nav(payload, days)
    fills = _fills(payload, daily_days)
    amounts_by_day = defaultdict(list)
    groups = defaultdict(list)
    for fill_index, (day, row) in enumerate(fills):
        amounts_by_day[day].append(row["amount"])
        groups[(day, row["code"])].append((fill_index, row))

    daily_report = []
    annual_ratios = defaultdict(list)
    previous_nav = _number(payload["init_cash"], "init_cash", positive=True)
    for day in daily_days:
        amount = math.fsum(amounts_by_day[day])
        ratio = amount / previous_nav
        if not math.isfinite(ratio) or ratio > policy.daily_turnover_cap:
            _fail(f"daily_turnover_cap:{day.date().isoformat()}")
        annual_ratios[str(day.year)].append(ratio)
        daily_report.append(
            {
                "date": day.date().isoformat(),
                "pretrade_nav": previous_nav,
                "two_sided_traded_value_cny": amount,
                "two_sided_turnover": ratio,
            }
        )
        previous_nav = navs[day]
    annual = {year: math.fsum(ratios) for year, ratios in sorted(annual_ratios.items())}
    for year, ratio in annual.items():
        if not math.isfinite(ratio) or ratio > policy.annual_turnover_cap:
            _fail(f"annual_turnover_cap:{year}")

    liquidity_report = []
    participation_report = []
    positions = {day: index for index, day in enumerate(days)}
    lookback = costs.volume_lookback_sessions
    for (day, code), group in sorted(groups.items()):
        position = positions[day]
        if position < lookback:
            _fail(f"liquidity_history_incomplete:{code}:{day.date().isoformat()}")
        history_days = days[position - lookback : position]
        amounts = []
        volumes = []
        for historical_day in history_days:
            key = (historical_day, code)
            if key not in quotes.index:
                _fail(
                    f"liquidity_history_missing_security_session:{code}:{historical_day.date().isoformat()}"
                )
            row = quotes.loc[key]
            amounts.append(_number(row["$amount"], "liquidity_history.amount") * 1000.0)
            volumes.append(_number(row["$volume"], "liquidity_history.volume"))
        average = math.fsum(amounts) / lookback
        if not math.isfinite(average) or average < policy.min_avg_daily_amount:
            _fail(f"min_avg_daily_amount:{code}:{day.date().isoformat()}")
        liquidity_report.append(
            {
                "date": day.date().isoformat(),
                "code": code,
                "lookback_sessions": lookback,
                "history_start": history_days[0].date().isoformat(),
                "history_end": history_days[-1].date().isoformat(),
                "average_daily_amount_cny": average,
            }
        )
        # Exactly mirror previous_day matching: nearest positive observed volume
        # among N previous market sessions, expressed in shares. Zero is not valid
        # reference volume, but is an explicit observed zero for the amount mean.
        reference = next(
            ((d, v) for d, v in reversed(list(zip(history_days, volumes, strict=True))) if v > 0),
            None,
        )
        if reference is None:
            _fail(f"causal_reference_volume_missing:{code}:{day.date().isoformat()}")
        reference_day, raw_volume = reference
        reference_shares = raw_volume * costs.volume_unit_multiplier
        _number(reference_shares, "causal_reference_volume_shares", positive=True)
        if measurement_contract.participation == "PER_FILL_SHARES_OVER_CAUSAL_REFERENCE_VOLUME":
            measured = [(index, row["shares"]) for index, row in group]
        else:
            measured = [(None, sum(row["shares"] for _, row in group))]
        for fill_index, shares in measured:
            ratio = shares / reference_shares
            if not math.isfinite(ratio) or ratio > policy.max_participation_rate:
                _fail(f"max_participation_rate:{code}:{day.date().isoformat()}")
            participation_report.append(
                {
                    "date": day.date().isoformat(),
                    "code": code,
                    "fill_index": fill_index,
                    "executed_shares": shares,
                    "reference_session": reference_day.date().isoformat(),
                    "reference_volume_shares": reference_shares,
                    "participation_rate": ratio,
                }
            )
    return ResearchRiskMeasurementReport(
        ledger_hash=expected_ledger_hash,
        measurement_contract_hash=measurement_contract.content_hash,
        policy_hash=_canonical_hash(policy.to_dict()),
        _measurements_json=json.dumps(
            {
                "daily": daily_report,
                "annual": annual,
                "liquidity": liquidity_report,
                "participation": participation_report,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ),
    )
