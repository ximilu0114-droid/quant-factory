"""Capacity evidence produced by replaying the real daily order simulator.

This module does not estimate capacity from turnover or a liquidity heuristic.  It
runs a fresh :class:`~src.backtest.runner.DailyBacktestRunner` at every requested
AUM and records the resulting orders, fills, costs, return, and ledger identity.
Economic thresholds and the tested AUM grid are always supplied by the caller.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from src.backtest.runner import BacktestResult, DailyBacktestRunner

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_FILL_RATIO_DEFINITION = "aggregate_dealt_shares/aggregate_desired_shares"


class CapacityReplayError(ValueError):
    """The replay grid or its authenticated observations are not comparable."""


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _finite_number(value: object, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CapacityReplayError(f"{field} 必须是有限数")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        qualifier = "有限正数" if positive else "有限数"
        raise CapacityReplayError(f"{field} 必须是{qualifier}")
    return result


def _nonnegative_integer(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CapacityReplayError(f"{field} 必须是非负整数")
    return value


def _content_hash(value: object, field: str) -> str:
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise CapacityReplayError(f"{field} 必须是 64 位小写 SHA-256")
    return value


@dataclass(frozen=True, slots=True)
class CapacityReplayObservation:
    """One AUM replay, bound to a scenario and deterministic runner ledger."""

    aum: float
    total_return: float
    requested_shares: int
    dealt_shares: int
    total_cost: float
    trade_count: int
    order_count: int
    rejected_order_count: int
    partial_order_count: int
    ledger_hash: str
    scenario_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "aum", _finite_number(self.aum, "aum", positive=True))
        object.__setattr__(self, "total_return", _finite_number(self.total_return, "total_return"))
        object.__setattr__(self, "total_cost", _finite_number(self.total_cost, "total_cost"))
        if self.total_cost < 0:
            raise CapacityReplayError("total_cost 不得为负")
        for field in (
            "requested_shares",
            "dealt_shares",
            "trade_count",
            "order_count",
            "rejected_order_count",
            "partial_order_count",
        ):
            _nonnegative_integer(getattr(self, field), field)
        if self.requested_shares <= 0:
            raise CapacityReplayError("容量重放至少需要一个有效申报数量")
        if self.dealt_shares > self.requested_shares:
            raise CapacityReplayError("dealt_shares 不得超过 requested_shares")
        if self.rejected_order_count + self.partial_order_count > self.order_count:
            raise CapacityReplayError("拒单与部分成交数不得超过订单数")
        _content_hash(self.ledger_hash, "ledger_hash")
        _content_hash(self.scenario_hash, "scenario_hash")

    @property
    def quantity_fill_ratio(self) -> float:
        return float(self.dealt_shares / self.requested_shares)

    def to_dict(self) -> dict[str, object]:
        return {
            "aum": self.aum,
            "total_return": self.total_return,
            "requested_shares": self.requested_shares,
            "dealt_shares": self.dealt_shares,
            "quantity_fill_ratio": self.quantity_fill_ratio,
            "total_cost": self.total_cost,
            "trade_count": self.trade_count,
            "order_count": self.order_count,
            "rejected_order_count": self.rejected_order_count,
            "partial_order_count": self.partial_order_count,
            "ledger_hash": self.ledger_hash,
            "scenario_hash": self.scenario_hash,
        }


@dataclass(frozen=True, slots=True)
class CapacityReplayAssessment:
    """Threshold assessment for one replayed AUM."""

    observation: CapacityReplayObservation
    return_degradation: float
    eligible: bool

    def to_dict(self) -> dict[str, object]:
        result = self.observation.to_dict()
        result.update(
            {
                "return_degradation": self.return_degradation,
                "eligible": self.eligible,
            }
        )
        return result


@dataclass(frozen=True, slots=True)
class CapacityReplayReport:
    """A discrete, non-interpolated capacity bracket from real order replays."""

    scenario_hash: str
    baseline_aum: float
    baseline_return: float
    minimum_quantity_fill_ratio: float
    maximum_return_degradation: float
    capacity_status: str
    supported_aum_lower_bound: float | None
    first_ineligible_aum: float | None
    return_improvement_observed: bool
    assessments: tuple[CapacityReplayAssessment, ...]
    report_hash: str

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def blockers(self) -> tuple[str, ...]:
        result = ["locked_oos_not_evaluated"]
        if self.capacity_status == "INDETERMINATE_NON_MONOTONIC":
            result.append("non_monotonic_capacity_curve")
        if self.return_improvement_observed:
            result.append("return_improvement_requires_explanation")
        if self.capacity_status == "LOWER_BOUND_ONLY":
            result.append("capacity_not_bracketed_by_tested_grid")
        return tuple(result)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.capacity-replay.v1",
            "scenario_hash": self.scenario_hash,
            "baseline_aum": self.baseline_aum,
            "baseline_return": self.baseline_return,
            "fill_ratio_definition": _FILL_RATIO_DEFINITION,
            "minimum_quantity_fill_ratio": self.minimum_quantity_fill_ratio,
            "maximum_return_degradation": self.maximum_return_degradation,
            "capacity_status": self.capacity_status,
            "supported_aum_lower_bound": self.supported_aum_lower_bound,
            "first_ineligible_aum": self.first_ineligible_aum,
            "return_improvement_observed": self.return_improvement_observed,
            "assessments": [item.to_dict() for item in self.assessments],
            "research_ready": self.research_ready,
            "blockers": list(self.blockers),
            "report_hash": self.report_hash,
        }


def _validated_thresholds(
    minimum_quantity_fill_ratio: object,
    maximum_return_degradation: object,
) -> tuple[float, float]:
    minimum_fill = _finite_number(
        minimum_quantity_fill_ratio,
        "minimum_quantity_fill_ratio",
    )
    if not 0 <= minimum_fill <= 1:
        raise CapacityReplayError("minimum_quantity_fill_ratio 必须位于 [0, 1]")
    maximum_degradation = _finite_number(
        maximum_return_degradation,
        "maximum_return_degradation",
    )
    if maximum_degradation < 0:
        raise CapacityReplayError("maximum_return_degradation 不得为负")
    return minimum_fill, maximum_degradation


def evaluate_capacity_replay(
    observations: Sequence[CapacityReplayObservation],
    *,
    baseline_aum: float,
    minimum_quantity_fill_ratio: float,
    maximum_return_degradation: float,
) -> CapacityReplayReport:
    """Build a discrete capacity bracket without smoothing or interpolation.

    ``maximum_return_degradation`` is an absolute return difference from the
    smallest, baseline AUM.  A failed point followed by a higher passing point is
    indeterminate rather than silently selecting the later point.
    """
    if len(observations) < 2:
        raise CapacityReplayError("容量重放至少需要两个 AUM 点")
    if any(not isinstance(item, CapacityReplayObservation) for item in observations):
        raise CapacityReplayError("observations 必须全部为 CapacityReplayObservation")
    ordered = tuple(sorted(observations, key=lambda item: item.aum))
    if len({item.aum for item in ordered}) != len(ordered):
        raise CapacityReplayError("AUM 点不得重复")
    baseline = _finite_number(baseline_aum, "baseline_aum", positive=True)
    if baseline != ordered[0].aum:
        raise CapacityReplayError("baseline_aum 必须是测试网格中最小的 AUM")
    scenario_hashes = {item.scenario_hash for item in ordered}
    if len(scenario_hashes) != 1:
        raise CapacityReplayError("所有 AUM 必须绑定同一 scenario_hash")
    ledger_hashes = {item.ledger_hash for item in ordered}
    if len(ledger_hashes) != len(ordered):
        raise CapacityReplayError("每个 AUM 必须产生独立的账本 hash")
    minimum_fill, maximum_degradation = _validated_thresholds(
        minimum_quantity_fill_ratio,
        maximum_return_degradation,
    )

    baseline_return = ordered[0].total_return
    assessments = tuple(
        CapacityReplayAssessment(
            observation=item,
            return_degradation=float(baseline_return - item.total_return),
            eligible=(
                item.quantity_fill_ratio >= minimum_fill
                and baseline_return - item.total_return <= maximum_degradation
            ),
        )
        for item in ordered
    )
    eligibility = [item.eligible for item in assessments]
    false_seen = False
    non_monotonic = False
    for eligible in eligibility:
        if not eligible:
            false_seen = True
        elif false_seen:
            non_monotonic = True

    if non_monotonic:
        status = "INDETERMINATE_NON_MONOTONIC"
        supported_aum = None
        first_ineligible = None
    elif not eligibility[0]:
        status = "BELOW_TESTED_BASELINE"
        supported_aum = None
        first_ineligible = ordered[0].aum
    elif all(eligibility):
        status = "LOWER_BOUND_ONLY"
        supported_aum = ordered[-1].aum
        first_ineligible = None
    else:
        status = "BRACKETED"
        first_failure = eligibility.index(False)
        supported_aum = ordered[first_failure - 1].aum
        first_ineligible = ordered[first_failure].aum

    improvement = any(item.total_return > baseline_return for item in ordered[1:])
    body: dict[str, object] = {
        "schema_version": "quantfactory.capacity-replay.v1",
        "scenario_hash": ordered[0].scenario_hash,
        "baseline_aum": baseline,
        "baseline_return": baseline_return,
        "fill_ratio_definition": _FILL_RATIO_DEFINITION,
        "minimum_quantity_fill_ratio": minimum_fill,
        "maximum_return_degradation": maximum_degradation,
        "capacity_status": status,
        "supported_aum_lower_bound": supported_aum,
        "first_ineligible_aum": first_ineligible,
        "return_improvement_observed": improvement,
        "assessments": [item.to_dict() for item in assessments],
    }
    return CapacityReplayReport(
        scenario_hash=ordered[0].scenario_hash,
        baseline_aum=baseline,
        baseline_return=baseline_return,
        minimum_quantity_fill_ratio=minimum_fill,
        maximum_return_degradation=maximum_degradation,
        capacity_status=status,
        supported_aum_lower_bound=supported_aum,
        first_ineligible_aum=first_ineligible,
        return_improvement_observed=improvement,
        assessments=assessments,
        report_hash=_canonical_hash(body),
    )


def _observation_from_result(
    result: BacktestResult,
    *,
    aum: float,
    scenario_hash: str,
) -> CapacityReplayObservation:
    if float(result.init_cash) != aum:
        raise CapacityReplayError("Runner result.init_cash 与请求 AUM 不一致")
    requested_shares = 0
    dealt_shares = 0
    rejected = 0
    partial = 0
    for order in result.orders:
        desired = _nonnegative_integer(order.desired_shares, "order.desired_shares")
        dealt = _nonnegative_integer(order.dealt_shares, "order.dealt_shares")
        if desired <= 0 or dealt > desired:
            raise CapacityReplayError("Runner 产生了非法订单数量")
        requested_shares += desired
        dealt_shares += dealt
        rejected += order.status == "rejected"
        partial += order.status == "partial"
    total_cost = math.fsum(float(trade.total_cost) for trade in result.trades)
    return CapacityReplayObservation(
        aum=aum,
        total_return=float(result.total_return),
        requested_shares=requested_shares,
        dealt_shares=dealt_shares,
        total_cost=total_cost,
        trade_count=len(result.trades),
        order_count=len(result.orders),
        rejected_order_count=rejected,
        partial_order_count=partial,
        ledger_hash=result.ledger_hash,
        scenario_hash=scenario_hash,
    )


def replay_runner_capacity(
    aum_grid: Sequence[float],
    *,
    runner_factory: Callable[[float], DailyBacktestRunner],
    scenario_hash: str,
    baseline_aum: float,
    minimum_quantity_fill_ratio: float,
    maximum_return_degradation: float,
) -> CapacityReplayReport:
    """Run a fresh existing backtest runner for every explicitly requested AUM."""
    if not callable(runner_factory):
        raise CapacityReplayError("runner_factory 必须可调用")
    _content_hash(scenario_hash, "scenario_hash")
    if len(aum_grid) < 2:
        raise CapacityReplayError("aum_grid 至少需要两个点")
    grid = tuple(_finite_number(item, "aum_grid", positive=True) for item in aum_grid)
    if any(right <= left for left, right in pairwise(grid)):
        raise CapacityReplayError("aum_grid 必须严格递增且不重复")
    baseline = _finite_number(baseline_aum, "baseline_aum", positive=True)
    if baseline != grid[0]:
        raise CapacityReplayError("baseline_aum 必须等于 aum_grid 的第一个点")
    _validated_thresholds(minimum_quantity_fill_ratio, maximum_return_degradation)

    observations: list[CapacityReplayObservation] = []
    for aum in grid:
        runner = runner_factory(aum)
        if not isinstance(runner, DailyBacktestRunner):
            raise CapacityReplayError("runner_factory 必须返回 DailyBacktestRunner")
        if float(runner.init_cash) != aum:
            raise CapacityReplayError("Runner.init_cash 与请求 AUM 不一致")
        result = runner.run()
        observations.append(
            _observation_from_result(
                result,
                aum=aum,
                scenario_hash=scenario_hash,
            )
        )
    return evaluate_capacity_replay(
        observations,
        baseline_aum=baseline,
        minimum_quantity_fill_ratio=minimum_quantity_fill_ratio,
        maximum_return_degradation=maximum_return_degradation,
    )


__all__ = [
    "CapacityReplayAssessment",
    "CapacityReplayError",
    "CapacityReplayObservation",
    "CapacityReplayReport",
    "evaluate_capacity_replay",
    "replay_runner_capacity",
]
