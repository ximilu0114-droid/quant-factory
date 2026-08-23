"""Serial AUM x participation x liquidity capacity replay."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from src.anti_overfit.capacity_replay import CapacityReplayReport, replay_runner_capacity
from src.backtest.runner import DailyBacktestRunner

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


class CapacitySurfaceError(ValueError):
    """The capacity surface is too large, ambiguous, or not runner-bound."""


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


def _positive(value: object, field: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CapacitySurfaceError(f"{field} 必须是有限数")
    result = float(value)
    if not math.isfinite(result) or result < 0 or (not allow_zero and result <= 0):
        qualifier = "非负" if allow_zero else "正"
        raise CapacitySurfaceError(f"{field} 必须是有限{qualifier}数")
    return result


def _hash(value: object, field: str) -> str:
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise CapacitySurfaceError(f"{field} 必须是 64 位小写 SHA-256")
    return value


@dataclass(frozen=True, slots=True)
class CapacitySurfaceScenario:
    """One runner scenario before AUM is applied."""

    participation_rate: float
    liquidity_floor: float
    universe_hash: str
    scenario_hash: str

    def __post_init__(self) -> None:
        participation = _positive(
            self.participation_rate,
            "participation_rate",
        )
        if participation > 1:
            raise CapacitySurfaceError("participation_rate 必须位于 (0, 1]")
        object.__setattr__(self, "participation_rate", participation)
        object.__setattr__(
            self,
            "liquidity_floor",
            _positive(self.liquidity_floor, "liquidity_floor", allow_zero=True),
        )
        _hash(self.universe_hash, "universe_hash")
        _hash(self.scenario_hash, "scenario_hash")

    def to_dict(self) -> dict[str, object]:
        return {
            "participation_rate": self.participation_rate,
            "liquidity_floor": self.liquidity_floor,
            "universe_hash": self.universe_hash,
            "scenario_hash": self.scenario_hash,
        }


@dataclass(frozen=True, slots=True)
class CapacitySurfaceSlice:
    scenario: CapacitySurfaceScenario
    capacity: CapacityReplayReport

    def to_dict(self) -> dict[str, object]:
        return {"scenario": self.scenario.to_dict(), "capacity": self.capacity.to_dict()}


@dataclass(frozen=True, slots=True)
class CapacitySurfaceReport:
    candidate_id: str
    baseline_aum: float
    aum_grid: tuple[float, ...]
    participation_rates: tuple[float, ...]
    liquidity_floors: tuple[float, ...]
    replay_count: int
    return_improvement_slice_count: int
    non_monotonic_slice_count: int
    slices: tuple[CapacitySurfaceSlice, ...]
    report_hash: str

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def blockers(self) -> tuple[str, ...]:
        blockers = ["locked_oos_not_evaluated"]
        if self.return_improvement_slice_count:
            blockers.append("return_improvement_requires_explanation")
        if self.non_monotonic_slice_count:
            blockers.append("non_monotonic_capacity_surface")
        return tuple(blockers)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.capacity-surface.v1",
            "candidate_id": self.candidate_id,
            "baseline_aum": self.baseline_aum,
            "aum_grid": list(self.aum_grid),
            "participation_rates": list(self.participation_rates),
            "liquidity_floors": list(self.liquidity_floors),
            "replay_count": self.replay_count,
            "return_improvement_slice_count": self.return_improvement_slice_count,
            "non_monotonic_slice_count": self.non_monotonic_slice_count,
            "slices": [item.to_dict() for item in self.slices],
            "research_ready": self.research_ready,
            "blockers": list(self.blockers),
            "report_hash": self.report_hash,
        }


def _scenario_hash(*, participation_rate: float, liquidity_floor: float, universe_hash: str) -> str:
    return _canonical_hash(
        {
            "schema_version": "quantfactory.capacity-surface-scenario.v1",
            "participation_rate": participation_rate,
            "liquidity_floor": liquidity_floor,
            "universe_hash": universe_hash,
        }
    )


def replay_runner_capacity_surface(
    aum_grid: Sequence[float],
    participation_rates: Sequence[float],
    liquidity_universes: Mapping[float, str],
    *,
    candidate_id: str,
    runner_factory: Callable[[float, CapacitySurfaceScenario], DailyBacktestRunner],
    baseline_aum: float,
    minimum_quantity_fill_ratio: float,
    maximum_return_degradation: float,
    max_replays: int,
) -> CapacitySurfaceReport:
    """Replay every surface point serially and reject an oversized grid."""
    if not isinstance(candidate_id, str) or not candidate_id:
        raise CapacitySurfaceError("candidate_id 必须是非空字符串")
    if not callable(runner_factory):
        raise CapacitySurfaceError("runner_factory 必须可调用")
    if isinstance(max_replays, bool) or not isinstance(max_replays, int) or max_replays < 1:
        raise CapacitySurfaceError("max_replays 必须是正整数")
    aums = tuple(_positive(item, "aum_grid") for item in aum_grid)
    if len(aums) < 2 or any(right <= left for left, right in pairwise(aums)):
        raise CapacitySurfaceError("aum_grid 至少两点且必须严格递增")
    participation = tuple(_positive(item, "participation_rates") for item in participation_rates)
    if (
        not participation
        or len(set(participation)) != len(participation)
        or any(item > 1 for item in participation)
    ):
        raise CapacitySurfaceError("participation_rates 必须唯一且位于 (0, 1]")
    participation = tuple(sorted(participation))
    liquidity: list[tuple[float, str]] = []
    for raw_floor, universe_hash in liquidity_universes.items():
        floor = _positive(raw_floor, "liquidity_floor", allow_zero=True)
        liquidity.append((floor, _hash(universe_hash, "universe_hash")))
    liquidity.sort()
    if not liquidity or len({item[0] for item in liquidity}) != len(liquidity):
        raise CapacitySurfaceError("liquidity_universes 必须包含唯一门槛")
    replay_count = len(aums) * len(participation) * len(liquidity)
    if replay_count > max_replays:
        raise CapacitySurfaceError(
            f"容量面需要 {replay_count} 次回放，超过 max_replays={max_replays}"
        )
    baseline = _positive(baseline_aum, "baseline_aum")
    if baseline != aums[0]:
        raise CapacitySurfaceError("baseline_aum 必须是 aum_grid 首点")

    slices: list[CapacitySurfaceSlice] = []
    for rate in participation:
        for floor, universe_hash in liquidity:
            scenario = CapacitySurfaceScenario(
                participation_rate=rate,
                liquidity_floor=floor,
                universe_hash=universe_hash,
                scenario_hash=_scenario_hash(
                    participation_rate=rate,
                    liquidity_floor=floor,
                    universe_hash=universe_hash,
                ),
            )

            def checked_runner(
                aum: float,
                bound_scenario: CapacitySurfaceScenario = scenario,
                bound_rate: float = rate,
            ) -> DailyBacktestRunner:
                runner = runner_factory(aum, bound_scenario)
                if not isinstance(runner, DailyBacktestRunner):
                    raise CapacitySurfaceError("runner_factory 必须返回 DailyBacktestRunner")
                if float(runner.cost_cfg.volume_participation) != bound_rate:
                    raise CapacitySurfaceError(
                        "Runner CostConfig.volume_participation 与容量面场景不一致"
                    )
                return runner

            capacity = replay_runner_capacity(
                aums,
                runner_factory=checked_runner,
                scenario_hash=scenario.scenario_hash,
                baseline_aum=baseline,
                minimum_quantity_fill_ratio=minimum_quantity_fill_ratio,
                maximum_return_degradation=maximum_return_degradation,
            )
            slices.append(CapacitySurfaceSlice(scenario=scenario, capacity=capacity))

    ordered = tuple(
        sorted(
            slices,
            key=lambda item: (
                item.scenario.participation_rate,
                item.scenario.liquidity_floor,
            ),
        )
    )
    improvement_count = sum(item.capacity.return_improvement_observed for item in ordered)
    non_monotonic_count = sum(
        item.capacity.capacity_status == "INDETERMINATE_NON_MONOTONIC" for item in ordered
    )
    body: dict[str, object] = {
        "schema_version": "quantfactory.capacity-surface.v1",
        "candidate_id": candidate_id,
        "baseline_aum": baseline,
        "aum_grid": list(aums),
        "participation_rates": list(participation),
        "liquidity_floors": [item[0] for item in liquidity],
        "replay_count": replay_count,
        "return_improvement_slice_count": improvement_count,
        "non_monotonic_slice_count": non_monotonic_count,
        "slices": [item.to_dict() for item in ordered],
    }
    return CapacitySurfaceReport(
        candidate_id=candidate_id,
        baseline_aum=baseline,
        aum_grid=aums,
        participation_rates=participation,
        liquidity_floors=tuple(item[0] for item in liquidity),
        replay_count=replay_count,
        return_improvement_slice_count=improvement_count,
        non_monotonic_slice_count=non_monotonic_count,
        slices=ordered,
        report_hash=_canonical_hash(body),
    )


__all__ = [
    "CapacitySurfaceError",
    "CapacitySurfaceReport",
    "CapacitySurfaceScenario",
    "CapacitySurfaceSlice",
    "replay_runner_capacity_surface",
]
