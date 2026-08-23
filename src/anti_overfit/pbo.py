"""Combinatorially symmetric cross-validation on a fixed OOS return matrix.

This module estimates the probability of backtest overfitting (PBO) without
rerunning a strategy over discontinuous date ranges.  Every candidate must
already have one return on the same stitched OOS calendar.  The implementation
streams combinations and requires an explicit work cap so it remains suitable
for a small single-user VPS.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import rankdata


class PBOError(ValueError):
    """The candidate matrix or CSCV configuration is unsafe or ambiguous."""


@dataclass(frozen=True, slots=True)
class PBOCombinationResult:
    """One symmetric in-sample/out-of-sample candidate-selection path."""

    in_sample_blocks: tuple[int, ...]
    selected_candidate_id: str
    in_sample_score: float
    out_of_sample_score: float
    out_of_sample_rank: float
    rank_logit: float
    selection_tied: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "in_sample_blocks": list(self.in_sample_blocks),
            "selected_candidate_id": self.selected_candidate_id,
            "in_sample_score": self.in_sample_score,
            "out_of_sample_score": self.out_of_sample_score,
            "out_of_sample_rank": self.out_of_sample_rank,
            "rank_logit": self.rank_logit,
            "selection_tied": self.selection_tied,
        }


@dataclass(frozen=True, slots=True)
class PBOReport:
    """Replayable CSCV/PBO evidence for one complete candidate family."""

    status: str
    probability_of_backtest_overfitting: float | None
    diagnostic_scored_subset_probability: float
    degradation_probability: float
    session_count: int
    candidate_count: int
    family_candidate_count: int
    n_blocks: int
    block_sizes: tuple[int, ...]
    combination_count: int
    selection_metric: str
    selection_tie_count: int
    dates_hash: str
    candidate_ids_hash: str
    combinations: tuple[PBOCombinationResult, ...]
    report_hash: str

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def blockers(self) -> tuple[str, ...]:
        blockers = ["locked_oos_not_evaluated"]
        if self.status != "COMPUTED_FULL_FAMILY":
            blockers.append(self.status.lower())
        return tuple(blockers)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.pbo.v1",
            "status": self.status,
            "probability_of_backtest_overfitting": self.probability_of_backtest_overfitting,
            "diagnostic_scored_subset_probability": (self.diagnostic_scored_subset_probability),
            "degradation_probability": self.degradation_probability,
            "session_count": self.session_count,
            "candidate_count": self.candidate_count,
            "family_candidate_count": self.family_candidate_count,
            "n_blocks": self.n_blocks,
            "block_sizes": list(self.block_sizes),
            "combination_count": self.combination_count,
            "selection_metric": self.selection_metric,
            "selection_tie_count": self.selection_tie_count,
            "dates_hash": self.dates_hash,
            "candidate_ids_hash": self.candidate_ids_hash,
            "combinations": [item.to_dict() for item in self.combinations],
            "research_ready": self.research_ready,
            "blockers": list(self.blockers),
            "report_hash": self.report_hash,
        }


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


def _positive_integer(value: object, field: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PBOError(f"{field} 必须是 >= {minimum} 的整数")
    return value


def _validated_returns(active_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    if not isinstance(active_returns, pd.DataFrame):
        raise PBOError("active_returns 必须是 pandas.DataFrame")
    if active_returns.shape[0] < 4:
        raise PBOError("至少需要 4 个 OOS 收益日")
    if active_returns.shape[1] < 2:
        raise PBOError("PBO 至少需要两个候选")
    columns = list(active_returns.columns)
    if any(not isinstance(item, str) or not item for item in columns):
        raise PBOError("candidate_id 必须是非空字符串")
    if len(columns) != len(set(columns)):
        raise PBOError("candidate_id 不得重复")
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(active_returns.index, errors="raise"))
        values = active_returns.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise PBOError("active_returns 日期或数值无效") from exc
    if dates.tz is not None:
        raise PBOError("active_returns 日期不得带时区")
    dates = dates.normalize()
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise PBOError("active_returns 日期必须唯一且严格递增")
    if not np.isfinite(values).all():
        raise PBOError("active_returns 不得包含 NaN/Infinity")
    frame = pd.DataFrame(values, index=dates, columns=columns, dtype=float)
    return frame.reindex(columns=sorted(columns)), dates


def _scores(values: np.ndarray, metric: str) -> np.ndarray:
    means = np.mean(values, axis=0)
    if metric == "mean":
        return means
    deviations = np.std(values, axis=0, ddof=1)
    if not np.isfinite(deviations).all() or (deviations <= 0).any():
        raise PBOError("selection_metric=sharpe 时每个候选都必须有非零波动")
    result = means / deviations
    if not np.isfinite(result).all():
        raise PBOError("selection score 含非有限值")
    return result


def estimate_probability_of_backtest_overfitting(
    active_returns: pd.DataFrame,
    *,
    family_candidate_count: int,
    n_blocks: int,
    selection_metric: Literal["mean", "sharpe"],
    max_combinations: int,
) -> PBOReport:
    """Run exact half-split CSCV over a complete, shared-calendar OOS matrix.

    No paths are randomly sampled.  ``max_combinations`` is a resource ceiling:
    exceeding it rejects the request instead of changing the estimate.
    """
    normalized, dates = _validated_returns(active_returns)
    family_count = _positive_integer(family_candidate_count, "family_candidate_count")
    if family_count < normalized.shape[1]:
        raise PBOError("family_candidate_count 不得小于已评分候选数")
    blocks_count = _positive_integer(n_blocks, "n_blocks", minimum=4)
    if blocks_count % 2:
        raise PBOError("n_blocks 必须是偶数")
    if blocks_count > len(normalized):
        raise PBOError("n_blocks 不得超过收益日数")
    if selection_metric not in {"mean", "sharpe"}:
        raise PBOError("selection_metric 必须是 mean 或 sharpe")
    work_cap = _positive_integer(max_combinations, "max_combinations")
    combination_count = math.comb(blocks_count, blocks_count // 2)
    if combination_count > work_cap:
        raise PBOError(f"PBO 需要 {combination_count} 个组合，超过 max_combinations={work_cap}")

    positions = np.arange(len(normalized), dtype=np.int64)
    block_positions = tuple(
        np.asarray(item, dtype=np.int64) for item in np.array_split(positions, blocks_count)
    )
    values = normalized.to_numpy(dtype=float)
    candidate_ids = tuple(str(item) for item in normalized.columns)
    paths: list[PBOCombinationResult] = []
    selection_ties = 0
    degradation_count = 0
    for in_sample_blocks in combinations(range(blocks_count), blocks_count // 2):
        in_set = set(in_sample_blocks)
        out_sample_blocks = tuple(index for index in range(blocks_count) if index not in in_set)
        in_positions = np.concatenate([block_positions[index] for index in in_sample_blocks])
        out_positions = np.concatenate([block_positions[index] for index in out_sample_blocks])
        in_scores = _scores(values[in_positions], selection_metric)
        out_scores = _scores(values[out_positions], selection_metric)
        maximum = float(np.max(in_scores))
        selected_positions = np.flatnonzero(in_scores == maximum)
        selection_tied = len(selected_positions) != 1
        selection_ties += int(selection_tied)
        # Columns are sorted, so tie handling is deterministic but explicitly
        # makes the full-family PBO indeterminate below.
        selected_position = int(selected_positions[0])
        ranks = rankdata(out_scores, method="average")
        selected_rank = float(ranks[selected_position])
        omega = selected_rank / (len(candidate_ids) + 1.0)
        rank_logit = float(math.log(omega / (1.0 - omega)))
        selected_out_score = float(out_scores[selected_position])
        degradation_count += int(selected_out_score <= 0.0)
        paths.append(
            PBOCombinationResult(
                in_sample_blocks=tuple(in_sample_blocks),
                selected_candidate_id=candidate_ids[selected_position],
                in_sample_score=maximum,
                out_of_sample_score=selected_out_score,
                out_of_sample_rank=selected_rank,
                rank_logit=rank_logit,
                selection_tied=selection_tied,
            )
        )

    diagnostic_probability = float(sum(item.rank_logit <= 0.0 for item in paths) / len(paths))
    if family_count != normalized.shape[1]:
        status = "INDETERMINATE_UNSCORED_ATTEMPTS"
        probability = None
    elif selection_ties:
        status = "INDETERMINATE_SELECTION_TIES"
        probability = None
    else:
        status = "COMPUTED_FULL_FAMILY"
        probability = diagnostic_probability
    encoded_dates = [item.strftime("%Y-%m-%d") for item in dates]
    dates_hash = _canonical_hash(encoded_dates)
    candidate_ids_hash = _canonical_hash(candidate_ids)
    body: dict[str, object] = {
        "schema_version": "quantfactory.pbo.v1",
        "status": status,
        "probability_of_backtest_overfitting": probability,
        "diagnostic_scored_subset_probability": diagnostic_probability,
        "degradation_probability": degradation_count / len(paths),
        "session_count": len(normalized),
        "candidate_count": normalized.shape[1],
        "family_candidate_count": family_count,
        "n_blocks": blocks_count,
        "block_sizes": [len(item) for item in block_positions],
        "combination_count": len(paths),
        "selection_metric": selection_metric,
        "selection_tie_count": selection_ties,
        "dates_hash": dates_hash,
        "candidate_ids_hash": candidate_ids_hash,
        "combinations": [item.to_dict() for item in paths],
    }
    return PBOReport(
        status=status,
        probability_of_backtest_overfitting=probability,
        diagnostic_scored_subset_probability=diagnostic_probability,
        degradation_probability=float(degradation_count / len(paths)),
        session_count=len(normalized),
        candidate_count=normalized.shape[1],
        family_candidate_count=family_count,
        n_blocks=blocks_count,
        block_sizes=tuple(len(item) for item in block_positions),
        combination_count=len(paths),
        selection_metric=selection_metric,
        selection_tie_count=selection_ties,
        dates_hash=dates_hash,
        candidate_ids_hash=candidate_ids_hash,
        combinations=tuple(paths),
        report_hash=_canonical_hash(body),
    )


__all__ = [
    "PBOCombinationResult",
    "PBOError",
    "PBOReport",
    "estimate_probability_of_backtest_overfitting",
]
