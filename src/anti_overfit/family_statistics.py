"""Dependence-aware family statistics for stitched out-of-sample returns.

The implementation follows the stationary-bootstrap idea of Politis and Romano
and the family maximum-null framing of White's Reality Check.  It deliberately
does not infer a block length, significance level, annualisation convention, or
family size: each can change a research conclusion and therefore must be passed
explicitly by the caller.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


class FamilyStatisticsError(ValueError):
    """The candidate-return family is incomplete or statistically ambiguous."""


@dataclass(frozen=True, slots=True)
class CandidateFamilyStatistic:
    """One candidate's OOS estimate under the shared family resamples."""

    candidate_id: str
    mean_daily_active_return: float
    mean_ci_low: float
    mean_ci_high: float
    daily_sharpe: float | None
    annualized_sharpe: float | None
    skewness: float | None
    kurtosis: float | None
    deflated_sharpe_probability: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "mean_daily_active_return": self.mean_daily_active_return,
            "mean_ci_low": self.mean_ci_low,
            "mean_ci_high": self.mean_ci_high,
            "daily_sharpe": self.daily_sharpe,
            "annualized_sharpe": self.annualized_sharpe,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "deflated_sharpe_probability": self.deflated_sharpe_probability,
        }


@dataclass(frozen=True, slots=True)
class FamilyStatisticsReport:
    """Authenticated statistical summary of one complete scored family matrix."""

    session_count: int
    first_session: str
    last_session: str
    dates_hash: str
    candidate_ids_hash: str
    scored_candidate_count: int
    family_candidate_count: int
    best_candidate_id: str
    reality_check_status: str
    family_reality_check_p_value: float | None
    scored_subset_reality_check_p_value: float
    n_resamples: int
    expected_block_length: float
    confidence_level: float
    trading_days_per_year: int
    seed: int
    dsr_status: str
    expected_max_daily_sharpe: float | None
    candidates: tuple[CandidateFamilyStatistic, ...]
    report_hash: str

    @property
    def research_ready(self) -> bool:
        # This is window-OOS family evidence, not the unique locked-OOS decision.
        return False

    @property
    def blockers(self) -> tuple[str, ...]:
        result = ["locked_oos_not_evaluated", "order_replayed_capacity_not_included"]
        if self.reality_check_status != "COMPUTED_FULL_FAMILY":
            result.append(self.reality_check_status.lower())
        if self.dsr_status != "COMPUTED":
            result.append(self.dsr_status.lower())
        return tuple(dict.fromkeys(result))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.family-statistics.v1",
            "session_count": self.session_count,
            "first_session": self.first_session,
            "last_session": self.last_session,
            "dates_hash": self.dates_hash,
            "candidate_ids_hash": self.candidate_ids_hash,
            "scored_candidate_count": self.scored_candidate_count,
            "family_candidate_count": self.family_candidate_count,
            "best_candidate_id": self.best_candidate_id,
            "reality_check_status": self.reality_check_status,
            "family_reality_check_p_value": self.family_reality_check_p_value,
            "scored_subset_reality_check_p_value": self.scored_subset_reality_check_p_value,
            "n_resamples": self.n_resamples,
            "expected_block_length": self.expected_block_length,
            "confidence_level": self.confidence_level,
            "trading_days_per_year": self.trading_days_per_year,
            "seed": self.seed,
            "dsr_status": self.dsr_status,
            "expected_max_daily_sharpe": self.expected_max_daily_sharpe,
            "candidates": [item.to_dict() for item in self.candidates],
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
        raise FamilyStatisticsError(f"{field} 必须是 >= {minimum} 的整数")
    return value


def _validated_returns(active_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    if not isinstance(active_returns, pd.DataFrame):
        raise FamilyStatisticsError("active_returns 必须是 pandas.DataFrame")
    if active_returns.shape[0] < 4:
        raise FamilyStatisticsError("至少需要 4 个 OOS 收益日以计算四阶矩")
    if active_returns.shape[1] < 1:
        raise FamilyStatisticsError("至少需要一个已评分候选")
    columns = list(active_returns.columns)
    if any(not isinstance(item, str) or not item for item in columns):
        raise FamilyStatisticsError("candidate_id 必须是非空字符串")
    if len(columns) != len(set(columns)):
        raise FamilyStatisticsError("candidate_id 不得重复")
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(active_returns.index, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise FamilyStatisticsError("active_returns 日期索引无效") from exc
    if dates.tz is not None:
        raise FamilyStatisticsError("active_returns 日期索引不得带时区")
    dates = dates.normalize()
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise FamilyStatisticsError("active_returns 日期必须唯一且严格递增")
    try:
        values = active_returns.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise FamilyStatisticsError("active_returns 必须全部是数值") from exc
    if not np.isfinite(values).all():
        raise FamilyStatisticsError("active_returns 不得包含 NaN/Infinity")
    normalized = pd.DataFrame(values, index=dates, columns=columns, dtype=float)
    normalized = normalized.reindex(columns=sorted(columns))
    return normalized, dates


def _stationary_bootstrap_indices(
    *,
    sample_size: int,
    n_resamples: int,
    expected_block_length: float,
    rng: np.random.Generator,
) -> np.ndarray:
    restart_probability = 1.0 / expected_block_length
    result = np.empty((n_resamples, sample_size), dtype=np.int64)
    result[:, 0] = rng.integers(0, sample_size, size=n_resamples)
    for offset in range(1, sample_size):
        restart = rng.random(n_resamples) < restart_probability
        continuation = (result[:, offset - 1] + 1) % sample_size
        starts = rng.integers(0, sample_size, size=n_resamples)
        result[:, offset] = np.where(restart, starts, continuation)
    return result


def _daily_sharpe(values: np.ndarray) -> float | None:
    # Exact equality identifies the mathematical zero-variance case without
    # introducing an arbitrary economic tolerance.
    if np.all(values == values[0]):
        return None
    standard_deviation = float(np.std(values, ddof=1))
    if not math.isfinite(standard_deviation) or standard_deviation <= 0:
        return None
    result = float(np.mean(values) / standard_deviation)
    return result if math.isfinite(result) else None


def _moments(values: np.ndarray) -> tuple[float | None, float | None]:
    if np.all(values == values[0]):
        return None, None
    if float(np.std(values, ddof=1)) <= 0:
        return None, None
    skewness = float(skew(values, bias=False))
    fourth_moment = float(kurtosis(values, fisher=False, bias=False))
    return (
        skewness if math.isfinite(skewness) else None,
        fourth_moment if math.isfinite(fourth_moment) else None,
    )


def _expected_max_sharpe(sharpes: np.ndarray, trial_count: int) -> float | None:
    if sharpes.size < 2 or trial_count < 2:
        return None
    standard_deviation = float(np.std(sharpes, ddof=1))
    if not math.isfinite(standard_deviation) or standard_deviation <= 0:
        return None
    gamma = 0.5772156649015329
    maximum_z = (1.0 - gamma) * norm.ppf(1.0 - 1.0 / trial_count) + gamma * norm.ppf(
        1.0 - 1.0 / (trial_count * math.e)
    )
    result = float(np.mean(sharpes) + standard_deviation * maximum_z)
    return result if math.isfinite(result) else None


def _deflated_probability(
    *,
    sharpe: float | None,
    expected_max_sharpe: float | None,
    session_count: int,
    skewness: float | None,
    fourth_moment: float | None,
) -> float | None:
    if None in (sharpe, expected_max_sharpe, skewness, fourth_moment):
        return None
    assert sharpe is not None
    assert expected_max_sharpe is not None
    assert skewness is not None
    assert fourth_moment is not None
    variance_term = 1.0 - skewness * sharpe + ((fourth_moment - 1.0) / 4.0) * sharpe**2
    if not math.isfinite(variance_term) or variance_term <= 0:
        return None
    statistic = (
        (sharpe - expected_max_sharpe) * math.sqrt(session_count - 1) / math.sqrt(variance_term)
    )
    probability = float(norm.cdf(statistic))
    return probability if math.isfinite(probability) else None


def evaluate_oos_candidate_family(
    active_returns: pd.DataFrame,
    *,
    family_candidate_count: int,
    n_resamples: int,
    expected_block_length: float,
    confidence_level: float,
    trading_days_per_year: int,
    seed: int,
) -> FamilyStatisticsReport:
    """Evaluate a same-calendar OOS family without assuming independent returns.

    ``family_candidate_count`` must include failed/rejected candidates.  Their
    absence from ``active_returns`` remains visible: the family reality check can
    still be computed over scored hypotheses, while DSR is marked indeterminate
    because the full distribution of trial Sharpes is unavailable.
    """
    normalized, dates = _validated_returns(active_returns)
    family_count = _positive_integer(family_candidate_count, "family_candidate_count")
    if family_count < normalized.shape[1]:
        raise FamilyStatisticsError("family_candidate_count 不得小于已评分候选数")
    resample_count = _positive_integer(n_resamples, "n_resamples", minimum=2)
    annualization = _positive_integer(trading_days_per_year, "trading_days_per_year")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise FamilyStatisticsError("seed 必须是 int")
    if isinstance(expected_block_length, bool) or not isinstance(
        expected_block_length, (int, float)
    ):
        raise FamilyStatisticsError("expected_block_length 必须是有限数")
    block_length = float(expected_block_length)
    if not math.isfinite(block_length) or block_length < 1.0 or block_length > normalized.shape[0]:
        raise FamilyStatisticsError("expected_block_length 必须位于 [1, session_count]")
    if isinstance(confidence_level, bool) or not isinstance(confidence_level, (int, float)):
        raise FamilyStatisticsError("confidence_level 必须是有限数")
    confidence = float(confidence_level)
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise FamilyStatisticsError("confidence_level 必须位于 (0, 1)")

    values = normalized.to_numpy(dtype=float)
    means = np.mean(values, axis=0)
    best_position = int(np.argmax(means))
    best_candidate = str(normalized.columns[best_position])
    rng = np.random.default_rng(seed)
    indices = _stationary_bootstrap_indices(
        sample_size=values.shape[0],
        n_resamples=resample_count,
        expected_block_length=block_length,
        rng=rng,
    )
    centered_bootstrap_means = np.mean((values - means)[indices], axis=1)
    bootstrap_maxima = np.max(centered_bootstrap_means, axis=1)
    observed_best_mean = float(means[best_position])
    reality_p = float(
        (1 + np.count_nonzero(bootstrap_maxima >= observed_best_mean)) / (resample_count + 1)
    )
    full_family_reality_p = reality_p if family_count == normalized.shape[1] else None
    reality_status = (
        "COMPUTED_FULL_FAMILY"
        if full_family_reality_p is not None
        else "INDETERMINATE_UNSCORED_ATTEMPTS"
    )

    bootstrap_means = np.mean(values[indices], axis=1)
    tail = (1.0 - confidence) / 2.0
    daily_sharpes = np.asarray(
        [
            value
            for value in (_daily_sharpe(values[:, index]) for index in range(values.shape[1]))
            if value is not None
        ],
        dtype=float,
    )
    if family_count != normalized.shape[1]:
        dsr_status = "INDETERMINATE_UNSCORED_ATTEMPTS"
        expected_max = None
    elif daily_sharpes.size != normalized.shape[1]:
        dsr_status = "INDETERMINATE_UNDEFINED_SHARPE"
        expected_max = None
    else:
        expected_max = _expected_max_sharpe(daily_sharpes, family_count)
        dsr_status = "COMPUTED" if expected_max is not None else "INDETERMINATE_TRIAL_VARIANCE"

    candidates: list[CandidateFamilyStatistic] = []
    for position, candidate_id in enumerate(normalized.columns):
        candidate_values = values[:, position]
        candidate_sharpe = _daily_sharpe(candidate_values)
        skewness, fourth_moment = _moments(candidate_values)
        candidates.append(
            CandidateFamilyStatistic(
                candidate_id=str(candidate_id),
                mean_daily_active_return=float(means[position]),
                mean_ci_low=float(np.quantile(bootstrap_means[:, position], tail)),
                mean_ci_high=float(np.quantile(bootstrap_means[:, position], 1.0 - tail)),
                daily_sharpe=candidate_sharpe,
                annualized_sharpe=(
                    candidate_sharpe * math.sqrt(annualization)
                    if candidate_sharpe is not None
                    else None
                ),
                skewness=skewness,
                kurtosis=fourth_moment,
                deflated_sharpe_probability=(
                    _deflated_probability(
                        sharpe=candidate_sharpe,
                        expected_max_sharpe=expected_max,
                        session_count=values.shape[0],
                        skewness=skewness,
                        fourth_moment=fourth_moment,
                    )
                    if dsr_status == "COMPUTED"
                    else None
                ),
            )
        )
    candidates.sort(key=lambda item: item.candidate_id)
    encoded_dates = [item.date().isoformat() for item in dates]
    body: dict[str, object] = {
        "schema_version": "quantfactory.family-statistics.v1",
        "session_count": len(dates),
        "first_session": encoded_dates[0],
        "last_session": encoded_dates[-1],
        "dates_hash": _canonical_hash(encoded_dates),
        "candidate_ids_hash": _canonical_hash(sorted(normalized.columns)),
        "scored_candidate_count": normalized.shape[1],
        "family_candidate_count": family_count,
        "best_candidate_id": best_candidate,
        "reality_check_status": reality_status,
        "family_reality_check_p_value": full_family_reality_p,
        "scored_subset_reality_check_p_value": reality_p,
        "n_resamples": resample_count,
        "expected_block_length": block_length,
        "confidence_level": confidence,
        "trading_days_per_year": annualization,
        "seed": seed,
        "dsr_status": dsr_status,
        "expected_max_daily_sharpe": expected_max,
        "candidates": [item.to_dict() for item in candidates],
    }
    return FamilyStatisticsReport(
        session_count=len(dates),
        first_session=encoded_dates[0],
        last_session=encoded_dates[-1],
        dates_hash=str(body["dates_hash"]),
        candidate_ids_hash=str(body["candidate_ids_hash"]),
        scored_candidate_count=normalized.shape[1],
        family_candidate_count=family_count,
        best_candidate_id=best_candidate,
        reality_check_status=reality_status,
        family_reality_check_p_value=full_family_reality_p,
        scored_subset_reality_check_p_value=reality_p,
        n_resamples=resample_count,
        expected_block_length=block_length,
        confidence_level=confidence,
        trading_days_per_year=annualization,
        seed=seed,
        dsr_status=dsr_status,
        expected_max_daily_sharpe=expected_max,
        candidates=tuple(candidates),
        report_hash=_canonical_hash(body),
    )


__all__ = [
    "CandidateFamilyStatistic",
    "FamilyStatisticsError",
    "FamilyStatisticsReport",
    "evaluate_oos_candidate_family",
]
