from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.experiments import (
    ExperimentIntegrityError,
    ExperimentRegistry,
    ExperimentStatus,
    NoEligibleCandidateError,
    TemporalStrategyContract,
    WalkForwardDesignError,
    build_nested_walk_forward_schedule,
    evaluate_nested_walk_forward,
)


def test_same_run_retry_cannot_reopen_train_validation_or_oos(tmp_path: Path) -> None:
    schedule = _schedule(sessions=19)
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    context = {"run_id": "wf-retry"}
    family = registry.register_family(
        context=context,
        experiment_type="nested_walk_forward",
        definition={"schedule_hash": schedule.schedule_hash},
    )
    calls = []

    def score(_candidate, _sessions, stage):
        calls.append(stage)
        return 1.0

    def oos(_candidate, sessions):
        calls.append("oos")
        return pd.Series(0.01, index=sessions)

    kwargs = {
        "candidate_ids": ["a"],
        "score_candidate": score,
        "run_oos": oos,
        "experiment_registry": registry,
        "experiment_context": context,
        "family_id": family.family_id,
    }
    evaluate_nested_walk_forward(schedule, **kwargs)
    initial_calls = list(calls)
    with pytest.raises(ExperimentIntegrityError):
        evaluate_nested_walk_forward(schedule, **kwargs)
    assert calls == initial_calls


def _contract(**overrides: int) -> TemporalStrategyContract:
    values = {
        "max_signal_lookback_sessions": 2,
        "label_span_sessions": 1,
        "max_holding_sessions": 2,
        "execution_delay_sessions": 1,
    }
    values.update(overrides)
    return TemporalStrategyContract(**values)


def _schedule(*, sessions: int = 31):
    calendar = pd.bdate_range("2024-01-02", periods=sessions)
    return build_nested_walk_forward_schedule(
        calendar,
        contract=_contract(),
        train_sessions=6,
        validation_sessions=3,
        oos_sessions=2,
        expanding_train=False,
    )


def test_contract_derives_gaps_from_strategy_timing() -> None:
    contract = _contract(
        max_signal_lookback_sessions=20,
        label_span_sessions=3,
        max_holding_sessions=5,
        execution_delay_sessions=1,
    )

    assert contract.warmup_sessions == 20
    assert contract.purge_sessions == 6
    assert contract.embargo_sessions == 6
    assert "max(label_span,max_holding)" in contract.to_dict()["derivation"]


def test_schedule_uses_only_explicit_market_sessions_and_disjoint_masks() -> None:
    calendar = pd.DatetimeIndex(
        pd.to_datetime(
            [
                "2024-01-02",
                "2024-01-03",
                "2024-01-05",
                "2024-01-08",
                "2024-01-10",
                "2024-01-11",
                "2024-01-15",
                "2024-01-16",
                "2024-01-18",
                "2024-01-22",
                "2024-01-23",
                "2024-01-25",
                "2024-01-29",
                "2024-01-30",
                "2024-02-01",
                "2024-02-05",
                "2024-02-06",
                "2024-02-08",
                "2024-02-19",
            ]
        )
    )
    schedule = build_nested_walk_forward_schedule(
        calendar,
        contract=_contract(),
        train_sessions=6,
        validation_sessions=3,
        oos_sessions=2,
        expanding_train=False,
    )
    fold = schedule.folds[0]

    assert len(fold.purge) == _contract().purge_sessions
    assert len(fold.embargo) == _contract().embargo_sessions
    assert set(fold.train).isdisjoint(fold.validation)
    assert set(fold.train).isdisjoint(fold.oos)
    assert set(fold.validation).isdisjoint(fold.oos)
    assert set(fold.train + fold.purge + fold.validation + fold.embargo + fold.oos) <= set(calendar)
    assert pd.Timestamp("2024-02-09") not in fold.oos


def test_oos_masks_never_overlap_and_default_step_makes_them_contiguous() -> None:
    schedule = _schedule()
    flattened = [session for fold in schedule.folds for session in fold.oos]

    assert len(flattened) == len(set(flattened))
    for previous, current in zip(schedule.folds, schedule.folds[1:]):
        previous_end = schedule.sessions.index(previous.oos[-1])
        current_start = schedule.sessions.index(current.oos[0])
        assert current_start == previous_end + 1


def test_schedule_hash_changes_with_contract_or_calendar() -> None:
    calendar = pd.bdate_range("2024-01-02", periods=31)
    baseline = build_nested_walk_forward_schedule(
        calendar,
        contract=_contract(),
        train_sessions=6,
        validation_sessions=3,
        oos_sessions=2,
        expanding_train=False,
    )
    changed = build_nested_walk_forward_schedule(
        calendar,
        contract=_contract(max_holding_sessions=3),
        train_sessions=6,
        validation_sessions=3,
        oos_sessions=2,
        expanding_train=False,
    )

    assert baseline.schedule_hash != changed.schedule_hash


def test_explicit_scoring_start_uses_only_prior_sessions_as_warmup() -> None:
    calendar = pd.bdate_range("2023-12-20", periods=35)
    scoring_start = calendar[5]
    schedule = build_nested_walk_forward_schedule(
        calendar,
        contract=_contract(max_signal_lookback_sessions=5),
        train_sessions=6,
        validation_sessions=3,
        oos_sessions=2,
        expanding_train=True,
        scoring_start=scoring_start,
    )

    first = schedule.folds[0]
    assert schedule.scoring_start == scoring_start
    assert first.train[0] == scoring_start
    assert first.train_warmup == tuple(calendar[:5])
    assert set(first.train_warmup).isdisjoint(first.train)


def test_nested_selection_never_scores_oos_and_stitches_raw_returns() -> None:
    schedule = _schedule()
    score_calls: list[tuple[str, tuple[pd.Timestamp, ...], str]] = []
    oos_calls: list[tuple[str, tuple[pd.Timestamp, ...]]] = []

    def score(candidate: str, sessions: tuple[pd.Timestamp, ...], stage: str) -> float:
        score_calls.append((candidate, sessions, stage))
        fold_index = next(
            fold.index for fold in schedule.folds if sessions in (fold.train, fold.validation)
        )
        if stage == "train":
            return 0.0
        return 2.0 if candidate == ("a" if fold_index % 2 == 0 else "b") else 1.0

    def run_oos(candidate: str, sessions: tuple[pd.Timestamp, ...]) -> pd.Series:
        oos_calls.append((candidate, sessions))
        value = 0.02 if candidate == "a" else -0.01
        return pd.Series([value] * len(sessions), index=sessions)

    result = evaluate_nested_walk_forward(
        schedule,
        candidate_ids=["b", "a"],
        score_candidate=score,
        run_oos=run_oos,
    )

    for _, sessions, _ in score_calls:
        fold = next(
            candidate_fold
            for candidate_fold in schedule.folds
            if sessions in (candidate_fold.train, candidate_fold.validation)
        )
        assert set(sessions).isdisjoint(fold.oos)
        assert sessions[-1] < fold.oos[0]
    assert [item.selected_candidate_id for item in result.folds] == [
        "a" if fold.index % 2 == 0 else "b" for fold in schedule.folds
    ]
    assert len(oos_calls) == len(schedule.folds)
    expected_total = math.prod(1 + value for value in result.stitched_oos_returns) - 1
    assert result.stitched_metrics.total_return == pytest.approx(expected_total)
    assert len(result.result_hash) == 64


def test_all_undefined_validation_scores_return_no_candidate() -> None:
    schedule = _schedule(sessions=20)
    oos_called = False

    def run_oos(_candidate: str, sessions: tuple[pd.Timestamp, ...]) -> pd.Series:
        nonlocal oos_called
        oos_called = True
        return pd.Series(0.0, index=sessions)

    with pytest.raises(NoEligibleCandidateError, match="均未定义"):
        evaluate_nested_walk_forward(
            schedule,
            candidate_ids=["a", "b"],
            score_candidate=lambda *_args: float("nan"),
            run_oos=run_oos,
        )

    assert oos_called is False


def test_oos_runner_must_return_exact_authorized_index() -> None:
    schedule = _schedule(sessions=20)

    with pytest.raises(WalkForwardDesignError, match="索引与授权 mask 不一致"):
        evaluate_nested_walk_forward(
            schedule,
            candidate_ids=["a"],
            score_candidate=lambda *_args: 1.0,
            run_oos=lambda _candidate, sessions: pd.Series(
                [0.01],
                index=sessions[:1],
            ),
        )


def test_registry_records_every_selection_and_only_selected_oos(tmp_path: Path) -> None:
    schedule = _schedule(sessions=23)
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    context = {"run_id": "wf-run"}
    family = registry.register_family(
        context=context,
        experiment_type="nested_walk_forward",
        definition={"schedule_hash": schedule.schedule_hash},
    )

    result = evaluate_nested_walk_forward(
        schedule,
        candidate_ids=["a", "b"],
        score_candidate=lambda candidate, _sessions, _stage: 2.0 if candidate == "b" else 1.0,
        run_oos=lambda _candidate, sessions: pd.Series(0.01, index=sessions),
        experiment_registry=registry,
        experiment_context=context,
        family_id=family.family_id,
    )

    attempts = registry.attempts(family.family_id)
    assert len(attempts) == len(schedule.folds) * 8
    for fold in schedule.folds:
        selection = [event for event in attempts if event.stage == f"wf.{fold.index}.selection"]
        oos = [event for event in attempts if event.stage == f"wf.{fold.index}.oos"]
        assert [event.status for event in selection].count(ExperimentStatus.ACCEPTED) == 1
        assert len(oos) == 1
        assert oos[0].payload["candidate_id"] == "b"
    assert all(item.selected_candidate_id == "b" for item in result.folds)


def test_registry_counts_failed_candidate_without_persisting_error_text(tmp_path: Path) -> None:
    schedule = _schedule(sessions=20)
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")
    context = {"run_id": "wf-error-run"}
    family = registry.register_family(
        context=context,
        experiment_type="nested_walk_forward",
        definition={"schedule_hash": schedule.schedule_hash},
    )

    def score(candidate: str, _sessions, _stage) -> float:
        if candidate == "bad":
            raise RuntimeError("secret-value-must-not-be-stored")
        return 1.0

    result = evaluate_nested_walk_forward(
        schedule,
        candidate_ids=["bad", "good"],
        score_candidate=score,
        run_oos=lambda _candidate, sessions: pd.Series(0.01, index=sessions),
        experiment_registry=registry,
        experiment_context=context,
        family_id=family.family_id,
    )

    attempts = registry.attempts(family.family_id)
    failure = next(
        event
        for event in attempts
        if event.stage == "wf.0.evaluation" and event.payload["candidate_id"] == "bad"
    )
    assert failure.status is ExperimentStatus.BACKTEST_ERROR
    assert failure.payload["error_type"] == "RuntimeError"
    assert "secret-value" not in repr(failure.payload)
    assert result.folds[0].selected_candidate_id == "good"


def test_rejects_overlapping_oos_step_and_missing_strategy_declarations() -> None:
    calendar = pd.bdate_range("2024-01-02", periods=40)
    with pytest.raises(WalkForwardDesignError, match="OOS 重叠"):
        build_nested_walk_forward_schedule(
            calendar,
            contract=_contract(),
            train_sessions=6,
            validation_sessions=3,
            oos_sessions=3,
            step_sessions=2,
            expanding_train=False,
        )
    with pytest.raises(WalkForwardDesignError, match="max_holding_sessions"):
        _contract(max_holding_sessions=0)
