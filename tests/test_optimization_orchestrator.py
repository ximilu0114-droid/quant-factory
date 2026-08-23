from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.data_access import (
    AccessPurpose,
    DataPlane,
    DateWindow,
    DevDataSession,
    RunDataContext,
)
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.optimization import (
    CandidateEvaluation,
    HumanControlDecision,
    MetricConstraint,
    MetricObjective,
    OptimizationBudget,
    OptimizationCandidate,
    OptimizationContractError,
    OptimizationRunContract,
    OptimizationRunStatus,
    ParameterRelation,
    freeze_optimization_candidate,
    run_bounded_optimization,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _session(monkeypatch, tmp_path: Path, *, manifest_hash: str | None = SHA_B) -> DevDataSession:
    session = object.__new__(DevDataSession)
    object.__setattr__(
        session,
        "context",
        RunDataContext(
            run_id="m6-run",
            actor="pytest",
            protocol_hash=SHA_A,
            snapshot_id="sealed-dev",
            plane=DataPlane.DEV,
            purpose=AccessPurpose.DEMO,
        ),
    )
    object.__setattr__(session, "window", DateWindow("2024-01-02", "2024-12-31"))
    object.__setattr__(
        session,
        "raw_permit",
        SimpleNamespace(snapshot_manifest_hash=manifest_hash),
    )
    object.__setattr__(
        session,
        "qlib_permit",
        SimpleNamespace(snapshot_manifest_hash=manifest_hash),
    )
    monkeypatch.setattr(DevDataSession, "raw_root", lambda _self: tmp_path / "raw")
    monkeypatch.setattr(DevDataSession, "qlib_root", lambda _self: tmp_path / "qlib")
    return session


def _contract(*, seed: int = 7) -> OptimizationRunContract:
    return OptimizationRunContract(
        train_window=DateWindow("2024-01-02", "2024-06-28"),
        validation_window=DateWindow("2024-07-01", "2024-09-30"),
        cost_config={"commission_bps": 1.5, "slippage_bps": 10.0},
        benchmark={"code": "000300.SH", "series_hash": SHA_A},
        strategy_family={"name": "double_ma", "source_hash": SHA_B},
        seed=seed,
    )


def _budget(**overrides) -> OptimizationBudget:
    values = {
        "max_candidates": 10,
        "max_failures": 3,
        "max_wallclock_seconds": 60.0,
        "max_family_size": 10,
        "early_stop_patience": None,
    }
    values.update(overrides)
    return OptimizationBudget(**values)


def _candidate(short: int, long: int) -> OptimizationCandidate:
    return OptimizationCandidate(
        kind="parameters",
        payload={"parameters": {"short_window": short, "long_window": long}},
    )


def _run(
    monkeypatch,
    tmp_path: Path,
    *,
    candidates,
    evaluator,
    objective: MetricObjective | None = None,
    constraints=(),
    relations=(),
    budget: OptimizationBudget | None = None,
    control=None,
    registry: ExperimentRegistry | None = None,
    session: DevDataSession | None = None,
):
    selected_registry = registry or ExperimentRegistry(tmp_path / "experiments.sqlite3")
    selected_session = session or _session(monkeypatch, tmp_path)
    result = run_bounded_optimization(
        candidates=candidates,
        evaluator=evaluator,
        data_session=selected_session,
        run_contract=_contract(),
        objective=objective or MetricObjective("score", "maximize"),
        constraints=constraints,
        parameter_relations=relations,
        budget=budget or _budget(),
        experiment_registry=selected_registry,
        experiment_context=selected_session.context,
        control=control,
    )
    return result, selected_registry, selected_session


def test_mixed_parameter_and_code_candidates_have_immutable_identities() -> None:
    raw = {"parameters": {"short_window": 3, "long_window": 10}}
    parameter = OptimizationCandidate("parameters", raw)
    code = OptimizationCandidate("code", {"artifact_hash": SHA_A})
    linked = OptimizationCandidate(
        "code_parameters",
        {"artifact_hash": SHA_B, "parameters": {"lookback": 20}},
        parent_candidate_id=code.candidate_id,
    )
    raw["parameters"]["short_window"] = 99

    assert parameter.parameters["short_window"] == 3
    assert len({parameter.candidate_id, code.candidate_id, linked.candidate_id}) == 3
    assert linked.parent_candidate_id == code.candidate_id


def test_fixed_seed_produces_same_family_ranking_and_result_hash(
    monkeypatch, tmp_path: Path
) -> None:
    candidates = [_candidate(3, 10), _candidate(5, 20), _candidate(8, 30)]

    def evaluate(request):
        short = request.candidate.parameters["short_window"]
        return CandidateEvaluation(
            train_metrics={"score": float(short) / 2},
            validation_metrics={"score": float(short), "drawdown": -0.10},
        )

    first, _, _ = _run(
        monkeypatch,
        tmp_path / "first",
        candidates=candidates,
        evaluator=evaluate,
    )
    second, _, _ = _run(
        monkeypatch,
        tmp_path / "second",
        candidates=list(reversed(candidates)),
        evaluator=evaluate,
    )

    assert first.family_id == second.family_id
    assert first.ranked_candidate_ids == second.ranked_candidate_ids
    assert first.result_hash == second.result_hash
    assert first.recommended_candidate_id == candidates[2].candidate_id
    assert first.status is OptimizationRunStatus.CANDIDATE_RECOMMENDED


def test_selection_uses_validation_not_train_metrics(monkeypatch, tmp_path: Path) -> None:
    high_train = _candidate(3, 10)
    high_validation = _candidate(5, 20)

    def evaluate(request):
        if request.candidate == high_train:
            return CandidateEvaluation(
                train_metrics={"score": 100.0},
                validation_metrics={"score": 1.0},
            )
        return CandidateEvaluation(
            train_metrics={"score": 0.0},
            validation_metrics={"score": 2.0},
        )

    result, _, _ = _run(
        monkeypatch,
        tmp_path,
        candidates=[high_train, high_validation],
        evaluator=evaluate,
    )

    assert result.recommended_candidate_id == high_validation.candidate_id
    assert "oos" not in repr(result.run_contract.to_dict()).lower()


def test_hard_constraints_return_no_candidate_without_relaxation(
    monkeypatch, tmp_path: Path
) -> None:
    result, registry, _ = _run(
        monkeypatch,
        tmp_path,
        candidates=[_candidate(3, 10), _candidate(5, 20)],
        evaluator=lambda _request: CandidateEvaluation(
            train_metrics={"score": 2.0},
            validation_metrics={"score": 2.0, "drawdown": -0.30},
        ),
        constraints=(MetricConstraint("drawdown", ">=", -0.20),),
    )

    assert result.status is OptimizationRunStatus.NO_CANDIDATE
    assert result.recommended_candidate_id is None
    assert all(item.reason_code == "hard_constraint_failed" for item in result.outcomes)
    assert registry.candidate_count(result.family_id) == 2


def test_parameter_relation_fails_before_evaluator_and_is_counted(
    monkeypatch, tmp_path: Path
) -> None:
    calls = 0

    def evaluator(_request):
        nonlocal calls
        calls += 1
        return CandidateEvaluation(train_metrics={"score": 1}, validation_metrics={"score": 1})

    result, registry, _ = _run(
        monkeypatch,
        tmp_path,
        candidates=[_candidate(20, 10)],
        evaluator=evaluator,
        relations=(ParameterRelation("short_window", "<", "long_window"),),
    )

    assert calls == 0
    assert result.status is OptimizationRunStatus.NO_CANDIDATE
    assert result.outcomes[0].status == ExperimentStatus.VALIDATION_ERROR.value
    assert registry.candidate_count(result.family_id) == 1


def test_failures_are_counted_redacted_and_stop_at_explicit_budget(
    monkeypatch, tmp_path: Path
) -> None:
    candidates = [_candidate(3, 10), _candidate(5, 20), _candidate(8, 30)]

    def explode(_request):
        raise RuntimeError("secret-token-must-not-be-persisted")

    result, registry, _ = _run(
        monkeypatch,
        tmp_path,
        candidates=candidates,
        evaluator=explode,
        budget=_budget(max_failures=1),
    )

    assert len(result.outcomes) == 1
    assert result.stopped_reason == "failure_budget_exhausted"
    attempts = registry.attempts(result.family_id)
    assert registry.candidate_count(result.family_id) == 1
    assert attempts[-1].payload["error_type"] == "RuntimeError"
    assert "secret-token" not in repr(attempts)


def test_candidate_budget_is_a_hard_upper_bound(monkeypatch, tmp_path: Path) -> None:
    result, registry, _ = _run(
        monkeypatch,
        tmp_path,
        candidates=[_candidate(3, 10), _candidate(5, 20), _candidate(8, 30)],
        evaluator=lambda _request: CandidateEvaluation(
            train_metrics={"score": 1}, validation_metrics={"score": 1}
        ),
        budget=_budget(max_candidates=2),
    )

    assert len(result.outcomes) == 2
    assert registry.candidate_count(result.family_id) == 2


def test_human_reject_annotation_pause_and_freeze_are_append_only(
    monkeypatch, tmp_path: Path
) -> None:
    candidates = [_candidate(3, 10), _candidate(5, 20), _candidate(8, 30)]
    seen = 0

    def control(candidate):
        nonlocal seen
        seen += 1
        if candidate.candidate_id == candidates[0].candidate_id:
            return HumanControlDecision("reject", actor="owner", note="not this one")
        if seen == 3:
            return HumanControlDecision("pause", actor="owner", note="inspect first")
        return HumanControlDecision("continue", actor="owner", note="reviewed")

    result, registry, _ = _run(
        monkeypatch,
        tmp_path,
        candidates=candidates,
        evaluator=lambda request: CandidateEvaluation(
            train_metrics={"score": 1},
            validation_metrics={"score": float(request.candidate.parameters["short_window"])},
        ),
        control=control,
    )

    assert result.status is OptimizationRunStatus.PAUSED
    assert result.recommended_candidate_id is None
    assert any(
        event.status is ExperimentStatus.PAUSED for event in registry.attempts(result.family_id)
    )
    assert "not this one" not in repr(registry.attempts(result.family_id))

    completed, complete_registry, complete_session = _run(
        monkeypatch,
        tmp_path / "complete",
        candidates=candidates,
        evaluator=lambda request: CandidateEvaluation(
            train_metrics={"score": 1},
            validation_metrics={"score": float(request.candidate.parameters["short_window"])},
        ),
    )
    chosen = completed.ranked_candidate_ids[-1]
    frozen = freeze_optimization_candidate(
        completed,
        candidate_id=chosen,
        approved_by="owner",
        approval_reference="signed-local-approval",
        experiment_registry=complete_registry,
        experiment_context=complete_session.context,
    )

    assert frozen.candidate_id == chosen
    assert len(frozen.freeze_hash) == 64
    assert complete_registry.attempts(completed.family_id)[-1].status is ExperimentStatus.FROZEN
    assert "signed-local-approval" not in repr(complete_registry.attempts(completed.family_id))


def test_only_eligible_candidate_can_be_frozen(monkeypatch, tmp_path: Path) -> None:
    good = _candidate(3, 10)
    bad = _candidate(5, 20)
    result, registry, session = _run(
        monkeypatch,
        tmp_path,
        candidates=[good, bad],
        evaluator=lambda request: CandidateEvaluation(
            train_metrics={"score": 1},
            validation_metrics={
                "score": 1,
                "drawdown": -0.1 if request.candidate == good else -0.5,
            },
        ),
        constraints=(MetricConstraint("drawdown", ">=", -0.2),),
    )

    with pytest.raises(OptimizationContractError, match="全部硬约束"):
        freeze_optimization_candidate(
            result,
            candidate_id=bad.candidate_id,
            approved_by="owner",
            approval_reference="approval",
            experiment_registry=registry,
            experiment_context=session.context,
        )


def test_unsealed_or_locked_session_is_rejected_before_registry_or_evaluator(
    monkeypatch, tmp_path: Path
) -> None:
    evaluator_called = False
    legacy = _session(monkeypatch, tmp_path, manifest_hash=None)
    registry = ExperimentRegistry(tmp_path / "registry.sqlite3")

    def evaluator(_request):
        nonlocal evaluator_called
        evaluator_called = True
        return CandidateEvaluation(train_metrics={"score": 1}, validation_metrics={"score": 1})

    with pytest.raises(OptimizationContractError, match="sealed DEV"):
        run_bounded_optimization(
            candidates=[_candidate(3, 10)],
            evaluator=evaluator,
            data_session=legacy,
            run_contract=_contract(),
            objective=MetricObjective("score", "maximize"),
            constraints=(),
            parameter_relations=(),
            budget=_budget(),
            experiment_registry=registry,
        )

    assert evaluator_called is False
    assert registry.families() == ()

    locked = _session(monkeypatch, tmp_path)
    object.__setattr__(
        locked,
        "context",
        RunDataContext(
            run_id="locked-run",
            actor="pytest",
            protocol_hash=SHA_A,
            snapshot_id="locked",
            plane=DataPlane.LOCKED,
            purpose=AccessPurpose.LOCKED_EVAL,
        ),
    )
    with pytest.raises(OptimizationContractError, match="LOCKED"):
        run_bounded_optimization(
            candidates=[_candidate(3, 10)],
            evaluator=evaluator,
            data_session=locked,
            run_contract=_contract(),
            objective=MetricObjective("score", "maximize"),
            constraints=(),
            parameter_relations=(),
            budget=_budget(),
            experiment_registry=registry,
        )


def test_windows_must_be_disjoint_and_inside_authorized_dev_window(
    monkeypatch, tmp_path: Path
) -> None:
    with pytest.raises(OptimizationContractError, match="严格互斥"):
        OptimizationRunContract(
            train_window=DateWindow("2024-01-02", "2024-07-01"),
            validation_window=DateWindow("2024-07-01", "2024-09-30"),
            cost_config={"cost": 1},
            benchmark={"code": "x"},
            strategy_family={"name": "x"},
            seed=1,
        )

    session = _session(monkeypatch, tmp_path)
    outside = OptimizationRunContract(
        train_window=DateWindow("2023-01-02", "2023-06-30"),
        validation_window=DateWindow("2023-07-01", "2023-09-30"),
        cost_config={"cost": 1},
        benchmark={"code": "x"},
        strategy_family={"name": "x"},
        seed=1,
    )
    with pytest.raises(OptimizationContractError, match="授权窗口"):
        run_bounded_optimization(
            candidates=[_candidate(3, 10)],
            evaluator=lambda _request: CandidateEvaluation(
                train_metrics={"score": 1}, validation_metrics={"score": 1}
            ),
            data_session=session,
            run_contract=outside,
            objective=MetricObjective("score", "maximize"),
            constraints=(),
            parameter_relations=(),
            budget=_budget(),
            experiment_registry=ExperimentRegistry(tmp_path / "outside.sqlite3"),
        )


def test_invalid_budget_candidate_and_undefined_metrics_fail_closed(
    monkeypatch, tmp_path: Path
) -> None:
    with pytest.raises(OptimizationContractError, match="max_candidates"):
        _budget(max_candidates=11)
    with pytest.raises(OptimizationContractError, match="StrategyArtifact"):
        OptimizationCandidate("code", {"artifact_hash": "not-a-hash"})

    result, registry, _ = _run(
        monkeypatch,
        tmp_path,
        candidates=[_candidate(3, 10)],
        evaluator=lambda _request: CandidateEvaluation(
            train_metrics={"score": 1}, validation_metrics={"score": float("nan")}
        ),
    )
    assert result.status is OptimizationRunStatus.NO_CANDIDATE
    assert result.outcomes[0].reason_code == "validation_objective_undefined"
    assert registry.attempts(result.family_id)[-1].payload["objective_value"] is None
