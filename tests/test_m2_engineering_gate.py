from __future__ import annotations

import hashlib

import pytest

from src.backtest.m2_gate import (
    REQUIRED_M2_SCENARIOS,
    M2GateError,
    M2ScenarioEvidence,
    evaluate_m2_engineering_gate,
)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _evidence() -> tuple[M2ScenarioEvidence, ...]:
    blocked = {
        "terminal_or_unknown_state_fail_closed",
        "unknown_corporate_action_fail_closed",
    }
    return tuple(
        M2ScenarioEvidence(
            scenario_id=scenario_id,
            status="BLOCKED_AS_EXPECTED" if scenario_id in blocked else "PASSED",
            evidence_hash=_hash("evidence:" + scenario_id),
        )
        for scenario_id in REQUIRED_M2_SCENARIOS
    )


def test_complete_matrix_passes_only_the_engineering_gate() -> None:
    report = evaluate_m2_engineering_gate(
        _evidence(),
        runner_source_hash=_hash("runner-source"),
    )

    assert report.status == "ENGINEERING_VALID"
    assert report.research_ready is False
    assert report.blockers == (
        "campaign_snapshot_market_state_and_corporate_actions_not_certified",
    )
    assert tuple(report.to_dict()["scenario_evidence"]) == tuple(sorted(REQUIRED_M2_SCENARIOS))
    assert len(report.report_hash) == 64


def test_missing_duplicate_or_reused_evidence_fails_closed() -> None:
    evidence = _evidence()
    with pytest.raises(M2GateError, match="不完整"):
        evaluate_m2_engineering_gate(
            evidence[:-1],
            runner_source_hash=_hash("runner-source"),
        )
    with pytest.raises(M2GateError, match="禁止重复"):
        evaluate_m2_engineering_gate(
            (*evidence[:-1], evidence[0]),
            runner_source_hash=_hash("runner-source"),
        )
    reused = (
        evidence[0],
        M2ScenarioEvidence(
            scenario_id=evidence[1].scenario_id,
            status=evidence[1].status,
            evidence_hash=evidence[0].evidence_hash,
        ),
        *evidence[2:],
    )
    with pytest.raises(M2GateError, match="独立证据"):
        evaluate_m2_engineering_gate(
            reused,
            runner_source_hash=_hash("runner-source"),
        )


def test_status_hash_and_input_types_are_strict() -> None:
    with pytest.raises(M2GateError, match="status"):
        M2ScenarioEvidence(
            scenario_id=REQUIRED_M2_SCENARIOS[0],
            status="SKIPPED",
            evidence_hash=_hash("x"),
        )
    with pytest.raises(M2GateError, match="SHA-256"):
        evaluate_m2_engineering_gate(_evidence(), runner_source_hash="short")
    with pytest.raises(TypeError, match="tuple"):
        evaluate_m2_engineering_gate(  # type: ignore[arg-type]
            list(_evidence()),
            runner_source_hash=_hash("runner-source"),
        )
