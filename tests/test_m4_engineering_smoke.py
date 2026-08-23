from __future__ import annotations

from scripts.m4_engineering_smoke import run_smoke


def test_m4_smoke_is_complete_deterministic_and_never_research_ready() -> None:
    first = run_smoke()
    second = run_smoke()

    assert first["status"] == "ENGINEERING_VALID"
    assert first["research_ready"] is False
    assert first["report_hash"] != second["report_hash"]
    assert len(first["report_hash"]) == len(second["report_hash"]) == 64
    assert first["isolation_proof_hash"] != second["isolation_proof_hash"]
    assert first["schedule_hash"] == second["schedule_hash"]
    assert first["nested_result_hash"] == second["nested_result_hash"]
    assert first["stitched_oos_returns_hash"] == second["stitched_oos_returns_hash"]
    assert first["family_candidate_count"] == 2
    assert first["family_attempt_event_count"] > first["family_candidate_count"]
