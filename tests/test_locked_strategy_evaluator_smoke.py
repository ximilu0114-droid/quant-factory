from scripts.locked_strategy_evaluator_smoke import run_smoke


def test_locked_strategy_evaluator_smoke_runs_fixed_entry_and_remains_blocked() -> None:
    report = run_smoke()

    assert report["status"] == "ENGINEERING_VALID"
    assert report["research_ready"] is False
    assert report["outcome_status"] == "BLOCKED"
    assert report["fixed_strategy_entry_exercised"] is True
    assert report["one_time_retry_blocked"] is True
    assert report["n_days"] == 4.0
    assert "data_quality_not_research_ready" in report["research_blockers"]
    assert "fixed_universe_historical_availability_unverified" in report["research_blockers"]
    assert "benchmark_not_provided" in report["research_blockers"]
