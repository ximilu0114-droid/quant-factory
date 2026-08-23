from __future__ import annotations

from src.backtest.m2_gate import REQUIRED_M2_SCENARIOS
from src.backtest.m2_gold import run_m2_gold_scenarios


def test_real_gold_scenario_matrix_is_complete_and_deterministic() -> None:
    first = run_m2_gold_scenarios()
    second = run_m2_gold_scenarios()

    assert first.status == "ENGINEERING_VALID"
    assert first.research_ready is False
    assert tuple(item.scenario_id for item in first.scenario_evidence) == tuple(
        sorted(REQUIRED_M2_SCENARIOS)
    )
    assert first.runner_source_hash == second.runner_source_hash
    assert first.report_hash == second.report_hash
    assert first.scenario_evidence == second.scenario_evidence
