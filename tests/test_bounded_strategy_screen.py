"""Unresolved source facts must stop the actual entry point before AI or trials."""

import json
from types import SimpleNamespace

import pytest

from scripts import bounded_strategy_screen as screen
from src.data_layer.corporate_action_readiness import CorporateActionReadinessError


def test_authored_catalogue_is_finite_immutable_and_has_no_generation_bypass():
    from src.strategy_factory.authored import authored_catalogue
    from tests.test_strategy_artifact_adapter import _artifact

    artifact = _artifact("expr", "$close", lookback=1)
    plan = {"authored_artifacts": [artifact.to_dict()], "budget": {"max_candidates": 1}}
    assert authored_catalogue(plan)[0].artifact_hash == artifact.artifact_hash
    for changes in (
        {"generation_prompts": ["generate another"]},
        {"frozen_failed_screen": "another-run"},
        {"budget": {"max_candidates": 0}},
        {"budget": {"max_candidates": True}},
        {"authored_artifacts": []},
        {
            "authored_artifacts": [artifact.to_dict(), artifact.to_dict()],
            "budget": {"max_candidates": 2},
        },
    ):
        with pytest.raises(ValueError):
            authored_catalogue({**plan, **changes})


def test_source_preflight_blocks_before_generation_benchmark_or_trial_claim(tmp_path, monkeypatch):
    plan = {
        "train_start": "2024-01-02",
        "valid_end": "2024-12-31",
        "history_start": "2023-01-02",
        "snapshot_id": "synthetic-test-only",
        "benchmark_index": "000300.SH",
        "data_audit_ledger": "synthetic-unused.sqlite3",
    }
    source_plan = tmp_path / "input.json"
    source_plan.write_text(json.dumps(plan))
    output = tmp_path / "output"
    monkeypatch.setattr(
        screen.sys, "argv", ["screen", "--plan", str(source_plan), "--output-root", str(output)]
    )
    monkeypatch.setattr(screen, "authorize_run", lambda **_: object())
    monkeypatch.setattr(screen, "logger", SimpleNamespace(remove=lambda: None))
    monkeypatch.setattr(screen, "open_runtime_dev_session", lambda *_, **__: object())
    monkeypatch.setattr(
        screen,
        "load_point_in_time_index_universe",
        lambda *args: SimpleNamespace(members_between=lambda *args: {"AAA"}),
    )

    class Incomplete:
        def to_dict(self):
            return {"complete_dev_schedule": False, "evidence": "synthetic unresolved event"}

        def require_complete_instructions(self):
            raise CorporateActionReadinessError("synthetic unresolved source event")

    def preflight(*args, **kwargs):
        assert kwargs["cash_policy"] == "UNRESOLVED"
        assert kwargs["reviewed_references"] == kwargs["reviewed_corrections"] == ()
        return Incomplete()

    def forbidden(*args, **kwargs):
        raise AssertionError("source preflight must finish before AI, market scoring, or claims")

    monkeypatch.setattr(screen, "prepare_dev_corporate_actions", preflight)
    for name in ("create_client", "load_sealed_benchmark_series", "run_bounded_optimization"):
        monkeypatch.setattr(screen, name, forbidden)
    assert screen.main() == 2
    assert json.loads((output / "corporate-action-preflight.json").read_text())["evidence"]
    result = json.loads((output / "result.json").read_text())
    assert result["reason"] == "[BLOCKED] synthetic unresolved source event"
    assert result["research_ready"] is result["promotion_allowed"] is False


@pytest.mark.parametrize("broken_text", [True, False])
def test_failure_detail_keeps_original_error_when_formatting_or_disk_fails(
    tmp_path, monkeypatch, broken_text
):
    class BrokenError(RuntimeError):
        def __str__(self):
            raise RuntimeError("broken text formatter")

    original = BrokenError() if broken_text else RuntimeError("original runner error")

    def disk_failure(*args, **kwargs):
        raise OSError("full disk")

    monkeypatch.setattr(screen, "_safe_json", disk_failure)
    with pytest.raises(type(original)) as captured:
        try:
            raise original
        except BaseException as error:
            screen._record_stage_failure(
                error,
                output=tmp_path / "failure.json",
                candidate_id="synthetic",
                stage="validation",
            )
            raise
    assert captured.value is original
    assert original.evaluation_stage == "validation"
