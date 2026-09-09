"""Simple UI orchestration: bounded trials, training feedback, real append-only records."""

from __future__ import annotations

import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from cli.studio_data import commands
from src.backtest.core_contract import CORE_EXECUTION_CONTRACT
from src.data_access import AccessPurpose, DataPlane, RunDataContext
from src.experiments import ExperimentRegistry
from src.web import jobs
from src.web.contracts import StudioRequest
from src.web.services import studio


@pytest.mark.parametrize(
    "payload",
    [
        {"rounds": -1},
        {"rounds": 51},
        {"rounds": True},
        {"rounds": 1.5},
        {"audit_path": "/tmp/arbitrary"},
        {"source_job_id": "../bad"},
        {"run_mode": "research"},
        {"optimization_mode": "change_execution_costs"},
    ],
)
def test_compact_request_cannot_override_execution_or_budget(payload):
    with pytest.raises(ValidationError):
        StudioRequest(**payload)


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    context = RunDataContext(
        run_id="studio-test",
        actor="test",
        protocol_hash="a" * 64,
        snapshot_id="test-dev",
        plane=DataPlane.DEV,
        purpose=AccessPurpose.DEMO,
    )
    session = SimpleNamespace(context=context, to_manifest_dict=lambda: {"manifest_hash": "a" * 64})
    monkeypatch.setattr(studio, "open_runtime_dev_session", lambda *a, **k: session)
    monkeypatch.setattr(studio, "authorize_run", lambda **k: object())
    monkeypatch.setattr(studio, "_prepare_actions", lambda *args: object())
    monkeypatch.setattr(studio, "EXPERIMENT_REGISTRY_PATH", tmp_path / "experiments.sqlite3")
    monkeypatch.setattr(
        studio.backtest, "resolve_run_universe", lambda **k: (["000001.SZ"], "pit", object())
    )
    monkeypatch.setattr(studio, "instantiate_strategy_artifact", lambda artifact: artifact)
    monkeypatch.setattr(
        studio,
        "analyze_training",
        lambda *a, **k: {
            "diagnosis": "training evidence",
            "counterargument": "may overfit",
            "proposed_change": "simple numeric revision",
        },
    )
    artifacts = {}
    prompts = []
    calls = []

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        number = len(prompts)
        artifact = SimpleNamespace(
            artifact_hash=f"{number:064x}",
            code=f"strategy_{number}",
            to_dict=lambda: {"code": f"strategy_{number}"},
        )
        artifacts[artifact.artifact_hash] = artifact
        return SimpleNamespace(artifact=artifact, validation=SimpleNamespace(ok=True))

    async def replay(artifact, pool, start, end, *args, **kwargs):
        calls.append((artifact.artifact_hash, start, end))
        score = {1: 0.1, 2: 0.2, 3: 0.15}[int(artifact.artifact_hash, 16)]
        if start == "2025-10-02":
            score = -0.987654321
        return {
            "metrics": {"total_return": score, "max_drawdown": -0.1, "sharpe": float("nan")},
            "run_id": str(len(calls)),
        }

    monkeypatch.setattr(studio, "generate_strategy", generate)
    monkeypatch.setattr(studio, "_load_generated_artifact", artifacts.__getitem__)
    monkeypatch.setattr(studio.backtest, "_run_strategy_backtest", replay)
    plan = {
        "idea": "simple trend",
        "rounds": 2,
        "source_job_id": None,
        "source_artifact_hash": None,
        "backend": "mock",
        "scenario": {
            "start": "2025-01-01",
            "train_end": "2025-10-01",
            "validation_start": "2025-10-02",
            "end": "2025-12-31",
            "cash": 1_000_000,
            "data_snapshot": "test-dev",
            "manifest_hash": "a" * 64,
            "audit_path": str(tmp_path / "data.sqlite3"),
            "index_universe": "000300.SH",
            "execution_contract_hash": CORE_EXECUTION_CONTRACT.contract_hash,
        },
    }
    return plan, prompts, calls


def test_fixed_rounds_never_feed_validation_back_or_choose_runner_up(pipeline):
    plan, prompts, calls = pipeline
    result = asyncio.run(studio.run(jobs.Job(job_id="b" * 64, name="studio"), plan=plan))
    assert len(prompts) == 3
    assert len(calls) == 4
    assert all(end == plan["scenario"]["train_end"] for _, _, end in calls[:-1])
    assert result["artifact_hash"] == f"{2:064x}"
    assert result["validation"]["metrics"]["total_return"] == -0.987654321
    assert all("987654321" not in prompt for prompt in prompts)
    assert "strategy_2" in prompts[2]
    assert result["research_ready"] is False
    registry = ExperimentRegistry(studio.EXPERIMENT_REGISTRY_PATH, read_only=True)
    events = registry.attempts(result["family_id"])
    assert len([e for e in events if e.stage == "candidate.started"]) == 3
    assert [e.stage for e in events][-2:] == ["selection", "validation"]
    assert result["backtest"]["metrics"]["sharpe"] is None


def test_failed_generation_consumes_round_and_is_retained(pipeline, monkeypatch):
    plan, prompts, _calls = pipeline
    generate = studio.generate_strategy

    def fail_middle(prompt, **kwargs):
        if len(prompts) == 1:
            prompts.append(prompt)
            raise ValueError("provider unavailable")
        return generate(prompt, **kwargs)

    monkeypatch.setattr(studio, "generate_strategy", fail_middle)
    result = asyncio.run(studio.run(jobs.Job(job_id="b" * 64, name="studio"), plan=plan))
    assert len(prompts) == 3
    assert result["rounds"][1]["status"] == "failed"
    assert len(result["rounds"]) == 3
    events = ExperimentRegistry(studio.EXPERIMENT_REGISTRY_PATH).attempts(result["family_id"])
    assert any(e.stage == "result" and e.status.value == "error" for e in events)


def test_initial_backtest_does_not_read_validation(pipeline):
    plan, prompts, calls = pipeline
    plan["rounds"] = 0
    result = asyncio.run(studio.run(jobs.Job(job_id="b" * 64, name="studio"), plan=plan))
    assert len(prompts) == len(calls) == 1
    assert result["validation"] is None
    assert result["optimization_completed"] is False


def test_replays_use_full_frozen_universe_for_the_complete_action_schedule(pipeline, monkeypatch):
    plan, _prompts, _calls = pipeline
    requested = []

    def resolve(**kwargs):
        requested.append((kwargs["start"], kwargs["end"]))
        return ["000001.SZ"], "pit", object()

    monkeypatch.setattr(studio.backtest, "resolve_run_universe", resolve)
    asyncio.run(studio.run(jobs.Job(job_id="b" * 64, name="studio"), plan=plan))
    assert requested == [(plan["scenario"]["start"], plan["scenario"]["end"])] * 4


@pytest.mark.parametrize("start", ["2024-01-01", "2024-01-02"])
def test_explicit_actions_reach_shared_runner_and_fresh_account(monkeypatch, start):
    import pandas as pd

    from src.backtest import file_exchange
    from src.backtest import runner as runner_module
    from src.web.services import backtest

    captured = {}

    class ReachedRunner(Exception):
        pass

    class Runner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self):
            raise ReachedRunner

    prepared = SimpleNamespace(
        require_complete_instructions=lambda: (),
        revisions=(),
        suspended_references=(),
        to_dict=lambda: {"schedule_hash": "a" * 64},
    )
    monkeypatch.setattr(backtest, "require_dev_data_session", lambda *a, **k: object())
    quote = pd.DataFrame(
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-02"), "000001.SZ")], names=["datetime", "instrument"]
        )
    )
    monkeypatch.setattr(
        file_exchange, "FileFeatureExchange", lambda **k: SimpleNamespace(quote_df=quote)
    )
    monkeypatch.setattr(runner_module, "DailyBacktestRunner", Runner)
    with pytest.raises(ReachedRunner):
        asyncio.run(
            backtest._run_strategy_backtest(
                object(),
                ["000001.SZ"],
                start,
                "2024-12-31",
                1_000_000,
                0.001,
                prepared_corporate_actions=prepared,
            )
        )
    assert captured["corporate_action_mode"] == "explicit"
    assert captured["explicit_corporate_actions"] == ()
    assert captured["explicit_account_initialization"].corporate_action_schedule_hash == "a" * 64
    assert captured["explicit_account_initialization"].account_start == pd.Timestamp("2024-01-02")
    assert captured["start_date"] == "2024-01-02"


def test_retry_failed_validation_preserves_winner_without_any_ai_calls(pipeline, monkeypatch):
    plan, prompts, calls = pipeline
    replay = studio.backtest._run_strategy_backtest

    async def failed_check(artifact, pool, start, end, *args, **kwargs):
        if start == plan["scenario"]["validation_start"]:
            raise ValueError("temporary replay failure")
        return await replay(artifact, pool, start, end, *args, **kwargs)

    monkeypatch.setattr(studio.backtest, "_run_strategy_backtest", failed_check)
    original = asyncio.run(studio.run(jobs.Job(job_id="b" * 64, name="studio"), plan=plan))
    monkeypatch.setattr(
        jobs, "get_job_history", lambda _: {"job": {"status": "done", "result": original}}
    )
    retry_plan = studio.prepare_validation_retry("b" * 64)
    monkeypatch.setattr(studio.backtest, "_run_strategy_backtest", replay)
    result = asyncio.run(studio.run(jobs.Job(job_id="c" * 64, name="studio"), plan=retry_plan))
    assert len(prompts) == 3
    assert len(calls) == 4
    assert result["artifact_hash"] == original["artifact_hash"]
    assert result["rounds"] == original["rounds"]
    assert result["validation"] is not None
    assert result["validation_error"] is None
    monkeypatch.setattr(
        jobs, "get_job_history", lambda _: {"job": {"status": "done", "result": result}}
    )
    with pytest.raises(ValueError, match="已产生"):
        studio.prepare_validation_retry("c" * 64)


def test_stop_prevents_next_generation_and_validation(pipeline):
    plan, prompts, calls = pipeline
    job = jobs.Job(job_id="b" * 64, name="studio")
    job.cancel_event.set()
    with pytest.raises(jobs.JobCancellationConfirmed):
        asyncio.run(studio.run(job, plan=plan))
    assert prompts == calls == []


def test_completed_optimization_continues_without_observed_validation(pipeline, monkeypatch):
    plan, prompts, calls = pipeline
    source = asyncio.run(studio.run(jobs.Job(job_id="a" * 64, name="studio"), plan=plan))
    monkeypatch.setattr(studio, "_scenario", lambda start, end: dict(source["scenario"]))
    monkeypatch.setattr(studio, "_backend", lambda: "mock")
    monkeypatch.setattr(
        jobs,
        "get_job_history",
        lambda _: {
            "job": {
                "status": "done",
                "result": source,
            }
        },
    )
    continuation = studio.prepare("", 1, "a" * 64)
    assert continuation["validation_disabled"] is True
    prompts.clear()
    calls.clear()
    result = asyncio.run(studio.run(jobs.Job(job_id="b" * 64, name="studio"), plan=continuation))
    assert result["validation"] is None
    assert all(end == plan["scenario"]["train_end"] for _, _, end in calls)
    assert all("987654321" not in prompt for prompt in prompts)


def test_round_analysis_and_monotone_progress_survive_reload(pipeline):
    from src.web.services import studio_activity

    plan, prompts, _ = pipeline
    job = jobs.Job(job_id="d" * 64, name="studio")
    result = asyncio.run(studio.run(job, plan=plan))
    assert result["rounds"][1]["analysis"]["counterargument"] == "may overfit"
    assert "simple numeric revision" in prompts[1]
    events = studio_activity.read(job.job_id)
    values = [event["current"] / event["total"] for event in events]
    assert values == sorted(values)
    assert values[0] == 0 and values[-1] == 1
    assert any("反方检验" in event["label"] for event in events)


def test_old_source_cannot_reopen_same_displayed_validation(pipeline, monkeypatch):
    plan, _, _ = pipeline
    monkeypatch.setattr(
        jobs, "list_jobs", lambda: [{"job_id": "a" * 64, "name": "studio", "status": "done"}]
    )
    monkeypatch.setattr(
        jobs,
        "get_job_history",
        lambda _: {
            "job": {
                "result": {
                    "scenario": plan["scenario"],
                    "validation": {"metrics": {"total_return": 0.1}},
                }
            }
        },
    )
    assert studio._validation_exposed(plan["scenario"])
    # Re-downloading the same dates cannot make observed market outcomes unseen.
    assert studio._validation_exposed({**plan["scenario"], "manifest_hash": "f" * 64})


def test_analysis_failure_consumes_round_without_generating_revision(pipeline, monkeypatch):
    plan, prompts, calls = pipeline

    def fail(*args, **kwargs):
        raise ValueError("analysis service unavailable")

    monkeypatch.setattr(studio, "analyze_training", fail)
    result = asyncio.run(studio.run(jobs.Job(job_id="a" * 64, name="studio"), plan=plan))
    assert len(prompts) == 1
    assert [row["status"] for row in result["rounds"]] == ["completed", "failed", "failed"]
    assert len(calls) == 2  # Baseline and fixed winner's final replay only.


def test_refresh_discovers_historical_members_before_publication():
    discover, publish = commands("studio-test", date(2026, 9, 7))
    assert "discover-index-pool" in discover
    assert "--index-discovery" in publish
    assert (
        discover[discover.index("--output") + 1] == publish[publish.index("--index-discovery") + 1]
    )
    assert publish[publish.index("--tables") + 1].split(",") == [
        "stock_basic",
        "trade_cal",
        "daily",
        "adj_factor",
        "daily_basic",
        "stk_limit",
        "suspend_d",
        "dividend",
        "index_daily",
        "index_weight",
    ]
    assert "--run-mode" in publish and "demo" in publish
