"""M7 may start only from a complete authenticated M6 artifact family."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.backtest.costs import CostConfig
from src.evaluation.evidence import seal_evidence_bundle
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.optimization.m6 import build_artifact_candidates
from src.optimization.orchestrator import (
    freeze_optimization_candidate,
    optimization_result_from_dict,
)
from src.strategy_factory.artifact import build_strategy_artifact
from src.web.services import m7
from src.web.services import reports as reports_svc


def _artifact(period: int):
    response = json.dumps(
        {
            "schema_version": 1,
            "form": "func",
            "code": f"def factor_func(df):\n    return df['$close'].pct_change(periods={period})",
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": period,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 1,
                "max_holding_sessions": None,
                "selection_count": 1,
                "parameter_constraints": {},
            },
        }
    )
    return build_strategy_artifact(
        response,
        expected_form="func",
        backend="minimax",
        model="MiniMax-M3",
        prompt=f"period={period}",
        selection_limit=1,
    )


def test_campaign_result_cannot_enter_single_family_web_handoff(tmp_path, monkeypatch):
    run_id, _, _ = _sealed_m6(tmp_path, monkeypatch)
    original = m7._verified_json

    def load(bundle, name):
        result = original(bundle, name)
        if name == "optimization_result.json":
            result["campaign_identity"] = {"campaign_id": "bound-campaign"}
        return result

    monkeypatch.setattr(m7, "_verified_json", load)
    with pytest.raises(m7.M7HandoffError, match="完整历史入口"):
        m7.load_m6_handoff(run_id)


def _sealed_m6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, scored_rejection: bool = False
) -> tuple[str, Path, str]:
    root = tmp_path / "m6"
    run_id = "20260829T100000000000_abcdef123456"
    run = root / run_id
    run.mkdir(parents=True)
    artifacts = [_artifact(1), _artifact(2)]
    candidates = build_artifact_candidates(artifacts)
    candidate_ids = [item.candidate.candidate_id for item in candidates]
    family_id = "c" * 64
    result_hash = "d" * 64
    result = {
        "schema_version": "quantfactory.bounded-optimization-result.v1",
        "family_id": family_id,
        "status": "candidate_recommended",
        "recommended_candidate_id": candidate_ids[0],
        "ranked_candidate_ids": candidate_ids,
        "outcomes": [
            {
                "candidate_id": candidate_id,
                "attempt_number": index,
                "status": "success",
                "train_metrics": {"sharpe": 0.5},
                "validation_metrics": {"sharpe": 0.4},
                "objective_value": 0.4,
                "failed_constraints": [],
                "reason_code": None,
            }
            for index, candidate_id in enumerate(candidate_ids)
        ],
        "stopped_reason": "candidate_budget_exhausted",
        "result_hash": result_hash,
        "data_snapshot": {"snapshot_id": "sealed-dev", "manifest_hash": "a" * 64},
        "run_contract": {
            "train_window": {"start": "2024-01-02", "end": "2024-06-28"},
            "validation_window": {"start": "2024-07-01", "end": "2024-12-31"},
            "cost_config": asdict(CostConfig()),
            "benchmark": {"index_code": "000300.SH"},
            "strategy_family": {"candidate_ids": sorted(candidate_ids)},
            "seed": 7,
        },
    }
    if scored_rejection:
        result["outcomes"][-1]["status"] = "rejected"
        result["outcomes"][-1]["reason_code"] = "hard_constraint_failed"
        result["ranked_candidate_ids"] = candidate_ids[:1]
    registry_path = tmp_path / "registry.sqlite3"
    registry = ExperimentRegistry(registry_path)
    context = {"run_id": "m6-authorization"}
    family = registry.register_family(
        context=context,
        experiment_type="bounded_parameter_code_optimization",
        definition={
            "candidates": [item.candidate.to_dict() for item in candidates],
            "data_snapshot": result["data_snapshot"],
            "run_contract": result["run_contract"],
            "objective": {"metric": "sharpe", "direction": "maximize"},
        },
    )
    family_id = family.family_id
    result["family_id"] = family_id
    result_hash = hashlib.sha256(
        json.dumps(
            {key: value for key, value in result.items() if key != "result_hash"},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    result["result_hash"] = result_hash
    for outcome in result["outcomes"]:
        registry.claim_attempt(
            context=context,
            family_id=family_id,
            attempt_number=outcome["attempt_number"],
            stage="candidate",
            payload={"candidate_id": outcome["candidate_id"]},
        )
        registry.record_attempt(
            context=context,
            family_id=family_id,
            attempt_number=outcome["attempt_number"],
            stage="candidate",
            status=ExperimentStatus(outcome["status"]),
            payload=outcome,
        )
    for rank, candidate_id in enumerate(result["ranked_candidate_ids"], start=1):
        registry.record_attempt(
            context=context,
            family_id=family_id,
            attempt_number=candidate_ids.index(candidate_id),
            stage="selection",
            status=ExperimentStatus.ACCEPTED if rank == 1 else ExperimentStatus.REJECTED,
            payload={
                "candidate_id": candidate_id,
                "rank": rank,
                "objective": {"metric": "sharpe", "direction": "maximize"},
                "objective_value": 0.4,
            },
        )
    monkeypatch.setattr(m7.optimize_svc, "EXPERIMENT_REGISTRY_PATH", registry_path)
    catalog = {
        item.candidate.candidate_id: {
            "artifact_hash": artifact.artifact_hash,
            "display_name": f"candidate-{index}",
            "form": artifact.form,
            "model": artifact.model,
            "parameters": {},
        }
        for index, (item, artifact) in enumerate(zip(candidates, artifacts, strict=True))
    }
    run_manifest = {
        "schema_version": "quantfactory.web-m6-run.v1",
        "run_id": "m6-authorization",
        "data_snapshot": {
            "snapshot_id": "sealed-dev",
            "manifest_hash": "a" * 64,
        },
        "execution_policy": {
            "signal_price": "adjusted",
            "corporate_actions": "strict",
            "unknown_st_policy": "block",
            "max_stale_mark_sessions": 20,
            "init_cash": 1_000_000.0,
            "warmup_days": 365,
        },
        "universe": {
            "mode": "static_pool",
            "source": "named:owner_pool",
            "member_count": 2,
            "members_hash": hashlib.sha256(
                json.dumps(
                    ["000001.SZ", "600000.SH"],
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
        },
    }
    traces = {
        "schema_version": "quantfactory.web-m6-curves.v1",
        "family_id": family_id,
        "result_hash": result_hash,
        "candidate_ids": sorted(candidate_ids),
        "traces": {
            candidate_id: {
                "train": {
                    "dates": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"],
                    "portfolio_nav": [1.0, 1.01, 1.0, 1.02, 1.03],
                    "benchmark_nav": [1.0, 1.0, 1.01, 1.01, 1.02],
                },
                "validation": {
                    "dates": ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04", "2024-07-05"],
                    "portfolio_nav": [1.0, 1.01, 1.02, 1.01, 1.04],
                    "benchmark_nav": [1.0, 1.0, 1.01, 1.0, 1.02],
                },
            }
            for candidate_id in candidate_ids
        },
    }
    for name, payload in (
        ("optimization_result.json", result),
        ("candidate_manifest.json", catalog),
        ("candidate_traces.json", traces),
    ):
        (run / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    trace_path = run / "candidate_traces.json"
    run_manifest["curve_evidence"] = {
        "path": "candidate_traces.json",
        "content_hash": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
    }
    (run / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run / "report.html").write_text("<html>M6</html>", encoding="utf-8")
    seal_evidence_bundle(
        run,
        run_id="m6-authorization",
        credibility="EXPERIMENTAL",
        run_config={"operation": "web_m6_bounded_artifact_optimization"},
        data_snapshot={"snapshot_id": "sealed-dev", "manifest_hash": "a" * 64},
        strategy={"candidate_ids": sorted(candidate_ids)},
        environment={"python": "test"},
        metrics={},
        blockers=("locked_oos_promotion_forbidden",),
    )
    by_hash = {artifact.artifact_hash: artifact for artifact in artifacts}
    monkeypatch.setattr(m7, "_M6_ROOT", root)
    monkeypatch.setattr(
        m7.optimize_svc,
        "_load_generated_artifact",
        lambda artifact_hash: by_hash[artifact_hash],
    )
    return run_id, run, candidate_ids[0]


def test_m7_handoff_rebuilds_exact_family_without_locked_capability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id, _run, recommended = _sealed_m6(tmp_path, monkeypatch)

    handoff = m7.load_m6_handoff(run_id)
    public = handoff.public_dict()

    assert handoff.recommended_candidate_id == recommended
    assert len(handoff.candidates) == 2
    assert public["locked_oos_access"] == "NOT_INJECTED"
    assert public["threshold_policy"] == "OWNER_MUST_SUPPLY_ALL"
    assert public["baseline_aum"] == 1_000_000.0
    assert public["active_return_observations"] == 4
    assert public["scenario"] == {
        "run_mode": "demo",
        "data_snapshot": "sealed-dev",
        "start": "2024-07-01",
        "end": "2024-12-31",
    }
    assert reports_svc._m6_evidence_compatibility(_run)[0] is True


def test_m7_handoff_rejects_tampered_or_incomplete_m6(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id, run, _recommended = _sealed_m6(tmp_path, monkeypatch)
    (run / "candidate_manifest.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(m7.M7HandoffError, match="evidence bundle 校验失败"):
        m7.load_m6_handoff(run_id)


def test_m7_handoff_requires_authenticated_family_registry(tmp_path, monkeypatch) -> None:
    run_id, _run, _recommended = _sealed_m6(tmp_path, monkeypatch)
    monkeypatch.setattr(m7.optimize_svc, "EXPERIMENT_REGISTRY_PATH", tmp_path / "missing.sqlite3")
    with pytest.raises(m7.M7HandoffError, match="家族账本"):
        m7.load_m6_handoff(run_id)


def test_m7_counts_scored_candidates_rejected_by_hard_constraints(tmp_path, monkeypatch) -> None:
    run_id, _run, _recommended = _sealed_m6(tmp_path, monkeypatch, scored_rejection=True)
    handoff = m7.load_m6_handoff(run_id)
    assert len(handoff.candidates) == 2
    assert len(handoff.result["ranked_candidate_ids"]) == 1


def test_m7_preserves_verified_human_freeze_and_rejects_stale_handoff(
    tmp_path, monkeypatch
) -> None:
    run_id, run, recommended = _sealed_m6(tmp_path, monkeypatch)
    handoff = m7.load_m6_handoff(run_id)
    result = optimization_result_from_dict(
        json.loads((run / "optimization_result.json").read_text())
    )
    freeze_optimization_candidate(
        result,
        candidate_id=recommended,
        approved_by="owner",
        approval_reference="explicit test approval",
        experiment_registry=ExperimentRegistry(m7.optimize_svc.EXPERIMENT_REGISTRY_PATH),
        experiment_context={"run_id": "m6-authorization"},
    )
    refreshed = m7.load_m6_handoff(run_id)
    assert refreshed.recommended_candidate_id == recommended
    assert refreshed.family_history_hash != handoff.family_history_hash
    with pytest.raises(m7.M7HandoffError, match="执行前已变化"):
        asyncio.run(
            m7.run(job=None, handoff=handoff, settings={}, data_session=None, authorization=None)
        )


@pytest.mark.parametrize("terminal", [None, ExperimentStatus.ERROR, ExperimentStatus.SUCCESS])
def test_m7_handoff_cannot_hide_other_runs_or_interrupted_trials(
    tmp_path, monkeypatch, terminal
) -> None:
    run_id, run, recommended = _sealed_m6(tmp_path, monkeypatch)
    result = json.loads((run / "optimization_result.json").read_text())
    registry = ExperimentRegistry(m7.optimize_svc.EXPERIMENT_REGISTRY_PATH)
    registry.claim_attempt(
        context={"run_id": "another-development-run"},
        family_id=result["family_id"],
        attempt_number=0,
        stage="candidate",
        payload={"candidate_id": recommended},
    )
    if terminal is not None:
        registry.record_attempt(
            context={"run_id": "another-development-run"},
            family_id=result["family_id"],
            attempt_number=0,
            stage="candidate",
            status=terminal,
            payload={"candidate_id": recommended},
        )
    with pytest.raises(m7.M7HandoffError, match="家族.*未解释|完整家族"):
        m7.load_m6_handoff(run_id)
    assert reports_svc._m6_evidence_compatibility(run)[0] is False


def test_m7_cannot_seal_statistics_if_family_changes_during_replay(tmp_path, monkeypatch) -> None:
    run_id, _run, recommended = _sealed_m6(tmp_path, monkeypatch)
    handoff = m7.load_m6_handoff(run_id)
    session = SimpleNamespace(context=SimpleNamespace(snapshot_id="sealed-dev"))
    monkeypatch.setattr(m7, "require_dev_data_session", lambda *args, **kwargs: session)
    from src.web.services import backtest as backtest_svc

    monkeypatch.setattr(
        backtest_svc,
        "resolve_run_universe",
        lambda **kwargs: (["000001.SZ"], "named:owner_pool", None),
    )
    monkeypatch.setattr(
        m7.optimize_svc, "universe_manifest", lambda *args: dict(handoff.run_manifest["universe"])
    )
    monkeypatch.setattr(m7, "BacktestContext", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(
        m7,
        "load_sealed_benchmark_series",
        lambda *args: SimpleNamespace(optimization_identity=lambda: {"index_code": "000300.SH"}),
    )
    monkeypatch.setattr(m7, "M7ReplayPolicy", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(m7, "_M7_ROOT", tmp_path / "must-not-be-published")

    def replay(**kwargs):
        ExperimentRegistry(m7.optimize_svc.EXPERIMENT_REGISTRY_PATH).claim_attempt(
            context={"run_id": "concurrent-development"},
            family_id=str(handoff.result["family_id"]),
            attempt_number=0,
            stage="candidate",
            payload={"candidate_id": recommended},
        )
        return {}

    monkeypatch.setattr(m7, "run_m7_artifact_replay", replay)
    settings = {
        "capacity_aums": [1_000_000],
        "participation_rates": [0.1],
        "minimum_fill_ratio": 0.5,
        "maximum_capacity_return_degradation": 0.1,
        "cost_stress_multiplier": 2.0,
        "maximum_perturbation_return_degradation": 0.1,
        "maximum_allowed_improvement": 0.1,
        "n_resamples": 100,
        "expected_block_length": 2.0,
        "confidence_level": 0.95,
        "trading_days_per_year": 244,
        "seed": 7,
        "pbo_blocks": 4,
        "pbo_selection_metric": "sharpe",
        "pbo_max_combinations": 100,
        "maximum_family_reality_check_p_value": 0.05,
        "maximum_pbo_probability": 0.5,
        "minimum_deflated_sharpe_probability": 0.95,
        "max_total_replays": 100,
    }
    with pytest.raises(m7.M7HandoffError, match="家族.*未解释|完整家族"):
        asyncio.run(
            m7.run(
                job=SimpleNamespace(send_log=AsyncMock(), send_progress=AsyncMock()),
                handoff=handoff,
                settings=settings,
                data_session=session,
                authorization=None,
            )
        )
    assert not m7._M7_ROOT.exists()
