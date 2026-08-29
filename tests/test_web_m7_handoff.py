"""M7 may start only from a complete authenticated M6 artifact family."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from src.backtest.costs import CostConfig
from src.evaluation.evidence import seal_evidence_bundle
from src.optimization.m6 import build_artifact_candidates
from src.strategy_factory.artifact import build_strategy_artifact
from src.web.services import m7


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


def _sealed_m6(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path, str]:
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
                "status": "success",
                "train_metrics": {"sharpe": 0.5},
                "validation_metrics": {"sharpe": 0.4},
            }
            for candidate_id in candidate_ids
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


def test_m7_handoff_rejects_tampered_or_incomplete_m6(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id, run, _recommended = _sealed_m6(tmp_path, monkeypatch)
    (run / "candidate_manifest.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(m7.M7HandoffError, match="evidence bundle 校验失败"):
        m7.load_m6_handoff(run_id)
