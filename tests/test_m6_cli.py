from __future__ import annotations

import json
from argparse import Namespace

import pytest

from cli import optimize
from src.research_protocol import RunAuthorization


def _authorization() -> RunAuthorization:
    return RunAuthorization(
        run_id="m6-cli",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash="",
        purpose="optimize",
        mode="demo",
        locked_oos_start=None,
        protocol_provenance_hash="a" * 64,
    )


def _args(**overrides) -> Namespace:
    values = {
        "run_mode": "demo",
        "protocol": None,
        "start": "2025-01-02",
        "end": "2025-12-31",
        "pool": None,
        "index_universe": None,
        "data_snapshot": None,
        "grid_json": None,
        "artifact": [],
        "freeze_recommended": False,
        "approved_by": None,
        "approval_reference": None,
    }
    values.update(overrides)
    return Namespace(**values)


def test_orchestrate_requires_sealed_snapshot_before_context_or_candidate_io(
    monkeypatch,
) -> None:
    monkeypatch.setattr(optimize, "preflight", lambda *_args, **_kwargs: _authorization())
    monkeypatch.setattr(
        optimize,
        "_build_context",
        lambda *_args, **_kwargs: pytest.fail("context must not be built"),
    )

    with pytest.raises(SystemExit, match="data-snapshot"):
        optimize.cmd_orchestrate(_args(grid_json="must-not-read.json"))


def test_orchestrate_rejects_incomplete_freeze_approval_before_context(
    monkeypatch,
) -> None:
    monkeypatch.setattr(optimize, "preflight", lambda *_args, **_kwargs: _authorization())
    monkeypatch.setattr(
        optimize,
        "_build_context",
        lambda *_args, **_kwargs: pytest.fail("context must not be built"),
    )

    with pytest.raises(SystemExit, match="approved-by"):
        optimize.cmd_orchestrate(
            _args(
                data_snapshot="sealed",
                grid_json="must-not-read.json",
                freeze_recommended=True,
            )
        )


def test_m6_semantics_evidence_args_fail_closed_before_context(monkeypatch) -> None:
    monkeypatch.setattr(optimize, "preflight", lambda *_args, **_kwargs: _authorization())
    monkeypatch.setattr(
        optimize,
        "_build_context",
        lambda *_args, **_kwargs: pytest.fail("context must not be built"),
    )

    with pytest.raises(SystemExit, match="必须成对指定"):
        optimize.cmd_orchestrate(
            _args(
                data_snapshot="sealed",
                grid_json="must-not-read.json",
                benchmark_index="000300.SH",
                benchmark_semantics_evidence="evidence-dir",
                benchmark_max_absolute_error=None,
            )
        )


def test_m6_benchmark_resolution_applies_explicit_semantics_evidence(monkeypatch) -> None:
    session = object()
    loaded = object()
    attested = object()
    captured = {}
    monkeypatch.setattr(
        optimize,
        "load_sealed_benchmark_series",
        lambda received_session, code: captured.update(
            session=received_session,
            code=code,
        )
        or loaded,
    )

    def fake_attest(benchmark, *, evidence_dir, max_absolute_error):
        captured.update(
            benchmark=benchmark,
            evidence_dir=evidence_dir,
            max_absolute_error=max_absolute_error,
        )
        return attested

    monkeypatch.setattr(optimize, "attest_benchmark_semantics", fake_attest)
    result = optimize._resolve_optimization_benchmark(
        _args(
            benchmark_index="000300.SH",
            benchmark_semantics_evidence="evidence-dir",
            benchmark_max_absolute_error=0.1,
        ),
        session,
    )

    assert result is attested
    assert captured == {
        "session": session,
        "code": "000300.SH",
        "benchmark": loaded,
        "evidence_dir": "evidence-dir",
        "max_absolute_error": 0.1,
    }


def test_index_universe_unverified_semantics_are_optimization_blockers() -> None:
    universe = type(
        "Universe",
        (),
        {
            "research_blockers": (
                "index_weight_historical_available_at_unverified",
                "index_weight_provider_completeness_unverified",
            )
        },
    )()

    assert optimize._universe_research_blockers(universe) == (
        "index_weight_historical_available_at_unverified",
        "index_weight_provider_completeness_unverified",
    )
    assert optimize._universe_research_blockers(None) == ()


def test_strict_json_rejects_duplicate_keys_and_nonfinite_values(tmp_path) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"x":1,"x":2}', encoding="utf-8")
    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_text('{"x":NaN}', encoding="utf-8")

    with pytest.raises(SystemExit, match="重复 key"):
        optimize._strict_json(duplicate)
    with pytest.raises(SystemExit, match="禁止 NaN"):
        optimize._strict_json(nonfinite)


def test_constraint_and_relation_schema_are_exact(tmp_path) -> None:
    constraints = tmp_path / "constraints.json"
    constraints.write_text(
        json.dumps([{"metric": "drawdown", "operator": ">=", "threshold": -0.2}]),
        encoding="utf-8",
    )
    relations = tmp_path / "relations.json"
    relations.write_text(
        json.dumps([{"left": "short", "operator": "<", "right": "long"}]),
        encoding="utf-8",
    )

    assert optimize._load_m6_constraints(constraints)[0].threshold == -0.2
    assert optimize._load_m6_relations(relations)[0].operator == "<"

    constraints.write_text(json.dumps([{"metric": "x"}]), encoding="utf-8")
    with pytest.raises(SystemExit, match="精确包含"):
        optimize._load_m6_constraints(constraints)
