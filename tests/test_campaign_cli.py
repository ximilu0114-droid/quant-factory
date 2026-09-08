"""Public-document campaign CLI tests using invented signing keys only."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from cli import campaign
from src.experiments.campaign import sign_campaign_document
from src.research_protocol.operator_io import write_operator_json
from tests.test_campaign_optimization import (
    bind_synthetic_physical_window,
    synthetic_campaign_bundle,
)


def _files(tmp_path):
    bundle = synthetic_campaign_bundle(tmp_path)
    authority = write_operator_json(
        tmp_path / "authority.json", bundle["signed_authority"].to_dict()
    )
    policy = write_operator_json(tmp_path / "policy.json", bundle["public_policy"])
    revision = write_operator_json(tmp_path / "revision.json", bundle["signed_revision"].to_dict())
    args = [
        "--ledger",
        bundle["authority"].ledger_path,
        "--authority",
        str(authority),
        "--trust-policy",
        str(policy),
    ]
    return bundle, args, revision


def test_prepare_preserves_explicit_budget_and_never_signs_or_overwrites(tmp_path, capsys):
    bundle, _args, _revision = _files(tmp_path)
    source = write_operator_json(tmp_path / "unsigned.json", bundle["revision"].to_dict())
    target = tmp_path / "prepared.json"
    command = ["prepare", "--document", str(source), "--out", str(target)]
    assert campaign.main(command) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "UNSIGNED"
    prepared = json.loads(target.read_text())
    assert prepared == bundle["revision"].to_dict()
    assert "signature" not in prepared
    assert prepared["campaign"]["total_trial_budget"] == 2
    assert campaign.main(command) == 2


def test_missing_budget_remains_blocked_without_output_file(tmp_path, capsys):
    bundle, _args, _revision = _files(tmp_path)
    payload = bundle["revision"].to_dict()
    payload["campaign"].pop("total_trial_budget")
    source = write_operator_json(tmp_path / "missing-budget.json", payload)
    target = tmp_path / "prepared.json"
    assert campaign.main(["prepare", "--document", str(source), "--out", str(target)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"
    assert not target.exists()


def test_verify_and_status_do_not_mutate_ledger_or_allow_promotion(tmp_path, capsys):
    bundle, args, revision = _files(tmp_path)
    before = hashlib.sha256(bundle["registry"].path.read_bytes()).hexdigest()
    policy_path = args[-1]
    assert (
        campaign.main(["verify", "--signed-document", str(revision), "--trust-policy", policy_path])
        == 0
    )
    verified = json.loads(capsys.readouterr().out)
    assert verified["status"] == "SIGNATURE_VERIFIED"
    assert verified["promotion_allowed"] is False
    assert campaign.main(["status", *args, "--campaign-id", "synthetic-campaign"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["trial_count"] == 0 and status["remaining_trials"] == 2
    assert "campaign_independence_not_certified" in status["promotion_blockers"]
    assert status["promotion_allowed"] is False
    assert hashlib.sha256(bundle["registry"].path.read_bytes()).hexdigest() == before


def test_register_signed_revision_retains_existing_total_budget(tmp_path, capsys):
    bundle, args, _revision = _files(tmp_path)
    document = replace(
        bundle["revision"],
        protocol_hash="d" * 64,
        parent_revision_hash=bundle["revision"].content_hash,
        nonce="second-revision",
    )
    signed = sign_campaign_document(
        document, key_id=bundle["owner_id"], private_key=bundle["owner_key"]
    )
    source = write_operator_json(tmp_path / "second.json", signed.to_dict())
    assert campaign.main(["register", *args, "--signed-revision", str(source)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["revision_hash"] == document.content_hash
    snapshot = bundle["registry"].campaign_snapshot("synthetic-campaign")
    assert len(snapshot.revisions) == 2
    assert snapshot.campaign.total_trial_budget == 2
    assert snapshot.trial_count == 0


def test_register_rejects_wrong_path_or_signature_without_new_ledger(tmp_path, capsys):
    bundle, args, revision = _files(tmp_path)
    wrong_path = tmp_path / "different.sqlite3"
    args[1] = str(wrong_path)
    assert campaign.main(["register", *args, "--signed-revision", str(revision)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"
    assert not wrong_path.exists()
    tampered = bundle["signed_revision"].to_dict()
    tampered["signature"] = "AA=="
    source = write_operator_json(tmp_path / "tampered.json", tampered)
    assert campaign.main(["register", *args, "--signed-revision", str(source)]) == 2
    assert not wrong_path.exists()


@pytest.mark.parametrize("flag", ["--private-key", "--ready", "--reset-budget"])
def test_cli_has_no_private_key_or_budget_reset_escape(flag, capsys):
    assert campaign.main(["status", flag, "do-not-use"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"


def test_m6_cli_seals_campaign_curves_and_inspect_checks_the_complete_history(
    monkeypatch, tmp_path, capsys
):
    from types import SimpleNamespace

    from cli import optimize
    from src.data_layer.benchmark import SealedBenchmarkSeries
    from src.evaluation.evidence import verify_evidence_bundle
    from tests.test_m6_cli import _args, _authorization
    from tests.test_m6_optimization import _benchmark, _context, _func_artifact

    bundle, ledger_args, _revision = _files(tmp_path)
    context = _context(monkeypatch, tmp_path)
    bind_synthetic_physical_window(monkeypatch, context.data_session)
    context.exchange = SimpleNamespace(
        codes=context.pool, quote=SimpleNamespace(get_all_stock=lambda: context.pool)
    )
    benchmark = _benchmark(context)
    original_identity = SealedBenchmarkSeries.optimization_identity
    monkeypatch.setattr(
        SealedBenchmarkSeries,
        "optimization_identity",
        lambda self: {**original_identity(self), "return_basis": "PRICE_INDEX"},
    )
    authority = replace(
        _authorization(),
        run_id=context.data_session.context.run_id,
        protocol_hash=context.data_session.context.protocol_hash,
    )
    monkeypatch.setattr(optimize, "preflight", lambda *_args, **_kwargs: authority)
    monkeypatch.setattr(optimize, "_setup_logger", lambda: None)
    monkeypatch.setattr(optimize, "_build_context", lambda *_args, **_kwargs: context)
    monkeypatch.setattr(optimize, "_resolve_optimization_benchmark", lambda *_args: benchmark)
    out_dir = tmp_path / "sealed-m6"
    out_dir.mkdir()
    monkeypatch.setattr(optimize, "_make_out_dir", lambda *_args: out_dir)
    artifact = _func_artifact()
    artifact_path = write_operator_json(tmp_path / "artifact.json", artifact.to_dict())
    empty_constraints = tmp_path / "empty-constraints.json"
    empty_constraints.write_text("[]\n", encoding="utf-8")

    def synthetic_slice(_strategy, _context, *, start, end, benchmark, trace_sink):
        assert bundle["registry"].campaign_snapshot("synthetic-campaign").trial_count == 1
        trace_sink(
            {
                "schema_version": "quantfactory.m6-curve-trace.v1",
                "start": start,
                "end": end,
                "dates": [start, end],
                "portfolio_nav": [1.0, 1.02],
                "benchmark_nav": [1.0, 1.01],
            }
        )
        return {"score": 1.0}

    monkeypatch.setattr("src.optimization.m6._run_strategy_slice", synthetic_slice)
    args = _args(
        start=context.start,
        end=context.end,
        data_snapshot="sealed-dev",
        artifact=[str(artifact_path)],
        artifact_parameters_json=None,
        signal_price=context.signal_price,
        corporate_actions=context.corporate_actions,
        unknown_st_policy=context.unknown_st_policy,
        max_stale_mark_sessions=context.max_stale_mark_sessions,
        cash=context.init_cash,
        warmup_days=context.warmup_days,
        train_end=context.train_end,
        valid_end=context.valid_end,
        seed=1,
        max_candidates=1,
        max_failures=1,
        max_wallclock_seconds=60.0,
        max_family_size=1,
        early_stop_patience=None,
        constraints_json=str(empty_constraints),
        relations_json=str(empty_constraints),
        objective="score",
        direction="maximize",
        campaign_ledger=ledger_args[1],
        campaign_authority=ledger_args[3],
        campaign_trust_policy=ledger_args[5],
        campaign_revision_hash=bundle["revision"].content_hash,
    )
    optimize.cmd_orchestrate(args)
    capsys.readouterr()
    sealed = verify_evidence_bundle(out_dir)
    assert {
        "run_manifest.json",
        "optimization_result.json",
        "candidate_manifest.json",
        "candidate_traces.json",
    } <= {item.relative_path for item in sealed.artifacts}
    run = json.loads((out_dir / "run_manifest.json").read_text())
    assert run["campaign_identity"]["campaign_id"] == "synthetic-campaign"
    assert run["execution_policy"]["warmup_days"] == context.warmup_days
    assert run["universe"]["members"] == context.pool
    assert (
        run["curve_evidence"]["content_hash"]
        == hashlib.sha256((out_dir / "candidate_traces.json").read_bytes()).hexdigest()
    )
    before = bundle["registry"].campaign_snapshot("synthetic-campaign").history_hash
    assert (
        campaign.main(
            [
                "m7-inspect",
                *ledger_args,
                "--campaign-id",
                "synthetic-campaign",
                "--bundle",
                str(out_dir),
                "--artifact",
                str(artifact_path),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "EVIDENCE_VERIFIED"
    assert bundle["registry"].campaign_snapshot("synthetic-campaign").history_hash == before


@pytest.mark.parametrize("blocked", [False, True])
def test_m7_run_uses_sealed_inputs_and_never_creates_a_report_after_gate_failure(
    monkeypatch, tmp_path, capsys, blocked
):
    from types import SimpleNamespace

    from src.anti_overfit import campaign_replay
    from tests.test_campaign_m7_evidence import _policy

    policy_path = write_operator_json(tmp_path / "m7-policy.json", _policy().to_dict())
    evidence = SimpleNamespace(
        data_snapshot={"authorized_window": {"start": "2024-01-02", "end": "2024-12-31"}}
    )
    registry, artifacts, authorization, context, benchmark = (
        object(),
        (object(),),
        object(),
        object(),
        object(),
    )
    monkeypatch.setattr(
        campaign, "_load_m7_evidence", lambda _args: (registry, artifacts, evidence)
    )
    observed = {}

    def gate(args, purpose, **kwargs):
        observed["gate"] = (args.protocol, purpose.value, kwargs)
        return authorization

    monkeypatch.setattr("cli._research_gate.preflight", gate)

    def loader(**kwargs):
        observed["loader"] = kwargs
        if blocked:
            raise RuntimeError("DATA_ONLY blocks execution")
        return context, benchmark

    monkeypatch.setattr(campaign_replay, "open_campaign_replay_inputs", loader)

    def replay(**kwargs):
        observed["replay"] = kwargs
        return {"report_hash": "d" * 64, "credibility": "EXPERIMENTAL", "promotion_allowed": False}

    monkeypatch.setattr(campaign_replay, "run_campaign_m7_replay", replay)
    output = tmp_path / "report.json"
    args = [
        "m7-run",
        "--ledger",
        "ledger",
        "--authority",
        "authority",
        "--trust-policy",
        "trust",
        "--campaign-id",
        "synthetic-campaign",
        "--bundle",
        "sealed-run",
        "--artifact",
        "artifact",
        "--protocol",
        "explicit-protocol.yaml",
        "--snapshot-store",
        "explicit-store",
        "--data-audit-ledger",
        "original-ledger",
        "--policy",
        str(policy_path),
        "--selected-trial-id",
        "selected-claim-hash",
        "--out",
        str(output),
    ]
    assert campaign.main(args) == (2 if blocked else 0)
    result = json.loads(capsys.readouterr().out)
    assert observed["gate"] == (
        "explicit-protocol.yaml",
        "anti_overfit",
        {"start": "2024-01-02", "end": "2024-12-31", "research_capable": False},
    )
    assert observed["loader"]["evidence"] is evidence
    assert observed["loader"]["authorization"] is authorization
    assert observed["loader"]["snapshot_store_dir"] == "explicit-store"
    assert observed["loader"]["audit_path"] == "original-ledger"
    if blocked:
        assert result["status"] == "BLOCKED" and not output.exists()
        assert "replay" not in observed
    else:
        assert result["status"] == "EXPERIMENTAL"
        assert observed["replay"]["selected_trial_id"] == "selected-claim-hash"
        assert observed["replay"]["context"] is context
        assert observed["replay"]["benchmark"] is benchmark
        assert json.loads(output.read_text())["report_hash"] == "d" * 64
        assert campaign.main(args) == 2


def test_m7_run_requires_every_policy_field_before_loading_evidence(monkeypatch, tmp_path, capsys):
    from tests.test_campaign_m7_evidence import _policy

    incomplete = _policy().to_dict()
    incomplete.pop("max_total_replays")
    policy_path = write_operator_json(tmp_path / "policy.json", incomplete)
    monkeypatch.setattr(
        campaign, "_load_m7_evidence", lambda _args: pytest.fail("missing policy must fail first")
    )
    args = [
        "m7-run",
        "--ledger",
        "ledger",
        "--authority",
        "authority",
        "--trust-policy",
        "trust",
        "--campaign-id",
        "synthetic",
        "--bundle",
        "sealed",
        "--artifact",
        "artifact",
        "--protocol",
        "protocol",
        "--snapshot-store",
        "store",
        "--data-audit-ledger",
        "audit",
        "--policy",
        str(policy_path),
        "--selected-trial-id",
        "claim",
        "--out",
        str(tmp_path / "result.json"),
    ]
    assert campaign.main(args) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"


def test_cli_checks_campaign_physical_scope_before_universe_or_exchange_reads(
    monkeypatch, tmp_path
):
    from cli import optimize
    from src.data_access import DateWindow
    from src.experiments import ExperimentIntegrityError
    from tests.test_campaign_optimization import _session
    from tests.test_m6_cli import _args, _authorization

    bundle, ledger_args, _revision = _files(tmp_path)
    session = _session(monkeypatch, tmp_path)
    bind_synthetic_physical_window(
        monkeypatch, session, window=DateWindow("2023-01-01", "2025-12-31")
    )
    monkeypatch.setattr(optimize, "open_runtime_dev_session", lambda *_args, **_kwargs: session)
    monkeypatch.setattr(
        optimize,
        "_resolve_optimization_universe",
        lambda *_args: pytest.fail("physical scope must be checked before raw universe reads"),
    )
    args = _args(
        start="2024-01-02",
        end="2024-12-31",
        warmup_days=0,
        campaign_ledger=ledger_args[1],
        campaign_authority=ledger_args[3],
        campaign_trust_policy=ledger_args[5],
        campaign_revision_hash=bundle["revision"].content_hash,
    )
    with pytest.raises(ExperimentIntegrityError, match="physical window"):
        optimize._build_context(args, _authorization())
