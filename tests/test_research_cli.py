"""Public-document and CLI tests; all signing keys here are ephemeral pytest fixtures."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from cli import research
from src.productization.lifecycle import ApprovalRole
from src.research_protocol.operator_io import (
    ResearchOperatorInputError,
    lifecycle_public_policy_from_dict,
    read_operator_json,
    write_operator_json,
)
from src.research_protocol.research_authorization import (
    ResearchRunRequest,
    research_run_request_from_dict,
    sign_research_run_request,
)


def _approval_inputs(tmp_path):
    keys = {role: Ed25519PrivateKey.generate() for role in ApprovalRole}
    payload = {
        "schema_version": "quantfactory.lifecycle-trust-policy-public.v1",
        "keys": [
            {
                "key_id": role.value.lower(),
                "role": role.value,
                "public_key": base64.b64encode(
                    key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
                ).decode("ascii"),
            }
            for role, key in keys.items()
        ],
    }
    path = tmp_path / "approval-public.json"
    write_operator_json(path, payload)
    return path, payload, keys[ApprovalRole.RESEARCH_OWNER]


def _signed_inputs(tmp_path):
    path, payload, key = _approval_inputs(tmp_path)
    request = ResearchRunRequest(
        run_id="pytest-research-run",
        nonce="pytest-owner-nonce",
        purpose="optimize",
        start="2024-01-02",
        end="2024-01-03",
        protocol_hash="a" * 64,
        snapshot_id="pytest-snapshot",
        manifest_hash="b" * 64,
        certificate_hash="c" * 64,
        data_trust_policy_hash="d" * 64,
        approval_trust_policy_hash=lifecycle_public_policy_from_dict(payload).policy_hash,
        actor="pytest-owner",
        expires_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    signed = sign_research_run_request(request, key_id="research_owner", private_key=key)
    signed_path = tmp_path / "signed-request.json"
    write_operator_json(signed_path, signed.to_dict())
    return path, signed_path, signed, key


@pytest.mark.parametrize(
    "raw",
    [
        '{"outer":{"x":1,"x":2}}',
        '{"x":NaN}',
        '{"x":Infinity}',
        '{"x":1e999}',
        "[]",
        "{} trailing",
    ],
)
def test_operator_json_rejects_ambiguous_or_nonfinite_documents(tmp_path, raw):
    path = tmp_path / "input.json"
    path.write_text(raw)
    with pytest.raises(ResearchOperatorInputError):
        read_operator_json(path, label="test input")


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo", "oversized"])
def test_operator_json_requires_bounded_single_link_regular_file(tmp_path, kind, monkeypatch):
    from src.research_protocol import operator_io

    source = tmp_path / "source.json"
    source.write_text("{}")
    target = tmp_path / "target.json"
    if kind == "symlink":
        target.symlink_to(source)
    elif kind == "hardlink":
        os.link(source, target)
    elif kind == "fifo":
        os.mkfifo(target)
    else:
        target.write_text('{"large":true}')
        monkeypatch.setattr(operator_io, "MAX_OPERATOR_JSON_BYTES", 4)
    with pytest.raises(ResearchOperatorInputError):
        read_operator_json(target, label="test input")


def test_operator_json_detects_rewrite_on_the_same_open_descriptor(tmp_path, monkeypatch):
    from src.research_protocol import operator_io

    path = tmp_path / "changing.json"
    path.write_text('{"value":1}')
    original_read = operator_io.os.read
    changed = False

    def changing_read(descriptor, size):
        nonlocal changed
        data = original_read(descriptor, size)
        if not changed:
            changed = True
            path.write_text('{"value":2}')
        return data

    monkeypatch.setattr(operator_io.os, "read", changing_read)
    with pytest.raises(ResearchOperatorInputError, match="读取时发生变化"):
        read_operator_json(path, label="test input")


def test_unsigned_output_never_overwrites_an_existing_document(tmp_path):
    path = tmp_path / "review.json"
    write_operator_json(path, {"approved": False})
    with pytest.raises(FileExistsError):
        write_operator_json(path, {"approved": True})
    assert read_operator_json(path, label="review") == {"approved": False}


@pytest.mark.parametrize("command", ["execute-backtest", "execute-batch"])
def test_execution_failure_does_not_claim_that_no_trial_started(monkeypatch, capsys, command):
    def interrupted_after_claim(_args):
        raise RuntimeError("synthetic failure after the permanent trial claim")

    monkeypatch.setattr(research, f"cmd_{command.replace('-', '_')}", interrupted_after_claim)
    options = [
        "protocol",
        "evidence-request",
        "evidence-root",
        "data-trust-policy",
        "snapshot-store",
        "data-audit-ledger",
        "approval-trust-policy",
        "signed-request",
        "campaign-ledger",
        "campaign-authority",
        "campaign-trust-policy",
    ]
    options.extend(
        ["signed-execution-request", "artifact", "output"]
        if command == "execute-backtest"
        else ["signed-batch-request", "output-directory"]
    )
    args = [command]
    for name in options:
        args.extend([f"--{name}", f"synthetic-{name}"])
    assert research.main(args) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["execution_started"] is None
    assert "CHECK_PERSISTENT_CAMPAIGN_LEDGER" in payload["execution_status"]
    assert payload["capability_exported"] is False


def test_batch_existing_output_is_rejected_before_source_or_strategy_access(tmp_path, monkeypatch):
    from types import SimpleNamespace

    output = tmp_path / "existing-batch"
    output.mkdir()
    marker = output / "prior-result.json"
    marker.write_text("prior evidence")
    monkeypatch.setattr(
        research,
        "read_operator_json",
        lambda *a, **kw: pytest.fail("existing output must block before reading approvals"),
    )
    with pytest.raises(ResearchOperatorInputError, match="already exists"):
        research.cmd_execute_batch(SimpleNamespace(output_directory=str(output)))
    assert marker.read_text() == "prior evidence"


def test_batch_verification_refuses_overwriting_evidence_before_data_access(tmp_path, monkeypatch):
    from types import SimpleNamespace

    output = tmp_path / "prior-verification.json"
    output.write_text('{"original":true}')
    monkeypatch.setattr(
        research, "_verify_data", lambda *a, **kw: pytest.fail("must refuse before source access")
    )
    with pytest.raises(ResearchOperatorInputError, match="already exists"):
        research.cmd_verify_batch(SimpleNamespace(output=str(output)))
    assert output.read_text() == '{"original":true}'


def test_batch_verification_uses_read_only_registry_and_never_authorizes_execution(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from cli import campaign
    from src.research_protocol import batch_evidence

    policy = object()
    registry = object()
    args = SimpleNamespace(
        output=str(tmp_path / "verification.json"),
        batch_directory="existing-batch",
        campaign_ledger="existing-ledger",
        campaign_authority="authority",
        campaign_trust_policy="trust",
    )
    monkeypatch.setattr(research, "_verify_data", lambda _args: ("certificate", "protocol", None))
    monkeypatch.setattr(research, "_approval_policy", lambda _args: policy)
    monkeypatch.setattr(
        research,
        "authorize_research_run",
        lambda *a, **kw: pytest.fail("verification must not create a new data or execution grant"),
    )

    def open_read_only(**kwargs):
        assert kwargs["read_only"] is True
        assert kwargs["ledger"] == "existing-ledger"
        return registry

    def verify(**kwargs):
        assert kwargs["registry"] is registry
        assert kwargs["approval_trust_policy"] is policy
        return SimpleNamespace(
            to_dict=lambda: {
                "status": "FIXED_BATCH_FILES_AND_EXECUTION_HISTORY_VERIFIED",
                "evidence_hash": "a" * 64,
                "executable": False,
            }
        )

    monkeypatch.setattr(campaign, "open_campaign_registry", open_read_only)
    monkeypatch.setattr(batch_evidence, "verify_certified_batch_evidence", verify)
    result = research.cmd_verify_batch(args)
    assert result["execution_started"] is False
    assert result["promotion_allowed"] is False
    assert result["capability_exported"] is False
    assert json.loads(Path(args.output).read_text())["executable"] is False


def test_batch_statistics_refuses_overwrite_before_reading_inputs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    output = tmp_path / "existing.json"
    output.write_text("original")
    monkeypatch.setattr(research, "_verify_data", lambda *a: pytest.fail("must not read data"))
    with pytest.raises(ResearchOperatorInputError, match="already exists"):
        research.cmd_batch_statistics(SimpleNamespace(output=output))
    assert output.read_text() == "original"


def test_promotion_refuses_overwrite_before_source_access(tmp_path, monkeypatch):
    from types import SimpleNamespace

    output = tmp_path / "review.json"
    output.write_text("original")
    monkeypatch.setattr(research, "_verify_data", lambda *_: pytest.fail("source access"))
    with pytest.raises(ResearchOperatorInputError, match="already exists"):
        research.cmd_prepare_promotion(
            SimpleNamespace(output=output, archive_root=tmp_path / "archive")
        )
    assert output.read_text() == "original"


def test_independence_uses_existing_audits_and_never_creates_missing_history(tmp_path):
    from types import SimpleNamespace

    path = tmp_path / "ledgers.json"
    path.write_text(json.dumps({"development": str(tmp_path / "missing.sqlite3")}))
    with pytest.raises(ResearchOperatorInputError, match="missing"):
        research._independence_inputs(SimpleNamespace(audit_ledgers=path), object(), object())
    assert not (tmp_path / "missing.sqlite3").exists()


@pytest.mark.parametrize(
    "command", ["prepare-independence", "verify-independence", "prepare-promotion"]
)
def test_research_review_commands_have_explicit_public_inputs(command):
    parser = research.build_parser()
    with pytest.raises(ResearchOperatorInputError):
        parser.parse_args([command])
    assert command in parser.format_help()


def test_batch_statistics_reverifies_original_batches_before_benchmark_only_read(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from cli import campaign
    from src.anti_overfit import certified_batch
    from src.data_access import DateWindow
    from src.data_access import session as sessions
    from src.research_protocol import batch_evidence, runtime
    from tests.test_campaign_m7_evidence import _policy

    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(_policy().to_dict()))
    args = SimpleNamespace(
        output=tmp_path / "statistics.json",
        batch_directory=["batch-a", "batch-b"],
        campaign_id="campaign",
        campaign_ledger="ledger",
        campaign_authority="authority",
        campaign_trust_policy="trust",
        policy=policy_path,
        protocol="protocol.yaml",
        actor="operator",
        snapshot_store="store",
        data_audit_ledger="audit",
    )
    certificate = SimpleNamespace(window=DateWindow("2024-01-02", "2024-01-10"), snapshot_id="id")
    monkeypatch.setattr(research, "_verify_data", lambda _a: (certificate, object(), None))
    monkeypatch.setattr(research, "_approval_policy", lambda _a: object())
    monkeypatch.setattr(research, "authorize_research_run", lambda **k: pytest.fail("no grant"))
    registry, session, authorization = object(), object(), object()
    receipts = {name: object() for name in args.batch_directory}
    calls = []

    def open_registry(**kwargs):
        assert kwargs["read_only"] is True
        return registry

    def verify(**kwargs):
        assert kwargs["registry"] is registry
        name = kwargs["evidence_directory"]
        calls.append(name if kwargs.get("market_session") is None else "risk:" + name)
        assert kwargs.get("market_session") in (None, session)
        return receipts[kwargs["evidence_directory"]]

    def evaluate(**kwargs):
        assert calls[:2] == args.batch_directory
        assert kwargs["evidences"] == tuple(receipts.values())
        calls.append("preflight" if kwargs["benchmark_session"] is None else "statistics")
        assert kwargs["benchmark_session"] in (None, session)
        return {
            "status": "STATISTICS_RECONCILED",
            "evidence_hash": "a" * 64,
            "execution_trial_count": 4,
            "statistical_hypothesis_count": 2,
            "promotion_allowed": False,
        }

    def authorize(**kwargs):
        assert kwargs["mode"] == "demo"
        assert calls[-1] == "preflight"
        return authorization

    def open_session(auth, **kwargs):
        assert auth is authorization
        assert kwargs["snapshot_id"] == certificate.snapshot_id
        assert kwargs["start"] == certificate.window.start
        assert kwargs["end"] == certificate.window.end
        return session

    monkeypatch.setattr(campaign, "open_campaign_registry", open_registry)
    monkeypatch.setattr(batch_evidence, "verify_certified_batch_evidence", verify)
    monkeypatch.setattr(certified_batch, "evaluate_certified_batch_campaign", evaluate)
    monkeypatch.setattr(runtime, "authorize_run", authorize)
    monkeypatch.setattr(sessions, "open_runtime_dev_session", open_session)
    result = research.cmd_batch_statistics(args)
    assert calls == [
        "batch-a",
        "batch-b",
        "preflight",
        "risk:batch-a",
        "risk:batch-b",
        "statistics",
    ]
    assert result["execution_started"] is result["capability_exported"] is False
    assert result["research_ready"] is result["promotion_allowed"] is False


def test_public_approval_policy_matches_existing_lifecycle_schema(tmp_path):
    from src.web.services.governance import _policy_from_payload

    _, payload, _ = _approval_inputs(tmp_path)
    parsed = lifecycle_public_policy_from_dict(payload)
    assert parsed.policy_hash == _policy_from_payload(payload).policy_hash
    payload["keys"][0]["private_key"] = "not allowed"
    with pytest.raises(ResearchOperatorInputError, match="字段集"):
        lifecycle_public_policy_from_dict(payload)


def test_request_verify_checks_real_owner_signature_without_granting_a_capability(tmp_path, capsys):
    policy_path, signed_path, signed, _ = _signed_inputs(tmp_path)
    status = research.main(
        [
            "request",
            "verify",
            "--signed-request",
            str(signed_path),
            "--approval-trust-policy",
            str(policy_path),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert status == 0
    assert payload["status"] == "SIGNATURE_VERIFIED"
    assert payload["request_hash"] == signed.request.request_hash
    assert payload["research_authorized"] is False
    assert payload["capability_exported"] is False
    assert "signature" not in payload


def test_successful_diagnostic_redacts_known_secret_values(tmp_path, monkeypatch, capsys):
    policy_path, signed_path, signed, key = _signed_inputs(tmp_path)
    secret = "pytest-sensitive-identifier-123456789"
    monkeypatch.setenv("TUSHARE_TOKEN", secret)
    signed = sign_research_run_request(
        replace(signed.request, run_id=secret), key_id=signed.key_id, private_key=key
    )
    signed_path.write_text(json.dumps(signed.to_dict()))
    assert (
        research.main(
            [
                "request",
                "verify",
                "--signed-request",
                str(signed_path),
                "--approval-trust-policy",
                str(policy_path),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert secret not in output
    assert json.loads(output)["run_id"] == "<redacted>"


@pytest.mark.parametrize("failure", ["tampered", "expired"])
def test_bad_owner_approval_blocks_before_any_snapshot_or_evidence_acquisition(
    tmp_path, monkeypatch, capsys, failure
):
    policy_path, signed_path, signed, key = _signed_inputs(tmp_path)
    if failure == "tampered":
        bad = replace(signed, signature=b"\0" * 64)
    else:
        bad = sign_research_run_request(
            replace(signed.request, expires_at="2000-01-01T00:00:00+00:00"),
            key_id=signed.key_id,
            private_key=key,
        )
    signed_path.write_text(json.dumps(bad.to_dict()))
    calls = []
    monkeypatch.setattr(research, "_verify_data", lambda *a, **kw: calls.append("data opened"))
    arguments = [
        "authorize-diagnostic",
        "--signed-request",
        str(signed_path),
        "--approval-trust-policy",
        str(policy_path),
    ]
    for flag in (
        "--protocol",
        "--evidence-request",
        "--evidence-root",
        "--data-trust-policy",
        "--snapshot-store",
        "--data-audit-ledger",
    ):
        arguments.extend([flag, str(tmp_path / "must-not-open")])
    assert research.main(arguments) == 2
    assert calls == []
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"


def test_cli_errors_redact_known_tokens_and_never_print_tracebacks(tmp_path, monkeypatch, capsys):
    secret = "pytest-secret-token-123456789"
    monkeypatch.setenv("TUSHARE_TOKEN", secret)
    monkeypatch.setattr(
        research,
        "signed_research_run_request_from_dict",
        lambda payload: (_ for _ in ()).throw(ValueError(f"token={secret}")),
    )
    source = tmp_path / "untrusted.json"
    source.write_text("{}")
    assert (
        research.main(
            [
                "request",
                "verify",
                "--signed-request",
                str(source),
                "--approval-trust-policy",
                "unused",
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert "Traceback" not in captured.out + captured.err
    assert json.loads(captured.out)["status"] == "BLOCKED"


def test_cli_argument_errors_are_redacted_blocked_diagnostics(monkeypatch, capsys):
    secret = "pytest-private-argument-123456789"
    monkeypatch.setenv("TUSHARE_TOKEN", secret)
    assert research.main([secret]) == 2
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    assert captured.err == ""
    assert json.loads(captured.out)["status"] == "BLOCKED"


def _published_synthetic_inputs(tmp_path):
    from src.data_access import (
        AccessPurpose,
        AuditLedger,
        DataPlane,
        DateWindow,
        RunDataContext,
    )
    from src.data_access.snapshot import ImmutableDevSnapshotStore, SnapshotObjectProvenance
    from src.research_certification import trust_policy_from_dict
    from src.research_protocol import OOSWindow, assign_version, to_yaml
    from tests.test_research_data_certification import (
        canonical,
        refresh_evidence,
        synthetic_certification_fixture,
    )
    from tests.test_research_protocol_runtime import _decided_protocol

    source = synthetic_certification_fixture(tmp_path / "source")
    template = _decided_protocol()
    protocol = assign_version(
        replace(
            template,
            default_universe="000300.SH",
            benchmark=replace(template.benchmark, code="000300.SH", total_return=False),
            locked_oos_window=OOSWindow(
                train_start="2024-01-01",
                train_end="2024-01-02",
                valid_end="2024-01-04",
                locked_oos_start="2024-01-05",
                locked_oos_end="2024-02-28",
                min_effective_n=2,
            ),
        ),
        author="pytest-owner",
    )
    protocol_path = tmp_path / "sealed.yaml"
    to_yaml(protocol, protocol_path)
    audit_path = tmp_path / "publication.sqlite3"
    store_path = tmp_path / "snapshots"
    store = ImmutableDevSnapshotStore(store_path, audit=AuditLedger(audit_path))
    provenance = tuple(
        SnapshotObjectProvenance(
            root_id=entry.root_id,
            relative_path=entry.relative_path,
            source=entry.source,
            event_time=(
                DateWindow("2020-01-01", "2020-01-01")
                if entry.source == "tushare.stock_basic"
                else entry.event_time
            ),
            available_at=entry.available_at,
            fetched_at=entry.fetched_at,
            as_of=entry.as_of,
            request=entry.request,
        )
        for entry in source["manifest"].entries
    )
    published = store.publish(
        context=RunDataContext(
            run_id="pytest-source-publication",
            actor="pytest-owner",
            protocol_hash=protocol.content_hash,
            snapshot_id=source["manifest"].snapshot_id,
            plane=DataPlane.DEV,
            purpose=AccessPurpose.INGEST,
        ),
        source_roots=source["roots"],
        provenance=provenance,
    )
    source["manifest"] = published.manifest
    source["roots"] = published.roots
    source["scope"]["manifest_hash"] = published.manifest_hash
    source["scope"]["protocol_hash"] = protocol.content_hash
    source["policy_payload"]["protocol_hash"] = protocol.content_hash
    source["policy_payload"]["scope_hash"] = hashlib.sha256(canonical(source["scope"])).hexdigest()
    refresh_evidence(source)
    request_path = tmp_path / "evidence-request.json"
    policy_path = tmp_path / "data-public.json"
    write_operator_json(request_path, source["request"])
    write_operator_json(policy_path, source["policy_payload"])
    policy_hash = trust_policy_from_dict(source["policy_payload"]).policy_hash
    arguments = [
        "--protocol",
        str(protocol_path),
        "--evidence-request",
        str(request_path),
        "--evidence-root",
        str(source["evidence_root"]),
        "--data-trust-policy",
        str(policy_path),
        "--snapshot-store",
        str(store_path),
        "--data-audit-ledger",
        str(audit_path),
    ]
    return arguments, policy_hash, source, store


def test_real_cli_chain_verifies_published_synthetic_evidence_but_blocks_production_authority(
    tmp_path,
):
    def invoke(arguments, expected_exit=0):
        completed = subprocess.run(
            [sys.executable, "-B", "-m", "cli.research", *arguments],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert completed.returncode == expected_exit, completed.stdout + completed.stderr
        assert "Traceback" not in completed.stdout + completed.stderr
        return json.loads(completed.stdout)

    arguments, policy_hash, _, store = _published_synthetic_inputs(tmp_path)
    verification_args = arguments + [
        "--approved-data-trust-policy-hash",
        policy_hash,
        "--actor",
        "pytest-owner",
    ]
    verified = invoke(["data", "verify", *verification_args])
    assert verified["certificate"]["evidence_class"] == "SYNTHETIC_TEST_ONLY"
    assert verified["research_authorized"] is False
    approval_path, _, owner_key = _approval_inputs(tmp_path)
    unsigned_path = tmp_path / "unsigned-request.json"
    prepared = invoke(
        [
            "request",
            "prepare",
            *verification_args,
            "--approval-trust-policy",
            str(approval_path),
            "--run-id",
            "pytest-review-run",
            "--nonce",
            "review-nonce",
            "--purpose",
            "backtest",
            "--start",
            "2024-01-02",
            "--end",
            "2024-01-03",
            "--expires-at",
            (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
            "--output",
            str(unsigned_path),
        ]
    )
    assert prepared["status"] == "UNSIGNED_REQUEST_PREPARED"
    unsigned = research_run_request_from_dict(read_operator_json(unsigned_path, label="unsigned"))
    assert unsigned.certificate_hash == verified["certificate"]["certificate_hash"]
    signed = sign_research_run_request(unsigned, key_id="research_owner", private_key=owner_key)
    signed_path = tmp_path / "signed-request.json"
    write_operator_json(signed_path, signed.to_dict())
    verified_signature = invoke(
        [
            "request",
            "verify",
            "--signed-request",
            str(signed_path),
            "--approval-trust-policy",
            str(approval_path),
        ]
    )
    assert verified_signature["status"] == "SIGNATURE_VERIFIED"
    blocked = invoke(
        [
            "authorize-diagnostic",
            *arguments,
            "--signed-request",
            str(signed_path),
            "--approval-trust-policy",
            str(approval_path),
        ],
        expected_exit=2,
    )
    assert blocked["status"] == "BLOCKED"
    assert "SYNTHETIC_TEST_ONLY" in blocked["reason"]
    assert blocked["capability_exported"] is False
    assert any(
        event.action == "research.run.authorize" and event.decision.value == "deny"
        for event in store.audit.events()
    )


def test_cli_missing_fact_evidence_never_becomes_a_ready_certificate(tmp_path, capsys):
    arguments, policy_hash, source, _ = _published_synthetic_inputs(tmp_path)
    source["request"]["evidence"] = []
    request_path = arguments[arguments.index("--evidence-request") + 1]
    Path(request_path).write_text(json.dumps(source["request"]))
    assert (
        research.main(
            [
                "data",
                "verify",
                *arguments,
                "--approved-data-trust-policy-hash",
                policy_hash,
                "--actor",
                "pytest-owner",
            ]
        )
        == 2
    )
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["status"] == "BLOCKED"
    assert "missing_raw_evidence" in blocked["reason"]


def test_signed_subwindow_cannot_acquire_complete_snapshot_roots(tmp_path, capsys, monkeypatch):
    arguments, policy_hash, source, _ = _published_synthetic_inputs(tmp_path)
    approval_path, approval_payload, owner_key = _approval_inputs(tmp_path)
    request = ResearchRunRequest(
        run_id="pytest-narrow-run",
        nonce="pytest-narrow-nonce",
        purpose="backtest",
        start="2024-01-03",
        end="2024-01-03",
        protocol_hash=source["scope"]["protocol_hash"],
        snapshot_id=source["scope"]["snapshot_id"],
        manifest_hash=source["scope"]["manifest_hash"],
        certificate_hash="c" * 64,
        data_trust_policy_hash=policy_hash,
        approval_trust_policy_hash=lifecycle_public_policy_from_dict(approval_payload).policy_hash,
        actor="pytest-owner",
        expires_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    signed_path = tmp_path / "narrow-signed.json"
    write_operator_json(
        signed_path,
        sign_research_run_request(
            request, key_id="research_owner", private_key=owner_key
        ).to_dict(),
    )
    calls = []
    monkeypatch.setattr(
        research.ImmutableDevSnapshotStore,
        "load",
        lambda *a, **kw: calls.append("snapshot opened"),
    )
    assert (
        research.main(
            [
                "authorize-diagnostic",
                *arguments,
                "--signed-request",
                str(signed_path),
                "--approval-trust-policy",
                str(approval_path),
            ]
        )
        == 2
    )
    assert calls == []
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["status"] == "BLOCKED"
    assert "禁止子窗开放全根" in blocked["reason"]
