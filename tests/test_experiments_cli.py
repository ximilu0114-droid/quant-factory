from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

from cli.experiments import cmd_prefreeze_proof, cmd_verify
from src.data_access import AccessPurpose, AuditLedger, DataPlane, RunDataContext
from src.experiments import ExperimentRegistry

_PROTOCOL_HASH = "a" * 64


def test_verify_registry_cli_reports_counts_without_prompt_payload(
    tmp_path: Path,
    capsys,
) -> None:
    path = tmp_path / "registry.sqlite3"
    registry = ExperimentRegistry(path)
    family = registry.register_family(
        context={"run_id": "run-1"},
        experiment_type="code_iteration",
        definition={"prompt": "private research request"},
    )
    registry.record_attempt(
        context={"run_id": "run-1"},
        family_id=family.family_id,
        attempt_number=0,
        stage="baseline",
        status="success",
        payload={"raw_response": "private model response"},
    )

    cmd_verify(Namespace(registry=str(path)))

    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload["status"] == "VERIFIED"
    assert payload["family_count"] == 1
    assert payload["families"][0]["candidate_count"] == 1
    assert "private research request" not in output
    assert "private model response" not in output


def test_prefreeze_proof_cli_emits_a_desensitized_logical_proof(
    tmp_path: Path,
    capsys,
) -> None:
    registry_path = tmp_path / "registry.sqlite3"
    audit_path = tmp_path / "audit.sqlite3"
    context = RunDataContext(
        run_id="run-1",
        actor="pytest",
        protocol_hash=_PROTOCOL_HASH,
        snapshot_id="snapshot-1",
        plane=DataPlane.DEV,
        purpose=AccessPurpose.OPTIMIZE,
    )
    registry = ExperimentRegistry(registry_path)
    family = registry.register_family(
        context=context,
        experiment_type="code_iteration",
        definition={"prompt": "private research request"},
    )
    registry.record_attempt(
        context=context,
        family_id=family.family_id,
        attempt_number=0,
        stage="candidate",
        status="success",
        payload={"raw_response": "private model response"},
    )
    AuditLedger(audit_path).append(
        context=context,
        action="authorize_read",
        decision="allow",
        reason="test",
    )

    cmd_prefreeze_proof(
        Namespace(
            registry=str(registry_path),
            audit=str(audit_path),
            family_id=family.family_id,
            protocol_hash=_PROTOCOL_HASH,
            snapshot_id="snapshot-1",
        )
    )

    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload["logical_isolation_passed"] is True
    assert payload["locked_attempt_count"] == 0
    assert payload["research_ready"] is False
    assert "private research request" not in output
    assert "private model response" not in output


def test_prefreeze_proof_cli_does_not_create_missing_ledgers(tmp_path: Path) -> None:
    registry_path = tmp_path / "missing-registry.sqlite3"
    audit_path = tmp_path / "missing-audit.sqlite3"

    try:
        cmd_prefreeze_proof(
            Namespace(
                registry=str(registry_path),
                audit=str(audit_path),
                family_id="b" * 64,
                protocol_hash=_PROTOCOL_HASH,
                snapshot_id="snapshot-1",
            )
        )
    except SystemExit as exc:
        assert "[BLOCKED]" in str(exc)
    else:
        raise AssertionError("missing ledgers 必须 fail-closed")
    assert not registry_path.exists()
    assert not audit_path.exists()
