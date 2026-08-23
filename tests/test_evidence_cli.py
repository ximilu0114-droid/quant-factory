from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest

from cli import evidence as evidence_cli
from cli.evidence import cmd_verify
from src.evaluation.evidence import seal_evidence_bundle


def _bundle(root: Path) -> Path:
    root.mkdir()
    (root / "result.txt").write_text("ok", encoding="utf-8")
    seal_evidence_bundle(
        root,
        run_id="run-1",
        credibility="DEMO",
        run_config={},
        data_snapshot={},
        strategy={},
        environment={},
        metrics={},
        blockers=("research_gate_not_passed",),
    )
    return root


def test_verify_cli_prints_authenticated_identity(tmp_path: Path, capsys) -> None:
    root = _bundle(tmp_path / "bundle")

    cmd_verify(Namespace(path=str(root)))

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "VERIFIED"
    assert payload["artifact_count"] == 1
    assert payload["blockers"] == ["research_gate_not_passed"]


def test_verify_cli_blocks_tampered_bundle(tmp_path: Path) -> None:
    root = _bundle(tmp_path / "bundle")
    (root / "result.txt").write_text("changed", encoding="utf-8")

    with pytest.raises(SystemExit, match=r"\[BLOCKED\]"):
        cmd_verify(Namespace(path=str(root)))


def test_reconstruct_cli_prints_strict_json(monkeypatch, tmp_path: Path, capsys) -> None:
    result = type(
        "Result",
        (),
        {
            "to_dict": lambda _self: {
                "status": "RECONSTRUCTED",
                "reconstruction_hash": "a" * 64,
            }
        },
    )()
    monkeypatch.setattr(
        evidence_cli,
        "reconstruct_backtest_evidence",
        lambda path: result if path == tmp_path else pytest.fail("wrong path"),
    )

    evidence_cli.cmd_reconstruct(Namespace(path=str(tmp_path)))

    assert json.loads(capsys.readouterr().out)["status"] == "RECONSTRUCTED"
