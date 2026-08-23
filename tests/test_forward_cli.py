from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from cli import forward as forward_cli
from cli.forward import (
    build_parser,
    cmd_decision,
    cmd_events,
    cmd_register,
    cmd_replay,
    cmd_report,
    cmd_review,
    cmd_verify,
)
from src.research_protocol import RunPurpose

SHA = "a" * 64


def _register_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "register",
            "--actor",
            "owner",
            "--label",
            "candidate",
            "--candidate-hash",
            "1" * 64,
            "--strategy-artifact-hash",
            "2" * 64,
            "--execution-contract-hash",
            "3" * 64,
            "--simulator-hash",
            "4" * 64,
            "--cost-config-hash",
            "5" * 64,
            "--universe-contract-hash",
            "6" * 64,
            "--benchmark-contract-hash",
            "7" * 64,
            "--protocol-hash",
            "8" * 64,
            "--mode",
            "HISTORICAL_DRILL",
            "--ledger",
            str(tmp_path / "forward.sqlite3"),
        ]
    )


def test_register_verify_and_observing_report_are_machine_readable(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    register_args = _register_args(tmp_path)
    cmd_register(register_args)
    campaign = json.loads(capsys.readouterr().out)

    verify_args = build_parser().parse_args(
        ["verify", "--ledger", str(tmp_path / "forward.sqlite3")]
    )
    cmd_verify(verify_args)
    verified = json.loads(capsys.readouterr().out)

    report_args = build_parser().parse_args(
        [
            "report",
            "--campaign-id",
            campaign["campaign_id"],
            "--ledger",
            str(tmp_path / "forward.sqlite3"),
        ]
    )
    cmd_report(report_args)
    report = json.loads(capsys.readouterr().out)

    events_args = build_parser().parse_args(
        [
            "events",
            "--campaign-id",
            campaign["campaign_id"],
            "--ledger",
            str(tmp_path / "forward.sqlite3"),
        ]
    )
    cmd_events(events_args)
    events = json.loads(capsys.readouterr().out)

    assert verified["status"] == "VERIFIED"
    assert verified["event_count"] == 1
    assert report["engineering_20_status"] == "OBSERVING"
    assert report["behavior_60_status"] == "OBSERVING"
    assert report["research_ready"] is False
    assert "twenty_forward_sessions_not_completed" in report["research_blockers"]
    assert events["event_count"] == 1
    assert events["events"][0]["object_hash"] == campaign["object_hash"]


def test_review_rejects_unknown_target_without_appending(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    args = _register_args(tmp_path)
    cmd_register(args)
    campaign = json.loads(capsys.readouterr().out)
    review_args = build_parser().parse_args(
        [
            "review",
            "--campaign-id",
            campaign["campaign_id"],
            "--target-hash",
            SHA,
            "--action",
            "COMMENT",
            "--actor",
            "owner",
            "--reason",
            "not a real object",
            "--ledger",
            str(tmp_path / "forward.sqlite3"),
        ]
    )

    with pytest.raises(SystemExit, match=r"\[BLOCKED\]"):
        cmd_review(review_args)


def test_decision_command_requires_sealed_snapshot_and_passes_exact_json(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    decision_path = tmp_path / "decision.json"
    decision_payload = {
        "signals": {"000001.SZ": 1.0},
        "target_weights": {"000001.SZ": 0.5},
        "theoretical_orders": [{"code": "000001.SZ", "side": "buy", "desired_shares": 100}],
    }
    decision_path.write_text(json.dumps(decision_payload), encoding="utf-8")
    args = build_parser().parse_args(
        [
            "decision",
            "--campaign-id",
            "1" * 64,
            "--actor",
            "owner",
            "--data-start",
            "2026-08-01",
            "--signal-session",
            "2026-08-17",
            "--execution-session",
            "2026-08-18",
            "--strategy-artifact-hash",
            "2" * 64,
            "--decision-json",
            str(decision_path),
            "--data-snapshot",
            "sealed-v1",
            "--snapshot-store",
            str(tmp_path / "snapshots"),
            "--data-audit-ledger",
            str(tmp_path / "audit.sqlite3"),
            "--ledger",
            str(tmp_path / "forward.sqlite3"),
        ]
    )
    authorization = object()
    session = object()
    seen: dict[str, object] = {}

    def fake_preflight(_args, purpose, **kwargs):
        seen["preflight"] = (purpose, kwargs)
        return authorization

    def fake_open(auth, **kwargs):
        seen["open"] = (auth, kwargs)
        return session

    class FakeLedger:
        def record_decision(self, **kwargs):
            seen["decision"] = kwargs
            return SimpleNamespace(to_dict=lambda: {"decision_hash": "d" * 64})

    monkeypatch.setattr(forward_cli, "preflight", fake_preflight)
    monkeypatch.setattr(forward_cli, "open_runtime_dev_session", fake_open)
    monkeypatch.setattr(forward_cli, "ForwardObservationLedger", lambda _path: FakeLedger())

    cmd_decision(args)
    output = json.loads(capsys.readouterr().out)

    assert seen["preflight"] == (
        RunPurpose.FORWARD_VALIDATION,
        {
            "start": "2026-08-01",
            "end": "2026-08-17",
            "research_capable": False,
        },
    )
    assert seen["open"][0] is authorization
    assert seen["open"][1]["snapshot_id"] == "sealed-v1"
    assert seen["decision"]["data_session"] is session
    assert seen["decision"]["signals"] == decision_payload["signals"]
    assert seen["decision"]["target_weights"] == decision_payload["target_weights"]
    assert seen["decision"]["theoretical_orders"] == decision_payload["theoretical_orders"]
    assert output["decision_hash"] == "d" * 64


def test_replay_command_derives_exact_window_from_frozen_decision(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    m2_path = tmp_path / "m2.json"
    monitoring_path = tmp_path / "monitoring.json"
    m2_payload = {"schema_version": 2}
    monitoring_payload = {
        "data_latency_seconds": 1.0,
        "signal_drift_l1": 0.0,
        "rejected_order_count": 0,
        "max_volume_participation": 0.01,
        "modeled_slippage_bps": 5.0,
        "turnover_rate": 0.1,
        "nav_difference": 0.0,
    }
    m2_path.write_text(json.dumps(m2_payload), encoding="utf-8")
    monitoring_path.write_text(json.dumps(monitoring_payload), encoding="utf-8")
    args = build_parser().parse_args(
        [
            "replay",
            "--campaign-id",
            "1" * 64,
            "--decision-hash",
            "2" * 64,
            "--actor",
            "owner",
            "--m2-ledger-json",
            str(m2_path),
            "--monitoring-json",
            str(monitoring_path),
            "--anomaly-code",
            "DATA_DELAY",
            "--unexplained-ledger-difference-code",
            "NAV_MISMATCH",
            "--data-snapshot",
            "sealed-v2",
            "--snapshot-store",
            str(tmp_path / "snapshots"),
            "--data-audit-ledger",
            str(tmp_path / "audit.sqlite3"),
            "--ledger",
            str(tmp_path / "forward.sqlite3"),
        ]
    )
    authorization = object()
    session = object()
    seen: dict[str, object] = {}
    frozen = SimpleNamespace(
        signal_session=date(2026, 8, 17),
        execution_session=date(2026, 8, 18),
    )

    class FakeLedger:
        def decision(self, campaign_id, decision_hash):
            seen["lookup"] = (campaign_id, decision_hash)
            return frozen

        def record_replay(self, **kwargs):
            seen["replay"] = kwargs
            return SimpleNamespace(to_dict=lambda: {"replay_hash": "e" * 64})

    fake_ledger = FakeLedger()
    monkeypatch.setattr(forward_cli, "ForwardObservationLedger", lambda _path: fake_ledger)
    monkeypatch.setattr(
        forward_cli,
        "preflight",
        lambda _args, purpose, **kwargs: (
            seen.__setitem__("preflight", (purpose, kwargs)) or authorization
        ),
    )
    monkeypatch.setattr(
        forward_cli,
        "open_runtime_dev_session",
        lambda auth, **kwargs: (seen.__setitem__("open", (auth, kwargs)) or session),
    )

    cmd_replay(args)
    output = json.loads(capsys.readouterr().out)

    assert seen["preflight"] == (
        RunPurpose.FORWARD_VALIDATION,
        {
            "start": "2026-08-17",
            "end": "2026-08-18",
            "research_capable": False,
        },
    )
    assert seen["open"][1]["start"] == date(2026, 8, 17)
    assert seen["open"][1]["end"] == date(2026, 8, 18)
    assert seen["replay"]["data_session"] is session
    assert seen["replay"]["m2_ledger_payload"] == m2_payload
    assert seen["replay"]["monitoring"] == monitoring_payload
    assert seen["replay"]["anomaly_codes"] == ["DATA_DELAY"]
    assert seen["replay"]["unexplained_ledger_difference_codes"] == ["NAV_MISMATCH"]
    assert output["replay_hash"] == "e" * 64


def test_runner_replay_command_uses_envelope_snapshot_window_start(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_path = tmp_path / "runner-replay.json"
    monitoring_path = tmp_path / "monitoring.json"
    replay_payload = {
        "schema_version": "quantfactory.runner-forward-replay.v1",
        "data_snapshot": {"authorized_window": {"start": "2025-01-02", "end": "2026-08-18"}},
    }
    monitoring_payload = {
        "data_latency_seconds": 1.0,
        "signal_drift_l1": 0.0,
        "rejected_order_count": 0,
        "max_volume_participation": 0.01,
        "modeled_slippage_bps": 5.0,
        "turnover_rate": 0.1,
        "nav_difference": 0.0,
    }
    replay_path.write_text(json.dumps(replay_payload), encoding="utf-8")
    monitoring_path.write_text(json.dumps(monitoring_payload), encoding="utf-8")
    args = build_parser().parse_args(
        [
            "replay",
            "--campaign-id",
            "1" * 64,
            "--decision-hash",
            "2" * 64,
            "--actor",
            "owner",
            "--m2-ledger-json",
            str(replay_path),
            "--monitoring-json",
            str(monitoring_path),
            "--data-snapshot",
            "sealed-v2",
            "--snapshot-store",
            str(tmp_path / "snapshots"),
            "--data-audit-ledger",
            str(tmp_path / "audit.sqlite3"),
            "--ledger",
            str(tmp_path / "forward.sqlite3"),
        ]
    )
    authorization = object()
    session = object()
    seen: dict[str, object] = {}

    class FakeLedger:
        def decision(self, _campaign_id, _decision_hash):
            return SimpleNamespace(
                signal_session=date(2026, 8, 17),
                execution_session=date(2026, 8, 18),
            )

        def record_replay(self, **kwargs):
            seen["replay"] = kwargs
            return SimpleNamespace(to_dict=lambda: {"replay_hash": "e" * 64})

    monkeypatch.setattr(forward_cli, "ForwardObservationLedger", lambda _path: FakeLedger())
    monkeypatch.setattr(
        forward_cli,
        "preflight",
        lambda _args, purpose, **kwargs: (
            seen.__setitem__("preflight", (purpose, kwargs)) or authorization
        ),
    )
    monkeypatch.setattr(
        forward_cli,
        "open_runtime_dev_session",
        lambda auth, **kwargs: (seen.__setitem__("open", (auth, kwargs)) or session),
    )

    cmd_replay(args)
    output = json.loads(capsys.readouterr().out)

    assert seen["preflight"] == (
        RunPurpose.FORWARD_VALIDATION,
        {"start": "2025-01-02", "end": "2026-08-18", "research_capable": False},
    )
    assert seen["open"][1]["start"] == "2025-01-02"
    assert seen["open"][1]["end"] == date(2026, 8, 18)
    assert seen["replay"]["m2_ledger_payload"] == replay_payload
    assert output["replay_hash"] == "e" * 64


def test_decision_json_rejects_duplicate_keys_before_data_open(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    decision_path = tmp_path / "decision.json"
    decision_path.write_text(
        '{"signals":{},"signals":{},"target_weights":{},"theoretical_orders":[]}', encoding="utf-8"
    )
    args = build_parser().parse_args(
        [
            "decision",
            "--campaign-id",
            "1" * 64,
            "--actor",
            "owner",
            "--data-start",
            "2026-08-01",
            "--signal-session",
            "2026-08-17",
            "--execution-session",
            "2026-08-18",
            "--strategy-artifact-hash",
            "2" * 64,
            "--decision-json",
            str(decision_path),
            "--data-snapshot",
            "sealed-v1",
        ]
    )
    monkeypatch.setattr(forward_cli, "preflight", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        forward_cli,
        "open_runtime_dev_session",
        lambda *_args, **_kwargs: pytest.fail("data session must not open"),
    )

    with pytest.raises(SystemExit, match="重复 key"):
        cmd_decision(args)
