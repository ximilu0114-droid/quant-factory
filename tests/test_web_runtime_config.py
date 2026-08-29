"""Web runtime configuration must keep snapshot audit selection explicit."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.web import routers
from src.web.jobs import Job
from src.web.runtime_config import (
    configure_data_audit_ledger,
    data_audit_ledger_path,
)


@pytest.fixture(autouse=True)
def _reset_runtime_config() -> None:
    configure_data_audit_ledger(None)
    yield
    configure_data_audit_ledger(None)


def test_explicit_web_data_audit_ledger_is_preserved(tmp_path: Path) -> None:
    ledger = tmp_path / "snapshot-audit.sqlite3"
    ledger.touch()

    selected = configure_data_audit_ledger(ledger)

    assert selected == ledger
    assert data_audit_ledger_path() == ledger


def test_web_data_audit_ledger_rejects_missing_or_symlink(tmp_path: Path) -> None:
    missing = tmp_path / "missing.sqlite3"
    with pytest.raises(ValueError, match="不存在"):
        configure_data_audit_ledger(missing)

    ledger = tmp_path / "audit.sqlite3"
    ledger.touch()
    link = tmp_path / "linked.sqlite3"
    link.symlink_to(ledger)
    with pytest.raises(ValueError, match="符号链接"):
        configure_data_audit_ledger(link)


def test_demo_session_receives_the_selected_snapshot_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = tmp_path / "snapshot-audit.sqlite3"
    ledger.touch()
    configure_data_audit_ledger(ledger)
    captured: dict[str, object] = {}
    expected = object()

    def fake_open(authorization: object, **kwargs: object) -> object:
        captured.update({"authorization": authorization, **kwargs})
        return expected

    monkeypatch.setattr(routers, "open_runtime_dev_session", fake_open)
    authorization = object()
    session = asyncio.run(
        routers._open_demo_session(
            Job(job_id="runtime-config", name="test"),
            {
                "start": "2024-01-02",
                "end": "2025-12-31",
                "data_snapshot": "dev-snapshot-v1",
            },
            authorization,  # type: ignore[arg-type]
            actor="pytest.web",
        )
    )

    assert session is expected
    assert captured["authorization"] is authorization
    assert captured["snapshot_id"] == "dev-snapshot-v1"
    assert captured["start"] == "2023-01-02"
    assert captured["audit_path"] == ledger
