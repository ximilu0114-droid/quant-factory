from __future__ import annotations

from pathlib import Path

import pytest

import src.utils.qlib_init as qlib_init_module
from src.data_access import DataAccessDenied, open_legacy_dev_session
from src.research_protocol.runtime import RunAuthorization


def _session(tmp_path: Path, provider: Path, name: str):
    raw = tmp_path / f"raw-{name}"
    raw.mkdir()
    authorization = RunAuthorization(
        run_id=name,
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash="",
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    return open_legacy_dev_session(
        authorization,
        start="2024-01-01",
        end="2024-01-31",
        actor="pytest",
        raw_dir=raw,
        qlib_dir=provider,
        audit_path=tmp_path / f"audit-{name}.sqlite3",
    )


def test_init_qlib_is_idempotent_but_reinitializes_for_a_new_provider(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict] = []
    provider_a = tmp_path / "provider-a"
    provider_b = tmp_path / "provider-b"
    provider_a.mkdir()
    provider_b.mkdir()
    session_a = _session(tmp_path, provider_a, "provider-a")
    session_b = _session(tmp_path, provider_b, "provider-b")

    monkeypatch.setattr(qlib_init_module, "_QLIB_INIT_CONFIG", None)
    monkeypatch.setattr(
        qlib_init_module.qlib,
        "init",
        lambda **kwargs: (
            calls.append(kwargs),
            setattr(qlib_init_module.C, "joblib_backend", "multiprocessing"),
        ),
    )

    qlib_init_module.init_qlib(data_session=session_a, region="CN")
    qlib_init_module.init_qlib(data_session=session_a, region="cn")
    qlib_init_module.init_qlib(data_session=session_b, region="cn")

    assert calls == [
        {
            "provider_uri": str(provider_a.resolve()),
            "region": "cn",
            "clear_mem_cache": True,
        },
        {
            "provider_uri": str(provider_b.resolve()),
            "region": "cn",
            "clear_mem_cache": True,
        },
    ]
    assert qlib_init_module._QLIB_INIT_CONFIG == (
        str(provider_b.resolve()),
        "cn",
    )
    assert qlib_init_module.C.joblib_backend == "threading"


def test_failed_reinitialization_does_not_cache_a_stale_provider(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    provider = tmp_path / "broken-provider"
    provider.mkdir()
    session = _session(tmp_path, provider, "broken-provider")
    monkeypatch.setattr(
        qlib_init_module,
        "_QLIB_INIT_CONFIG",
        ("/previous/provider", "cn"),
    )

    def fail_init(**_kwargs) -> None:
        raise ValueError("broken")

    monkeypatch.setattr(qlib_init_module.qlib, "init", fail_init)

    with pytest.raises(RuntimeError, match="cause=ValueError: broken"):
        qlib_init_module.init_qlib(data_session=session, region="cn")

    assert qlib_init_module._QLIB_INIT_CONFIG is None


def test_init_qlib_rejects_missing_session_before_qlib_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(
        qlib_init_module.qlib,
        "init",
        lambda **kwargs: calls.append(kwargs),
    )

    with pytest.raises(DataAccessDenied, match="缺少 DEV data session"):
        qlib_init_module.init_qlib(data_session=None, region="cn")  # type: ignore[arg-type]

    assert calls == []
