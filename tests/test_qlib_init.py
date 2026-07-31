from __future__ import annotations

from pathlib import Path

import pytest

import src.utils.qlib_init as qlib_init_module


def test_init_qlib_is_idempotent_but_reinitializes_for_a_new_provider(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict] = []
    provider_a = tmp_path / "provider-a"
    provider_b = tmp_path / "provider-b"
    provider_a.mkdir()
    provider_b.mkdir()

    monkeypatch.setattr(qlib_init_module, "_QLIB_INIT_CONFIG", None)
    monkeypatch.setattr(
        qlib_init_module.qlib,
        "init",
        lambda **kwargs: (
            calls.append(kwargs),
            setattr(qlib_init_module.C, "joblib_backend", "multiprocessing"),
        ),
    )

    qlib_init_module.init_qlib(provider_a, region="CN")
    qlib_init_module.init_qlib(provider_a / ".", region="cn")
    qlib_init_module.init_qlib(provider_b, region="cn")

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
    monkeypatch.setattr(
        qlib_init_module,
        "_QLIB_INIT_CONFIG",
        ("/previous/provider", "cn"),
    )

    def fail_init(**_kwargs) -> None:
        raise ValueError("broken")

    monkeypatch.setattr(qlib_init_module.qlib, "init", fail_init)

    with pytest.raises(RuntimeError, match="Qlib 初始化失败"):
        qlib_init_module.init_qlib(provider, region="cn")

    assert qlib_init_module._QLIB_INIT_CONFIG is None
