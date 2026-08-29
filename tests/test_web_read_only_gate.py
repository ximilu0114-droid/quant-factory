"""The local Web boundary permits only the confirmed DEMO mutation allowlist."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

import src.web.app as web_app_module
from src.data_access import DataAccessDenied
from src.web import jobs
from src.web.app import _is_allowed_demo_mutation, _is_loopback_client, create_app
from src.web.services import data as data_service
from src.web.services import settings as settings_service


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", "/api/optimize/param"),
        ("post", "/api/data/pull"),
        ("post", "/api/data/convert"),
        ("post", "/api/optimize/code-iter"),
        ("post", "/api/anti-overfit/run"),
        ("put", "/api/settings"),
    ],
)
def test_retired_mutation_routes_are_not_registered(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str
) -> None:
    calls: list[str] = []

    async def must_not_start_job(*_args, **_kwargs):
        calls.append("job")
        raise AssertionError("Web gate must block before a job starts")

    monkeypatch.setattr(jobs, "run_coro_as_job", must_not_start_job)

    app = create_app()
    registered = {
        (registered_method, getattr(route, "path", ""))
        for route in app.routes
        for registered_method in (getattr(route, "methods", None) or set())
    }
    assert (method.upper(), path) not in registered
    assert calls == []


@pytest.mark.parametrize(
    "path",
    [
        "/api/generate",
        "/api/backtest",
        "/api/optimize/artifact-family",
        "/api/anti-overfit/m7",
    ],
)
def test_demo_routes_reach_strict_request_validation_without_starting_invalid_job(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    calls: list[str] = []

    async def must_not_start_job(*_args, **_kwargs):
        calls.append("job")
        raise AssertionError("invalid request must not start a job")

    monkeypatch.setattr(jobs, "run_coro_as_job", must_not_start_job)

    with TestClient(create_app()) as client:
        response = client.post(path, json={}, headers={"Idempotency-Key": "invalid-demo"})

    assert response.status_code == 422
    assert response.json()["detail"]
    assert calls == []


def test_demo_mutation_allowlist_is_exact() -> None:
    assert _is_allowed_demo_mutation("POST", "/api/generate") is True
    assert _is_allowed_demo_mutation("POST", "/api/backtest") is True
    assert _is_allowed_demo_mutation("POST", "/api/optimize/artifact-family") is True
    assert _is_allowed_demo_mutation("POST", "/api/anti-overfit/m7") is True
    assert _is_allowed_demo_mutation("POST", "/api/universe/upload") is True
    assert _is_allowed_demo_mutation("DELETE", "/api/reports/backtest/run") is True
    assert _is_allowed_demo_mutation("POST", f"/api/jobs/{'a' * 64}/cancel") is True
    assert _is_allowed_demo_mutation("PUT", "/api/generate") is False
    assert _is_allowed_demo_mutation("POST", "/api/generate/extra") is False
    assert _is_allowed_demo_mutation("POST", "/api/optimize/param") is False
    assert _is_allowed_demo_mutation("POST", "/api/jobs/not-a-job/cancel") is False
    assert _is_allowed_demo_mutation("DELETE", "/api/settings") is False


def test_foreign_browser_origin_cannot_submit_demo_mutation() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/backtest",
            json={},
            headers={"Origin": "https://example.test", "Idempotency-Key": "foreign"},
        )

    assert response.status_code == 403
    assert response.json()["credibility"] == "BLOCKED"


def test_read_only_web_methods_remain_available() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/health")
        head_response = client.head("/api/health")
        options_response = client.options("/api/backtest")

    assert response.status_code == 200
    assert head_response.status_code in {200, 405}
    assert options_response.status_code in {200, 204, 405}


def test_read_only_job_history_endpoint_exposes_verified_transition_chain(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_path = tmp_path / "web-jobs.sqlite3"
    monkeypatch.setattr(web_app_module, "WEB_JOB_REGISTRY_PATH", registry_path)

    with TestClient(create_app()) as client:
        registry = jobs._registry()
        submitted = registry.submit(
            name="backtest",
            idempotency_key="web-read-job",
            request_hash="a" * 64,
            actor="local-owner",
        )
        registry.transition(
            job_id=submitted.job_id,
            status="running",
            actor="web-supervisor",
            reason="worker started",
        )
        registry.transition(
            job_id=submitted.job_id,
            status="done",
            actor="web-supervisor",
            reason="worker completed",
            result={"evidence_hash": "b" * 64},
        )
        response = client.get(f"/api/jobs/{submitted.job_id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["job"]["status"] == "done"
    assert [event["status"] for event in payload["events"]] == ["pending", "running", "done"]
    assert payload["events"][-1]["event_hash"] == payload["job"]["latest_event_hash"]


def test_forbidden_stock_st_job_path_is_not_registered() -> None:
    app = create_app()
    paths = {getattr(route, "path", "") for route in app.routes}

    assert "/api/data/pull-st-status" not in paths
    assert not hasattr(data_service, "pull_st_status")


def test_settings_service_never_returns_or_persists_secret_values(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings_service, "_ENV_PATH", tmp_path / "missing.env")
    for key in (
        "TUSHARE_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "QWEN_API_KEY",
        "MINIMAX_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TUSHARE_TOKEN", "must-not-leak")

    result = asyncio.run(settings_service.get())

    assert result == {
        "settings": {},
        "env": {
            "TUSHARE_TOKEN": True,
            "OPENAI_API_KEY": False,
            "ANTHROPIC_API_KEY": False,
            "DEEPSEEK_API_KEY": False,
            "QWEN_API_KEY": False,
            "MINIMAX_API_KEY": False,
        },
        "persistence": "BLOCKED",
    }
    assert "must-not-leak" not in repr(result)
    with pytest.raises(DataAccessDenied, match=r"\[BLOCKED\].*设置写入已关闭"):
        asyncio.run(settings_service.set({"TUSHARE_TOKEN": "must-not-persist"}))


def test_settings_reclassifies_minimax_openai_compat_configuration(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings_service, "_ENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-minimax-secret")
    monkeypatch.setenv("OPENAI_MODEL", "MiniMax-M3")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.minimaxi.com/v1")

    result = asyncio.run(settings_service.get())

    assert result["env"]["OPENAI_API_KEY"] is False
    assert result["env"]["MINIMAX_API_KEY"] is True
    assert "legacy-minimax-secret" not in repr(result)


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("::1", True),
        ("testclient", True),
        ("192.168.1.10", False),
        ("example.test", False),
        (None, False),
    ],
)
def test_web_client_boundary_is_loopback_only(host: str | None, expected: bool) -> None:
    assert _is_loopback_client(host) is expected
