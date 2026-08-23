"""M0 Web boundary must block all state-changing HTTP requests."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

import src.web.app as web_app_module
from src.data_access import DataAccessDenied
from src.web import jobs
from src.web.app import _is_loopback_client, create_app
from src.web.services import data as data_service
from src.web.services import settings as settings_service


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", "/api/backtest"),
        ("post", "/api/generate"),
        ("post", "/api/optimize/param"),
        ("post", "/api/data/pull"),
        ("post", "/api/anti-overfit/run"),
        ("put", "/api/settings"),
        ("delete", "/api/reports/any-run"),
    ],
)
def test_mutating_web_endpoints_are_blocked_before_job_or_payload(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str
) -> None:
    calls: list[str] = []

    async def must_not_start_job(*_args, **_kwargs):
        calls.append("job")
        raise AssertionError("M0 Web gate must block before a job starts")

    monkeypatch.setattr(jobs, "run_coro_as_job", must_not_start_job)

    with TestClient(create_app()) as client:
        response = client.request(method.upper(), path, json={})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "[BLOCKED] M0 阶段 Web 仅允许只读访问；禁止启动任务或修改状态",
        "credibility": "BLOCKED",
        "blocked_reasons": ["M0 阶段 Web 仅允许只读访问；禁止启动任务或修改状态"],
    }
    assert calls == []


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "TUSHARE_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "QWEN_API_KEY",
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
        },
        "persistence": "BLOCKED",
    }
    assert "must-not-leak" not in repr(result)
    with pytest.raises(DataAccessDenied, match=r"\[BLOCKED\].*设置写入已关闭"):
        asyncio.run(settings_service.set({"TUSHARE_TOKEN": "must-not-persist"}))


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
