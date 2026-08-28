"""The LLM configuration loader must not expose data-provider credentials."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from src.strategy_factory.llm_client import (
    MiniMaxClient,
    OpenAIClient,
    _load_llm_environment,
    create_client,
)


def test_llm_dotenv_loader_ignores_tushare_credentials(monkeypatch, tmp_path) -> None:
    for key in ("OPENAI_API_KEY", "TUSHARE_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "OPENAI_API_KEY=llm-secret\nTUSHARE_TOKEN=data-secret\n",
        encoding="utf-8",
    )

    _load_llm_environment(env_path)

    assert os.environ["OPENAI_API_KEY"] == "llm-secret"
    assert "TUSHARE_TOKEN" not in os.environ


def test_llm_dotenv_loader_does_not_override_process_environment(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "process-secret")
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=file-secret\n", encoding="utf-8")

    _load_llm_environment(env_path)

    assert os.environ["OPENAI_API_KEY"] == "process-secret"


def test_explicit_real_backend_never_falls_back_to_mock(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY 未配置"):
        create_client("openai")


def test_openai_json_mode_requests_provider_enforced_json(monkeypatch) -> None:
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
                usage=None,
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    client = OpenAIClient(
        api_key="test-key",
        model="gpt-test",
        base_url="https://api.openai.com/v1",
    )

    client.chat("return JSON", system="system", json_mode=True)

    assert captured["response_format"] == {"type": "json_object"}


def test_openai_backend_rejects_minimax_compat_configuration() -> None:
    with pytest.raises(ValueError, match="请选择.*MiniMax"):
        OpenAIClient(
            api_key="test-key",
            model="MiniMax-M3",
            base_url="https://api.minimaxi.com/v1",
        )


def test_minimax_backend_accepts_legacy_openai_compat_environment(monkeypatch) -> None:
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("MINIMAX_MODEL", raising=False)
    monkeypatch.delenv("MINIMAX_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-minimax-key")
    monkeypatch.setenv("OPENAI_MODEL", "MiniMax-M3")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.minimaxi.com/v1")

    client = create_client("minimax")

    assert isinstance(client, MiniMaxClient)
    assert client.api_key == "legacy-minimax-key"
    assert client.model == "MiniMax-M3"
    assert client.base_url == "https://api.minimaxi.com/v1"


def test_minimax_environment_is_isolated_and_defaults_to_cn_m3(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "MINIMAX_API_KEY=minimax-test-secret\n"
        "MINIMAX_MODEL=MiniMax-M3\n"
        "MINIMAX_BASE_URL=https://api.minimaxi.com/v1\n",
        encoding="utf-8",
    )

    _load_llm_environment(env_path)
    client = create_client("minimax")

    assert isinstance(client, MiniMaxClient)
    assert client.model == "MiniMax-M3"
    assert client.base_url == "https://api.minimaxi.com/v1"


def test_minimax_client_separates_reasoning_and_uses_completion_token_limit(monkeypatch) -> None:
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="result-code"))],
                usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 12}),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    client = MiniMaxClient(api_key="test-key")

    response = client.chat("prompt", system="system", max_tokens=321)

    assert response.content == "result-code"
    assert response.usage == {"total_tokens": 12}
    assert captured["client"]["base_url"] == "https://api.minimaxi.com/v1"
    assert captured["model"] == "MiniMax-M3"
    assert captured["max_completion_tokens"] == 321
    assert captured["extra_body"] == {"reasoning_split": True}
