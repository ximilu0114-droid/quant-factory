from __future__ import annotations

from src.strategy_factory.generator import generate_strategy
from src.strategy_factory.llm_client import LLMClient
from src.utils.redaction import redact_secrets


def test_redacts_environment_secret_and_common_key_shapes(monkeypatch) -> None:
    monkeypatch.setenv("TUSHARE_TOKEN", "provider-secret-value-123456")
    message = (
        "request failed token=provider-secret-value-123456 "
        "api_key=sk-example_abcdefghijklmnopqrstuvwxyz Authorization: Bearer abc.def"
    )

    redacted = redact_secrets(message)

    assert "provider-secret" not in redacted
    assert "sk-example" not in redacted
    assert "abc.def" not in redacted
    assert redacted.count("<redacted>") >= 3


def test_preserves_non_secret_failure_context() -> None:
    assert redact_secrets("timeout while calling minimax") == "timeout while calling minimax"


def test_generation_failure_never_returns_or_logs_provider_secret(monkeypatch, capsys) -> None:
    secret = "sk-cp-secret-value-abcdefghijklmnopqrstuvwxyz"
    monkeypatch.setenv("MINIMAX_API_KEY", secret)

    class ExplosiveClient(LLMClient):
        backend = "minimax"
        model = "MiniMax-M3"

        def chat(self, *args, **kwargs):
            raise RuntimeError(f"Authorization: Bearer {secret}")

        def is_available(self) -> bool:
            return True

    result = generate_strategy("test", client=ExplosiveClient())
    captured = capsys.readouterr()

    assert secret not in result.error
    assert secret not in result.validation.error
    assert secret not in captured.out
    assert secret not in captured.err
