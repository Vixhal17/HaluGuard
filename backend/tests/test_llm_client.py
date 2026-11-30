"""Unit tests for llm_client.py and config.py."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from groq import GroqError

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import config
import llm_client


def test_config_groq_model_default_and_env_override(monkeypatch: Any) -> None:
    """GROQ_MODEL defaults to openai/gpt-oss-120b and respects env override."""
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setattr(config, "load_dotenv", lambda *_a, **_kw: False)
    reloaded = importlib.reload(config)
    assert reloaded.GROQ_MODEL == "openai/gpt-oss-120b"

    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    reloaded = importlib.reload(config)
    assert reloaded.GROQ_MODEL == "openai/gpt-oss-20b"

    monkeypatch.delenv("GROQ_MODEL", raising=False)
    importlib.reload(config)


def test_call_llm_retries_twice_then_raises_clear_error(monkeypatch: Any) -> None:
    """Transient Groq failures retry twice (3 total attempts) before raising RuntimeError."""
    attempts = 0
    sleeps: list[float] = []

    class _FailingCompletions:
        def create(self, **_kwargs: Any) -> None:
            nonlocal attempts
            attempts += 1
            raise GroqError("Temporary Groq outage")

    class _FakeGroq:
        def __init__(self, **_kwargs: Any) -> None:
            self.chat = SimpleNamespace(completions=_FailingCompletions())

    monkeypatch.setattr(llm_client, "get_groq_api_key", lambda: "test-key")
    monkeypatch.setattr(llm_client, "Groq", _FakeGroq)
    monkeypatch.setattr(llm_client.time, "sleep", lambda sec: sleeps.append(sec))

    with pytest.raises(llm_client.LLMError, match="failed after 3 attempts"):
        llm_client.call_llm("Say hello")

    assert attempts == 3
    assert len(sleeps) == 2


def test_call_llm_retries_on_empty_response_and_empty_choices(
    monkeypatch: Any,
) -> None:
    """Empty content or empty choices retry twice and raise LLMError."""
    attempts = 0

    class _EmptyCompletions:
        def create(self, **_kwargs: Any) -> SimpleNamespace:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return SimpleNamespace(choices=[])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="   "))]
            )

    class _FakeGroq:
        def __init__(self, **_kwargs: Any) -> None:
            self.chat = SimpleNamespace(completions=_EmptyCompletions())

    monkeypatch.setattr(llm_client, "get_groq_api_key", lambda: "test-key")
    monkeypatch.setattr(llm_client, "Groq", _FakeGroq)
    monkeypatch.setattr(llm_client.time, "sleep", lambda _sec: None)

    with pytest.raises(llm_client.LLMError, match="failed after 3 attempts"):
        llm_client.call_llm("Say hello")

    assert attempts == 3


def test_call_llm_succeeds_on_second_attempt(monkeypatch: Any) -> None:
    """A transient first failure should succeed on the second attempt."""
    attempts = 0

    class _FlakyCompletions:
        def create(self, **_kwargs: Any) -> SimpleNamespace:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise GroqError("Temporary rate limit")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="  Hello!  "))]
            )

    class _FakeGroq:
        def __init__(self, **_kwargs: Any) -> None:
            self.chat = SimpleNamespace(completions=_FlakyCompletions())

    monkeypatch.setattr(llm_client, "get_groq_api_key", lambda: "test-key")
    monkeypatch.setattr(llm_client, "Groq", _FakeGroq)
    monkeypatch.setattr(llm_client.time, "sleep", lambda _sec: None)

    result = llm_client.call_llm("Say hello")
    assert result == "Hello!"
    assert attempts == 2


def test_retry_delay_respects_rate_limit_hint() -> None:
    """RateLimitError retry delay uses Groq's wait hint plus small buffer."""
    from groq import RateLimitError
    import httpx

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    err = RateLimitError("Please try again in 7.5s.", response=resp, body=None)
    assert llm_client._retry_delay_seconds(err, 0) == 8.0
