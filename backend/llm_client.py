"""Wrapper around the Groq chat completions API with retries and timeout handling."""

import json
import re
import time
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    GroqError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from config import (
    GROQ_MODEL,
    LLM_MAX_RETRIES,
    LLM_RETRY_DELAY_SECONDS,
    LLM_TIMEOUT_SECONDS,
    get_groq_api_key,
)


class LLMError(RuntimeError):
    """Raised when the upstream Groq LLM service fails."""


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    """Compute retry delay, honoring Groq's rate-limit wait hint when present."""
    if isinstance(exc, RateLimitError):
        match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", str(exc), re.I)
        if match:
            return min(max(float(match.group(1)) + 0.5, 2.0), 15.0)
        return 8.0
    return LLM_RETRY_DELAY_SECONDS * (attempt + 1)


def parse_json_response(raw_text: str) -> Any:
    """Parse JSON from an LLM response, tolerating markdown fences or prose."""
    cleaned = raw_text.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    unfenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        return json.loads(unfenced)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(unfenced):
        if char in "{[":
            try:
                parsed, _ = decoder.raw_decode(unfenced, index)
                return parsed
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError("No valid JSON object or array found.", cleaned, 0)


def call_llm(
    prompt: str,
    system: str = "",
    temperature: float = 0.0,
    json_mode: bool = False,
) -> str:
    """Send a prompt to the Groq LLM and return the response text.

    Retries up to LLM_MAX_RETRIES times on transient failures (timeouts,
    rate limits, connection errors, 5xx errors, or empty responses).
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    try:
        api_key = get_groq_api_key()
    except RuntimeError as exc:
        raise LLMError(str(exc)) from exc

    # Disable the SDK's internal retries so retry behavior stays explicit here.
    client = Groq(api_key=api_key, timeout=LLM_TIMEOUT_SECONDS, max_retries=0)

    messages: list[dict[str, str]] = []
    if system.strip():
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    request_kwargs: dict[str, Any] = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        request_kwargs["response_format"] = {"type": "json_object"}

    last_error: Exception | None = None
    total_attempts = LLM_MAX_RETRIES + 1

    for attempt in range(total_attempts):
        try:
            response = client.chat.completions.create(**request_kwargs)
            if not response.choices:
                raise GroqError("Groq returned no completion choices.")
            content = response.choices[0].message.content
            if content is None or not content.strip():
                raise GroqError("Groq returned an empty response.")
            return content.strip()
        except AuthenticationError as exc:
            raise LLMError(
                "Groq authentication failed. Verify GROQ_API_KEY in backend/.env."
            ) from exc
        except (BadRequestError, NotFoundError, PermissionDeniedError) as exc:
            raise LLMError(f"Groq request failed ({type(exc).__name__}): {exc}") from exc
        except APITimeoutError as exc:
            last_error = LLMError(
                f"Groq request timed out after {LLM_TIMEOUT_SECONDS}s."
            )
            last_error.__cause__ = exc
            retry_exc: Exception = exc
        except (RateLimitError, APIConnectionError, APIStatusError, GroqError) as exc:
            last_error = LLMError(f"Groq API error: {exc}")
            last_error.__cause__ = exc
            retry_exc = exc

        if attempt < LLM_MAX_RETRIES:
            time.sleep(_retry_delay_seconds(retry_exc, attempt))

    raise LLMError(
        f"Groq call failed after {total_attempts} attempts: {last_error}"
    ) from last_error
