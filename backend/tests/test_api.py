"""API endpoint tests using FastAPI TestClient with run_pipeline mocked."""

import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main
from llm_client import LLMError
from pipeline.verifier import NLIModelUnavailableError
from schemas import CheckResponse

client = TestClient(main.app)


def test_health_endpoint() -> None:
    """GET /api/health returns 200 and {'status': 'ok'}."""
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_examples_endpoint() -> None:
    """GET /api/examples returns 200 and a list of 3 strings."""
    response = client.get("/api/examples")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["examples"], list)
    assert len(body["examples"]) == 3
    assert all(isinstance(item, str) for item in body["examples"])


def test_check_endpoint_valid_request(monkeypatch: Any) -> None:
    """POST /api/check returns 200 and matches CheckResponse schema."""
    sample_output = {
        "question": "Who discovered penicillin?",
        "original_answer": "Alexander Fleming discovered penicillin in 1928.",
        "claims": [
            {
                "claim": "Alexander Fleming discovered penicillin in 1928.",
                "label": "SUPPORTED",
                "confidence": 0.96,
                "reason": "Wikipedia confirms Fleming discovered penicillin in 1928.",
                "evidence": "Alexander Fleming discovered penicillin in 1928.",
                "source_url": "https://en.wikipedia.org/wiki/Penicillin",
            }
        ],
        "corrected_answer": "Alexander Fleming discovered penicillin in 1928.",
        "stats": {
            "total": 1,
            "supported": 1,
            "contradicted": 0,
            "not_enough_info": 0,
        },
        "time_taken_seconds": 1.25,
    }
    monkeypatch.setattr(main, "run_pipeline", lambda *_a, **_kw: sample_output)

    response = client.post(
        "/api/check",
        json={"question": "Who discovered penicillin?", "verifier": "llm"},
    )
    assert response.status_code == 200
    parsed = CheckResponse(**response.json())
    assert parsed.stats.total == 1


def test_check_endpoint_accepts_custom_answer(monkeypatch: Any) -> None:
    """POST /api/check accepts custom_answer without a question."""
    captured: dict[str, Any] = {}

    def fake_pipeline(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "question": "Custom text verification",
            "original_answer": "Albert Einstein won the Nobel Prize in 1921.",
            "claims": [],
            "corrected_answer": "Albert Einstein won the Nobel Prize in 1921.",
            "stats": {"total": 0, "supported": 0, "contradicted": 0, "not_enough_info": 0},
            "time_taken_seconds": 0.5,
        }

    monkeypatch.setattr(main, "run_pipeline", fake_pipeline)
    response = client.post(
        "/api/check",
        json={
            "custom_answer": "Albert Einstein won the Nobel Prize in 1921.",
            "verifier": "llm",
        },
    )
    assert response.status_code == 200
    assert captured["custom_answer"] == "Albert Einstein won the Nobel Prize in 1921."


def test_check_endpoint_rejects_invalid_inputs() -> None:
    """Too short, too long, missing question, and bad verifier all return 422."""
    invalid_payloads = [
        {"question": "Hi", "verifier": "llm"},
        {"question": "x" * 501, "verifier": "llm"},
        {"verifier": "llm"},
        {"question": "Who discovered penicillin?", "verifier": "invalid"},
    ]
    for payload in invalid_payloads:
        response = client.post("/api/check", json=payload)
        assert response.status_code == 422


def test_check_endpoint_returns_502_on_groq_error(monkeypatch: Any) -> None:
    """LLMError returns 502 with JSON detail regardless of error wording."""

    def raise_llm_error(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise LLMError("Upstream provider timed out")

    monkeypatch.setattr(main, "run_pipeline", raise_llm_error)

    response = client.post(
        "/api/check",
        json={"question": "Who discovered penicillin?", "verifier": "llm"},
    )
    assert response.status_code == 502
    body = response.json()
    assert "detail" in body
    assert "Upstream provider timed out" in body["detail"]


def test_check_endpoint_returns_503_when_nli_model_unavailable(
    monkeypatch: Any,
) -> None:
    """NLIModelUnavailableError returns 503 with a clear JSON detail."""

    def raise_nli_unavailable(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise NLIModelUnavailableError("NLI model is offline.")

    monkeypatch.setattr(main, "run_pipeline", raise_nli_unavailable)

    response = client.post(
        "/api/check",
        json={"question": "Who discovered penicillin?", "verifier": "nli"},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "NLI model is offline."}


def test_lifespan_continues_when_nli_preload_fails(monkeypatch: Any) -> None:
    """Server startup logs a warning and stays healthy if NLI preload fails."""

    def fail_preload() -> tuple[Any, Any]:
        raise NLIModelUnavailableError("Offline during startup")

    monkeypatch.setattr(main, "_load_nli_model", fail_preload)

    with TestClient(main.app) as lifespan_client:
        response = lifespan_client.get("/api/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_check_endpoint_returns_500_without_leaking_trace(monkeypatch: Any) -> None:
    """Unexpected internal errors return 500 with generic JSON detail."""

    def raise_unexpected(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise KeyError("secret_internal_debug_key")

    monkeypatch.setattr(main, "run_pipeline", raise_unexpected)

    response = client.post(
        "/api/check",
        json={"question": "Who discovered penicillin?", "verifier": "llm"},
    )
    assert response.status_code == 500
    body = response.json()
    assert body == {"detail": "An internal server error occurred."}
    assert "secret_internal_debug_key" not in response.text


def test_cors_header_present_for_localhost_3000() -> None:
    """Requests from configured origins receive Access-Control-Allow-Origin."""
    for origin in (
        "http://localhost:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
    ):
        response = client.get(
            "/api/health",
            headers={"Origin": origin},
        )
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == origin


def test_check_stream_endpoint_returns_sse_events(monkeypatch: Any) -> None:
    """POST /api/check/stream streams SSE events ending with complete."""
    sample_events = [
        {"type": "status", "stage": "generating", "message": "Generating..."},
        {"type": "answer", "original_answer": "Penicillin was discovered in 1928."},
        {
            "type": "complete",
            "result": {
                "question": "Who discovered penicillin?",
                "original_answer": "Penicillin was discovered in 1928.",
                "claims": [],
                "corrected_answer": "Penicillin was discovered in 1928.",
                "stats": {"total": 0, "supported": 0, "contradicted": 0, "not_enough_info": 0},
                "time_taken_seconds": 0.5,
            },
        },
    ]

    monkeypatch.setattr(main, "run_pipeline_stream", lambda *_a, **_kw: iter(sample_events))

    response = client.post(
        "/api/check/stream",
        json={"question": "Who discovered penicillin?", "verifier": "llm"},
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers.get("content-type", "")
    assert "event: status" in response.text
    assert "event: complete" in response.text


def test_check_stream_endpoint_yields_error_event_on_failure(monkeypatch: Any) -> None:
    """Stream catches pipeline failure and emits an SSE error event."""
    def fail_stream(*_a: Any, **_kw: Any) -> Any:
        raise LLMError("Groq service unavailable")
        yield  # Make it a generator

    monkeypatch.setattr(main, "run_pipeline_stream", fail_stream)

    response = client.post(
        "/api/check/stream",
        json={"question": "Who discovered penicillin?", "verifier": "llm"},
    )
    assert response.status_code == 200
    assert "event: error" in response.text
    assert "Groq service unavailable" in response.text
