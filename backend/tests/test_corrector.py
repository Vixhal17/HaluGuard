"""Unit tests for pipeline/corrector.py."""

import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pipeline import corrector


def test_corrector_returns_original_when_no_contradictions(monkeypatch: Any) -> None:
    """When nothing is contradicted, return original unchanged without calling LLM."""

    def fail_if_called(**_kwargs: Any) -> str:
        raise AssertionError("call_llm should not be called when no claims are contradicted.")

    monkeypatch.setattr(corrector, "call_llm", fail_if_called)

    original = "Albert Einstein won the Nobel Prize in Physics in 1921."
    claims = [
        {"claim": original, "label": "SUPPORTED", "evidence": "1921 Nobel Prize in Physics."},
        {"claim": "Einstein played violin.", "label": "NOT ENOUGH INFO", "evidence": ""},
    ]
    assert corrector.correct_answer(original, claims) == original


def test_corrector_sends_only_contradicted_claims_and_evidence(
    monkeypatch: Any,
) -> None:
    """Only CONTRADICTED claims and their evidence should be sent to the corrector LLM."""
    captured: dict[str, str] = {}

    def fake_call_llm(prompt: str, **_kwargs: Any) -> str:
        captured["prompt"] = prompt
        return "Einstein won the Nobel Prize in Physics in 1921."

    monkeypatch.setattr(corrector, "call_llm", fake_call_llm)

    original = "Einstein was born in Germany. He won the Nobel Prize in 1935. He liked sailing."
    claims = [
        {
            "claim": "Einstein was born in Germany.",
            "label": "SUPPORTED",
            "evidence": "Einstein was born in Ulm in the German Empire.",
        },
        {
            "claim": "Einstein won the Nobel Prize in 1935.",
            "label": "CONTRADICTED",
            "evidence": "He received the 1921 Nobel Prize in Physics.",
        },
        {
            "claim": "Einstein liked sailing.",
            "label": "NOT ENOUGH INFO",
            "evidence": "Unrelated sailing note.",
        },
    ]

    corrected = corrector.correct_answer(original, claims)
    assert corrected == "Einstein won the Nobel Prize in Physics in 1921."
    assert "Einstein won the Nobel Prize in 1935." in captured["prompt"]
    assert "He received the 1921 Nobel Prize in Physics." in captured["prompt"]
    assert "Einstein was born in Ulm in the German Empire." not in captured["prompt"]
    assert "Unrelated sailing note." not in captured["prompt"]
    assert "Einstein liked sailing." in captured["prompt"]
