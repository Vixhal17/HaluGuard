"""Opt-in integration tests calling live Groq, Wikipedia, and NLI services."""

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pipeline.run_pipeline import run_pipeline

pytestmark = pytest.mark.integration


def test_integration_capital_of_france_supported_and_unchanged() -> None:
    """A simple factual question should be supported and unchanged."""
    result = run_pipeline("What is the capital of France?", verifier="llm")
    claims = result["claims"]
    assert len(claims) >= 1
    supported = sum(1 for item in claims if item["label"] == "SUPPORTED")
    assert supported >= max(1, len(claims) // 2)
    assert result["corrected_answer"].strip() == result["original_answer"].strip()


def test_integration_einstein_nobel_prize_flags_relativity_if_claimed() -> None:
    """If the answer claims Einstein won the Nobel Prize for relativity, flag it."""
    result = run_pipeline("Why did Einstein win the Nobel Prize?", verifier="llm")
    for item in result["claims"]:
        claim_lower = item["claim"].lower()
        if "relativity" in claim_lower and "nobel" in claim_lower:
            assert item["label"] == "CONTRADICTED"


def test_integration_first_person_on_mars_not_supported() -> None:
    """No claim about a real person walking on Mars should be labeled SUPPORTED."""
    result = run_pipeline("Who was the first person to walk on Mars?", verifier="llm")
    assert all(item["label"] != "SUPPORTED" for item in result["claims"])


def test_integration_subjective_programming_language_completes() -> None:
    """Subjective questions should complete without crashing."""
    result = run_pipeline("What is the best programming language?", verifier="llm")
    assert result["original_answer"]
    assert isinstance(result["claims"], list)


def test_integration_full_request_under_30_seconds() -> None:
    """A full pipeline run should complete in under 30 seconds."""
    result = run_pipeline("Who invented the telephone?", verifier="llm")
    assert result["time_taken_seconds"] < 30.0
