"""Unit tests for pipeline/claim_splitter.py."""

import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pipeline import claim_splitter


def test_split_claims_parses_valid_json_object(monkeypatch: Any) -> None:
    """Valid JSON object with a claims list should be parsed cleanly."""
    monkeypatch.setattr(
        claim_splitter,
        "call_llm",
        lambda **_kwargs: '{"claims": ["Einstein was born in Ulm.", "Einstein won the Nobel Prize in 1921."]}',
    )

    claims = claim_splitter.split_claims("Some answer text.")
    assert claims == [
        "Einstein was born in Ulm.",
        "Einstein won the Nobel Prize in 1921.",
    ]


def test_split_claims_parses_valid_json_array(monkeypatch: Any) -> None:
    """Top-level JSON array should also be parsed cleanly."""
    monkeypatch.setattr(
        claim_splitter,
        "call_llm",
        lambda **_kwargs: '["Paris is in France.", "Paris is on the Seine."]',
    )

    claims = claim_splitter.split_claims("Some answer text.")
    assert claims == ["Paris is in France.", "Paris is on the Seine."]


def test_split_claims_falls_back_on_invalid_json(monkeypatch: Any) -> None:
    """Plain text or malformed JSON should fall back to sentence splitting."""
    monkeypatch.setattr(
        claim_splitter,
        "call_llm",
        lambda **_kwargs: "Not valid JSON at all.",
    )

    claims = claim_splitter.split_claims(
        "Albert Einstein was a physicist. He won the 1921 Nobel Prize."
    )
    assert claims == [
        "Albert Einstein was a physicist.",
        "He won the 1921 Nobel Prize.",
    ]


def test_split_claims_extracts_json_with_surrounding_text(
    monkeypatch: Any,
) -> None:
    """Valid JSON wrapped in markdown fences or prose should be extracted cleanly."""
    monkeypatch.setattr(
        claim_splitter,
        "call_llm",
        lambda **_kwargs: 'Here are the claims:\n```json\n{"claims": ["Claim one."]}\n```',
    )

    claims = claim_splitter.split_claims("First sentence. Second sentence.")
    assert claims == ["Claim one."]


def test_split_claims_empty_answer_returns_empty_list(monkeypatch: Any) -> None:
    """Empty or whitespace-only answers return an empty list without calling LLM."""

    def fail_if_called(**_kwargs: Any) -> str:
        raise AssertionError("call_llm should not be called for empty answers.")

    monkeypatch.setattr(claim_splitter, "call_llm", fail_if_called)

    assert claim_splitter.split_claims("") == []
    assert claim_splitter.split_claims("   \n  ") == []
