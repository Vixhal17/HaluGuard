"""Unit tests for pipeline/verifier.py."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pipeline import verifier


def test_verify_claim_empty_evidence_skips_llm(monkeypatch: Any) -> None:
    """Empty evidence returns NOT ENOUGH INFO immediately without calling LLM."""

    def fail_if_called(**_kwargs: Any) -> str:
        raise AssertionError("call_llm should not be invoked when evidence is empty.")

    monkeypatch.setattr(verifier, "call_llm", fail_if_called)

    result = verifier.verify_claim("Water boils at 100 C.", "")
    assert result["label"] == "NOT ENOUGH INFO"
    assert result["confidence"] == 0.0


def test_verify_claim_unexpected_label_becomes_not_enough_info(
    monkeypatch: Any,
) -> None:
    """Unexpected label values from the LLM default to NOT ENOUGH INFO."""
    monkeypatch.setattr(
        verifier,
        "call_llm",
        lambda **_kwargs: '{"label": "PARTIALLY_TRUE", "confidence": 0.8, "reason": "Mixed."}',
    )

    result = verifier.verify_claim("Some claim.", "Some evidence.")
    assert result["label"] == "NOT ENOUGH INFO"
    assert result["confidence"] == 0.8


def test_verify_claim_malformed_json_does_not_crash(monkeypatch: Any) -> None:
    """Malformed JSON from the LLM returns a safe NOT ENOUGH INFO fallback."""
    monkeypatch.setattr(verifier, "call_llm", lambda **_kwargs: "{bad json")

    result = verifier.verify_claim("Some claim.", "Some evidence.")
    assert result["label"] == "NOT ENOUGH INFO"
    assert result["confidence"] == 0.0
    assert result["reason"]


def test_verify_claim_extracts_fenced_json_response(monkeypatch: Any) -> None:
    """Markdown-fenced or prose-wrapped JSON should still parse accurately."""
    monkeypatch.setattr(
        verifier,
        "call_llm",
        lambda **_kwargs: 'Result:\n```json\n{"label": "SUPPORTED", "confidence": 0.92, "reason": "Confirmed."}\n```',
    )

    result = verifier.verify_claim("Some claim.", "Some evidence.")
    assert result["label"] == "SUPPORTED"
    assert result["confidence"] == 0.92
    assert result["reason"] == "Confirmed."


def test_verify_claim_clamps_confidence_between_zero_and_one(
    monkeypatch: Any,
) -> None:
    """Confidence values outside [0, 1] or non-numeric are clamped safely."""
    monkeypatch.setattr(
        verifier,
        "call_llm",
        lambda **_kwargs: '{"label": "SUPPORTED", "confidence": 1.8, "reason": "High."}',
    )
    high = verifier.verify_claim("Claim.", "Evidence.")
    assert 0.0 <= high["confidence"] <= 1.0
    assert high["confidence"] == 1.0

    monkeypatch.setattr(
        verifier,
        "call_llm",
        lambda **_kwargs: '{"label": "SUPPORTED", "confidence": -0.4, "reason": "Low."}',
    )
    low = verifier.verify_claim("Claim.", "Evidence.")
    assert 0.0 <= low["confidence"] <= 1.0
    assert low["confidence"] == 0.0

    monkeypatch.setattr(
        verifier,
        "call_llm",
        lambda **_kwargs: '{"label": "SUPPORTED", "confidence": "not-a-number", "reason": "Bad."}',
    )
    invalid = verifier.verify_claim("Claim.", "Evidence.")
    assert invalid["confidence"] == 0.0

    monkeypatch.setattr(
        verifier,
        "call_llm",
        lambda **_kwargs: '{"label": "SUPPORTED", "confidence": NaN, "reason": "NaN."}',
    )
    nan_result = verifier.verify_claim("Claim.", "Evidence.")
    assert nan_result["confidence"] == 0.0
    assert verifier._clamp_confidence(float("inf")) == 0.0


def test_verify_claim_nli_maps_labels_correctly(monkeypatch: Any) -> None:
    """NLI model predictions map entailment/contradiction/neutral to verdict labels."""
    id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

    def fake_tokenizer(*_args: Any, **_kwargs: Any) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([[1, 2]])}

    for logits_values, expected_label in (
        ([0.1, 4.0, 0.2], "SUPPORTED"),
        ([4.0, 0.1, 0.2], "CONTRADICTED"),
        ([0.1, 0.2, 4.0], "NOT ENOUGH INFO"),
    ):
        fake_model = SimpleNamespace(
            config=SimpleNamespace(id2label=id2label),
            __call__=lambda *_a, _vals=logits_values, **_kw: SimpleNamespace(
                logits=torch.tensor([_vals])
            ),
        )

        # Wrap callable on a tiny class because SimpleNamespace is not directly callable.
        class _DummyModel:
            config = SimpleNamespace(id2label=id2label)

            def __call__(self, **_kwargs: Any) -> SimpleNamespace:
                return SimpleNamespace(logits=torch.tensor([logits_values]))

        monkeypatch.setattr(
            verifier, "_load_nli_model", lambda _m=_DummyModel(): (fake_tokenizer, _m)
        )
        result = verifier.verify_claim_nli("Some claim.", "Some evidence.")
        assert result["label"] == expected_label
        assert 0.0 <= result["confidence"] <= 1.0


def test_verify_claim_nli_aggregates_across_paragraphs(monkeypatch: Any) -> None:
    """Paragraph-level NLI picks a decisive match over a neutral intro paragraph."""
    id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
    per_paragraph = iter([[0.1, 0.2, 4.0], [4.0, 0.1, 0.2]])

    def fake_tokenizer(*_args: Any, **_kwargs: Any) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([[1, 2]])}

    class _MultiParaModel:
        config = SimpleNamespace(id2label=id2label)

        def __call__(self, **_kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(logits=torch.tensor([next(per_paragraph)]))

    monkeypatch.setattr(
        verifier, "_load_nli_model", lambda: (fake_tokenizer, _MultiParaModel())
    )

    result = verifier.verify_claim_nli(
        "Einstein won in 1935.",
        "Einstein was a German physicist.\n\nEinstein won the Nobel Prize in 1921.",
    )
    assert result["label"] == "CONTRADICTED"
    assert 0.0 <= result["confidence"] <= 1.0
