"""Unit tests for pipeline/run_pipeline.py."""

import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pipeline import run_pipeline as rp
from schemas import CheckResponse


def _mock_pipeline_dependencies(
    monkeypatch: Any,
    verdicts: list[dict[str, Any]],
) -> None:
    """Patch pipeline stages for offline deterministic tests."""
    monkeypatch.setattr(rp, "generate_answer", lambda _q: "Original answer text.")
    monkeypatch.setattr(
        rp,
        "split_claims",
        lambda _a: [f"Claim {i + 1}." for i in range(len(verdicts))],
    )
    monkeypatch.setattr(
        rp,
        "get_evidence",
        lambda c: {"evidence": f"Evidence for {c}", "source_url": "https://en.wikipedia.org/wiki/Test"},
    )
    iterator = iter(verdicts)
    monkeypatch.setattr(rp, "verify_claim", lambda _c, _e: next(iterator))
    monkeypatch.setattr(rp, "correct_answer", lambda a, _vc: f"Corrected: {a}")


def test_run_pipeline_stats_add_up_to_total(monkeypatch: Any) -> None:
    """Supported + contradicted + not_enough_info must equal total and len(claims)."""
    verdicts = [
        {"label": "SUPPORTED", "confidence": 0.9, "reason": "Confirmed."},
        {"label": "CONTRADICTED", "confidence": 0.85, "reason": "Wrong year."},
        {"label": "NOT ENOUGH INFO", "confidence": 0.2, "reason": "Not found."},
    ]
    _mock_pipeline_dependencies(monkeypatch, verdicts)

    result = rp.run_pipeline("Test question?", verifier="llm")
    stats = result["stats"]

    assert stats["supported"] == 1
    assert stats["contradicted"] == 1
    assert stats["not_enough_info"] == 1
    assert (
        stats["supported"] + stats["contradicted"] + stats["not_enough_info"]
        == stats["total"]
        == len(result["claims"])
        == 3
    )


def test_run_pipeline_output_matches_api_schema(monkeypatch: Any) -> None:
    """Output dictionary must validate cleanly against CheckResponse."""
    verdicts = [
        {"label": "SUPPORTED", "confidence": 0.95, "reason": "Confirmed."},
    ]
    _mock_pipeline_dependencies(monkeypatch, verdicts)

    result = rp.run_pipeline("Who was Albert Einstein?", verifier="llm")
    validated = CheckResponse(**result)

    assert validated.question == "Who was Albert Einstein?"
    assert validated.time_taken_seconds >= 0.0
    assert len(validated.claims) == 1


def test_run_pipeline_uses_nli_verifier_when_selected(monkeypatch: Any) -> None:
    """Passing verifier='nli' must invoke verify_claim_nli and skip verify_claim."""
    monkeypatch.setattr(rp, "generate_answer", lambda _q: "Original answer.")
    monkeypatch.setattr(rp, "split_claims", lambda _a: ["Claim 1."])
    monkeypatch.setattr(
        rp,
        "get_evidence",
        lambda _c: {"evidence": "Some evidence.", "source_url": "https://en.wikipedia.org/wiki/Test"},
    )
    monkeypatch.setattr(rp, "correct_answer", lambda a, _vc: a)

    def fail_llm_verifier(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("verify_claim should not be called when verifier='nli'.")

    nli_called = False

    def fake_nli_verifier(_claim: str, _evidence: str) -> dict[str, Any]:
        nonlocal nli_called
        nli_called = True
        return {"label": "SUPPORTED", "confidence": 0.91, "reason": "NLI entailment."}

    monkeypatch.setattr(rp, "verify_claim", fail_llm_verifier)
    monkeypatch.setattr(rp, "verify_claim_nli", fake_nli_verifier)

    result = rp.run_pipeline("Test question?", verifier="nli")
    assert nli_called is True
    assert result["claims"][0]["label"] == "SUPPORTED"


def test_run_pipeline_stream_yields_expected_event_sequence(monkeypatch: Any) -> None:
    """run_pipeline_stream yields status, answer, claims, verified claim, and complete events."""
    verdicts = [
        {"label": "SUPPORTED", "confidence": 0.9, "reason": "Confirmed."},
    ]
    _mock_pipeline_dependencies(monkeypatch, verdicts)

    events = list(rp.run_pipeline_stream("Test question?", verifier="llm"))
    event_types = [e["type"] for e in events]

    assert "status" in event_types
    assert "answer" in event_types
    assert "claims_extracted" in event_types
    assert "claim_verified" in event_types
    assert "complete" in event_types
    assert events[-1]["type"] == "complete"
    assert events[-1]["result"]["original_answer"] == "Original answer text."


def test_run_pipeline_preserves_claim_order_and_supports_custom_answer(
    monkeypatch: Any,
) -> None:
    """Concurrent verification preserves order and custom_answer skips generation."""

    def fail_generate(_q: str) -> str:
        raise AssertionError("generate_answer should not run when custom_answer is set.")

    monkeypatch.setattr(rp, "generate_answer", fail_generate)
    monkeypatch.setattr(rp, "split_claims", lambda _a: ["First.", "Second.", "Third."])
    monkeypatch.setattr(
        rp,
        "get_evidence",
        lambda c: {"evidence": f"Ev {c}", "source_url": "https://en.wikipedia.org/wiki/Test"},
    )
    monkeypatch.setattr(
        rp,
        "verify_claim",
        lambda c, _e: {"label": "SUPPORTED", "confidence": 0.9, "reason": c},
    )
    monkeypatch.setattr(rp, "correct_answer", lambda a, _vc: a)

    result = rp.run_pipeline(
        custom_answer="First. Second. Third.",
        verifier="llm",
    )
    assert [item["claim"] for item in result["claims"]] == [
        "First.",
        "Second.",
        "Third.",
    ]
    assert result["original_answer"] == "First. Second. Third."
    assert result["question"] == "Custom text verification"


def test_run_pipeline_caps_claims_to_max_claims(monkeypatch: Any) -> None:
    """Both run_pipeline and run_pipeline_stream cap claims to MAX_CLAIMS."""
    monkeypatch.setattr(rp, "generate_answer", lambda _q: "Long answer.")
    monkeypatch.setattr(
        rp,
        "split_claims",
        lambda _a: [f"Claim {i + 1}." for i in range(12)],
    )
    monkeypatch.setattr(
        rp,
        "get_evidence",
        lambda c: {"evidence": f"Ev {c}", "source_url": "https://en.wikipedia.org/wiki/Test"},
    )
    monkeypatch.setattr(
        rp,
        "verify_claim",
        lambda c, _e: {"label": "SUPPORTED", "confidence": 0.9, "reason": c},
    )
    monkeypatch.setattr(rp, "correct_answer", lambda a, _vc: a)

    sync_result = rp.run_pipeline("Test question?", verifier="llm")
    assert sync_result["stats"]["total"] == rp.MAX_CLAIMS
    assert len(sync_result["claims"]) == rp.MAX_CLAIMS

    stream_events = list(rp.run_pipeline_stream("Test question?", verifier="llm"))
    complete_event = stream_events[-1]
    assert complete_event["type"] == "complete"
    assert complete_event["result"]["stats"]["total"] == rp.MAX_CLAIMS
    assert len(complete_event["result"]["claims"]) == rp.MAX_CLAIMS
