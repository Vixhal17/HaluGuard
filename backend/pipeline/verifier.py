"""Verifies factual claims against Wikipedia evidence using an LLM or NLI model."""

import json
import math
import threading
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import NLI_MODEL_NAME
from llm_client import call_llm, parse_json_response

VALID_LABELS = frozenset({"SUPPORTED", "CONTRADICTED", "NOT ENOUGH INFO"})

NLI_TO_VERDICT: dict[str, str] = {
    "entailment": "SUPPORTED",
    "contradiction": "CONTRADICTED",
    "neutral": "NOT ENOUGH INFO",
}

VERIFIER_SYSTEM_PROMPT = (
    "You are a strict fact-checking judge. Judge the claim ONLY from the given "
    "evidence text. Never use outside or prior knowledge. "
    "Return ONLY a JSON object with three keys:\n"
    "- \"label\": must be \"SUPPORTED\", \"CONTRADICTED\", or \"NOT ENOUGH INFO\"\n"
    "- \"confidence\": a float from 0.0 to 1.0\n"
    "- \"reason\": one short sentence citing the evidence"
)

_nli_tokenizer: Any = None
_nli_model: Any = None
_NLI_LOCK = threading.Lock()


class NLIModelUnavailableError(RuntimeError):
    """Raised when the local NLI cross-encoder model cannot be loaded."""


def _not_enough_info(reason: str) -> dict[str, Any]:
    """Build a standard NOT ENOUGH INFO result dictionary."""
    return {"label": "NOT ENOUGH INFO", "confidence": 0.0, "reason": reason}


def _load_nli_model() -> tuple[Any, Any]:
    """Lazily load and cache the NLI tokenizer and sequence classifier once."""
    global _nli_tokenizer, _nli_model
    with _NLI_LOCK:
        if _nli_tokenizer is None or _nli_model is None:
            try:
                _nli_tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
                _nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
                _nli_model.eval()
            except Exception as exc:
                _nli_tokenizer = None
                _nli_model = None
                raise NLIModelUnavailableError(
                    f"NLI model '{NLI_MODEL_NAME}' is unavailable: {exc}"
                ) from exc
        return _nli_tokenizer, _nli_model


def _clamp_confidence(value: Any) -> float:
    """Convert a raw confidence value into a finite float clamped between 0.0 and 1.0."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(score):
        return 0.0
    return round(max(0.0, min(1.0, score)), 4)


def verify_claim(claim: str, evidence: str) -> dict[str, Any]:
    """Verify a claim strictly against evidence using the LLM."""
    if not evidence or not evidence.strip():
        return _not_enough_info("No evidence was available to verify this claim.")

    prompt = f"Evidence:\n{evidence.strip()}\n\nClaim:\n{claim.strip()}"
    raw_response = call_llm(
        prompt=prompt,
        system=VERIFIER_SYSTEM_PROMPT,
        temperature=0.0,
        json_mode=True,
    )

    try:
        parsed = parse_json_response(raw_response)
    except (json.JSONDecodeError, TypeError):
        return _not_enough_info("Verifier response could not be parsed as JSON.")

    if not isinstance(parsed, dict):
        return _not_enough_info("Verifier returned an unexpected JSON structure.")

    label = str(parsed.get("label", "")).strip().upper()
    if label not in VALID_LABELS:
        label = "NOT ENOUGH INFO"

    confidence = _clamp_confidence(parsed.get("confidence", 0.0))
    reason = str(parsed.get("reason", "")).strip() or "No reason provided."
    return {"label": label, "confidence": confidence, "reason": reason}


def _score_paragraph_nli(
    paragraph: str,
    claim: str,
    tokenizer: Any,
    model: Any,
) -> dict[str, Any]:
    """Run one NLI forward pass for a single evidence paragraph."""
    inputs = tokenizer(
        paragraph,
        claim,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with _NLI_LOCK:
        with torch.no_grad():
            logits = model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1)

    pred_idx = int(torch.argmax(probs).item())
    confidence = round(float(probs[pred_idx].item()), 4)
    raw_label = str(model.config.id2label.get(pred_idx, "neutral")).strip().lower()
    verdict = NLI_TO_VERDICT.get(raw_label, "NOT ENOUGH INFO")
    return {
        "label": verdict,
        "confidence": confidence,
        "reason": f"NLI model predicted {raw_label} with {confidence:.2f} probability.",
    }


def verify_claim_nli(claim: str, evidence: str) -> dict[str, Any]:
    """Verify each evidence paragraph with the NLI model and aggregate verdicts."""
    if not evidence or not evidence.strip():
        return _not_enough_info("No evidence was available to verify this claim.")

    tokenizer, model = _load_nli_model()
    paragraphs = [p.strip() for p in evidence.strip().split("\n\n") if p.strip()]
    results = [
        _score_paragraph_nli(paragraph, claim.strip(), tokenizer, model)
        for paragraph in paragraphs
    ]

    decisive = [r for r in results if r["label"] in ("SUPPORTED", "CONTRADICTED")]
    pool = decisive if decisive else results
    return max(pool, key=lambda item: float(item["confidence"]))
