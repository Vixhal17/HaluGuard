"""Orchestrates the full hallucination detection and correction pipeline."""

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any, Callable, Iterator

from config import MAX_CLAIMS
from pipeline.claim_splitter import split_claims
from pipeline.corrector import correct_answer
from pipeline.generator import generate_answer
from pipeline.retriever import get_evidence
from pipeline.verifier import verify_claim, verify_claim_nli

VALID_VERIFIERS = frozenset({"llm", "nli"})
MAX_WORKERS = 3


def _verify_single_claim(
    claim_text: str,
    verify_fn: Callable[[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Retrieve Wikipedia evidence and verify one factual claim."""
    retrieval = get_evidence(claim_text)
    evidence = retrieval["evidence"]
    verdict = verify_fn(claim_text, evidence)
    return {
        "claim": claim_text,
        "label": verdict["label"],
        "confidence": verdict["confidence"],
        "reason": verdict["reason"],
        "evidence": evidence,
        "source_url": retrieval["source_url"],
    }


def run_pipeline(
    question: str = "",
    verifier: str = "llm",
    custom_answer: str | None = None,
) -> dict[str, Any]:
    """Run generation (or custom text input), splitting, retrieval, verification, and correction."""
    verifier_mode = verifier.strip().lower()
    if verifier_mode not in VALID_VERIFIERS:
        raise ValueError(
            f"Unsupported verifier '{verifier}'. Choose 'llm' or 'nli'."
        )

    cleaned_custom = custom_answer.strip() if custom_answer else ""
    cleaned_question = question.strip()
    if not cleaned_custom and not cleaned_question:
        raise ValueError("Provide a non-empty question or custom answer.")

    start_time = time.perf_counter()

    if cleaned_custom:
        original_answer = cleaned_custom
        display_question = cleaned_question or "Custom text verification"
    else:
        original_answer = generate_answer(cleaned_question)
        display_question = cleaned_question

    claim_texts = split_claims(original_answer)[:MAX_CLAIMS]
    verify_fn = verify_claim_nli if verifier_mode == "nli" else verify_claim

    if len(claim_texts) <= 1:
        verified_claims = [
            _verify_single_claim(claim_text, verify_fn) for claim_text in claim_texts
        ]
    else:
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(claim_texts))) as pool:
            verified_claims = list(
                pool.map(lambda c: _verify_single_claim(c, verify_fn), claim_texts)
            )

    corrected_answer = correct_answer(original_answer, verified_claims)

    stats = {
        "total": len(verified_claims),
        "supported": sum(1 for item in verified_claims if item["label"] == "SUPPORTED"),
        "contradicted": sum(
            1 for item in verified_claims if item["label"] == "CONTRADICTED"
        ),
        "not_enough_info": sum(
            1 for item in verified_claims if item["label"] == "NOT ENOUGH INFO"
        ),
    }

    return {
        "question": display_question,
        "original_answer": original_answer,
        "claims": verified_claims,
        "corrected_answer": corrected_answer,
        "stats": stats,
        "time_taken_seconds": round(time.perf_counter() - start_time, 2),
    }


def run_pipeline_stream(
    question: str = "",
    verifier: str = "llm",
    custom_answer: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield incremental pipeline events (status, answer, claims, verified claim, correction, complete)."""
    verifier_mode = verifier.strip().lower()
    if verifier_mode not in VALID_VERIFIERS:
        raise ValueError(
            f"Unsupported verifier '{verifier}'. Choose 'llm' or 'nli'."
        )

    cleaned_custom = custom_answer.strip() if custom_answer else ""
    cleaned_question = question.strip()
    if not cleaned_custom and not cleaned_question:
        raise ValueError("Provide a non-empty question or custom answer.")

    start_time = time.perf_counter()

    if cleaned_custom:
        original_answer = cleaned_custom
        display_question = cleaned_question or "Custom text verification"
        yield {
            "type": "answer",
            "original_answer": original_answer,
            "question": display_question,
        }
    else:
        yield {
            "type": "status",
            "stage": "generating",
            "message": "Generating answer with LLM...",
        }
        original_answer = generate_answer(cleaned_question)
        display_question = cleaned_question
        yield {
            "type": "answer",
            "original_answer": original_answer,
            "question": display_question,
        }

    yield {
        "type": "status",
        "stage": "splitting",
        "message": "Extracting factual claims...",
    }
    claim_texts = split_claims(original_answer)[:MAX_CLAIMS]
    yield {
        "type": "claims_extracted",
        "claims": claim_texts,
        "total": len(claim_texts),
    }

    verify_fn = verify_claim_nli if verifier_mode == "nli" else verify_claim
    verified_claims: list[dict[str, Any]] = []

    for index, claim_text in enumerate(claim_texts):
        yield {
            "type": "status",
            "stage": "verifying",
            "message": f"Verifying claim {index + 1} of {len(claim_texts)} against Wikipedia...",
            "index": index,
            "total": len(claim_texts),
        }
        single_result = _verify_single_claim(claim_text, verify_fn)
        verified_claims.append(single_result)
        yield {
            "type": "claim_verified",
            "claim": single_result,
            "index": index,
            "total": len(claim_texts),
        }

    yield {
        "type": "status",
        "stage": "correcting",
        "message": "Synthesizing corrected answer...",
    }
    corrected_answer = correct_answer(original_answer, verified_claims)

    stats = {
        "total": len(verified_claims),
        "supported": sum(1 for item in verified_claims if item["label"] == "SUPPORTED"),
        "contradicted": sum(
            1 for item in verified_claims if item["label"] == "CONTRADICTED"
        ),
        "not_enough_info": sum(
            1 for item in verified_claims if item["label"] == "NOT ENOUGH INFO"
        ),
    }

    final_payload = {
        "question": display_question,
        "original_answer": original_answer,
        "claims": verified_claims,
        "corrected_answer": corrected_answer,
        "stats": stats,
        "time_taken_seconds": round(time.perf_counter() - start_time, 2),
    }

    yield {
        "type": "complete",
        "result": final_payload,
    }
