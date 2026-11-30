"""Splits a generated answer into standalone, verifiable factual claims."""

import json
import re
from typing import Any

from config import MAX_CLAIMS
from llm_client import call_llm, parse_json_response

CLAIM_SPLITTER_SYSTEM_PROMPT = (
    "You extract atomic factual claims from text. "
    "Return ONLY a JSON object with a single key \"claims\" containing a JSON "
    "list of short, self-contained factual claims, for example: "
    "{\"claims\": [\"Claim one.\", \"Claim two.\"]}. "
    "Rules:\n"
    "1. Each claim must state one clear fact.\n"
    "2. Replace all pronouns (he, she, it, they, his, her, their) with the "
    "specific person or entity name so each claim stands alone.\n"
    "3. Drop opinions, subjective judgments, and filler.\n"
    f"4. Extract at most {MAX_CLAIMS} of the most important verifiable facts "
    "(prioritizing specific names, dates, numbers, and key assertions).\n"
    "5. Output valid JSON only."
)


def _split_into_sentences(text: str) -> list[str]:
    """Fallback splitter used when LLM output cannot be parsed as JSON."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _extract_claims_from_json(raw_response: str) -> list[str]:
    """Parse a JSON list of claims from either a list or a dict wrapper."""
    parsed: Any = parse_json_response(raw_response)

    if isinstance(parsed, dict):
        # Groq json_mode requires a top-level JSON object rather than an array.
        raw_claims = parsed.get("claims")
        if raw_claims is None:
            raw_claims = next(
                (value for value in parsed.values() if isinstance(value, list)),
                None,
            )
    elif isinstance(parsed, list):
        raw_claims = parsed
    else:
        raise ValueError("Parsed JSON is neither a list nor an object.")

    if not isinstance(raw_claims, list):
        raise ValueError("JSON response does not contain a list of claims.")

    return [str(item).strip() for item in raw_claims if str(item).strip()]


def split_claims(answer: str) -> list[str]:
    """Split an answer into standalone factual claims, falling back to sentences."""
    cleaned_answer = answer.strip()
    if not cleaned_answer:
        return []

    raw_response = call_llm(
        prompt=f"Extract factual claims from this text:\n\n{cleaned_answer}",
        system=CLAIM_SPLITTER_SYSTEM_PROMPT,
        temperature=0.0,
        json_mode=True,
    )

    try:
        claims = _extract_claims_from_json(raw_response)
        return claims if claims else _split_into_sentences(cleaned_answer)
    except (json.JSONDecodeError, ValueError, TypeError):
        return _split_into_sentences(cleaned_answer)
