"""Rewrites an LLM answer to fix only claims contradicted by Wikipedia evidence."""

from typing import Any

from llm_client import call_llm

CORRECTOR_SYSTEM_PROMPT = (
    "You revise answers to fix factual errors using provided evidence. "
    "Rules:\n"
    "1. Fix ONLY the claims listed as CONTRADICTED using their evidence.\n"
    "2. Keep all other sentences and wording word for word.\n"
    "3. Do NOT add any new facts beyond what the evidence states.\n"
    "4. Soften any listed NOT ENOUGH INFO claims with hedging such as "
    "\"reportedly\" instead of deleting them.\n"
    "5. Return ONLY the revised plain-text answer with no commentary."
)


def _format_contradicted_claims(contradicted: list[dict[str, Any]]) -> str:
    """Format contradicted claims and their evidence into a clear prompt block."""
    blocks: list[str] = []
    for index, item in enumerate(contradicted, start=1):
        claim = str(item.get("claim", "")).strip()
        evidence = str(item.get("evidence", "")).strip()
        blocks.append(f"{index}. Contradicted Claim: {claim}\n   Evidence: {evidence}")
    return "\n\n".join(blocks)


def correct_answer(answer: str, verified_claims: list[dict[str, Any]]) -> str:
    """Fix only contradicted claims in the answer; return unchanged if none exist."""
    if not answer or not answer.strip():
        return ""

    contradicted = [
        item for item in verified_claims if item.get("label") == "CONTRADICTED"
    ]
    if not contradicted:
        return answer

    prompt_parts = [
        f"Original Answer:\n{answer.strip()}",
        f"Contradicted Claims and Evidence:\n{_format_contradicted_claims(contradicted)}",
    ]

    unverified = [
        str(item.get("claim", "")).strip()
        for item in verified_claims
        if item.get("label") == "NOT ENOUGH INFO" and str(item.get("claim", "")).strip()
    ]
    if unverified:
        bullets = "\n".join(f"- {claim}" for claim in unverified)
        prompt_parts.append(
            f"Unverified Claims (NOT ENOUGH INFO - soften phrasing, do not delete):\n{bullets}"
        )

    return call_llm(
        prompt="\n\n".join(prompt_parts),
        system=CORRECTOR_SYSTEM_PROMPT,
        temperature=0.0,
    )
