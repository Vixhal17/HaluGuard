"""Generates an initial plain-text answer to a user question using the LLM."""

from llm_client import call_llm

GENERATOR_SYSTEM_PROMPT = (
    "You are a knowledgeable assistant. Answer the user's question in plain "
    "prose of 3 to 6 sentences. Do not use bullet points, headings, or markdown."
)


def generate_answer(question: str) -> str:
    """Generate a 3 to 6 sentence plain-text answer for the given question."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must be a non-empty string.")

    return call_llm(
        prompt=cleaned_question,
        system=GENERATOR_SYSTEM_PROMPT,
        temperature=0.7,
    )
