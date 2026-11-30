"""Application configuration and constants loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
NLI_MODEL_NAME: str = "cross-encoder/nli-deberta-v3-small"
CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000,http://127.0.0.1:3001",
    ).split(",")
    if origin.strip()
]

LLM_TIMEOUT_SECONDS: float = 30.0
LLM_MAX_RETRIES: int = 2
LLM_RETRY_DELAY_SECONDS: float = 1.0
MAX_CLAIMS: int = 8


def get_groq_api_key() -> str:
    """Return the Groq API key from the environment or raise a clear error."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Copy backend/.env.example to backend/.env "
            "and set your Groq API key."
        )
    return api_key
