"""Pydantic request and response schemas for the FastAPI endpoints."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

VerdictLabel = Literal["SUPPORTED", "CONTRADICTED", "NOT ENOUGH INFO"]
VerifierType = Literal["llm", "nli"]


class CheckRequest(BaseModel):
    """Input payload for checking hallucinations in an answer or question."""

    question: (
        Annotated[
            str,
            StringConstraints(strip_whitespace=True, min_length=5, max_length=500),
        ]
        | None
    ) = None
    custom_answer: (
        Annotated[
            str,
            StringConstraints(strip_whitespace=True, min_length=10, max_length=3000),
        ]
        | None
    ) = None
    verifier: VerifierType = "llm"

    @model_validator(mode="after")
    def validate_input_present(self) -> "CheckRequest":
        """Ensure either a question or custom answer text is provided."""
        if self.question is None and self.custom_answer is None:
            raise ValueError("Provide either 'question' or 'custom_answer'.")
        return self


class ClaimResult(BaseModel):
    """Verification outcome and Wikipedia evidence for a single claim."""

    claim: str
    label: VerdictLabel
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    evidence: str
    source_url: str


class PipelineStats(BaseModel):
    """Summary counts of claim verification labels."""

    total: int = Field(ge=0)
    supported: int = Field(ge=0)
    contradicted: int = Field(ge=0)
    not_enough_info: int = Field(ge=0)


class CheckResponse(BaseModel):
    """Full pipeline output returned by POST /api/check."""

    question: str
    original_answer: str
    claims: list[ClaimResult]
    corrected_answer: str
    stats: PipelineStats
    time_taken_seconds: float = Field(ge=0.0)


class HealthResponse(BaseModel):
    """Response model for GET /api/health."""

    status: str


class ExamplesResponse(BaseModel):
    """Response model for GET /api/examples."""

    examples: list[str]
