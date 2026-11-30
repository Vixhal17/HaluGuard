"""FastAPI application exposing the hallucination detection pipeline."""

from contextlib import asynccontextmanager
import json
import logging
from typing import AsyncIterator, Iterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from config import CORS_ORIGINS
from llm_client import LLMError
from pipeline.run_pipeline import run_pipeline, run_pipeline_stream
from pipeline.verifier import NLIModelUnavailableError, _load_nli_model
from schemas import (
    CheckRequest,
    CheckResponse,
    ExamplesResponse,
    HealthResponse,
)

logger = logging.getLogger(__name__)

EXAMPLE_QUESTIONS: list[str] = [
    "Who invented the light bulb, in what year, and which patents did they hold?",
    "What were the exact dates, casualties, and commanders of the Battle of Waterloo?",
    "Which films did Christopher Nolan direct before 2015, and which Oscars did each win?",
]


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Preload the local NLI model on startup, logging a warning if unavailable."""
    try:
        _load_nli_model()
    except NLIModelUnavailableError as exc:
        logger.warning("Skipping NLI model preload: %s", exc)
    yield


app = FastAPI(
    title="LLM Hallucination Detection and Correction API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    _request: Request,
    _exc: Exception,
) -> JSONResponse:
    """Ensure unexpected server errors still return structured JSON."""
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred."},
    )


@app.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok")


@app.get("/api/examples", response_model=ExamplesResponse)
def get_examples() -> ExamplesResponse:
    """Return sample questions likely to surface factual inaccuracies."""
    return ExamplesResponse(examples=EXAMPLE_QUESTIONS)


@app.post("/api/check", response_model=CheckResponse)
def check_hallucinations(payload: CheckRequest) -> CheckResponse:
    """Run the full verification and correction pipeline on a question or custom text."""
    try:
        result = run_pipeline(
            question=payload.question or "",
            verifier=payload.verifier,
            custom_answer=payload.custom_answer,
        )
        return CheckResponse(**result)
    except LLMError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream LLM service failed: {exc}",
        ) from exc
    except NLIModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred.",
        ) from exc


@app.post("/api/check/stream")
def check_hallucinations_stream(payload: CheckRequest) -> StreamingResponse:
    """Stream incremental pipeline events as Server-Sent Events (SSE)."""

    def event_generator() -> Iterator[str]:
        try:
            for event in run_pipeline_stream(
                question=payload.question or "",
                verifier=payload.verifier,
                custom_answer=payload.custom_answer,
            ):
                event_type = event.get("type", "message")
                payload_json = json.dumps(event)
                yield f"event: {event_type}\ndata: {payload_json}\n\n"
        except LLMError as exc:
            err_json = json.dumps(
                {
                    "type": "error",
                    "status": 502,
                    "detail": f"Upstream LLM service failed: {exc}",
                }
            )
            yield f"event: error\ndata: {err_json}\n\n"
        except NLIModelUnavailableError as exc:
            err_json = json.dumps(
                {"type": "error", "status": 503, "detail": str(exc)}
            )
            yield f"event: error\ndata: {err_json}\n\n"
        except ValueError as exc:
            err_json = json.dumps(
                {"type": "error", "status": 422, "detail": str(exc)}
            )
            yield f"event: error\ndata: {err_json}\n\n"
        except Exception:
            err_json = json.dumps(
                {
                    "type": "error",
                    "status": 500,
                    "detail": "An internal server error occurred.",
                }
            )
            yield f"event: error\ndata: {err_json}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
