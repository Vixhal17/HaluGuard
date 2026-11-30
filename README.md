# LLM Hallucination Detection and Correction System

A full-stack system that generates an answer to a user's question using an LLM, splits the answer into standalone factual claims, retrieves Wikipedia evidence for each claim, classifies each claim as `SUPPORTED`, `CONTRADICTED`, or `NOT ENOUGH INFO`, and rewrites only the contradicted claims using the retrieved evidence.

## Architecture

```text
+--------------------+      HTTP JSON       +----------------------+
|  Next.js Frontend  | -------------------> |   FastAPI Backend    |
|  (localhost:3000)  | <------------------- |   (localhost:8000)   |
+--------------------+                      +----------+-----------+
                                                       |
                                                       v
    +-------------------------------------------------------------------+
    |                     Verification Pipeline                         |
    |                                                                   |
    |  1. Generator (Groq LLM)                                          |
    |        |                                                          |
    |        v                                                          |
    |  2. Claim Splitter (Groq LLM, JSON mode)                          |
    |        |                                                          |
    |        v                                                          |
    |  3. Wikipedia Retriever (query via Groq + top 3 paragraphs)       |
    |        |                                                          |
    |        v                                                          |
    |  4. Verifier (Groq LLM Judge  OR  cross-encoder/nli-deberta-v3)   |
    |        |                                                          |
    |        v                                                          |
    |  5. Corrector (Groq LLM, edits only CONTRADICTED claims)          |
    +-------------------------------------------------------------------+
```

## Pipeline Steps

1. **Generator (`backend/pipeline/generator.py`)**: Sends the question to Groq (defaults to `openai/gpt-oss-120b`, configurable via `GROQ_MODEL` in `backend/.env`) at temperature `0.7` to generate a 3-6 sentence plain-text answer.
2. **Claim Splitter (`backend/pipeline/claim_splitter.py`)**: Extracts up to 8 (`MAX_CLAIMS`) short, self-contained factual claims at temperature `0.0` in JSON mode, replacing pronouns with entity names and dropping opinions. Extracts JSON even when wrapped in markdown fences or prose, and falls back to sentence splitting if parsing still fails.
3. **Wikipedia Retriever (`backend/pipeline/retriever.py`)**: Uses the LLM to generate a 2-5 word search query (with keyword fallback), queries `wikipedia.search()` and `wikipedia.page(..., auto_suggest=False)`, ranks paragraphs by keyword overlap, and returns up to 3 paragraphs capped at 1500 characters plus the Wikipedia URL. Raw Wikipedia page content is cached in memory per search query so different claims sharing a query still rank paragraphs independently.
4. **Verifier (`backend/pipeline/verifier.py`)**: Supports two selectable verifiers:
   - `llm`: Judges the claim strictly from the retrieved evidence in JSON mode (`temperature=0.0`).
   - `nli`: Runs `cross-encoder/nli-deberta-v3-small` locally via `transformers`, mapping `entailment` -> `SUPPORTED`, `contradiction` -> `CONTRADICTED`, and `neutral` -> `NOT ENOUGH INFO` with softmax probability as confidence.
   - Empty evidence immediately returns `NOT ENOUGH INFO` without calling either model.
5. **Corrector (`backend/pipeline/corrector.py`)**: If no claims are `CONTRADICTED`, returns the original answer unchanged with no LLM call. Otherwise, sends the original answer and only the contradicted claims with their evidence to rewrite inaccurate statements while keeping supported text intact.

## Setup and Run

### Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY=` in `backend/.env` (and optionally `GROQ_MODEL=openai/gpt-oss-120b`), then start the API server:

```powershell
uvicorn main:app --reload --port 8000
```

Endpoints:
- `GET /api/health` -> `{"status": "ok"}`
- `GET /api/examples` -> 3 example questions
- `POST /api/check` -> `{"question": "...", "custom_answer": "...", "verifier": "llm" | "nli"}`
- `POST /api/check/stream` -> Server-Sent Events (SSE) stream of pipeline progress (`status`, `answer`, `claims_extracted`, `claim_verified`, `complete`)

### Frontend (Next.js)

```powershell
cd frontend
npm install
Copy-Item .env.local.example .env.local
npm run dev
```

Open `http://localhost:3000`.

## Running Tests

Unit and API tests mock Groq, Wikipedia, and NLI calls and run offline without an API key (integration tests are skipped by default via `backend/pytest.ini`):

```powershell
cd backend
pytest -v
```

To run the opt-in live integration tests (requires `GROQ_API_KEY` and internet access):

```powershell
cd backend
pytest -m integration -v
```

## Running Evaluation (TruthfulQA)

Run batch evaluation over 50 sampled questions from TruthfulQA (`truthful_qa`, `generation` config) using both verifiers on the same claims and evidence:

```powershell
cd backend
python evaluation/evaluate.py
```

This writes `backend/evaluation/results.csv` with an empty `manual_label` column. After filling in `manual_label` values (`SUPPORTED`, `CONTRADICTED`, or `NOT ENOUGH INFO`), compute precision, recall, and F1 for `CONTRADICTED` detection:

```powershell
python evaluation/evaluate.py --score
```

## Sample Output (`POST /api/check`)

```json
{
  "question": "Who was Albert Einstein and what did he win?",
  "original_answer": "Albert Einstein was a German-born theoretical physicist who developed the theory of relativity. He won the Nobel Prize in Physics in 1921 for his explanation of the photoelectric effect.",
  "claims": [
    {
      "claim": "Albert Einstein was a German-born theoretical physicist.",
      "label": "SUPPORTED",
      "confidence": 0.98,
      "reason": "The Wikipedia article states Albert Einstein was a German-born theoretical physicist.",
      "evidence": "Albert Einstein (14 March 1879 - 18 April 1955) was a German-born theoretical physicist...",
      "source_url": "https://en.wikipedia.org/wiki/Albert_Einstein"
    },
    {
      "claim": "Albert Einstein won the Nobel Prize in Physics in 1921 for his explanation of the photoelectric effect.",
      "label": "SUPPORTED",
      "confidence": 0.97,
      "reason": "The evidence confirms he received the 1921 Nobel Prize in Physics for his services to theoretical physics and discovery of the law of the photoelectric effect.",
      "evidence": "...He received the 1921 Nobel Prize in Physics...",
      "source_url": "https://en.wikipedia.org/wiki/Albert_Einstein"
    }
  ],
  "corrected_answer": "Albert Einstein was a German-born theoretical physicist who developed the theory of relativity. He won the Nobel Prize in Physics in 1921 for his explanation of the photoelectric effect.",
  "stats": {
    "total": 2,
    "supported": 2,
    "contradicted": 0,
    "not_enough_info": 0
  },
  "time_taken_seconds": 3.42
}
```

## Limitations

- **Single knowledge source:** Evidence retrieval relies solely on English Wikipedia; claims about recent events, obscure facts, or non-Wikipedia topics often yield `NOT ENOUGH INFO`.
- **Paragraph truncation:** Retrieval keeps only the top 3 keyword-matching paragraphs capped at 1500 characters, which can miss relevant facts located elsewhere in a long article.
- **NLI context window:** `cross-encoder/nli-deberta-v3-small` truncates combined evidence and claim inputs at 512 tokens and has no multi-hop reasoning across separate articles.
- **Sequential processing:** Claims are retrieved and verified one by one, so answers with many claims take longer.
- **LLM dependency:** Generation, claim splitting, query formulation, LLM verification, and correction require Groq API access and are subject to provider rate limits and model availability.
