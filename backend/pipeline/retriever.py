"""Retrieves and ranks Wikipedia evidence paragraphs for a factual claim."""

from collections import OrderedDict
import re
import threading

import wikipedia
from wikipedia.exceptions import DisambiguationError, PageError, WikipediaException

from llm_client import call_llm

QUERY_SYSTEM_PROMPT = (
    "Convert the factual claim into a short Wikipedia search query of 2 to 5 words "
    "identifying the main subject. Return ONLY the search query with no quotes."
)

MAX_EVIDENCE_CHARS = 1500
TOP_PARAGRAPHS_COUNT = 3
MAX_CACHE_ENTRIES = 256
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "he", "her", "his", "in", "is", "it", "its", "of", "on", "or",
    "she", "that", "the", "their", "they", "this", "to", "was", "were", "with",
})

# Thread-safe bounded cache of raw (content, url) by lowercase search query.
_EVIDENCE_CACHE: OrderedDict[str, tuple[str, str]] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _extract_keywords(text: str) -> set[str]:
    """Return lowercase content words from text for overlap scoring."""
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    content_words = words - STOPWORDS
    return content_words if content_words else words


def _keyword_query(claim: str) -> str:
    """Build a deterministic 2-5 word fallback search query from claim keywords."""
    words = [w for w in re.findall(r"[A-Za-z0-9]+", claim) if w.lower() not in STOPWORDS]
    return " ".join(words[:5]) if words else claim[:60]


def _build_search_query(claim: str) -> str:
    """Use the LLM to write a 2-5 word query, falling back to claim keywords."""
    try:
        query = call_llm(prompt=claim, system=QUERY_SYSTEM_PROMPT, temperature=0.0)
        cleaned = re.sub(r"[\"']", "", query).strip()
        words = cleaned.split()
        if words:
            return " ".join(words[:5])
    except Exception:
        pass
    return _keyword_query(claim)


def _fetch_page(title: str) -> wikipedia.WikipediaPage | None:
    """Fetch a Wikipedia page, trying the first option on disambiguation."""
    try:
        return wikipedia.page(title, auto_suggest=False)
    except DisambiguationError as exc:
        if not exc.options:
            return None
        try:
            return wikipedia.page(exc.options[0], auto_suggest=False)
        except (DisambiguationError, PageError, WikipediaException, Exception):
            return None
    except (PageError, WikipediaException, Exception):
        return None


def _lookup_query(query: str) -> tuple[str, str] | None:
    """Fetch and cache (content, url) for a search query, or None on network error."""
    cache_key = query.lower()
    with _CACHE_LOCK:
        if cache_key in _EVIDENCE_CACHE:
            if isinstance(_EVIDENCE_CACHE, OrderedDict):
                _EVIDENCE_CACHE.move_to_end(cache_key)
            return _EVIDENCE_CACHE[cache_key]

    try:
        titles = wikipedia.search(query, results=3)
    except Exception:
        return None

    page = None
    for title in titles:
        page = _fetch_page(title)
        if page is not None:
            break

    entry = (page.content, page.url) if page is not None else ("", "")
    with _CACHE_LOCK:
        _EVIDENCE_CACHE[cache_key] = entry
        if isinstance(_EVIDENCE_CACHE, OrderedDict):
            _EVIDENCE_CACHE.move_to_end(cache_key)
            while len(_EVIDENCE_CACHE) > MAX_CACHE_ENTRIES:
                _EVIDENCE_CACHE.popitem(last=False)
    return entry


def _select_top_paragraphs(content: str, claim: str) -> str:
    """Include the lead paragraph plus top keyword-overlapping paragraphs (<=1500 chars)."""
    claim_keywords = _extract_keywords(claim)
    paragraphs = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.strip().startswith("==")
    ]
    if not paragraphs:
        return ""

    # Always keep the lead paragraph for entity context, then pick top matches from the rest.
    remaining = sorted(
        enumerate(paragraphs[1:], start=1),
        key=lambda item: (-len(claim_keywords & _extract_keywords(item[1])), item[0]),
    )
    selected = [paragraphs[0]] + [text for _, text in remaining[: TOP_PARAGRAPHS_COUNT - 1]]
    combined = "\n\n".join(selected)
    if len(combined) <= MAX_EVIDENCE_CHARS:
        return combined
    return combined[:MAX_EVIDENCE_CHARS].rsplit(" ", 1)[0].strip()


def get_evidence(claim: str) -> dict[str, str]:
    """Return Wikipedia evidence text and source URL for a factual claim."""
    cleaned_claim = claim.strip()
    if not cleaned_claim:
        return {"evidence": "", "source_url": ""}

    primary_query = _build_search_query(cleaned_claim)
    entry = _lookup_query(primary_query)
    if entry is None:
        return {"evidence": "", "source_url": ""}

    content, source_url = entry
    if not content:
        fallback = _keyword_query(cleaned_claim)
        if fallback and fallback.lower() != primary_query.lower():
            fallback_entry = _lookup_query(fallback)
            if fallback_entry is not None:
                content, source_url = fallback_entry

    if not content:
        return {"evidence": "", "source_url": ""}

    return {
        "evidence": _select_top_paragraphs(content, cleaned_claim),
        "source_url": source_url,
    }
