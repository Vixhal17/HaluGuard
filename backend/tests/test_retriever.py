"""Unit tests for pipeline/retriever.py."""

from collections import OrderedDict
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import wikipedia

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pipeline import retriever


def test_get_evidence_normal_page_caps_length_and_returns_url(
    monkeypatch: Any,
) -> None:
    """Normal Wikipedia retrieval caps evidence at 1500 chars and includes URL."""
    monkeypatch.setattr(retriever, "_EVIDENCE_CACHE", {})
    monkeypatch.setattr(retriever, "call_llm", lambda **_kwargs: "Albert Einstein")
    monkeypatch.setattr(retriever.wikipedia, "search", lambda *_a, **_kw: ["Albert Einstein"])

    long_paragraph = "Albert Einstein won the Nobel Prize in Physics in 1921. " * 25
    fake_page = SimpleNamespace(
        content="\n".join([long_paragraph, long_paragraph, long_paragraph]),
        url="https://en.wikipedia.org/wiki/Albert_Einstein",
    )
    monkeypatch.setattr(retriever.wikipedia, "page", lambda *_a, **_kw: fake_page)

    result = retriever.get_evidence("Albert Einstein won the Nobel Prize in 1921.")
    assert 0 < len(result["evidence"]) <= 1500
    assert result["source_url"] == "https://en.wikipedia.org/wiki/Albert_Einstein"


def test_get_evidence_disambiguation_uses_first_option(monkeypatch: Any) -> None:
    """DisambiguationError should fall back to fetching the first option."""
    monkeypatch.setattr(retriever, "_EVIDENCE_CACHE", {})
    monkeypatch.setattr(retriever, "call_llm", lambda **_kwargs: "Mercury")
    monkeypatch.setattr(retriever.wikipedia, "search", lambda *_a, **_kw: ["Mercury"])

    def fake_page(title: str, auto_suggest: bool = False) -> SimpleNamespace:
        assert auto_suggest is False
        if title == "Mercury":
            raise wikipedia.exceptions.DisambiguationError(
                "Mercury", ["Mercury (planet)", "Mercury (element)"]
            )
        return SimpleNamespace(
            content="Mercury is the first planet from the Sun.",
            url="https://en.wikipedia.org/wiki/Mercury_(planet)",
        )

    monkeypatch.setattr(retriever.wikipedia, "page", fake_page)

    result = retriever.get_evidence("Mercury is the closest planet to the Sun.")
    assert "Mercury is the first planet" in result["evidence"]
    assert result["source_url"] == "https://en.wikipedia.org/wiki/Mercury_(planet)"


def test_get_evidence_page_error_and_no_results_return_empty(
    monkeypatch: Any,
) -> None:
    """PageError or empty search results should return empty evidence without crashing."""
    monkeypatch.setattr(retriever, "_EVIDENCE_CACHE", {})
    monkeypatch.setattr(retriever, "call_llm", lambda **_kwargs: "Unknown Topic")
    monkeypatch.setattr(retriever.wikipedia, "search", lambda *_a, **_kw: [])

    assert retriever.get_evidence("Unknown topic fact.") == {
        "evidence": "",
        "source_url": "",
    }

    monkeypatch.setattr(retriever, "_EVIDENCE_CACHE", {})
    monkeypatch.setattr(retriever.wikipedia, "search", lambda *_a, **_kw: ["Missing Page"])

    def raise_page_error(*_args: Any, **_kwargs: Any) -> None:
        raise wikipedia.exceptions.PageError("Missing Page")

    monkeypatch.setattr(retriever.wikipedia, "page", raise_page_error)

    assert retriever.get_evidence("Missing page fact.") == {
        "evidence": "",
        "source_url": "",
    }


def test_get_evidence_uses_cache_for_repeated_query(monkeypatch: Any) -> None:
    """Calling get_evidence twice with the same search query hits Wikipedia once."""
    monkeypatch.setattr(retriever, "_EVIDENCE_CACHE", {})
    monkeypatch.setattr(retriever, "call_llm", lambda **_kwargs: "Albert Einstein")

    search_calls = 0
    page_calls = 0

    def fake_search(*_args: Any, **_kwargs: Any) -> list[str]:
        nonlocal search_calls
        search_calls += 1
        return ["Albert Einstein"]

    def fake_page(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        nonlocal page_calls
        page_calls += 1
        return SimpleNamespace(
            content="Albert Einstein was a physicist.",
            url="https://en.wikipedia.org/wiki/Albert_Einstein",
        )

    monkeypatch.setattr(retriever.wikipedia, "search", fake_search)
    monkeypatch.setattr(retriever.wikipedia, "page", fake_page)

    first = retriever.get_evidence("Albert Einstein was a physicist.")
    second = retriever.get_evidence("Albert Einstein was born in Germany.")

    assert first == second
    assert search_calls == 1
    assert page_calls == 1


def test_get_evidence_ranks_paragraphs_per_claim_on_shared_cached_query(
    monkeypatch: Any,
) -> None:
    """Two claims sharing one query reuse the cached page but rank different paragraphs."""
    monkeypatch.setattr(retriever, "_EVIDENCE_CACHE", {})
    monkeypatch.setattr(retriever, "call_llm", lambda **_kwargs: "Albert Einstein")

    page_calls = 0
    paragraphs = [
        "Albert Einstein played violin at chamber music gatherings.",
        "Albert Einstein collected vintage compasses in his study.",
        "Albert Einstein attended lectures in Zurich during his youth.",
        "Albert Einstein enjoyed sailing on lakes during summer holidays.",
        "Albert Einstein was born in Ulm in the Kingdom of Wurttemberg in 1879.",
        "Albert Einstein received the 1921 Nobel Prize in Physics for the photoelectric effect.",
    ]

    monkeypatch.setattr(retriever.wikipedia, "search", lambda *_a, **_kw: ["Albert Einstein"])

    def fake_page(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        nonlocal page_calls
        page_calls += 1
        return SimpleNamespace(
            content="\n".join(paragraphs),
            url="https://en.wikipedia.org/wiki/Albert_Einstein",
        )

    monkeypatch.setattr(retriever.wikipedia, "page", fake_page)

    birth_res = retriever.get_evidence("Albert Einstein was born in Ulm in 1879.")
    nobel_res = retriever.get_evidence(
        "Albert Einstein received the 1921 Nobel Prize in Physics."
    )

    assert page_calls == 1
    assert "born in Ulm" in birth_res["evidence"]
    assert "Nobel Prize in Physics" not in birth_res["evidence"]
    assert "Nobel Prize in Physics" in nobel_res["evidence"]
    assert "born in Ulm" not in nobel_res["evidence"]


def test_get_evidence_always_includes_lead_paragraph(monkeypatch: Any) -> None:
    """The article lead paragraph is kept even when it has zero keyword overlap."""
    monkeypatch.setattr(retriever, "_EVIDENCE_CACHE", {})
    monkeypatch.setattr(retriever, "call_llm", lambda **_kwargs: "Mars")
    monkeypatch.setattr(retriever.wikipedia, "search", lambda *_a, **_kw: ["Mars"])
    monkeypatch.setattr(
        retriever.wikipedia,
        "page",
        lambda *_a, **_kw: SimpleNamespace(
            content="\n".join([
                "Mars is the fourth planet from the Sun.",
                "Olympus Mons is a volcano on the red world.",
                "Rover Curiosity landed in Gale Crater in 2012.",
                "Phobos and Deimos orbit the red world.",
            ]),
            url="https://en.wikipedia.org/wiki/Mars",
        ),
    )

    result = retriever.get_evidence("Curiosity landed in Gale Crater in 2012.")
    assert "fourth planet from the Sun" in result["evidence"]
    assert "Gale Crater" in result["evidence"]


def test_get_evidence_falls_back_to_keyword_query_when_primary_empty(
    monkeypatch: Any,
) -> None:
    """If the LLM query returns no pages, retriever retries with claim keywords."""
    monkeypatch.setattr(retriever, "_EVIDENCE_CACHE", {})
    monkeypatch.setattr(retriever, "call_llm", lambda **_kwargs: "Nonexistent Query")

    seen_queries: list[str] = []

    def fake_search(query: str, results: int = 3) -> list[str]:
        seen_queries.append(query)
        return ["Penicillin"] if "Penicillin" in query else []

    monkeypatch.setattr(retriever.wikipedia, "search", fake_search)
    monkeypatch.setattr(
        retriever.wikipedia,
        "page",
        lambda *_a, **_kw: SimpleNamespace(
            content="Alexander Fleming discovered penicillin in 1928.",
            url="https://en.wikipedia.org/wiki/Penicillin",
        ),
    )

    result = retriever.get_evidence("Fleming discovered Penicillin in 1928.")
    assert len(seen_queries) == 2
    assert "discovered penicillin" in result["evidence"].lower()


def test_get_evidence_cache_evicts_oldest_when_bounded(monkeypatch: Any) -> None:
    """Bounded OrderedDict cache evicts the least recently used query."""
    monkeypatch.setattr(retriever, "_EVIDENCE_CACHE", OrderedDict())
    monkeypatch.setattr(retriever, "MAX_CACHE_ENTRIES", 2)
    monkeypatch.setattr(retriever, "call_llm", lambda prompt, **_kw: prompt)
    monkeypatch.setattr(retriever.wikipedia, "search", lambda q, results=3: [q])
    monkeypatch.setattr(
        retriever.wikipedia,
        "page",
        lambda title, auto_suggest=False: SimpleNamespace(
            content=f"Evidence for {title}.",
            url=f"https://en.wikipedia.org/wiki/{title}",
        ),
    )

    retriever.get_evidence("Alpha")
    retriever.get_evidence("Beta")
    retriever.get_evidence("Gamma")

    assert len(retriever._EVIDENCE_CACHE) == 2
    assert "alpha" not in retriever._EVIDENCE_CACHE
    assert "beta" in retriever._EVIDENCE_CACHE
    assert "gamma" in retriever._EVIDENCE_CACHE
