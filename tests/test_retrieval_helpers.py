"""Deterministic retrieval helpers: explicit seeding, citations, Lucene cleaning, routing."""

from src.agent.router import parse_strategy
from src.retrieval.graph_search import _lucene_clean, cite_from_id, explicit_seeds


def test_explicit_seeds_from_named_provisions():
    assert explicit_seeds("How does Article 6 relate to annex iii?") == ["art_6", "anx_III"]
    assert explicit_seeds("What is a provider?") == []


def test_cite_from_id():
    assert cite_from_id("art_6") == "Article 6"
    assert cite_from_id("anx_III") == "Annex III"
    assert cite_from_id("rct_52") == "Recital 52"
    assert cite_from_id("006.001") == "Article 6(1)"


def test_lucene_clean_drops_stopwords_and_special_chars():
    # "ai"/"system" match nearly every node, and Lucene syntax chars would break the query.
    assert _lucene_clean("What makes an AI system high-risk?") == "high risk"
    assert _lucene_clean('penalties: "Article" (99)!') == "penalties article"


def test_parse_strategy():
    assert parse_strategy("graph") == "graph"
    assert parse_strategy("  Vector.\n") == "vector"
    assert parse_strategy("I'd pick hybrid") == "hybrid"
    assert parse_strategy("") == "hybrid"
    assert parse_strategy(None) == "hybrid"
    assert parse_strategy("keyword search") == "hybrid"
