"""Corpus invariants on the built artifacts (parser output, chunks, graph edges).

These pin the numbers the evaluation was run on, so a parser or chunker change
that silently alters the corpus fails loudly. Skipped when the data layer hasn't
been built (data/processed is gitignored).
"""

import json
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

from src.graph.load_references import build_edges
from src.ingestion.parse_ai_act import cell_label_text
from src.retrieval.chunk import build_chunks

DOC_PATH = Path("data/processed/ai_act.json")
needs_corpus = pytest.mark.skipif(not DOC_PATH.exists(), reason="corpus not built")


@pytest.fixture(scope="module")
def doc():
    return json.loads(DOC_PATH.read_text(encoding="utf-8"))


def test_cell_label_text_handles_leading_spacer_cell():
    two_cell = BeautifulSoup("<tr><td>1.</td><td>Biometrics</td></tr>", "lxml").find("tr")
    spacer = BeautifulSoup("<tr><td> </td><td>1.</td><td>Machinery</td></tr>", "lxml").find("tr")
    assert cell_label_text(two_cell.find_all("td")) == ("1.", "Biometrics")
    assert cell_label_text(spacer.find_all("td")) == ("1.", "Machinery")
    empty = BeautifulSoup("<tr><td></td><td>1.</td></tr>", "lxml").find("tr")
    assert cell_label_text(empty.find_all("td")) is None


@needs_corpus
def test_structure_counts(doc):
    assert len(doc["articles"]) == 113
    assert sum(len(a["paragraphs"]) for a in doc["articles"]) == 519
    assert len(doc["recitals"]) == 180
    assert len(doc["annexes"]) == 13
    assert doc["source_url"].startswith("https://eur-lex.europa.eu/")


@needs_corpus
def test_chunks(doc):
    chunks = build_chunks(doc)
    assert len(chunks) == 1022
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    assert max(len(c["text"]) for c in chunks) < 5000  # long list-articles are sub-chunked
    provider = [c for c in chunks if c["citation"] == "Article 3 (3)"]
    assert provider and "provider" in provider[0]["text"]


@needs_corpus
def test_every_chunk_maps_to_a_graph_node(doc):
    node_ids = (
        {p["para_id"] for a in doc["articles"] for p in a["paragraphs"]}
        | {f"rct_{r['number']}" for r in doc["recitals"]}
        | {x["id"] for x in doc["annexes"]}
    )
    assert {c["node_id"] for c in build_chunks(doc)} <= node_ids


@needs_corpus
def test_reference_edges(doc):
    edges = {
        (r["source_id"], r["target_id"])
        for rows in build_edges(doc).values() for r in rows
    }
    assert len(edges) == 416
    # the headline path: Article 6's classification rules point to the Annex III list
    assert any(s.startswith("006.") and t == "anx_III" for s, t in edges)
