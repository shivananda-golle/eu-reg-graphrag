"""Sample-answer cache: matching rules and honesty guards."""

import json

from src.app.cache import SAMPLE_QUERIES, load_cache, lookup, normalize
from src.config import GEN_MODEL


def write_cache(tmp_path, **overrides):
    entry = {"query": "What makes an AI system high-risk?", "answer": "Article 6 ...",
             "strategy": "hybrid", "trace": {}, "gen_model": GEN_MODEL, **overrides}
    path = tmp_path / "cache.json"
    path.write_text(json.dumps([entry]))
    return load_cache(path)


def test_normalize_ignores_case_spacing_and_trailing_punctuation():
    assert normalize("  What makes an AI   system HIGH-RISK? ") == normalize("what makes an ai system high-risk")


def test_auto_mode_hits(tmp_path):
    cache = write_cache(tmp_path)
    assert lookup(cache, "what makes an AI system high-risk", None)["answer"] == "Article 6 ..."


def test_forced_strategy_must_match_cached_run(tmp_path):
    cache = write_cache(tmp_path)
    assert lookup(cache, "What makes an AI system high-risk?", "hybrid") is not None
    assert lookup(cache, "What makes an AI system high-risk?", "vector") is None


def test_stale_model_entries_are_ignored(tmp_path):
    cache = write_cache(tmp_path, gen_model="llama-3.3-70b-versatile")
    assert lookup(cache, "What makes an AI system high-risk?", None) is None


def test_unknown_question_misses(tmp_path):
    assert lookup(write_cache(tmp_path), "What is a provider?", None) is None


def test_missing_cache_file_is_empty(tmp_path):
    assert load_cache(tmp_path / "nope.json") == {}


def test_samples_are_distinct_after_normalization():
    assert len({normalize(q) for q in SAMPLE_QUERIES}) == len(SAMPLE_QUERIES)
