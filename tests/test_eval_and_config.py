"""Judge verdict parsing and per-model reasoning parameters."""

from src.config import reasoning_kw
from src.eval.judge import parse_scores


def test_parse_valid_verdict():
    assert parse_scores('{"faithfulness": 0.9, "correctness": 0.6}') == {
        "faithfulness": 0.9, "correctness": 0.6,
    }
    assert parse_scores('Verdict:\n{"faithfulness": 1, "correctness": 0}') == {
        "faithfulness": 1.0, "correctness": 0.0,
    }


def test_unreadable_verdict_is_none_not_zero():
    # A truncated/empty reply once got silently scored 0.0 — it must be rejected.
    assert parse_scores("") is None
    assert parse_scores(None) is None
    assert parse_scores('{"faithfulness": 0.9}') is None
    assert parse_scores('{"faithfulness": "high", "correctness": 0.5}') is None
    assert parse_scores('{"faithfulness": 9, "correctness": 0.5}') is None


def test_reasoning_kw_per_model_family():
    assert reasoning_kw("openai/gpt-oss-120b") == {"reasoning_effort": "low", "reasoning_format": "hidden"}
    assert reasoning_kw("qwen/qwen3.8-27b") == {"reasoning_effort": "none"}
    assert reasoning_kw("llama-3.3-70b-versatile") == {}  # non-reasoning models reject the params
