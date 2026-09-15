"""Graph outage handling: degrade to vector search, with a circuit breaker."""

import pytest

from src.agent import agent


@pytest.fixture
def graph_down(monkeypatch):
    calls = {"driver": 0}

    def dead_driver():
        calls["driver"] += 1
        raise ConnectionError("neo4j unreachable")

    def fake_vector(state):
        units = [{"citation": "Article 6(1)", "text": "high-risk ...", "score": 0.9}]
        return {"passages": units, "trace": {"retrieve": agent._retrieval_detail("vector", units, 0.0)}}

    monkeypatch.setattr(agent, "get_driver", dead_driver)
    monkeypatch.setattr(agent, "vector_node", fake_vector)
    monkeypatch.setattr(agent, "_graph_down_until", 0.0)
    return calls


@pytest.mark.parametrize("node, strategy", [(agent.graph_node, "graph"), (agent.hybrid_node, "hybrid")])
def test_graph_outage_falls_back_to_vector(graph_down, node, strategy):
    out = node({"query": "What makes an AI system high-risk?"})
    retrieve = out["trace"]["retrieve"]
    assert out["passages"][0]["citation"] == "Article 6(1)"
    assert retrieve["strategy"] == "vector"
    assert retrieve["fallback_from"] == strategy
    assert "fell back to vector" in retrieve["fallback"]


def test_circuit_breaker_skips_graph_after_failure(graph_down):
    agent.hybrid_node({"query": "q1"})
    agent.hybrid_node({"query": "q2"})
    agent.graph_node({"query": "q3"})
    assert graph_down["driver"] == 1  # only the first request paid for the dead database
