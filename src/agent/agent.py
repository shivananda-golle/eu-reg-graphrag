"""
Module 5 / UI — the agentic RAG pipeline (LangGraph), instrumented for tracing.

    route ──> vector ─┐
          ├> graph  ──┼─> generate ──> END
          └> hybrid ──┘

Each node records timing / tokens / intermediate data into a `trace` field
(merged via a reducer), so the Streamlit UI can show exactly what happened at
every stage. `forced_strategy` lets the UI override the router (manual mode).

Run:  uv run python -m src.agent.agent "your question"
"""

import os
import sys
import threading
import time
from typing import Annotated

from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, StateGraph
from neo4j import GraphDatabase
from typing_extensions import TypedDict

from src.agent.observability import log_run
from src.agent.router import route_with_meta
from src.config import ROUTER_MODEL, reasoning_kw
from src.retrieval.graph_search import ensure_fulltext_index, graph_retrieve
from src.retrieval.hybrid import hybrid_retrieve
from src.retrieval.rag import generate_with_meta
from src.retrieval.search import search

load_dotenv()


def condense_query(history: list[tuple[str, str]], question: str) -> str:
    """Rewrite a follow-up into a standalone question using the conversation, so
    retrieval works on 'what about deployers?' style follow-ups. Returns the
    question unchanged when there's no history."""
    if not history:
        return question
    convo = "\n".join(f"{role}: {content}" for role, content in history[-6:])
    try:
        resp = Groq().chat.completions.create(
            model=ROUTER_MODEL,
            temperature=0,
            max_tokens=512,  # headroom for the model's (hidden) reasoning tokens
            messages=[
                {"role": "system", "content":
                    "Rewrite the user's latest message into a single standalone question "
                    "about the EU AI Act, resolving references like 'it', 'that', 'they'. "
                    "If it is already standalone, return it unchanged. Output only the question."},
                {"role": "user", "content": f"Conversation so far:\n{convo}\n\nLatest message: {question}"},
            ],
            **reasoning_kw(ROUTER_MODEL),
        )
    except Exception as e:  # condensing is a nicety; the raw question still retrieves
        print(f"[condense] failed, using the question as-is: {e!r}")
        return question
    return (resp.choices[0].message.content or "").strip() or question


_driver = None
_driver_lock = threading.Lock()

# Circuit breaker: after a graph failure, skip Neo4j for a while so every request
# doesn't pay the connection timeout while the database is down (e.g. a paused
# free-tier AuraDB instance).
GRAPH_RETRY_AFTER_S = 60
_graph_down_until = 0.0


def get_driver():
    """Lazy Neo4j driver, reused across calls (graph/hybrid strategies)."""
    global _driver
    if _driver is None:
        with _driver_lock:  # concurrent first calls must not open two pools
            if _driver is None:
                driver = GraphDatabase.driver(
                    os.environ["NEO4J_URI"],
                    auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
                    connection_timeout=5,
                    # execute_query retries with backoff for up to 30s by default;
                    # keep short retries for blips but fail fast when the DB is down.
                    max_transaction_retry_time=5,
                )
                try:
                    driver.verify_connectivity()  # not retried: a dead DB fails in ~1s
                    ensure_fulltext_index(driver)
                except Exception:
                    driver.close()
                    raise
                _driver = driver  # publish only once fully initialised
    return _driver


def _merge(a: dict, b: dict) -> dict:
    return {**a, **b}


class AgentState(TypedDict, total=False):
    query: str
    forced_strategy: str | None
    strategy: str
    passages: list
    answer: str
    trace: Annotated[dict, _merge]


def _retrieval_detail(strategy: str, units: list, latency: float) -> dict:
    return {
        "strategy": strategy,
        "latency": latency,
        "n": len(units),
        "context_chars": sum(len(u["text"]) for u in units),
        "units": [
            {
                "citation": u["citation"],
                "score": u.get("score"),
                "via_reference": u.get("via_reference", False),
                "from_seed": u.get("from_seed"),
                "snippet": u["text"][:200].replace("\n", " "),
            }
            for u in units
        ],
    }


def route_node(state: AgentState) -> dict:
    forced = state.get("forced_strategy")
    if forced:
        return {"strategy": forced, "trace": {"route": {"strategy": forced, "manual": True}}}
    try:
        strategy, usage, latency = route_with_meta(state["query"])
    except Exception as e:  # router is an optimisation; hybrid is the best all-rounder
        print(f"[router] failed, defaulting to hybrid: {e!r}")
        return {"strategy": "hybrid", "trace": {"route": {
            "strategy": "hybrid", "manual": False, "error": type(e).__name__,
            "tokens": {"prompt": 0, "completion": 0, "total": 0}, "latency": 0.0}}}
    return {
        "strategy": strategy,
        "trace": {"route": {"strategy": strategy, "manual": False, "tokens": usage, "latency": latency}},
    }


def vector_node(state: AgentState) -> dict:
    t0 = time.time()
    hits = search(state["query"], 5)
    units = [
        {"citation": h.payload["citation"], "text": h.payload["text"], "score": round(h.score, 3)}
        for h in hits
    ]
    return {"passages": units, "trace": {"retrieve": _retrieval_detail("vector", units, time.time() - t0)}}


def _graph_or_fallback(strategy: str, retrieve, state: AgentState) -> dict:
    """Run a Neo4j-backed strategy; if the graph is unreachable, degrade to vector
    search and say so in the trace instead of failing the whole answer."""
    global _graph_down_until
    t0 = time.time()
    if time.time() >= _graph_down_until:
        try:
            units = retrieve(get_driver(), state["query"])
            return {"passages": units,
                    "trace": {"retrieve": _retrieval_detail(strategy, units, time.time() - t0)}}
        except Exception as e:
            print(f"[{strategy}] graph unavailable, falling back to vector: {e!r}")
            _graph_down_until = time.time() + GRAPH_RETRY_AFTER_S
    out = vector_node(state)
    out["trace"]["retrieve"].update(
        fallback_from=strategy, latency=time.time() - t0,
        fallback=f"Knowledge graph unavailable — {strategy} retrieval fell back to vector search.",
    )
    return out


def graph_node(state: AgentState) -> dict:
    return _graph_or_fallback("graph", graph_retrieve, state)


def hybrid_node(state: AgentState) -> dict:
    return _graph_or_fallback("hybrid", hybrid_retrieve, state)


def generate_node(state: AgentState) -> dict:
    answer, usage, latency, context = generate_with_meta(state["query"], state["passages"])
    return {
        "answer": answer,
        "trace": {"generate": {"tokens": usage, "latency": latency,
                               "context_chars": len(context), "context": context}},
    }


def build_agent():
    g = StateGraph(AgentState)
    g.add_node("route", route_node)
    g.add_node("vector", vector_node)
    g.add_node("graph", graph_node)
    g.add_node("hybrid", hybrid_node)
    g.add_node("generate", generate_node)

    g.set_entry_point("route")
    g.add_conditional_edges(
        "route", lambda s: s["strategy"],
        {"vector": "vector", "graph": "graph", "hybrid": "hybrid"},
    )
    for node in ("vector", "graph", "hybrid"):
        g.add_edge(node, "generate")
    g.add_edge("generate", END)
    return g.compile()


AGENT = build_agent()


def ask_traced(query: str, strategy: str | None = None) -> dict:
    """Run the agent and return full state incl. trace. strategy=None -> agent routes.
    Also logs the run to Langfuse (best-effort)."""
    t0 = time.time()
    state = AGENT.invoke({"query": query, "forced_strategy": strategy, "trace": {}})
    state["trace"]["total_latency"] = time.time() - t0
    log_run(query, state)
    return state


def ask(query: str) -> dict:
    return ask_traced(query)


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "What makes an AI system high-risk?"
    result = ask_traced(query)
    tr = result["trace"]
    print(f"Q: {query}")
    print(f"strategy: {result['strategy']} ({'manual' if tr['route'].get('manual') else 'auto'})")
    print(f"retrieved {tr['retrieve']['n']} units in {tr['retrieve']['latency']:.2f}s")
    print(f"generate: {tr['generate']['tokens']['total']} tokens in {tr['generate']['latency']:.2f}s")
    print(f"total: {tr['total_latency']:.2f}s\n")
    print(result["answer"])
