"""
EU AI Act GraphRAG — conversational demo UI (Streamlit).

A ChatGPT-style chat over the EU AI Act with a glass-box trace under every
answer: routing decision, what was retrieved (seeds, units, scores, traversal),
the exact context sent to the LLM, and the token + latency cost of each stage.
Follow-up questions are condensed into standalone questions (history-aware
retrieval) so the conversation flows naturally.

Public-demo guards: sample questions are served from a pre-computed cache (free,
instant), live questions are rate limited (src/app/guard.py), and dependencies
are health-checked once at startup (src/app/health.py).

Run (from the repo root):  uv run streamlit run src/app/streamlit_app.py
"""

import os
import sys

# Make `src` importable when launched via `streamlit run`.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import groq
import streamlit as st

from src.agent.agent import ask_traced, condense_query
from src.app.cache import SAMPLE_QUERIES, load_cache, lookup
from src.app.guard import RateLimiter, client_ip
from src.app.health import run_checks
from src.retrieval.embed import get_model

REPO_URL = os.environ.get("REPO_URL", "https://github.com/shivananda-golle/eu-reg-graphrag")

st.set_page_config(page_title="EU AI Act GraphRAG", page_icon="⚖️", layout="wide")

STRATEGIES = {
    "Auto (agent decides)": None,
    "Vector (semantic)": "vector",
    "Graph (traversal)": "graph",
    "Hybrid (both)": "hybrid",
}


@st.cache_resource
def _warm() -> dict:
    """Once per process: load the model, build the index if missing, health-check."""
    get_model()  # load the embedding model once, not per message
    # Build the Qdrant index from the baked embeddings if it isn't there yet
    # (fresh container). Cheap — seconds — and only runs once per boot.
    from src.retrieval.index import COLLECTION, build_index, get_client
    if not get_client().collection_exists(COLLECTION):
        build_index()
    return run_checks()


@st.cache_resource
def _limiter() -> RateLimiter:
    return RateLimiter.from_env()  # one limiter shared by every visitor session


@st.cache_resource
def _sample_cache() -> dict:
    return load_cache()


health = _warm()


def render_trace(tr: dict, condensed: str | None, cached: dict | None = None) -> None:
    """Render the per-stage trace under an assistant message."""
    route, retr, gen = tr["route"], tr["retrieve"], tr["generate"]
    route_tokens = route.get("tokens", {}).get("total", 0)
    total_tokens = route_tokens + gen["tokens"]["total"]

    if cached:
        st.info(f"⚡ Instant answer from the sample cache — a real `{cached['strategy']}` run "
                f"generated on {cached['generated_at']} by `{cached['gen_model']}`. "
                "Timings and tokens below are from that run.", icon="💾")
    if retr.get("fallback"):
        st.warning(retr["fallback"], icon="⚠️")

    # One compact line (not st.metric columns, which stack into a screen-tall block on phones).
    mode = "manual" if route.get("manual") else "auto"
    st.caption(f"**{route['strategy']}** ({mode}) · {tr['total_latency']:.2f}s · "
               f"{total_tokens:,} tokens · {retr['n']} retrieved units")

    with st.expander("🔍 Trace — how this answer was produced"):
        if condensed:
            st.caption(f"↻ Retrieved as standalone question: *{condensed}*")

        st.markdown(f"**1. Route → `{route['strategy']}`**")
        if route.get("manual"):
            st.caption("Manual override — router skipped.")
        else:
            st.caption(f"Router chose `{route['strategy']}` · {route['latency']:.2f}s · "
                       f"{route['tokens']['total']} tokens")

        st.markdown(f"**2. Retrieve (`{retr['strategy']}`)** — {retr['n']} units · "
                    f"{retr['latency']:.2f}s · 0 tokens (deterministic)")
        st.dataframe(
            [{"citation": u["citation"], "score": u["score"],
              "via_reference": u["via_reference"], "from_seed": u["from_seed"],
              "snippet": u["snippet"]} for u in retr["units"]],
            width="stretch", hide_index=True,
        )

        st.markdown(f"**3. Generate** — {gen['tokens']['total']} tokens "
                    f"(prompt {gen['tokens']['prompt']} / completion {gen['tokens']['completion']}) · "
                    f"{gen['latency']:.2f}s")
        with st.expander("Exact context sent to the LLM"):
            st.text(gen["context"])


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("Retrieval strategy")
choice = st.sidebar.radio("Pick one, or let the agent decide:", list(STRATEGIES))
st.sidebar.caption("Force a strategy to compare them on the same question.")
if st.sidebar.button("🗑️  Clear chat"):
    st.session_state.messages = []
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("System status")
for check in health.values():
    if check["ok"]:
        st.sidebar.caption(f"✅ {check['label']} — {check['detail']}")
    else:
        st.sidebar.caption(f"⚠️ {check['label']} — unavailable")
if not health["graph"]["ok"]:
    st.sidebar.caption("Graph and hybrid questions fall back to vector search.")
st.sidebar.caption("Checked at startup.")

# ── Header / banner ──────────────────────────────────────────────────────────
st.markdown("### ⚖️ EU AI Act — GraphRAG Assistant")  # h3: fits a phone screen
st.markdown(
    "Ask a compliance question about the **EU AI Act** (Regulation 2024/1689). An agent "
    "retrieves from a **knowledge graph** of the regulation's cross-references plus "
    "**semantic search**, then answers with **article-level citations** — every step is "
    f"shown in the trace. [Source code on GitHub]({REPO_URL})"
)
st.caption("A portfolio project, not legal advice. Always check the official text on EUR-Lex.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content, trace?, condensed?, cached?}

# ── Sample questions (main view, so they're visible on phones) ────────────────
if not st.session_state.messages and "pending" not in st.session_state:
    st.markdown("**Try a sample question** (instant):")
    for i, q in enumerate(SAMPLE_QUERIES):
        if st.button(q, key=f"sample_{i}", width="stretch"):
            st.session_state.pending = q
            st.rerun()

# ── Replay history ───────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("trace"):
            render_trace(msg["trace"], msg.get("condensed"), msg.get("cached"))

# ── New turn ─────────────────────────────────────────────────────────────────
prompt = st.chat_input("Ask about the EU AI Act…") or st.session_state.pop("pending", None)
if prompt:
    strategy = STRATEGIES[choice]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # 1) Sample questions: served from the cache — no LLM call, no rate limit.
        if hit := lookup(_sample_cache(), prompt, strategy):
            cached = {k: hit[k] for k in ("strategy", "generated_at", "gen_model")}
            st.markdown(hit["answer"])
            render_trace(hit["trace"], None, cached)
            st.session_state.messages.append({
                "role": "assistant", "content": hit["answer"], "trace": hit["trace"],
                "condensed": None, "cached": cached,
            })
            st.stop()

        # 2) Live questions spend the shared LLM quota: rate limit first.
        ip = client_ip(st.context.headers, st.context.ip_address)
        if refusal := _limiter().check(ip):
            st.warning(refusal, icon="⏳")
            st.session_state.messages.pop()  # drop the unanswered turn so history stays clean
            st.stop()

        # 3) Live answer.
        with st.spinner("Routing, retrieving, generating…"):
            history = [(m["role"], m["content"]) for m in st.session_state.messages[:-1]]
            standalone = condense_query(history, prompt)
            try:
                result = ask_traced(standalone, strategy)
            except groq.RateLimitError:
                result = None
                error = ("The demo's free LLM quota is used up for the moment (Groq rate "
                         "limit). Please try again in a minute — sample questions still work.")
            except groq.APIError as e:
                result = None
                error = "The language model service is unavailable right now. Please try again shortly."
                print(f"[app] LLM error: {e!r}")
            except Exception as e:  # never show a stack trace to a visitor
                result = None
                error = "Something went wrong while answering. Please try again."
                print(f"[app] unexpected error: {e!r}")
        if result is None:
            st.error(error)
            st.session_state.messages.pop()  # drop the unanswered turn so history stays clean
            st.stop()
        st.markdown(result["answer"])
        condensed = standalone if standalone.strip() != prompt.strip() else None
        render_trace(result["trace"], condensed)

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "trace": result["trace"],
        "condensed": condensed,
    })
