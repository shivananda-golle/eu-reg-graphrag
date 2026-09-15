"""
Seed the sample-question cache from real agent runs (auto routing).

Refuses to write an entry produced by a degraded run (graph fallback), so the
cache always reflects the system working as designed. Re-run after changing the
generator model or the corpus.

Run:  uv run python -m src.app.seed_cache
"""

import json
from datetime import datetime, timezone

from src.agent.agent import ask_traced
from src.app.cache import CACHE_PATH, SAMPLE_QUERIES
from src.config import GEN_MODEL, ROUTER_MODEL


def main() -> None:
    entries = []
    for query in SAMPLE_QUERIES:
        result = ask_traced(query)
        trace = result["trace"]
        if fallback := trace["retrieve"].get("fallback"):
            raise SystemExit(f"refusing to cache a degraded run for {query!r}: {fallback}")
        entries.append({
            "query": query,
            "answer": result["answer"],
            "strategy": result["strategy"],
            "trace": trace,
            "gen_model": GEN_MODEL,
            "router_model": ROUTER_MODEL,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        })
        cites = [u["citation"] for u in trace["retrieve"]["units"]]
        print(f"  [{result['strategy']:<6}] {query}\n           {len(cites)} units: {cites[:6]}…")

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(entries)} entries -> {CACHE_PATH}")


if __name__ == "__main__":
    main()
