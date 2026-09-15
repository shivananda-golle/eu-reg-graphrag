"""
Module 6 — print the evaluation scorecard (markdown) straight from results.json.

Docs tables should be pasted from this output, never typed by hand, so published
numbers always match one consistent run (same models, same corpus).

Run:  uv run python -m src.eval.report
"""

import json
from collections import defaultdict

from src.eval.run_eval import RESULTS_PATH, STRATEGIES

METRICS = ("context_recall", "faithfulness", "correctness")


def mean(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):.2f}" if values else "–"


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    strategies = [s for s in STRATEGIES if any(r["strategy"] == s for r in results)]
    by = defaultdict(list)
    for r in results:
        by[r["strategy"]].append(r)

    models = {(r.get("gen_model"), r.get("judge_model")) for r in results}
    print(f"runs: {len(results)} · generator/judge: {', '.join(f'{g} / {j}' for g, j in models)}\n")

    print("| Strategy | Context recall | Faithfulness | Correctness |")
    print("|----------|:--------------:|:------------:|:-----------:|")
    for s in strategies:
        print(f"| {s} | " + " | ".join(mean([r.get(m) for r in by[s]]) for m in METRICS) + " |")

    categories = list(dict.fromkeys(r["category"] for r in results))
    for metric in ("context_recall", "correctness"):
        print(f"\n{metric} by category:\n")
        print("| Category | " + " | ".join(strategies) + " |")
        print("|----------|" + "|".join(":---:" for _ in strategies) + "|")
        for c in categories:
            cells = [mean([r.get(metric) for r in by[s] if r["category"] == c]) for s in strategies]
            print(f"| {c} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
