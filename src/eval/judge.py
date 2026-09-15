"""
Module 6, task 6.3a — lightweight LLM-as-judge for answer quality.

Scores each result (in data/eval/results.json) on two axes, 0.0–1.0:
  - faithfulness: is every claim in the answer supported by the retrieved context?
  - correctness : does the answer match the key facts of the reference answer?

Uses a DIFFERENT model family than the generator (src/config.py: Qwen judges the
gpt-oss answers) to avoid self-preference.
Resumable: skips results already scored; saves after each.

Run (repeat until DONE):  uv run python -m src.eval.judge
"""

import json
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from src.config import JUDGE_MODEL, reasoning_kw

load_dotenv()

RESULTS_PATH = Path("data/eval/results.json")
CTX_CHARS = 4000  # cap context in the judge prompt to stay token-safe
PARSE_ATTEMPTS = 2

SYSTEM = (
    "You are a strict evaluator of answers about the EU AI Act. Score two things, "
    "each a number from 0.0 to 1.0:\n"
    "- faithfulness: is every factual claim in the ANSWER supported by the CONTEXT? "
    "1.0 = fully grounded, 0.0 = mostly unsupported/hallucinated.\n"
    "- correctness: does the ANSWER match the key facts in the REFERENCE answer? "
    "1.0 = matches the reference, 0.0 = wrong or missing the point.\n"
    'Respond with ONLY JSON: {"faithfulness": <float>, "correctness": <float>}'
)


def parse_scores(text: str | None) -> dict | None:
    """Both scores from the judge's reply, or None if it isn't a valid verdict.
    An unreadable reply must never be recorded as a 0.0 score."""
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else {}
        scores = {k: float(data[k]) for k in ("faithfulness", "correctness")}
    except (ValueError, KeyError, TypeError):
        return None
    return scores if all(0.0 <= v <= 1.0 for v in scores.values()) else None


def score(client: Groq, row: dict) -> dict | None:
    context = "\n".join(row["contexts"])[:CTX_CHARS] or "(no context retrieved)"
    user = (
        f"QUESTION:\n{row['question']}\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"ANSWER:\n{row['answer']}\n\n"
        f"REFERENCE:\n{row['reference_answer']}"
    )
    for _ in range(PARSE_ATTEMPTS):
        resp = client.chat.completions.create(
            model=JUDGE_MODEL,
            temperature=0,
            # Groq counts max_tokens against the per-minute token quota, so keep it
            # tight: the verdict is ~20 tokens.
            max_tokens=300,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            **reasoning_kw(JUDGE_MODEL),
        )
        if (scores := parse_scores(resp.choices[0].message.content)) is not None:
            return scores
    return None


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    todo = [r for r in results if "faithfulness" not in r]
    print(f"{len(results) - len(todo)} scored, {len(todo)} to judge")

    client = Groq(max_retries=6)  # SDK backs off on 429s, honouring retry-after
    unscored = 0
    for row in todo:
        s = score(client, row)
        if s is None:
            unscored += 1
            print(f"  [{row['id']:<5} {row['strategy']:<7}] no valid verdict — left unscored")
            continue
        row.update(s, judge_model=JUDGE_MODEL)
        RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [{row['id']:<5} {row['strategy']:<7}] faith={s['faithfulness']:.2f} corr={s['correctness']:.2f}")

    if unscored:
        raise SystemExit(f"{unscored} runs unscored — re-run to retry them")
    print(f"DONE — judged {len(results)} runs")


if __name__ == "__main__":
    main()
