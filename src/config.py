"""
Central LLM configuration — one place to swap models.

Groq retires models periodically (llama-3.3-70b-versatile and llama-3.1-8b-instant
were removed in 2026), so every model name is overridable via env var: a
deprecation becomes a config change on the deployment, not a code change.

The defaults are reasoning models, and their reasoning switches differ by family,
so use reasoning_kw(model) rather than hard-coding parameters at call sites.
"""

import os

from dotenv import load_dotenv

load_dotenv()

GEN_MODEL = os.environ.get("GEN_MODEL", "openai/gpt-oss-120b")      # writes cited answers
ROUTER_MODEL = os.environ.get("ROUTER_MODEL", "openai/gpt-oss-20b")  # routing + query condensing
# Judge is a different model family than the generator to avoid self-preference.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen/qwen3.8-27b")



def reasoning_kw(model: str) -> dict:
    """Groq reasoning parameters for a model, so callers get only the answer text.

    - gpt-oss: short thinking, hidden from the returned content.
    - qwen: thinking off. Its "low" effort turns thinking ON and can spend the
      whole max_tokens budget before answering (empty reply, finish_reason=length).
    - anything else (non-reasoning models) rejects these params: send none.
    """
    if model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": "low", "reasoning_format": "hidden"}
    if model.startswith("qwen/"):
        return {"reasoning_effort": "none"}
    return {}
