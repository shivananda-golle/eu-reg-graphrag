# EU AI Act GraphRAG — container for the Streamlit chat UI.
# One image, two targets: Hugging Face Spaces (Docker SDK) and AWS (App Runner/ECS).
# Listens on 7860 (HF default). Secrets (GROQ/NEO4J/LANGFUSE) come from env vars —
# see .env.example; on HF they are set as Space secrets.

FROM python:3.12-slim

# uv (fast, reproducible installs)
COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /usr/local/bin/uv

# Run as non-root uid 1000 (Hugging Face Spaces convention).
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/app/.venv/bin:/home/user/.local/bin:$PATH \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# 1) Dependencies first (cached layer). --no-install-project: we run from source.
COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) App code.
COPY --chown=user src/ ./src/

# 3) Prebuilt data artifacts (the corpus + embeddings) and the sample-answer cache.
#    Qdrant is rebuilt from the embeddings on first launch (seconds); Neo4j is the
#    managed AuraDB instance reached via env vars.
COPY --chown=user data/processed/ai_act.json \
                   data/processed/ai_act_chunks.jsonl \
                   data/processed/embeddings.npy ./data/processed/
COPY --chown=user data/cache/ ./data/cache/

# 4) Bake the embedding model into the image so cold starts don't re-download it.
RUN python -c "from src.retrieval.embed import get_model; get_model()"

EXPOSE 7860

# Liveness: Streamlit's built-in health endpoint (stdlib only; no curl in slim).
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:7860/_stcore/health', timeout=4).status == 200 else 1)"

# Boot: build the vector index + log a dependency health report, then start the
# app regardless (every dependency degrades gracefully; the log says what's wrong).
# Run from the venv directly: `uv run` would try to re-sync the project at startup.
CMD ["sh", "-c", "python -m src.app.health; exec streamlit run src/app/streamlit_app.py \
     --server.port=7860 --server.address=0.0.0.0 --server.headless=true \
     --server.enableCORS=false --server.enableXsrfProtection=false \
     --browser.gatherUsageStats=false --client.toolbarMode=viewer"]
