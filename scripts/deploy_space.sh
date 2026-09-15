#!/usr/bin/env bash
# Deploy the app to the Hugging Face Space (Docker SDK).
#
# Stages exactly what the Docker image needs — code, lockfile, prebuilt data
# artifacts (gitignored on GitHub) and the sample-answer cache — plus an HF README
# carrying the Space config header, then uploads it as one commit. HF rebuilds the
# image on every upload. Secrets are NOT uploaded: set them in the Space settings.
#
# Usage:  scripts/deploy_space.sh ["commit message"]
# Needs:  `uvx hf auth login` done once; data layer built (data/processed/*).
set -euo pipefail

SPACE="${SPACE:-shivananda15/eu-ai-act-graphrag}"
MESSAGE="${1:-Deploy $(git rev-parse --short HEAD)}"
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

for f in data/processed/ai_act.json data/processed/ai_act_chunks.jsonl \
         data/processed/embeddings.npy data/cache/sample_answers.json; do
  [[ -f "$f" ]] || { echo "missing $f — build the data layer / seed the cache first" >&2; exit 1; }
done

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp Dockerfile .dockerignore pyproject.toml uv.lock "$STAGE/"
cp -r src "$STAGE/src"
find "$STAGE/src" -name "__pycache__" -type d -prune -exec rm -rf {} +
mkdir -p "$STAGE/data/processed" "$STAGE/data/cache"
cp data/processed/ai_act.json data/processed/ai_act_chunks.jsonl \
   data/processed/embeddings.npy "$STAGE/data/processed/"
cp data/cache/sample_answers.json "$STAGE/data/cache/"

cat > "$STAGE/README.md" <<'EOF'
---
title: EU AI Act GraphRAG
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: GraphRAG compliance assistant for the EU AI Act
---

# EU AI Act — GraphRAG Assistant

Ask compliance questions about the EU AI Act and get answers with article-level
citations. An agent routes each question to vector search, knowledge-graph traversal
(Neo4j), or both, and the UI shows the full trace of every step.

Source code, evaluation and write-up: https://github.com/shivananda-golle/eu-reg-graphrag

A portfolio project, not legal advice.
EOF

echo "uploading $(du -sh "$STAGE" | cut -f1) to spaces/$SPACE ..."
# --delete removes files from earlier deploys that no longer exist locally.
uvx hf upload "$SPACE" "$STAGE" . --repo-type space \
  --commit-message "$MESSAGE" \
  --delete "src/**" --delete "data/**"
echo "done: https://huggingface.co/spaces/$SPACE  (build logs: Settings -> Logs)"
