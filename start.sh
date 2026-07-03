#!/usr/bin/env bash
# One-command launcher: set up deps if missing, check Ollama, start the API and
# UI, and open the browser. Falls back to the offline backend if Ollama is down.
set -euo pipefail
cd "$(dirname "$0")"

BACKEND_ENV=""

# --- Python deps ---
if [ ! -d backend/.venv ]; then
  echo "› Creating Python venv and installing deps…"
  (cd backend && python3 -m venv .venv && . .venv/bin/activate && pip install -q -r requirements.txt)
fi

# --- Node deps ---
if [ ! -d frontend/node_modules ]; then
  echo "› Installing frontend deps…"
  (cd frontend && npm install --silent)
fi

# --- Ollama check ---
OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
if curl -sf "$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
  echo "› Ollama is up at $OLLAMA_HOST"
else
  echo "⚠ Ollama not reachable at $OLLAMA_HOST — starting in OFFLINE mode."
  echo "  (Run 'ollama serve' + 'make ollama-setup' for real embeddings, then restart.)"
  BACKEND_ENV="SCS_EMBED_BACKEND=offline SCS_LLM_BACKEND=offline"
fi

echo "› Starting backend (:8000) and UI (:5173)…"
trap 'kill 0' INT TERM EXIT
( cd backend && . .venv/bin/activate && env $BACKEND_ENV uvicorn app.main:app --port 8000 ) &
( cd frontend && npm run dev ) &

sleep 2
( command -v open >/dev/null && open http://localhost:5173 ) || true
wait
