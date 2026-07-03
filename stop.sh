#!/usr/bin/env bash
# Stop the local dev services started by start.sh (uvicorn + vite). Pass
# --ollama to also stop a locally-running Ollama daemon.
set -uo pipefail

echo "› Stopping backend (uvicorn app.main) and UI (vite)…"
pkill -f "uvicorn app.main:app" 2>/dev/null && echo "  stopped backend" || echo "  backend not running"
pkill -f "vite" 2>/dev/null && echo "  stopped UI" || echo "  UI not running"

if [ "${1:-}" = "--ollama" ]; then
  pkill -f "ollama serve" 2>/dev/null && echo "  stopped ollama" || echo "  ollama not running"
fi
