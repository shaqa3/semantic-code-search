.PHONY: install backend backend-offline frontend dev start stop \
	ollama-setup eval eval-ollama index docker clean

# One-time setup: Python venv + npm deps.
install:
	cd backend && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
	cd frontend && npm install

# Pull the Ollama models the app expects (needs `ollama serve` running).
ollama-setup:
	ollama pull nomic-embed-text
	ollama pull qwen2.5-coder

# Run the API on :8000 against a local Ollama daemon (default backend).
backend:
	cd backend && . .venv/bin/activate && uvicorn app.main:app --reload --port 8000

# Run the API on :8000 with NO external dependency (hash embeddings + extractive
# explanations). Handy for a demo or a machine without Ollama.
backend-offline:
	cd backend && . .venv/bin/activate && \
		SCS_EMBED_BACKEND=offline SCS_LLM_BACKEND=offline \
		uvicorn app.main:app --reload --port 8000

# Run the UI on :5173 (proxies /api -> :8000).
frontend:
	cd frontend && npm run dev

# Run both together (Ollama backend).
dev:
	@echo "Starting backend (:8000) and UI (:5173)..."
	@trap 'kill 0' INT; \
	( cd backend && . .venv/bin/activate && uvicorn app.main:app --reload --port 8000 ) & \
	( cd frontend && npm run dev ) & \
	wait

# One-command launcher: setup if needed, Ollama check, start both, open browser.
start:
	./start.sh

# Stop the local services (add ARGS=--ollama to also stop the daemon).
stop:
	./stop.sh $(ARGS)

# Run the eval harness from the CLI (offline backend) and print the comparison.
# This is README Experiment 1; sweep it with `SCS_MAX_CHUNK_LINES=<n> make eval`.
eval:
	cd backend && . .venv/bin/activate && \
		SCS_EMBED_BACKEND=offline SCS_LLM_BACKEND=offline python -m app.evalcli

# Eval against real Ollama embeddings (needs `ollama serve` + models pulled).
eval-ollama:
	cd backend && . .venv/bin/activate && python -m app.evalcli

docker:
	docker compose up --build

clean:
	rm -rf backend/.venv backend/data/index.db frontend/node_modules frontend/dist
