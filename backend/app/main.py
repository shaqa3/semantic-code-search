"""FastAPI application: index a repo -> search by meaning -> explain / summarize.

The lifespan opens the SQLite-backed vector store and, if it's empty, indexes the
bundled sample repo so the app is useful the moment it boots. Search and eval are
plain JSON so they're easy to script against; explain and PR-summary stream
tokens over Server-Sent Events.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .config import settings
from .eval import run_eval, load_evalset
from .indexer import index_repo, seed_sample_repo
from .llm import ollama_ready, stream_explain, stream_pr_summary, risk_flags
from .models import (
    EvalRequest, ExplainRequest, IndexRequest, IndexResponse,
    PRSummaryRequest, SearchRequest,
)
from .retrieve import best_dense_score, retrieve
from .store import Store

store: Store = Store(settings.data_dir)
_last_eval: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if store.is_empty():
        try:
            nf, nc = await seed_sample_repo(store)
            if nf:
                print(f"[scs] indexed sample repo: {nf} files, {nc} chunks")
        except Exception as e:  # e.g. Ollama down and embed_backend=ollama
            print(f"[scs] sample-repo indexing skipped: {e}")
    yield


app = FastAPI(title="Semantic Code Search", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "store": store.stats(),
        "ollama_ready": await ollama_ready(),
    }


@app.get("/api/config")
async def get_config():
    return settings.public()


@app.get("/api/files")
async def list_files():
    return {"files": store.files(), "stats": store.stats()}


@app.post("/api/index", response_model=IndexResponse)
async def index(req: IndexRequest):
    try:
        name = req.name or os.path.basename(os.path.abspath(os.path.expanduser(req.path)).rstrip("/"))
        nf, nc = await index_repo(store, req.path, name=name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"indexing failed: {e}")
    if nf == 0:
        raise HTTPException(status_code=400, detail="no indexable source files found under that path")
    return IndexResponse(name=name, n_files=nf, n_chunks=nc)


@app.delete("/api/files/{file_id}")
async def delete_file(file_id: int):
    if not store.delete_file(file_id):
        raise HTTPException(status_code=404, detail="file not found")
    return {"deleted": file_id}


@app.post("/api/search")
async def search(req: SearchRequest):
    """Natural-language code search. Returns ranked symbol chunks with the dense
    and lexical sub-scores exposed, so the UI can double as a retrieval inspector."""
    if store.is_empty():
        raise HTTPException(status_code=400, detail="index is empty — index a repo first")
    top_k = req.top_k or settings.top_k
    results = await retrieve(
        store, req.query, top_k=top_k, candidate_k=settings.candidate_k, hybrid=req.hybrid
    )
    return {
        "results": [r.to_dict() for r in results],
        "best_dense": best_dense_score(results),
        "min_score": settings.min_score,
    }


@app.post("/api/explain")
async def explain(req: ExplainRequest):
    """Stream a plain-English explanation of one indexed symbol over SSE."""
    row = store.get_chunk(req.chunk_id)
    if not row:
        raise HTTPException(status_code=404, detail="chunk not found")

    async def event_stream() -> AsyncIterator[bytes]:
        def sse(event: str, data: dict) -> bytes:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

        yield sse("meta", {
            "path": row.path, "symbol": row.symbol, "kind": row.kind,
            "start_line": row.start_line, "end_line": row.end_line,
        })
        try:
            async for piece in stream_explain(row.symbol, row.path, row.text):
                yield sse("token", {"text": piece})
        except Exception as e:
            yield sse("error", {"message": f"generation failed: {e}"})
        yield sse("done", {})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/pr/summarize")
async def pr_summarize(req: PRSummaryRequest):
    """Summarize a unified diff + surface risk flags, streamed over SSE."""

    async def event_stream() -> AsyncIterator[bytes]:
        def sse(event: str, data: dict) -> bytes:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

        # Deterministic risk flags up front so they're always present regardless
        # of what the model writes.
        yield sse("flags", {"flags": risk_flags(req.diff)})
        try:
            async for piece in stream_pr_summary(req.diff):
                yield sse("token", {"text": piece})
        except Exception as e:
            yield sse("error", {"message": f"generation failed: {e}"})
        yield sse("done", {})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/eval")
async def evaluate(req: EvalRequest):
    global _last_eval
    evalset = load_evalset()
    if not evalset:
        raise HTTPException(status_code=400, detail="no evalset found")
    if store.is_empty():
        raise HTTPException(status_code=400, detail="index is empty")
    top_k = req.top_k or settings.top_k
    _last_eval = await run_eval(store, evalset, hybrid=req.hybrid, top_k=top_k)
    return _last_eval


@app.get("/api/eval/last")
async def last_eval():
    return _last_eval or {"summary": None, "per_question": []}
