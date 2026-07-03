# Semantic Code Search

Natural-language search over a codebase — *"where do we validate auth tokens?"*
→ ranked, symbol-level code results with file/line links — plus **"explain this
function"** and a **PR summarizer** with risk flags. Runs **entirely local on
[Ollama](https://ollama.com)** (`nomic-embed-text` for embeddings +
`qwen2.5-coder` for explanations), so no API keys and **no source code ever
leaves the machine** — which matters far more for a private repo than for a chat
demo.

The interesting part isn't the embeddings call — it's the parts wrappers skip:
**AST-aware chunking**, **code-aware hybrid retrieval**, and a **labelled eval
harness** that measures ranking quality directly.

```
┌── index ──────────────┐   ┌── retrieve ─────────────────┐   ┌── generate ───┐
│ walk repo             │   │ dense  (cosine, embeddings) │   │ explain symbol│
│ → symbol chunks (AST) │ → │ lexical (code-aware BM25)   │ → │ or summarize  │
│ → embed → SQLite+NumPy│   │ → RRF rerank (fusion)       │   │ a PR diff     │
└───────────────────────┘   └─────────────────────────────┘   └───────────────┘
        all local · offline fallback runs the whole loop with no GPU / daemon
```

## Why this design

**Symbol-aware chunking (the differentiator).** For prose, fixed token windows
are fine. For *code* they're actively harmful: a 40-line window slices a function
in half, so the embedding blurs across two unrelated bodies and the signature is
severed from its logic. The unit a developer actually searches for is the
**symbol** — a function, method, or class — so that's the unit we index:

- **Python** — the real `ast` module (stdlib). Every `def` / `async def` /
  `class` becomes a chunk with an exact line span and a dotted qualname
  (`ConnectionPool.acquire`). Genuinely AST-accurate, zero grammars to compile.
- **Brace languages** (JS/TS/Go/Java/Rust/…) — a lightweight, string/comment-aware
  brace-depth scanner finds top-level declarations and their bodies.
- **Fallback** — overlapping line windows for anything else, and for a single
  giant symbol that's split so it can't dominate the index.

No tree-sitter grammar to build means `python` + `numpy` runs the whole thing,
and CI needs no native toolchain. (See ["What was built vs. the idea"](#what-was-built-vs-the-original-idea).)

**Code-aware hybrid retrieval.** Two retrievers over the same chunks:

- **dense** — cosine over Ollama embeddings; catches *intent* (“validate auth
  tokens” → `verify_jwt`, which shares no literal token with the query).
- **lexical** — BM25, but tokenised for code: `getUserToken` indexes as
  `get`, `user`, `token` *and* the whole identifier, so a plain-English query
  lexically matches a camelCase symbol it never shares a raw token with. Nails
  exact names, error strings, flags.

They're fused with **Reciprocal Rank Fusion** — no score calibration between the
two very different scales. For code the two halves are unusually complementary,
because so much of what you search for is a literal identifier.

**Roll-your-own vector store.** SQLite for durability (one file you can copy) +
one NumPy matrix for a single-mat-vec cosine search + an in-process BM25 index.
No Chroma/FAISS/pgvector — the retrieval mechanics are visible, not hidden in a
library.

**Offline backend.** Hash-bag-of-words embeddings + an extractive explainer make
the entire loop — and CI — run with no GPU or daemon. Same code path end to end;
only the vectors and token source change.

## Results — and what running it actually taught me

Retrieval scored against a labelled set of 13 natural-language queries
(11 answerable + 2 out-of-repo negatives), each tagged with the file and often
the exact symbol that should come back. Two backends, and the comparison is more
interesting than "hybrid wins":

**Real Ollama embeddings** (`nomic-embed-text`, the recommended backend) —
`make eval-ollama`:

| retriever | hit@k | MRR | recall@k | symbol@1 | accuracy |
|-----------|:-----:|:---:|:--------:|:--------:|:--------:|
| dense only | **1.00** | **1.00** | **1.00** | **0.73** | **1.00** |
| hybrid (dense + BM25, RRF) | 0.91 | 0.909 | 0.91 | 0.64 | 0.92 |

**Offline hash embeddings** (deterministic floor, no model) — `make eval`:

| retriever | hit@k | MRR | recall@k | symbol@1 | accuracy |
|-----------|:-----:|:---:|:--------:|:--------:|:--------:|
| **hybrid (dense + BM25, RRF)** | **0.91** | **0.864** | **0.91** | **0.55** | 0.85 |
| dense only | 0.91 | 0.788 | 0.91 | 0.46 | 0.85 |

**The finding: hybrid's value is conditional, and the eval is what proved it.**
With a strong embedder on a small, semantically-distinct repo, dense retrieval is
already near-perfect (every answerable query at rank 1, MRR 1.00) — and RRF
fusion *slightly hurts*, because BM25 lexical noise can outrank an already-correct
dense result (here it demoted `debounce` below the cutoff). But with weak
embeddings — or on queries that hinge on an exact identifier or error string —
hybrid clearly wins: on the offline floor it lifts **MRR +0.076** and
**symbol@1 +0.09**. So hybrid is the robust *default* (you rarely control how good
the embedder is on a given repo), but "always rerank" is a myth the numbers
dispel. The UI's hybrid toggle lets you see this yourself.

**A real bug the live run caught: the confidence threshold was backend-dependent.**
Offline hash embeddings sit near cosine ~0.15; `nomic-embed-text` sits far higher
— even an out-of-repo query ("parse a PDF", "train a neural network") lands around
~0.43. A single `min_score = 0.15` let both negatives through as false positives
the moment real embeddings were plugged in (accuracy 0.85, not 1.00). The fix is a
[backend-aware default](backend/app/config.py) (0.15 offline / 0.5 Ollama), which
restores correct refusal (accuracy → 1.00). Exactly the kind of thing an eval
harness exists to surface.

> **Metrics, defined.** `hit@k` — a relevant chunk is anywhere in the top-k.
> `MRR` — 1/rank of the first relevant chunk, averaged (rewards ranking it
> *first*). `recall@k` — fraction of a query's relevant files retrieved.
> `symbol@1` — top result is the exact labelled symbol. The negatives check that
> an out-of-repo query stays below the confidence threshold instead of returning
> junk.

## Quickstart

```bash
# Local-first with Ollama (recommended)
ollama serve                 # in another terminal
make ollama-setup            # pull nomic-embed-text + qwen2.5-coder
make install                 # Python venv + npm deps
make dev                     # API :8000 + UI :5173

# …or run with NO Ollama at all (hash embeddings + extractive answers)
make backend-offline         # API :8000, zero external dependencies
make frontend                # UI :5173
```

`make start` does setup-if-needed, checks Ollama (falling back to offline if
it's down), launches both, and opens the browser.

The app **indexes its bundled sample repo on first boot** (a small multi-language
service: JWT auth, password hashing, a connection pool + migrations, and rate
limiters in Go/TS), so search works immediately. Point it at your own code from
the UI's index bar or:

```bash
curl -XPOST localhost:8000/api/index -H 'content-type: application/json' \
  -d '{"path": "/absolute/path/to/your/repo"}'
```

## Reproduce the experiment

```bash
make eval                    # hybrid vs dense-only table (offline, deterministic)
make eval-ollama             # same, against real Ollama embeddings
```

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/api/index` | Walk a repo path → symbol chunks → embed → store |
| `POST` | `/api/search` | NL query → ranked chunks (dense + lexical sub-scores exposed) |
| `POST` | `/api/explain` | Stream a plain-English explanation of one symbol (SSE) |
| `POST` | `/api/pr/summarize` | Summarize a unified diff + deterministic risk flags (SSE) |
| `POST` | `/api/eval` | Run the labelled eval set (`hybrid` on/off) |
| `GET`  | `/api/files`, `/api/health`, `/api/config` | Index contents, status, settings |

The `/api/search` response exposes each result's `dense` and `lexical`
sub-scores, so the UI's **hybrid toggle doubles as a retrieval inspector** — you
can watch exactly what the rerank moves.

## PR summarizer

Paste a `git diff`; the summary prose is generated by the code model, but the
**risk flags are deterministic** — a reviewer never relies on the model to
notice a secret, a missing test, destructive SQL, an injection-prone API, or a
left-behind TODO. Flags are computed by parsing the diff and are always present,
even in offline mode and even if the model output is weak.

## What was built vs. the original idea

- **Embeddings/LLM:** runs entirely on local **Ollama** (`nomic-embed-text` +
  `qwen2.5-coder`) rather than a hosted API — same architecture, zero external
  dependency at inference time, and the source never leaves the machine.
- **Chunking:** the brief said *tree-sitter*. Shipped a dependency-free
  equivalent instead — Python's real `ast` for Python, a structural brace scanner
  for other languages — so there's no native grammar to compile and CI stays
  toolchain-free. Same outcome (symbol-level chunks); one less thing to break.
- **Reranking:** hybrid dense + code-aware BM25 fused with RRF (no score
  calibration needed).
- **Offline mode:** a deterministic fallback backend so the app, the eval
  harness, and CI run anywhere with no GPU or daemon.

## Layout

```
backend/app/
  chunk.py      symbol-aware code chunker (ast + brace scanner + window fallback)
  store.py      SQLite + NumPy vector store, code-aware BM25
  retrieve.py   dense + lexical + RRF fusion
  llm.py        Ollama / offline embeddings, explain, PR summary + risk flags
  indexer.py    walk repo → chunk → embed → upsert
  eval.py       labelled retrieval eval (hit@k, MRR, recall, symbol@1)
  main.py       FastAPI: index / search / explain / pr / eval
  data/sample_repo, data/evalset.json, data/sample_pr.diff
frontend/src/   Vite + React + TS: search, explain, inspector, eval, PR summarizer
```

## Tech

Python · FastAPI · NumPy · SQLite · Ollama · React · Vite · TypeScript · Docker
