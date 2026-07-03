"""Runtime configuration, all overridable via environment variables.

The two backends (`embed` and `llm`) can each be `ollama` (talk to a local
Ollama daemon) or `offline` (deterministic, dependency-free). The offline
backend lets the whole loop — walk repo -> chunk by symbol -> embed -> retrieve
-> explain — run in CI and without a GPU, which is what the smoke test and eval
harness use. Nothing about a *code* index needs a hosted API, and a private repo
is exactly the thing you don't want to ship to one.
"""

import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # Where the SQLite index lives.
    data_dir: str = field(default_factory=lambda: _env("SCS_DATA_DIR", "data"))

    # Backends: "ollama" | "offline".
    embed_backend: str = field(default_factory=lambda: _env("SCS_EMBED_BACKEND", "ollama"))
    llm_backend: str = field(default_factory=lambda: _env("SCS_LLM_BACKEND", "ollama"))

    # Ollama connection + model names. A code-tuned chat model (qwen2.5-coder)
    # writes noticeably better function explanations and PR summaries than a
    # general model.
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://localhost:11434"))
    embed_model: str = field(default_factory=lambda: _env("SCS_EMBED_MODEL", "nomic-embed-text"))
    chat_model: str = field(default_factory=lambda: _env("SCS_CHAT_MODEL", "qwen2.5-coder"))

    # Offline hash-embedding dimensionality (only used when embed_backend=offline).
    hash_dim: int = field(default_factory=lambda: int(_env("SCS_HASH_DIM", "384")))

    # Chunking: a symbol (function/method/class) is the unit of retrieval. Symbols
    # longer than this many lines are split into overlapping line windows so a
    # single 600-line function doesn't become one unsearchable blob.
    max_chunk_lines: int = field(default_factory=lambda: int(_env("SCS_MAX_CHUNK_LINES", "80")))
    chunk_overlap_lines: int = field(default_factory=lambda: int(_env("SCS_CHUNK_OVERLAP_LINES", "12")))

    # Retrieval defaults.
    top_k: int = field(default_factory=lambda: int(_env("SCS_TOP_K", "8")))
    candidate_k: int = field(default_factory=lambda: int(_env("SCS_CANDIDATE_K", "40")))
    # If the best dense score is below this, search reports "nothing relevant"
    # rather than confidently returning junk. The right value is *backend-
    # dependent*: real embedding models (nomic-embed-text) sit on a much higher
    # cosine baseline — even an unrelated query lands around ~0.43 — than the
    # offline hash embeddings (~0.15). So unless SCS_MIN_SCORE is set explicitly,
    # we pick a sensible default per backend in __post_init__. (Learned the hard
    # way: a single 0.15 threshold let out-of-repo queries slip through as false
    # positives once real embeddings were plugged in.)
    min_score: float = field(default_factory=lambda: float(_env("SCS_MIN_SCORE", "0")) or -1.0)

    # Indexer limits — skip generated/vendored trees and huge files.
    max_file_bytes: int = field(default_factory=lambda: int(_env("SCS_MAX_FILE_BYTES", "200000")))

    def __post_init__(self) -> None:
        if self.min_score < 0:  # not set explicitly — choose per backend
            self.min_score = 0.15 if self.embed_backend == "offline" else 0.5

    def public(self) -> Dict[str, Any]:
        return asdict(self)


settings = Settings()
