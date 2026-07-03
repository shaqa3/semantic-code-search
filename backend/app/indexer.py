"""Indexing: walk a repo -> symbol chunks -> embeddings -> store.

Given a directory, we walk it, skip the usual noise (VCS, deps, build output,
binaries, oversized files), chunk each source file by symbol, embed every chunk,
and upsert the file. Re-indexing a path replaces its previous chunks, so the
index stays consistent as code changes.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

from .chunk import chunk_code, language_for
from .config import settings
from .llm import embed_texts
from .store import Store

# Directories never worth indexing.
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
    "dist", "build", "out", "target", ".next", ".nuxt", "vendor", ".mypy_cache",
    ".pytest_cache", "coverage", ".idea", ".vscode", "site-packages",
}


def _iter_source_files(root: str) -> List[str]:
    found: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            path = os.path.join(dirpath, name)
            if language_for(name) is None:
                continue
            try:
                if os.path.getsize(path) > settings.max_file_bytes:
                    continue
            except OSError:
                continue
            found.append(path)
    return sorted(found)


async def index_file(store: Store, abs_path: str, rel_path: str, reload: bool = True) -> int:
    """Chunk, embed, and upsert one file. Returns the chunk count."""
    with open(abs_path, encoding="utf-8", errors="replace") as f:
        source = f.read()
    lang = language_for(rel_path) or "text"
    chunks = chunk_code(rel_path, source, settings.max_chunk_lines, settings.chunk_overlap_lines)
    if not chunks:
        return 0
    # Prefix each chunk's embedding text with path + symbol so location and name
    # carry semantic weight, not just the body.
    embed_input = [f"{rel_path} :: {c.symbol}\n{c.text}" for c in chunks]
    embeddings = await embed_texts(embed_input)
    payload = [{
        "symbol": c.symbol, "kind": c.kind,
        "start_line": c.start_line, "end_line": c.end_line, "text": c.text,
    } for c in chunks]
    store.add_file(rel_path, lang, payload, embeddings, reload=reload)
    return len(chunks)


async def index_repo(store: Store, root: str, name: Optional[str] = None) -> Tuple[int, int]:
    """Index every source file under `root`. Returns (n_files, n_chunks).

    Paths are stored relative to `root`, prefixed with the repo name so multiple
    repos can share one index without path collisions.
    """
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(root):
        raise ValueError(f"not a directory: {root}")
    prefix = name or os.path.basename(root.rstrip("/")) or "repo"
    files = _iter_source_files(root)
    n_files = n_chunks = 0
    for abs_path in files:
        rel = os.path.join(prefix, os.path.relpath(abs_path, root))
        try:
            c = await index_file(store, abs_path, rel, reload=False)
        except Exception:
            continue  # skip a file that won't read/parse rather than fail the run
        if c:
            n_files += 1
            n_chunks += c
    store.reload()
    return n_files, n_chunks


def sample_repo_dir() -> str:
    return os.path.join(os.path.dirname(__file__), "..", "data", "sample_repo")


async def seed_sample_repo(store: Store) -> Tuple[int, int]:
    """Index the bundled sample repo (once, if the store is empty)."""
    d = sample_repo_dir()
    if not os.path.isdir(d):
        return 0, 0
    return await index_repo(store, d, name="sample_repo")
