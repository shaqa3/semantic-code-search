"""Vector store: SQLite for durability + NumPy for search.

Files and their symbol-level chunks live in SQLite; each chunk's embedding is a
float32 blob. On load we pull every embedding into one NumPy matrix so vector
search is a single normalised mat-vec (cosine similarity). A tiny in-process
BM25 index over the same chunks gives the lexical retriever for hybrid search.

Deliberately a "roll-your-own" vector DB — no Chroma/FAISS/pgvector — so the
whole project runs with just `python` + `numpy`, the index is a single file you
can copy, and the retrieval mechanics are visible rather than hidden in a lib.

BM25 tokenisation is *code-aware*: identifiers like `search_vector` and
`getUserToken` are split into their word parts (`search`, `vector`, `get`,
`user`, `token`) as well as kept whole, so a natural-language query ("get user
token") lexically matches a camelCase symbol it never shares a literal token
with.
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z0-9]+|[A-Z]+|[0-9]+")


def code_tokens(text: str) -> List[str]:
    """Lower-cased word tokens plus sub-tokens of identifiers.

    `getUserToken` -> ['getusertoken', 'get', 'user', 'token']
    `search_vector` -> ['search_vector'? no] -> ['search', 'vector'] (underscore
    splits at the _WORD_RE step). Whole identifiers are kept so exact-name
    queries still hit."""
    out: List[str] = []
    for w in _WORD_RE.findall(text):
        lw = w.lower()
        out.append(lw)
        parts = [p.lower() for p in _CAMEL_RE.findall(w)]
        if len(parts) > 1:
            out.extend(parts)
    return out


@dataclass
class ChunkRow:
    id: int
    file_id: int
    path: str
    language: str
    symbol: str
    kind: str
    start_line: int
    end_line: int
    index: int
    text: str


SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    path     TEXT NOT NULL,
    language TEXT NOT NULL,
    n_chunks INTEGER NOT NULL DEFAULT 0,
    created  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id    INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    idx        INTEGER NOT NULL,
    symbol     TEXT NOT NULL,
    kind       TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line   INTEGER NOT NULL,
    text       TEXT NOT NULL,
    embedding  BLOB NOT NULL,
    dim        INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id);
"""


class Store:
    def __init__(self, data_dir: str):
        os.makedirs(data_dir, exist_ok=True)
        self.path = os.path.join(data_dir, "index.db")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

        self._matrix: Optional[np.ndarray] = None      # (n_chunks, dim), L2-normalised
        self._ids: List[int] = []                      # row id per matrix row
        self._rows: Dict[int, ChunkRow] = {}
        self._bm25: Optional[_BM25] = None
        self._reload()

    # ---- mutation ------------------------------------------------------- #

    def add_file(
        self,
        path: str,
        language: str,
        chunks: List[dict],                 # {symbol, kind, start_line, end_line, text}
        embeddings: List[List[float]],
        reload: bool = True,
    ) -> int:
        assert len(chunks) == len(embeddings)
        with self._lock:
            cur = self._conn.cursor()
            # Re-indexing a path replaces the old copy.
            cur.execute("SELECT id FROM files WHERE path = ?", (path,))
            existing = cur.fetchone()
            if existing:
                cur.execute("DELETE FROM chunks WHERE file_id = ?", (existing["id"],))
                cur.execute("DELETE FROM files WHERE id = ?", (existing["id"],))
            cur.execute(
                "INSERT INTO files (path, language, n_chunks, created) VALUES (?,?,?, strftime('%s','now'))",
                (path, language, len(chunks)),
            )
            file_id = cur.lastrowid
            for i, (c, emb) in enumerate(zip(chunks, embeddings)):
                arr = np.asarray(emb, dtype=np.float32)
                cur.execute(
                    "INSERT INTO chunks (file_id, idx, symbol, kind, start_line, end_line, text, embedding, dim) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (file_id, i, c["symbol"], c["kind"], c["start_line"], c["end_line"],
                     c["text"], arr.tobytes(), arr.shape[0]),
                )
            self._conn.commit()
        if reload:
            self._reload()
        return file_id

    def delete_file(self, file_id: int) -> bool:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
            cur.execute("DELETE FROM files WHERE id = ?", (file_id,))
            deleted = cur.rowcount > 0
            self._conn.commit()
        self._reload()
        return deleted

    def clear(self) -> None:
        with self._lock:
            self._conn.executescript("DELETE FROM chunks; DELETE FROM files;")
            self._conn.commit()
        self._reload()

    def reload(self) -> None:
        self._reload()

    # ---- read ----------------------------------------------------------- #

    def files(self) -> List[dict]:
        cur = self._conn.execute(
            "SELECT id, path, language, n_chunks, created FROM files ORDER BY path"
        )
        return [dict(r) for r in cur.fetchall()]

    def stats(self) -> dict:
        files = self._conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        chs = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        langs = self._conn.execute(
            "SELECT language, COUNT(*) FROM files GROUP BY language"
        ).fetchall()
        dim = self._matrix.shape[1] if self._matrix is not None and self._matrix.size else 0
        return {
            "files": files, "chunks": chs, "dim": dim,
            "languages": {r[0]: r[1] for r in langs},
        }

    def get_chunk(self, chunk_id: int) -> Optional[ChunkRow]:
        return self._rows.get(chunk_id)

    def is_empty(self) -> bool:
        return len(self._ids) == 0

    # ---- search --------------------------------------------------------- #

    def search_vector(self, query_vec: List[float], k: int) -> List[Tuple[int, float]]:
        """Return [(chunk_id, cosine)] for the top-k nearest chunks."""
        if self._matrix is None or self._matrix.size == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        sims = self._matrix @ q
        k = min(k, sims.shape[0])
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self._ids[i], float(sims[i])) for i in top]

    def search_bm25(self, query: str, k: int) -> List[Tuple[int, float]]:
        if self._bm25 is None:
            return []
        return self._bm25.search(code_tokens(query), k)

    # ---- internal ------------------------------------------------------- #

    def _reload(self) -> None:
        cur = self._conn.execute(
            """SELECT c.id, c.file_id, c.idx, c.symbol, c.kind, c.start_line, c.end_line,
                      c.text, c.embedding, c.dim, f.path, f.language
                 FROM chunks c JOIN files f ON f.id = c.file_id
                ORDER BY c.id"""
        )
        rows = cur.fetchall()
        self._ids = []
        self._rows = {}
        vectors: List[np.ndarray] = []
        corpus: List[List[str]] = []
        for r in rows:
            self._ids.append(r["id"])
            self._rows[r["id"]] = ChunkRow(
                id=r["id"], file_id=r["file_id"], path=r["path"], language=r["language"],
                symbol=r["symbol"], kind=r["kind"], start_line=r["start_line"],
                end_line=r["end_line"], index=r["idx"], text=r["text"],
            )
            v = np.frombuffer(r["embedding"], dtype=np.float32, count=r["dim"]).copy()
            norm = np.linalg.norm(v)
            if norm > 0:
                v = v / norm
            vectors.append(v)
            # Index the symbol name + path alongside the body so identifier and
            # path tokens carry lexical weight.
            corpus.append(code_tokens(f"{r['path']} {r['symbol']} {r['text']}"))

        if vectors:
            self._matrix = np.vstack(vectors)
            self._bm25 = _BM25(corpus, self._ids)
        else:
            self._matrix = None
            self._bm25 = None


class _BM25:
    """Minimal BM25 (Okapi) over the chunk corpus — the lexical half of hybrid
    retrieval. Rare, exact query terms that vector search glosses over (a symbol
    name, an error string, a flag) are exactly what BM25 nails."""

    def __init__(self, corpus: List[List[str]], ids: List[int], k1: float = 1.5, b: float = 0.75):
        self.ids = ids
        self.k1 = k1
        self.b = b
        self.doc_len = [len(d) for d in corpus]
        self.avg_len = (sum(self.doc_len) / len(corpus)) if corpus else 0.0
        self.freqs: List[Counter] = [Counter(d) for d in corpus]
        df: Dict[str, int] = defaultdict(int)
        for d in self.freqs:
            for term in d:
                df[term] += 1
        n = len(corpus)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, q_tokens: List[str], k: int) -> List[Tuple[int, float]]:
        scores: List[Tuple[int, float]] = []
        for i, freq in enumerate(self.freqs):
            s = 0.0
            for t in q_tokens:
                if t not in freq:
                    continue
                idf = self.idf.get(t, 0.0)
                tf = freq[t]
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avg_len or 1))
                s += idf * (tf * (self.k1 + 1)) / denom
            if s > 0:
                scores.append((self.ids[i], s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]
