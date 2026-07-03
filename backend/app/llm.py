"""Embedding and generation backends.

Two implementations of each, chosen at runtime by config:

* **ollama**  — calls a local Ollama daemon's HTTP API (`/api/embeddings`,
  `/api/chat` with `stream: true`), using a code-tuned chat model
  (qwen2.5-coder) for explanations and PR summaries.
* **offline** — deterministic, dependency-free. Embeddings are a hashed
  bag-of-(code-)words projection; "explain" is an extractive summary built from
  the symbol's signature, docstring, and call sites; the PR summary is a
  structural digest of the diff with heuristic risk flags. This keeps the whole
  app — and CI — runnable with no GPU or daemon.

Everything downstream (chunking, the store, retrieval, eval) is backend-agnostic:
it only ever sees vectors and token streams.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import AsyncIterator, List

import httpx

from .config import settings
from .store import code_tokens


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #

def _hash_embed(text: str, dim: int) -> List[float]:
    """Deterministic hashed bag-of-words embedding, L2-normalised.

    Uses the same code-aware tokeniser as BM25 so identifiers contribute their
    sub-words. Captures lexical overlap (enough to make retrieval and the eval
    harness meaningful) with no model or network.
    """
    vec = [0.0] * dim
    for tok in code_tokens(text):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 8) & 1 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


async def embed_texts(texts: List[str]) -> List[List[float]]:
    if settings.embed_backend == "offline":
        return [_hash_embed(t, settings.hash_dim) for t in texts]

    out: List[List[float]] = []
    url = f"{settings.ollama_host}/api/embeddings"
    async with httpx.AsyncClient(timeout=60.0) as client:
        for t in texts:
            resp = await client.post(url, json={"model": settings.embed_model, "prompt": t})
            resp.raise_for_status()
            out.append(resp.json()["embedding"])
    return out


async def embed_one(text: str) -> List[float]:
    return (await embed_texts([text]))[0]


# --------------------------------------------------------------------------- #
# Explain a symbol
# --------------------------------------------------------------------------- #

EXPLAIN_SYSTEM = (
    "You are a senior engineer explaining code to a teammate. Given a code "
    "snippet, explain in 2-4 sentences what it does, its inputs/outputs, and any "
    "notable edge cases or side effects. Be concrete and reference real "
    "identifiers from the code. Do not invent behaviour that isn't in the snippet."
)


def _signature_line(code: str) -> str:
    for line in code.splitlines():
        s = line.strip()
        if s and not s.startswith(("#", "//", "*", "/*")):
            return s.rstrip("{:").strip()
    return ""


def _docstring(code: str) -> str:
    # Python triple-quoted docstring or a leading comment block.
    m = re.search(r'"""(.*?)"""|\'\'\'(.*?)\'\'\'', code, re.DOTALL)
    if m:
        return " ".join((m.group(1) or m.group(2)).split())[:280]
    comments = []
    for line in code.splitlines():
        s = line.strip()
        if s.startswith(("#", "//")):
            comments.append(s.lstrip("#/ ").strip())
        elif comments:
            break
    return " ".join(comments)[:280]


def _extractive_explain(symbol: str, code: str) -> str:
    """Offline explanation: assemble signature + docstring + a call summary.

    Honest and deterministic rather than clever — a real, grounded description
    with no model."""
    sig = _signature_line(code)
    doc = _docstring(code)
    # Identifiers called inside the body (name followed by "(").
    calls = []
    for m in re.finditer(r"\b([A-Za-z_][\w]*)\s*\(", code):
        name = m.group(1)
        if name not in {symbol, "if", "for", "while", "switch", "return", "func",
                        "function", "def", "print"} and name not in calls:
            calls.append(name)
    parts = [f"`{symbol}` — {sig}" if sig else f"`{symbol}`"]
    if doc:
        parts.append(doc if doc.endswith(".") else doc + ".")
    if calls:
        shown = ", ".join(f"`{c}`" for c in calls[:6])
        parts.append(f"Calls into {shown}.")
    parts.append(f"({len(code.splitlines())} lines.)")
    return " ".join(parts)


async def stream_explain(symbol: str, path: str, code: str) -> AsyncIterator[str]:
    if settings.llm_backend == "offline":
        answer = _extractive_explain(symbol, code)
        for word in answer.split(" "):
            yield word + " "
        return

    user = (
        f"File: {path}\nSymbol: {symbol}\n\n```\n{code}\n```\n\n"
        "Explain what this does."
    )
    async for piece in _ollama_chat(EXPLAIN_SYSTEM, user):
        yield piece


# --------------------------------------------------------------------------- #
# Summarise a PR / diff
# --------------------------------------------------------------------------- #

PR_SYSTEM = (
    "You are reviewing a pull request. Given a unified diff, produce: (1) a "
    "2-3 sentence summary of what the change does, (2) a short bullet list of "
    "the most important changes, and (3) any risk flags a reviewer should check "
    "(security-sensitive code, missing tests, large blast radius, TODOs). Be "
    "specific and reference real file and symbol names from the diff."
)

# File-path / content signals that a reviewer should look harder.
_RISK_PATTERNS = [
    (re.compile(r"auth|login|password|token|secret|crypto|jwt|oauth|session", re.I),
     "Touches authentication / secrets — verify access control and that no secret is logged."),
    (re.compile(r"\bDROP\b|\bDELETE\b|migrat|schema|ALTER TABLE", re.I),
     "Database schema / destructive SQL — confirm the migration is reversible."),
    (re.compile(r"TODO|FIXME|XXX|HACK"),
     "Leaves a TODO/FIXME in the change."),
    (re.compile(r"subprocess|os\.system|eval\(|exec\(|shell=True|innerHTML|dangerouslySetInnerHTML", re.I),
     "Uses a code-execution / injection-prone API — check inputs are trusted."),
]


def _parse_diff(diff: str) -> dict:
    files = []
    cur = None
    added = removed = 0
    for line in diff.splitlines():
        if line.startswith("diff --git") or line.startswith("+++ b/"):
            path = None
            if line.startswith("+++ b/"):
                path = line[6:].strip()
            elif " b/" in line:
                path = line.split(" b/")[-1].strip()
            if path and path != "/dev/null":
                cur = {"path": path, "added": 0, "removed": 0}
                files.append(cur)
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
            if cur:
                cur["added"] += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
            if cur:
                cur["removed"] += 1
    # De-dup files that appeared via both "diff --git" and "+++".
    seen = {}
    for f in files:
        seen.setdefault(f["path"], f)
    return {"files": list(seen.values()), "added": added, "removed": removed}


def risk_flags(diff: str) -> List[str]:
    flags = []
    parsed = _parse_diff(diff)
    touched = [f["path"] for f in parsed["files"]]
    has_tests = any(re.search(r"test|spec", p, re.I) for p in touched)
    has_src = any(not re.search(r"test|spec|readme|\.md$", p, re.I) for p in touched)
    if has_src and not has_tests:
        flags.append("No test files touched — behaviour change may be untested.")
    if parsed["added"] + parsed["removed"] > 400:
        flags.append(f"Large diff ({parsed['added']}+/{parsed['removed']}-) — big blast radius, review in pieces.")
    added_body = "\n".join(l for l in diff.splitlines() if l.startswith("+"))
    for pat, msg in _RISK_PATTERNS:
        if pat.search(added_body):
            flags.append(msg)
    return flags


def _extractive_pr_summary(diff: str) -> str:
    parsed = _parse_diff(diff)
    files = parsed["files"]
    lines = [
        f"**Summary.** {len(files)} file(s) changed, "
        f"+{parsed['added']}/-{parsed['removed']} lines.",
        "",
        "**Files:**",
    ]
    for f in files[:20]:
        lines.append(f"- `{f['path']}` (+{f['added']}/-{f['removed']})")
    flags = risk_flags(diff)
    if flags:
        lines.append("")
        lines.append("**Risk flags:**")
        for fl in flags:
            lines.append(f"- ⚠️ {fl}")
    else:
        lines.append("")
        lines.append("No automated risk flags.")
    return "\n".join(lines)


async def stream_pr_summary(diff: str) -> AsyncIterator[str]:
    if settings.llm_backend == "offline":
        answer = _extractive_pr_summary(diff)
        for chunk in re.findall(r"\S+\s*", answer):
            yield chunk
        return

    # Ollama path: let the code model write prose, but always append the
    # deterministic risk flags so the reviewer never relies on the model to
    # notice a secret or a missing test.
    async for piece in _ollama_chat(PR_SYSTEM, f"```diff\n{diff}\n```"):
        yield piece
    flags = risk_flags(diff)
    if flags:
        yield "\n\n**Automated risk flags:**\n"
        for fl in flags:
            yield f"- ⚠️ {fl}\n"


# --------------------------------------------------------------------------- #
# Shared Ollama chat streaming + health
# --------------------------------------------------------------------------- #

async def _ollama_chat(system: str, user: str) -> AsyncIterator[str]:
    url = f"{settings.ollama_host}/api/chat"
    payload = {
        "model": settings.chat_model,
        "stream": True,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    import json
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                piece = data.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if data.get("done"):
                    break


async def ollama_ready() -> bool:
    if settings.embed_backend == "offline" and settings.llm_backend == "offline":
        return True
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(f"{settings.ollama_host}/api/tags")
            return r.status_code == 200
    except Exception:
        return False
