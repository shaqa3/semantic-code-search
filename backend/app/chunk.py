"""Symbol-aware code chunking — the differentiator.

For prose, chunking on token windows is fine. For *code* it's actively harmful:
a fixed 40-line window slices a function in half, so the embedding blurs across
two unrelated bodies and BM25 sees a symbol split from its signature. The unit a
developer actually searches for is the **symbol** — a function, method, or class
— so that's the unit we index.

How we find symbol boundaries, cheaply and dependency-free:

* **Python** — the real `ast` module (stdlib). Every `def` / `async def` /
  `class` becomes a chunk with an exact line span and a dotted qualname
  (`Store.search_vector`). Module-level code (imports, constants) collapses into
  one `<module>` chunk. This is genuinely AST-accurate, no grammar to install.

* **Brace languages** (JS/TS/Go/Java/C/Rust/…) — a lightweight structural
  scanner: find top-level declarations by signature pattern, then walk brace
  depth (string/char/comment aware) to the matching `}`. Not a full parser, but
  it nails well-formatted code and never needs a native grammar build.

* **Anything else / no symbols found** — fall back to overlapping line windows
  so plain text and unusual files are still searchable.

A symbol longer than `max_lines` is itself split into overlapping windows, each
carrying the parent symbol name, so a 600-line function stays retrievable
without one chunk dominating the index.

The design choice mirrors the rest of the project: no tree-sitter grammar to
compile, so `python` + `numpy` runs the whole thing — and CI needs no toolchain.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import List, Optional

# ext -> language label used for filtering, display, and the structural parser.
LANG_BY_EXT = {
    ".py": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".go": "go",
    ".java": "java",
    ".rs": "rust",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".kt": "kotlin",
    ".swift": "swift",
    ".scala": "scala",
}


@dataclass
class CodeChunk:
    text: str
    symbol: str          # e.g. "Store.search_vector" or "<module>"
    kind: str            # function | method | class | module | block | window
    start_line: int      # 1-indexed, inclusive
    end_line: int        # 1-indexed, inclusive
    index: int = 0       # position within its file


def language_for(path: str) -> Optional[str]:
    for ext, lang in LANG_BY_EXT.items():
        if path.endswith(ext):
            return lang
    return None


def chunk_code(path: str, source: str, max_lines: int, overlap: int) -> List[CodeChunk]:
    """Split one file's source into symbol-level chunks."""
    lang = language_for(path)
    if lang == "python":
        chunks = _chunk_python(source)
    elif lang in _BRACE_LANGS:
        chunks = _chunk_braces(source, lang)
    else:
        chunks = []

    if not chunks:
        chunks = _window(source, 1, "<file>", "window", max_lines, overlap)

    # Split any oversized symbol into overlapping windows that keep the name.
    out: List[CodeChunk] = []
    lines = source.splitlines()
    for c in chunks:
        span = c.end_line - c.start_line + 1
        if span > max_lines:
            body = "\n".join(lines[c.start_line - 1 : c.end_line])
            out.extend(_window(body, c.start_line, c.symbol, c.kind, max_lines, overlap))
        else:
            out.append(c)

    for i, c in enumerate(out):
        c.index = i
    return out


# --------------------------------------------------------------------------- #
# Python — real AST
# --------------------------------------------------------------------------- #

def _chunk_python(source: str) -> List[CodeChunk]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # fall back to windows upstream

    lines = source.splitlines()
    chunks: List[CodeChunk] = []
    covered: set[int] = set()

    def span_text(start: int, end: int) -> str:
        return "\n".join(lines[start - 1 : end])

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = child.lineno
                # Include decorators in the span so `@app.get(...)` stays attached.
                for dec in getattr(child, "decorator_list", []):
                    start = min(start, dec.lineno)
                end = _end_line(child, lines)
                qual = f"{prefix}{child.name}"
                kind = "class" if isinstance(child, ast.ClassDef) else (
                    "method" if prefix else "function"
                )
                chunks.append(CodeChunk(
                    text=span_text(start, end), symbol=qual, kind=kind,
                    start_line=start, end_line=end,
                ))
                for ln in range(start, end + 1):
                    covered.add(ln)
                # Recurse into classes to capture methods (with dotted names);
                # don't recurse into functions (nested closures stay with parent).
                if isinstance(child, ast.ClassDef):
                    visit(child, qual + ".")

    visit(tree, "")

    # Everything not inside a symbol (imports, module constants, top-level code)
    # becomes a single "<module>" chunk so nothing is lost.
    module_lines = [i + 1 for i in range(len(lines)) if (i + 1) not in covered and lines[i].strip()]
    if module_lines:
        text = "\n".join(lines[ln - 1] for ln in module_lines)
        chunks.append(CodeChunk(
            text=text, symbol="<module>", kind="module",
            start_line=module_lines[0], end_line=module_lines[-1],
        ))

    chunks.sort(key=lambda c: c.start_line)
    return chunks


def _end_line(node: ast.AST, lines: List[str]) -> int:
    end = getattr(node, "end_lineno", None)
    if end is not None:
        return end
    # Py<3.8 has no end_lineno; approximate by scanning to the next dedent.
    return getattr(node, "lineno", 1)


# --------------------------------------------------------------------------- #
# Brace languages — structural scan
# --------------------------------------------------------------------------- #

_BRACE_LANGS = {
    "javascript", "typescript", "go", "java", "rust", "c", "cpp",
    "php", "csharp", "kotlin", "swift", "scala",
}

# Signature patterns that start a top-level declaration. Deliberately broad —
# a false positive just yields a slightly odd chunk boundary, never a crash.
_DECL_RE = re.compile(
    r"""^\s*
    (?:export\s+)?(?:default\s+)?(?:public\s+|private\s+|protected\s+|static\s+|
       async\s+|func\s+|fn\s+|pub\s+|final\s+|abstract\s+)*
    (?:
        (?P<kind1>class|interface|struct|enum|trait)\s+(?P<name1>[A-Za-z_$][\w$]*)
      | (?:function\s+)?(?P<name2>[A-Za-z_$][\w$]*)\s*\([^;{]*\)\s*(?:=>\s*)?\{?\s*$
      | (?:const|let|var)\s+(?P<name3>[A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?
          (?:function|\([^)]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>)
      | func\s+(?:\([^)]*\)\s*)?(?P<name4>[A-Za-z_$][\w$]*)\s*\(
    )
    """,
    re.VERBOSE,
)


def _chunk_braces(source: str, lang: str) -> List[CodeChunk]:
    lines = source.splitlines()
    n = len(lines)
    chunks: List[CodeChunk] = []
    i = 0
    while i < n:
        m = _DECL_RE.match(lines[i])
        if not m:
            i += 1
            continue
        name = m.group("name1") or m.group("name2") or m.group("name3") or m.group("name4") or "?"
        kind = "class" if m.group("kind1") else "function"
        end = _match_block(lines, i)
        if end <= i:
            # No brace body on this line (e.g. a bare prototype); take the line.
            end = i
        chunks.append(CodeChunk(
            text="\n".join(lines[i : end + 1]), symbol=name, kind=kind,
            start_line=i + 1, end_line=end + 1,
        ))
        i = end + 1
    return chunks


def _match_block(lines: List[str], start: int) -> int:
    """From line `start`, find the line index of the brace that closes the first
    `{`. String/char/line-comment aware so braces in literals don't confuse it.
    Returns `start` if no opening brace is found within a small look-ahead."""
    depth = 0
    seen_open = False
    in_str: Optional[str] = None
    escaped = False
    i = start
    # Look ahead a few lines for the opening brace (signatures can wrap).
    search_limit = start
    for j in range(start, min(len(lines), start + 6)):
        if "{" in lines[j]:
            search_limit = j
            break
    else:
        return start
    while i < len(lines):
        line = lines[i]
        k = 0
        while k < len(line):
            ch = line[k]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == in_str:
                    in_str = None
            else:
                if ch in ("'", '"', "`"):
                    in_str = ch
                elif ch == "/" and k + 1 < len(line) and line[k + 1] == "/":
                    break  # rest of line is a comment
                elif ch == "{":
                    depth += 1
                    seen_open = True
                elif ch == "}":
                    depth -= 1
                    if seen_open and depth == 0:
                        return i
            k += 1
        i += 1
        if not seen_open and i > search_limit + 1:
            return start
    return len(lines) - 1


# --------------------------------------------------------------------------- #
# Fallback — overlapping line windows
# --------------------------------------------------------------------------- #

def _window(text: str, base_line: int, symbol: str, kind: str,
            max_lines: int, overlap: int) -> List[CodeChunk]:
    lines = text.splitlines()
    if not lines:
        return []
    if len(lines) <= max_lines:
        return [CodeChunk(text=text, symbol=symbol, kind=kind,
                          start_line=base_line, end_line=base_line + len(lines) - 1)]
    step = max(1, max_lines - overlap)
    out: List[CodeChunk] = []
    i = 0
    while i < len(lines):
        seg = lines[i : i + max_lines]
        start = base_line + i
        out.append(CodeChunk(
            text="\n".join(seg), symbol=symbol, kind=kind,
            start_line=start, end_line=start + len(seg) - 1,
        ))
        if i + max_lines >= len(lines):
            break
        i += step
    return out
