import { useState } from "react";
import { search } from "../api";
import type { SearchResponse } from "../types";
import { ResultCard } from "./ResultCard";

const EXAMPLES = [
  "where do we validate auth tokens?",
  "how are passwords hashed?",
  "rate limiting logic",
  "retry a failed request with backoff",
  "format money for display",
  "apply pending schema migrations",
];

export function SearchView() {
  const [query, setQuery] = useState("");
  const [hybrid, setHybrid] = useState(true);
  const [resp, setResp] = useState<SearchResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(q: string) {
    const text = q.trim();
    if (!text) return;
    setQuery(text);
    setBusy(true);
    setError(null);
    try {
      setResp(await search(text, hybrid));
    } catch (e) {
      setError((e as Error).message);
      setResp(null);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <div className="searchbar">
        <input
          value={query}
          placeholder="Describe the code you're looking for…"
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && run(query)}
        />
        <button className="btn primary" onClick={() => run(query)} disabled={busy}>
          {busy ? "Searching…" : "Search"}
        </button>
      </div>

      <div className="opts">
        <label className="toggle">
          <input type="checkbox" checked={hybrid} onChange={(e) => setHybrid(e.target.checked)} />
          Hybrid (dense + BM25 · RRF)
        </label>
        <span className="hint">
          Toggle off for dense-only — a live retrieval inspector for what the rerank buys.
        </span>
      </div>

      <div className="examples">
        {EXAMPLES.map((ex) => (
          <span key={ex} className="chip" onClick={() => run(ex)}>
            {ex}
          </span>
        ))}
      </div>

      {error && <div className="err">⚠ {error}</div>}

      {resp && !error && (
        <>
          <div className="hint" style={{ marginBottom: 12 }}>
            {resp.results.length} results · best dense cosine{" "}
            <b style={{ color: "var(--text)" }}>{resp.best_dense.toFixed(3)}</b>
            {resp.best_dense < resp.min_score && " · below confidence threshold — likely nothing relevant"}
          </div>
          {resp.results.length === 0 && <div className="empty">No matches.</div>}
          {resp.results.map((r, i) => (
            <ResultCard key={r.chunk_id} result={r} rank={i + 1} />
          ))}
        </>
      )}

      {!resp && !error && (
        <div className="empty">Search your indexed code by meaning, or try an example above.</div>
      )}
    </div>
  );
}
