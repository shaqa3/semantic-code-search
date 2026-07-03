import { useState } from "react";
import { streamSSE } from "../api";
import type { Result } from "../types";

// Render inline `code` spans and **bold** from the explanation stream.
function renderExplain(text: string) {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return parts.map((p, i) => {
    if (p.startsWith("`") && p.endsWith("`")) return <code key={i}>{p.slice(1, -1)}</code>;
    if (p.startsWith("**") && p.endsWith("**")) return <b key={i}>{p.slice(2, -2)}</b>;
    return <span key={i}>{p}</span>;
  });
}

export function ResultCard({ result, rank }: { result: Result; rank: number }) {
  const [explanation, setExplanation] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function explain() {
    if (busy) return;
    setBusy(true);
    setExplanation("");
    let acc = "";
    try {
      await streamSSE(
        "/explain",
        { chunk_id: result.chunk_id },
        {
          token: (p) => {
            acc += p.text;
            setExplanation(acc);
          },
          error: (p) => setExplanation(`⚠ ${p.message}`),
          done: () => setBusy(false),
        },
      );
    } catch (e) {
      setExplanation(`⚠ ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="result">
      <div className="result-head">
        <span className="rank">#{rank}</span>
        <span className="path">{result.path}</span>
        <span className="lines">
          :{result.start_line}-{result.end_line}
        </span>
        <span className="lang">{result.language}</span>
        <span className="kind">{result.kind}</span>
        <span className="sym">{result.symbol}</span>
        <span className="scores">
          {result.dense != null && (
            <span className="score dense" title="dense cosine similarity">
              dense <b>{result.dense.toFixed(3)}</b>
            </span>
          )}
          {result.lexical != null && (
            <span className="score lex" title="BM25 lexical score">
              bm25 <b>{result.lexical.toFixed(2)}</b>
            </span>
          )}
        </span>
      </div>
      <pre className="code">{result.text}</pre>
      <div className="result-foot">
        <button className="btn" onClick={explain} disabled={busy}>
          {busy ? "Explaining…" : explanation ? "Re-explain" : "Explain this"}
        </button>
        {explanation !== null && (
          <div className="explain">{renderExplain(explanation)}</div>
        )}
      </div>
    </div>
  );
}
