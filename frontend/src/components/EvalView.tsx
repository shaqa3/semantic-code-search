import { useState } from "react";
import { runEval } from "../api";
import type { EvalResult } from "../types";

export function EvalView() {
  const [hybrid, setHybrid] = useState<EvalResult | null>(null);
  const [dense, setDense] = useState<EvalResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      const [h, d] = await Promise.all([runEval(true), runEval(false)]);
      setHybrid(h);
      setDense(d);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const hs = hybrid?.summary;
  const ds = dense?.summary;
  const rows: { label: string; key: keyof NonNullable<typeof hs>; fmt?: (n: number) => string }[] = [
    { label: "hit@k", key: "hit_at_k" },
    { label: "MRR", key: "mrr", fmt: (n) => n.toFixed(3) },
    { label: "recall@k", key: "recall_at_k" },
    { label: "symbol@1", key: "symbol_at_1" },
    { label: "accuracy", key: "accuracy" },
  ];

  return (
    <div>
      <div className="evalbar">
        <button className="btn primary" onClick={run} disabled={busy}>
          {busy ? "Running…" : "Run eval (hybrid vs dense)"}
        </button>
        <span className="hint">
          Labelled NL query → file/symbol set. Measures ranking directly and shows what the RRF rerank buys.
        </span>
      </div>

      {error && <div className="err">⚠ {error}</div>}

      {hs && ds && (
        <>
          <table className="eval">
            <thead>
              <tr>
                <th>metric</th>
                <th>hybrid</th>
                <th>dense only</th>
                <th>Δ</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const hv = hs[r.key] as number;
                const dv = ds[r.key] as number;
                const f = r.fmt ?? ((n: number) => n.toFixed(3));
                const delta = hv - dv;
                return (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    <td className="metric">
                      <b className={delta > 0 ? "win" : undefined}>{f(hv)}</b>
                    </td>
                    <td>{f(dv)}</td>
                    <td className={delta > 0 ? "win" : delta < 0 ? "tag-bad" : undefined}>
                      {delta > 0 ? "+" : ""}
                      {f(delta)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          <div className="hint" style={{ marginBottom: 10 }}>
            {hs.n_answerable} answerable + {hs.n_queries - hs.n_answerable} negative queries · top_k = {hs.top_k}
          </div>

          {hybrid!.per_question.map((q, i) => (
            <div className="q-row" key={i}>
              <div className="q">{q.query}</div>
              <div className="q-meta">
                {q.answerable ? (
                  <span className={q.hit ? "tag-ok" : "tag-bad"}>{q.hit ? "hit" : "miss"}</span>
                ) : (
                  <span className={q.false_positive ? "tag-bad" : "tag-ok"}>
                    {q.false_positive ? "false-positive" : "correctly-rejected"}
                  </span>
                )}
                {q.rank > 0 && <span>rank {q.rank}</span>}
                {q.answerable && <span>rr {q.reciprocal_rank}</span>}
                <span>cos {q.best_dense}</span>
                {q.top && (
                  <span>
                    → {q.top.path.split("/").slice(-1)[0]}:{q.top.lines} {q.top.symbol}
                  </span>
                )}
              </div>
            </div>
          ))}
        </>
      )}

      {!hs && !error && (
        <div className="empty">Run the harness to score retrieval quality on the labelled query set.</div>
      )}
    </div>
  );
}
