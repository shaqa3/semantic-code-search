import { useState } from "react";
import { streamSSE } from "../api";

const SAMPLE = `diff --git a/auth/tokens.py b/auth/tokens.py
--- a/auth/tokens.py
+++ b/auth/tokens.py
@@ def verify_jwt(token, secret):
-    if expected != sig:
+    if not hmac.compare_digest(expected, sig):
         raise ValueError("bad signature")
+    # TODO: reject "none" alg tokens
+    print("verified token for", claims.get("sub"))
     return claims
diff --git a/db/pool.py b/db/pool.py
--- a/db/pool.py
+++ b/db/pool.py
@@ def run_migration(conn, migrations_dir):
     return count
+
+def drop_all_tables(conn):
+    conn.executescript("DROP TABLE users; DROP TABLE sessions;")`;

function renderMarkdownish(text: string) {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g).map((p, i) => {
    if (p.startsWith("`") && p.endsWith("`")) return <code key={i}>{p.slice(1, -1)}</code>;
    if (p.startsWith("**") && p.endsWith("**")) return <b key={i}>{p.slice(2, -2)}</b>;
    return <span key={i}>{p}</span>;
  });
}

export function PRView() {
  const [diff, setDiff] = useState("");
  const [flags, setFlags] = useState<string[]>([]);
  const [summary, setSummary] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function summarize() {
    const d = diff.trim();
    if (!d || busy) return;
    setBusy(true);
    setError(null);
    setFlags([]);
    setSummary("");
    let acc = "";
    try {
      await streamSSE(
        "/pr/summarize",
        { diff: d },
        {
          flags: (p) => setFlags(p.flags),
          token: (p) => {
            acc += p.text;
            setSummary(acc);
          },
          error: (p) => setError(p.message),
          done: () => setBusy(false),
        },
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <div className="hint" style={{ marginBottom: 10 }}>
        Paste a unified diff. The summary is generated; the risk flags are deterministic (missing tests,
        auth/secrets, destructive SQL, injection-prone APIs, TODOs) so a reviewer never relies on the model to catch them.
      </div>
      <textarea
        className="diff"
        value={diff}
        placeholder="Paste `git diff` output here…"
        onChange={(e) => setDiff(e.target.value)}
      />
      <div className="evalbar" style={{ marginTop: 12 }}>
        <button className="btn primary" onClick={summarize} disabled={busy}>
          {busy ? "Summarizing…" : "Summarize PR"}
        </button>
        <button className="btn" onClick={() => setDiff(SAMPLE)} disabled={busy}>
          Load sample diff
        </button>
      </div>

      {error && <div className="err">⚠ {error}</div>}

      {flags.length > 0 && (
        <div className="flags">
          {flags.map((f, i) => (
            <div className="flag" key={i}>
              <span className="i">⚠</span>
              <span>{f}</span>
            </div>
          ))}
        </div>
      )}

      {summary && <div className="summary">{renderMarkdownish(summary)}</div>}
    </div>
  );
}
