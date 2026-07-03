import { useEffect, useState } from "react";
import { getConfig, getHealth, indexRepo, listFiles } from "./api";
import type { Config, FileInfo, Health, StoreStats } from "./types";
import { SearchView } from "./components/SearchView";
import { EvalView } from "./components/EvalView";
import { PRView } from "./components/PRView";

type Tab = "search" | "eval" | "pr";

function IndexPanel({ onIndexed }: { onIndexed: () => void }) {
  const [path, setPath] = useState("");
  const [files, setFiles] = useState<FileInfo[]>([]);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  async function refresh() {
    setFiles((await listFiles()).files);
  }
  useEffect(() => {
    refresh();
  }, []);

  async function doIndex() {
    const p = path.trim();
    if (!p || busy) return;
    setBusy(true);
    setMsg(null);
    try {
      const r = await indexRepo(p);
      setMsg(`Indexed ${r.name}: ${r.n_files} files, ${r.n_chunks} chunks.`);
      setPath("");
      await refresh();
      onIndexed();
    } catch (e) {
      setMsg(`⚠ ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="index-panel">
      <div className="searchbar" style={{ marginBottom: 0 }}>
        <input
          value={path}
          placeholder="Index another repo — absolute path, e.g. /Users/you/code/myproject"
          onChange={(e) => setPath(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && doIndex()}
        />
        <button className="btn" onClick={doIndex} disabled={busy}>
          {busy ? "Indexing…" : "Index"}
        </button>
      </div>
      {msg && <div className="hint" style={{ marginTop: 10 }}>{msg}</div>}
      {files.length > 0 && (
        <div className="filelist">
          {files.map((f) => (
            <span className="file-pill" key={f.id}>
              {f.path} · {f.n_chunks}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("search");
  const [health, setHealth] = useState<Health | null>(null);
  const [config, setConfig] = useState<Config | null>(null);
  const [stats, setStats] = useState<StoreStats | null>(null);

  async function refreshHealth() {
    try {
      const h = await getHealth();
      setHealth(h);
      setStats(h.store);
    } catch {
      /* backend not up yet */
    }
  }
  useEffect(() => {
    refreshHealth();
    getConfig().then(setConfig).catch(() => {});
  }, []);

  const offline = config && config.embed_backend === "offline";

  return (
    <div className="wrap">
      <header className="top">
        <div>
          <div className="brand">
            <span className="dot" />
            <h1>Semantic Code Search</h1>
          </div>
          <div className="sub">Local-first natural-language search over a codebase — on Ollama.</div>
        </div>
        <div className="badges">
          {config && (
            <span className={`badge ${offline ? "warn" : "ok"}`}>
              embed <b>{config.embed_backend}</b>
              {!offline && ` · ${config.embed_model}`}
            </span>
          )}
          {config && (
            <span className={`badge ${config.llm_backend === "offline" ? "warn" : "ok"}`}>
              llm <b>{config.llm_backend}</b>
              {config.llm_backend !== "offline" && ` · ${config.chat_model}`}
            </span>
          )}
          {health && (
            <span className={`badge ${health.ollama_ready ? "ok" : "warn"}`}>
              ollama <b>{health.ollama_ready ? "ready" : "down"}</b>
            </span>
          )}
          {stats && (
            <span className="badge">
              <b>{stats.files}</b> files · <b>{stats.chunks}</b> chunks
            </span>
          )}
        </div>
      </header>

      <IndexPanel onIndexed={refreshHealth} />

      <div className="tabs">
        <button className={`tab ${tab === "search" ? "active" : ""}`} onClick={() => setTab("search")}>
          Search
        </button>
        <button className={`tab ${tab === "eval" ? "active" : ""}`} onClick={() => setTab("eval")}>
          Evaluate
        </button>
        <button className={`tab ${tab === "pr" ? "active" : ""}`} onClick={() => setTab("pr")}>
          PR summarizer
        </button>
      </div>

      {tab === "search" && <SearchView />}
      {tab === "eval" && <EvalView />}
      {tab === "pr" && <PRView />}

      <footer>
        Local-first · Ollama (nomic-embed-text + qwen2.5-coder) · SQLite + NumPy vector store · roll-your-own BM25 + RRF
      </footer>
    </div>
  );
}
