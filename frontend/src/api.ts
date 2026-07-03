import type {
  Config, EvalResult, FileInfo, Health, SearchResponse, StoreStats,
} from "./types";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    headers: { "content-type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  if (res.status === 204) return undefined as T;
  return res.json();
}

export const getHealth = () => req<Health>("/health");
export const getConfig = () => req<Config>("/config");
export const listFiles = () =>
  req<{ files: FileInfo[]; stats: StoreStats }>("/files");
export const indexRepo = (path: string, name?: string) =>
  req<{ name: string; n_files: number; n_chunks: number }>("/index", {
    method: "POST",
    body: JSON.stringify({ path, name }),
  });
export const deleteFile = (id: number) =>
  req<{ deleted: number }>(`/files/${id}`, { method: "DELETE" });
export const search = (query: string, hybrid: boolean, top_k?: number) =>
  req<SearchResponse>("/search", {
    method: "POST",
    body: JSON.stringify({ query, hybrid, top_k }),
  });
export const runEval = (hybrid: boolean) =>
  req<EvalResult>("/eval", { method: "POST", body: JSON.stringify({ hybrid }) });

// ---- generic SSE POST stream --------------------------------------------- //

export interface SSEHandlers {
  [event: string]: (payload: any) => void;
}

/**
 * POST a JSON body and consume the text/event-stream response, dispatching each
 * `event:`/`data:` frame to the matching handler. The browser EventSource API is
 * GET-only, so we parse SSE frames by hand to be able to POST.
 */
export async function streamSSE(
  path: string,
  body: unknown,
  handlers: SSEHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`/api${path}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    handlers.error?.({ message: `request failed: ${res.status} ${res.statusText}` });
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatch = (frame: string) => {
    let event = "message";
    let data = "";
    for (const line of frame.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    if (!data) return;
    handlers[event]?.(JSON.parse(data));
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      if (frame.trim()) dispatch(frame);
    }
  }
}
