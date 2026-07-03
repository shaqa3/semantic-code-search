export interface StoreStats {
  files: number;
  chunks: number;
  dim: number;
  languages: Record<string, number>;
}

export interface Health {
  status: string;
  store: StoreStats;
  ollama_ready: boolean;
}

export interface Config {
  data_dir: string;
  embed_backend: string;
  llm_backend: string;
  ollama_host: string;
  embed_model: string;
  chat_model: string;
  hash_dim: number;
  max_chunk_lines: number;
  chunk_overlap_lines: number;
  top_k: number;
  candidate_k: number;
  min_score: number;
  max_file_bytes: number;
}

export interface FileInfo {
  id: number;
  path: string;
  language: string;
  n_chunks: number;
  created: number;
}

export interface Result {
  chunk_id: number;
  file_id: number;
  path: string;
  language: string;
  symbol: string;
  kind: string;
  start_line: number;
  end_line: number;
  text: string;
  score: number;
  dense: number | null;
  lexical: number | null;
}

export interface SearchResponse {
  results: Result[];
  best_dense: number;
  min_score: number;
}

export interface EvalSummary {
  n_queries: number;
  n_answerable: number;
  hit_at_k: number;
  mrr: number;
  recall_at_k: number;
  symbol_at_1: number;
  accuracy: number;
  hybrid: boolean;
  top_k: number;
}

export interface EvalQuery {
  query: string;
  answerable: boolean;
  hit: boolean | null;
  false_positive: boolean;
  rank: number;
  reciprocal_rank: number;
  recall: number;
  symbol_at_1: boolean;
  best_dense: number;
  correct: boolean;
  top: { path: string; symbol: string; lines: string } | null;
}

export interface EvalResult {
  summary: EvalSummary | null;
  per_question: EvalQuery[];
}
