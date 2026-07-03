"""Retrieval evaluation harness — the actual differentiator.

Semantic search is only as good as its ranking, so we measure ranking directly
against a labelled set of natural-language queries, each tagged with the file
(and often the exact symbol) that should come back:

* **hit@k**   — a relevant chunk is anywhere in the top-k.
* **MRR**     — 1/rank of the first relevant chunk (0 if none), averaged. Rewards
  putting the right result *first*, not just somewhere in the list.
* **symbol@1** — the single top result is the exact labelled symbol. The strict
  "did it nail it" score.
* **recall@k** — fraction of a query's relevant files that appear in the top-k
  (for queries with several right answers).

`negatives` (queries whose answer isn't in the repo) check that a low best-score
correctly signals "nothing relevant" rather than confidently returning junk.

Running the same set with `hybrid` on vs off is how the README's "what the RRF
rerank buys" numbers are produced — re-run after changing the chunker or model
to reproduce an experiment.
"""

from __future__ import annotations

import json
import os
from typing import List

from .config import settings
from .retrieve import best_dense_score, retrieve
from .store import Store


def load_evalset() -> list:
    path = os.path.join(os.path.dirname(__file__), "..", "data", "evalset.json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _path_matches(result_path: str, relevant: str) -> bool:
    # Label uses a basename or a suffix; match generously against the stored
    # (repo-prefixed) path.
    return relevant.lower() in result_path.lower()


async def run_eval(store: Store, evalset: list, hybrid: bool, top_k: int) -> dict:
    per_query = []
    for item in evalset:
        q = item["query"]
        answerable = item.get("answerable", True)
        rel_files = [f.lower() for f in item.get("relevant_files", [])]
        rel_symbol = (item.get("relevant_symbol") or "").lower()

        results = await retrieve(
            store, q, top_k=top_k, candidate_k=settings.candidate_k, hybrid=hybrid
        )
        best = best_dense_score(results)

        # rank of the first result matching any relevant file
        rank = 0
        matched_files = set()
        for i, r in enumerate(results):
            hit_file = any(_path_matches(r.path, rf) for rf in rel_files)
            if hit_file:
                matched_files.add(next(rf for rf in rel_files if _path_matches(r.path, rf)))
                if rank == 0:
                    rank = i + 1
        hit = rank > 0
        rr = (1.0 / rank) if rank else 0.0
        recall = (len(matched_files) / len(rel_files)) if rel_files else 0.0

        symbol_at_1 = False
        if results and rel_symbol:
            symbol_at_1 = rel_symbol in results[0].symbol.lower()

        if answerable:
            correct = hit
        else:
            # Correct behaviour on a negative: the top result is weakly matched.
            correct = best < settings.min_score
            hit = not correct  # for display: a "hit" on a negative is a false positive

        per_query.append({
            "query": q,
            "answerable": answerable,
            "hit": bool(hit) if answerable else None,
            "false_positive": (not answerable and best >= settings.min_score),
            "rank": rank,
            "reciprocal_rank": round(rr, 3),
            "recall": round(recall, 3),
            "symbol_at_1": symbol_at_1,
            "best_dense": round(best, 3),
            "correct": bool(correct),
            "top": (
                {"path": results[0].path, "symbol": results[0].symbol,
                 "lines": f"{results[0].start_line}-{results[0].end_line}"}
                if results else None
            ),
        })

    pos = [p for p in per_query if p["answerable"]]
    n = len(per_query) or 1
    npos = len(pos) or 1
    with_sym = [p for p in pos if p["symbol_at_1"] is not None]
    summary = {
        "n_queries": len(per_query),
        "n_answerable": len(pos),
        "hit_at_k": round(sum(1 for p in pos if p["hit"]) / npos, 3),
        "mrr": round(sum(p["reciprocal_rank"] for p in pos) / npos, 3),
        "recall_at_k": round(sum(p["recall"] for p in pos) / npos, 3),
        "symbol_at_1": round(sum(1 for p in pos if p["symbol_at_1"]) / npos, 3),
        "accuracy": round(sum(1 for p in per_query if p["correct"]) / n, 3),
        "hybrid": hybrid,
        "top_k": top_k,
    }
    return {"summary": summary, "per_question": per_query}
