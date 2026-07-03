"""Command-line eval runner: `python -m app.evalcli`.

Boots the store (indexing the sample repo if empty), runs the labelled query set
through both the hybrid and dense-only retrievers, and prints a comparison table.
This is what produces the numbers quoted in the README — re-run it after changing
the chunker, the embedding model, or the retriever to reproduce an experiment.
"""

import asyncio

from .config import settings
from .eval import load_evalset, run_eval
from .indexer import seed_sample_repo
from .store import Store


async def main() -> None:
    store = Store(settings.data_dir)
    if store.is_empty():
        nf, nc = await seed_sample_repo(store)
        print(f"indexed sample repo: {nf} files, {nc} chunks\n")

    evalset = load_evalset()
    if not evalset:
        print("no evalset found")
        return

    print(f"backend: embed={settings.embed_backend} llm={settings.llm_backend} "
          f"| max_chunk_lines={settings.max_chunk_lines} top_k={settings.top_k}\n")

    header = (f"{'retriever':<26}{'hit@k':>8}{'MRR':>8}{'recall@k':>10}"
              f"{'symbol@1':>10}{'accuracy':>10}")
    print(header)
    print("-" * len(header))
    for label, hybrid in [("hybrid (dense+BM25 RRF)", True), ("dense only", False)]:
        res = await run_eval(store, evalset, hybrid=hybrid, top_k=settings.top_k)
        s = res["summary"]
        print(f"{label:<26}{s['hit_at_k']:>8.2f}{s['mrr']:>8.3f}"
              f"{s['recall_at_k']:>10.2f}{s['symbol_at_1']:>10.2f}{s['accuracy']:>10.2f}")
    print(f"\n({res['summary']['n_answerable']} answerable + "
          f"{res['summary']['n_queries'] - res['summary']['n_answerable']} negative queries)")


if __name__ == "__main__":
    asyncio.run(main())
