"""Compare retrieval configurations on the answerable questions of evals/dataset.jsonl.

    python -m evals.experiments            # writes evals/results/experiments.md

Measures hit@1, hit@4, MRR and the median query latency for every embedding model x mode x reranker.
Offline and free: no LLM calls."""

import statistics
import time
from pathlib import Path

from app.index import Index
from app.retriever import Retriever
from evals.run import load_dataset

EMBEDDINGS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "minishlab/potion-multilingual-128M",
]
RERANKERS = [None, "BAAI/bge-reranker-v2-m3-int8"]
MODES = ["bm25", "dense", "hybrid"]
K = 4
OUT = Path(__file__).resolve().parent / "results" / "experiments.md"


def evaluate(retriever: Retriever, items: list[dict], mode: str) -> dict:
    hit1, hitk, rr, lat = [], [], [], []
    for item in items:
        t = time.perf_counter()
        docs = [h.chunk.doc for h in retriever.search(item["question"], k=K, mode=mode)]
        lat.append((time.perf_counter() - t) * 1000)
        rank = next((i + 1 for i, d in enumerate(docs) if d in item["expected_docs"]), None)
        hit1.append(rank == 1)
        hitk.append(rank is not None)
        rr.append(1 / rank if rank else 0.0)
    return {
        "hit1": statistics.mean(hit1),
        "hitk": statistics.mean(hitk),
        "mrr": statistics.mean(rr),
        "ms": statistics.median(lat),
    }


def main() -> None:
    items = [i for i in load_dataset() if i["type"] == "answerable"]
    rows = []
    for model in EMBEDDINGS:
        t = time.perf_counter()
        index = Index.build(model=model)
        build_s = time.perf_counter() - t
        for reranker in RERANKERS:
            retriever = Retriever(index, reranker=reranker)
            for mode in MODES:
                if reranker and mode != "dense":
                    continue  # the reranker reorders the dense candidates only
                m = evaluate(retriever, items, mode)
                name = model.split("/")[-1]
                rows.append((name, mode, reranker.split("/")[-1] if reranker else "—", m, build_s))
                print(name, mode, reranker, {k: round(v, 3) for k, v in m.items()})
    lines = [
        f"# Retrieval experiments ({len(items)} answerable questions, k={K})",
        "",
        "| Embedding model | Mode | Reranker | hit@1 | hit@4 | MRR | median ms/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, mode, rr, m, _ in sorted(rows, key=lambda r: -r[3]["mrr"]):
        lines.append(f"| {name} | {mode} | {rr} | {m['hit1']:.2f} | {m['hitk']:.2f} | {m['mrr']:.2f} | {m['ms']:.0f} |")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
