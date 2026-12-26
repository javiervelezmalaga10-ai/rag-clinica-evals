"""Retrieval: dense embeddings (default), BM25, or a hybrid fused with Reciprocal Rank Fusion,
optionally followed by a cross-encoder reranker over the top candidates.

The defaults were chosen with evals/experiments.py (results in the README)."""

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .index import Index, embed
from .text import tokenize

RRF_K = 60
# Chosen with evals/experiments.py: reranking the top 8 dense candidates gave hit@1 = 1.00 at ~1.7 s on CPU.
DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3-int8"
DEFAULT_CANDIDATES = 8
MODES = ("dense", "bm25", "hybrid")


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, index: Index, reranker: str | None = None, candidates: int = DEFAULT_CANDIDATES):
        self.index = index
        self.bm25 = BM25Okapi([tokenize(c.for_embedding()) for c in index.chunks])
        self.candidates = candidates
        self.reranker_name = reranker
        self._reranker = None
        if reranker:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._reranker = TextCrossEncoder(model_name=reranker)

    def _dense_scores(self, query: str) -> np.ndarray:
        return self.index.vectors @ embed([query], self.index.model)[0]

    def _ranking(self, query: str, mode: str) -> list[tuple[int, float]]:
        if mode == "dense":
            scores = self._dense_scores(query)
            return [(int(i), float(scores[i])) for i in np.argsort(-scores)]
        if mode == "bm25":
            scores = self.bm25.get_scores(tokenize(query))
            return [(int(i), float(scores[i])) for i in np.argsort(-scores)]
        if mode == "hybrid":
            fused: dict[int, float] = {}
            for sub in ("dense", "bm25"):
                for rank, (i, _) in enumerate(self._ranking(query, sub)):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
            return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")

    def search(self, query: str, k: int = 4, mode: str = "dense") -> list[Hit]:
        ranked = self._ranking(query, mode)
        if self._reranker is None:
            return [Hit(self.index.chunks[i], s) for i, s in ranked[:k]]
        pool = [i for i, _ in ranked[: self.candidates]]
        scores = list(self._reranker.rerank(query, [self.index.chunks[i].for_embedding() for i in pool]))
        order = sorted(range(len(pool)), key=lambda j: scores[j], reverse=True)[:k]
        return [Hit(self.index.chunks[pool[j]], float(scores[j])) for j in order]
