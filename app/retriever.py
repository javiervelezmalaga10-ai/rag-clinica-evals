"""Retrieval: dense embeddings (default), BM25, or a hybrid fused with Reciprocal Rank Fusion.

Dense is the default because it scored best on evals/dataset.jsonl (see README)."""
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .index import Index, embed
from .text import tokenize

RRF_K = 60


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, index: Index):
        self.index = index
        self.bm25 = BM25Okapi([tokenize(c.for_embedding()) for c in index.chunks])

    def _dense_ranking(self, query: str) -> np.ndarray:
        q = embed([query], self.index.model)[0]
        return np.argsort(-(self.index.vectors @ q))

    def _bm25_ranking(self, query: str) -> np.ndarray:
        return np.argsort(-self.bm25.get_scores(tokenize(query)))

    def search(self, query: str, k: int = 4, mode: str = "dense") -> list[Hit]:
        if mode == "dense":
            order = self._dense_ranking(query)
            return [Hit(self.index.chunks[i], 1.0 / (RRF_K + r + 1)) for r, i in enumerate(order[:k])]
        if mode == "bm25":
            order = self._bm25_ranking(query)
            return [Hit(self.index.chunks[i], 1.0 / (RRF_K + r + 1)) for r, i in enumerate(order[:k])]
        if mode != "hybrid":
            raise ValueError(f"unknown mode {mode!r}")
        scores: dict[int, float] = {}
        for ranking in (self._dense_ranking(query), self._bm25_ranking(query)):
            for rank, i in enumerate(ranking):
                scores[int(i)] = scores.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [Hit(self.index.chunks[i], scores[i]) for i in best]
