"""Build and load the vector index (embeddings on disk, no external database)."""

import json
from pathlib import Path

import numpy as np

from .chunking import Chunk, load_chunks

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
INDEX_DIR = ROOT / "data" / "index"

_embedders: dict = {}


def get_embedder(model: str = DEFAULT_MODEL):
    if model not in _embedders:
        from fastembed import TextEmbedding

        _embedders[model] = TextEmbedding(model_name=model)
    return _embedders[model]


def embed(texts: list[str], model: str = DEFAULT_MODEL) -> np.ndarray:
    vectors = np.array(list(get_embedder(model).embed(texts)), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, model: str = DEFAULT_MODEL):
        self.chunks, self.vectors, self.model = chunks, vectors, model

    @classmethod
    def build(cls, docs_dir: Path = DOCS_DIR, model: str = DEFAULT_MODEL) -> "Index":
        chunks = load_chunks(docs_dir)
        return cls(chunks, embed([c.for_embedding() for c in chunks], model), model)

    def save(self, index_dir: Path = INDEX_DIR) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "vectors.npy", self.vectors)
        (index_dir / "chunks.json").write_text(
            json.dumps(
                {"model": self.model, "chunks": [c.to_dict() for c in self.chunks]}, ensure_ascii=False, indent=1
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR) -> "Index":
        meta = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        return cls([Chunk(**c) for c in meta["chunks"]], np.load(index_dir / "vectors.npy"), meta["model"])

    @classmethod
    def load_or_build(cls, index_dir: Path = INDEX_DIR) -> "Index":
        if (index_dir / "chunks.json").exists():
            return cls.load(index_dir)
        index = cls.build()
        index.save(index_dir)
        return index


if __name__ == "__main__":
    idx = Index.build()
    idx.save()
    print(f"Indexed {len(idx.chunks)} chunks from {DOCS_DIR} with {idx.model}")
