"""HTTP API: POST /ask answers a patient question with sources."""
from functools import lru_cache

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from .generator import Generator
from .index import Index
from .retriever import Retriever

app = FastAPI(title="Clinic RAG assistant", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=4, ge=1, le=8)


class Source(BaseModel):
    id: str
    section: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    sources: list[Source]
    model: str
    latency_s: float


@lru_cache
def get_retriever() -> Retriever:
    return Retriever(Index.load_or_build())


@lru_cache
def get_generator() -> Generator:
    return Generator()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, retriever: Retriever = Depends(get_retriever), generator: Generator = Depends(get_generator)):
    hits = retriever.search(req.question, k=req.k)
    result = generator.answer(req.question, hits)
    return AskResponse(
        answer=result.text,
        citations=result.citations,
        sources=[Source(id=h.chunk.id, section=h.chunk.section, score=round(h.score, 4)) for h in hits],
        model=result.model,
        latency_s=result.latency_s,
    )
