"""HTTP API: POST /ask answers a patient question with sources.

Every request is logged as one JSON line (request id, latency, retrieval ids, tokens) so it can be
shipped to any log stack and used to build dashboards or to replay failures into the eval set."""

import json
import logging
import os
import time
import uuid
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel, Field

from .generator import Generator
from .index import Index
from .retriever import DEFAULT_RERANKER, Retriever

logger = logging.getLogger("rag")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(message)s")

app = FastAPI(title="Clinic RAG assistant", version="1.1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=4, ge=1, le=8)


class Source(BaseModel):
    id: str
    section: str
    score: float


class AskResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[str]
    sources: list[Source]
    model: str
    latency_s: float
    input_tokens: int
    output_tokens: int


@lru_cache
def get_retriever() -> Retriever:
    reranker = os.getenv("RERANKER", DEFAULT_RERANKER)
    return Retriever(Index.load_or_build(), reranker=None if reranker.lower() in ("", "none") else reranker)


@lru_cache
def get_generator() -> Generator:
    return Generator()


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    response = await call_next(request)
    response.headers["x-request-id"] = request.state.request_id
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(
    req: AskRequest,
    request: Request,
    retriever: Annotated[Retriever, Depends(get_retriever)],
    generator: Annotated[Generator, Depends(get_generator)],
) -> AskResponse:
    start = time.perf_counter()
    hits = retriever.search(req.question, k=req.k)
    retrieval_ms = round((time.perf_counter() - start) * 1000, 1)
    result = generator.answer(req.question, hits)
    total_s = round(time.perf_counter() - start, 3)
    logger.info(
        json.dumps(
            {
                "event": "ask",
                "request_id": request.state.request_id,
                "retrieval_ms": retrieval_ms,
                "latency_s": total_s,
                "retrieved": [h.chunk.id for h in hits],
                "citations": result.citations,
                "model": result.model,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }
        )
    )
    return AskResponse(
        request_id=request.state.request_id,
        answer=result.text,
        citations=result.citations,
        sources=[Source(id=h.chunk.id, section=h.chunk.section, score=round(h.score, 4)) for h in hits],
        model=result.model,
        latency_s=total_s,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
