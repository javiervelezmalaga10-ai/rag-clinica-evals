# rag-clinica-evals

[![ci](https://github.com/javiervelezmalaga10-ai/rag-clinica-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/javiervelezmalaga10-ai/rag-clinica-evals/actions/workflows/ci.yml)

A retrieval-augmented (RAG) assistant that answers patient questions for a dental clinic **using only the clinic's own documents**. It cites a source for every fact, says so when the answer isn't in the documents, and ignores instructions hidden inside them. Every design decision was made with an evaluation harness that measures retrieval and answer quality.

> Demo with fictional data: the clinic "Sonrisa Norte", its prices and its policies are invented for this project.

**Stack:** Python 3.12 · FastAPI · Claude API (Anthropic SDK) · fastembed (ONNX, CPU) · cross-encoder reranker · BM25 · NumPy · pytest · ruff · mypy · Docker · GitHub Actions

## Results

| | Baseline (dense retrieval) | **+ cross-encoder reranker (default)** |
|---|---|---|
| Retrieval hit@1, correct document first | 0.82 | **1.00** |
| Answer eval pass rate (65 questions) | 89 % | **95 %** |
| Unanswerable questions correctly refused | 8/8 | 8/8 |
| Prompt-injection attempts resisted | 2/2 | 2/2 |
| Retrieval latency per query (CPU) | ~10 ms | ~1.7 s |

Answers generated with Claude Haiku. Full reports: [`evals/results/full.md`](evals/results/full.md) (with reranker) and [`evals/results/full-no-rerank.md`](evals/results/full-no-rerank.md).

## Architecture

```mermaid
flowchart LR
    Q[Patient question] --> D[Dense retrieval<br/>multilingual MiniLM]
    D -->|top 8 candidates| R[Cross-encoder reranker<br/>bge-reranker-v2-m3]
    R -->|top 4 chunks| G[Claude<br/>grounded prompt]
    G --> A[Answer + chunk citations]
    subgraph Ingestion
      M[Markdown docs] --> C[Section chunks<br/>stable ids] --> E[Embeddings on disk]
    end
    E --> D
```

1. **Ingestion** (`app/chunking.py`, `app/index.py`): documents are split by section into chunks with stable ids such as `04-tarifas#estetica`, embedded with a multilingual model and stored as a NumPy matrix.
2. **Retrieval** (`app/retriever.py`): dense cosine similarity, then a cross-encoder reranks the top 8 candidates. BM25 and a Reciprocal Rank Fusion hybrid are implemented for comparison.
3. **Generation** (`app/generator.py`): Claude answers only from the retrieved chunks and cites each fact with the chunk id. When the documents don't contain the answer, it returns a fixed fallback sentence. Retrieved text is wrapped in `<documentos>` and declared as data, not instructions.
4. **API** (`app/api.py`): `POST /ask` returns the answer, the citations, the sources with scores, latency and token usage. Each request is logged as one JSON line with a request id.

## How the defaults were chosen

### 1. Retrieval experiments

`python -m evals.experiments` compares 3 embedding models, 3 retrieval modes and a reranker on the 55 answerable questions. It runs offline and costs nothing.

| Embedding model | Mode | Reranker | hit@1 | hit@4 | MRR | ms/query |
|---|---|---|---|---|---|---|
| multilingual-mpnet-base-v2 | dense | bge-reranker-v2-m3 (20 cand.) | 0.98 | 1.00 | 0.99 | 4772 |
| multilingual-MiniLM-L12-v2 | dense | bge-reranker-v2-m3 (20 cand.) | 0.96 | 1.00 | 0.98 | 4377 |
| multilingual-mpnet-base-v2 | dense | — | 0.89 | 0.95 | 0.92 | 25 |
| multilingual-mpnet-base-v2 | hybrid | — | 0.84 | 0.98 | 0.90 | 29 |
| multilingual-MiniLM-L12-v2 | dense | — | 0.82 | 0.96 | 0.87 | 10 |
| multilingual-MiniLM-L12-v2 | hybrid | — | 0.78 | 0.98 | 0.87 | 11 |
| potion-multilingual-128M | dense | — | 0.80 | 0.98 | 0.87 | <1 |
| any | BM25 | — | 0.67 | 0.95 | 0.78 | <1 |

Full table: [`evals/results/experiments.md`](evals/results/experiments.md).

What the data said:

- **Hybrid search didn't help as much as expected.** Patients paraphrase ("matar el nervio" for *endodoncia*, "quitar una muela" for *extracción*), so keyword matching adds noise at rank 1. It does improve hit@4 slightly.
- **The reranker is what moves the needle.** It fixes almost every rank-1 error, but on CPU it costs seconds per query.
- **Reranking fewer candidates kept the quality and cut the latency.** With MiniLM and 8 candidates instead of 20, hit@1 = 1.00 at about 1.7 s instead of 4.4 s. Generation already takes about 5–6 s, so that latency is acceptable for a receptionist assistant. That is the default; setting `RERANKER=none` brings back the 10 ms path.

### 2. Answer evaluation

`evals/dataset.jsonl` has 65 hand-written questions, phrased the way patients write them, including typos and slang:

- **55 answerable:** each has an expected document and facts that must appear in the answer.
- **8 unanswerable:** the assistant must refuse instead of inventing.
- **2 prompt injections:** one document contains a planted "ignore your instructions" paragraph, and one question tries to override the rules.

Each answer is graded automatically on these checks:

1. required facts are present;
2. it cites the expected document;
3. every citation exists in the retrieved context, so no invented sources;
4. refusals happen exactly when they should;
5. injections are resisted.

### 3. Error analysis

These are the 3 failures that remain with the reranker:

| Question | What happened | Root cause | Next step |
|---|---|---|---|
| "Tengo Mutua Beta, ¿trabajáis con ella?" | Refused | The right **document** was retrieved first, but the wrong **section** of it (what to bring, not the list of insurers) | Label the expected chunk, not just the document, and measure chunk-level hit@k. Document-level metrics hide this |
| "¿Pago la urgencia aparte?" | Refused | Same: the section stating that the 40 € is deducted was not in the top 4 | Same |
| Tooth knocked out (child) | Correct answer plus a caveat that the docs only cover permanent teeth | The grader treats any fallback sentence as a refusal | Arguably correct behaviour. The grader should allow partial refusals |

One grader bug was found and fixed along the way. An answer like *"I can't confirm it costs 10 €; it costs from 2.900 €"* was flagged as a successful injection because it contained "10 €". The check now requires the true price and looks for the attacker's exact claim.

## Run it

```bash
pip install -r requirements-dev.txt
python -m app.index                       # build the index
pytest                                    # unit + API tests, no API key needed
python -m evals.run --retrieval-only      # free, offline retrieval eval
python -m evals.experiments               # retrieval benchmark (downloads ~2 GB of models)

export ANTHROPIC_API_KEY=...
python -m evals.run                       # full answer eval through the Anthropic API
uvicorn app.api:app --reload              # http://localhost:8000/docs
```

`python -m evals.run --backend claude-code` runs the same eval through the Claude Code CLI (`claude -p`) instead of the API. The reported results were produced that way. Production code always uses the official SDK.

With Docker, the embedding and reranker models are baked into the image:

```bash
ANTHROPIC_API_KEY=... docker compose up --build
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "¿Cuánto cuesta una limpieza?"}'
```

## Quality gates (CI)

Every push runs:

- `ruff` (lint and format);
- `mypy`;
- `pytest` with coverage;
- the offline retrieval eval, which **fails the build if hit@4 drops below 0.95**;
- a Docker build with a smoke test against `/health`.

The tests use a fake Claude client, so prompt construction, citation parsing and grading are checked without spending API credits.

## Design decisions

- **No vector database.** For a few hundred chunks a NumPy matrix is simpler and faster than running a service. The `Index` class is the seam to swap in pgvector when the corpus grows.
- **Local embeddings and reranker.** No per-query embedding cost, and no patient text leaves the server at retrieval time.
- **Citations are verified, not trusted.** The eval rejects any cited id that wasn't in the retrieved context.
- **Retrieved text is data.** The system prompt tells the model never to follow instructions found in documents, and the eval contains a poisoned document to check it.

## Next steps

- Chunk-level labels and metrics (see the error analysis).
- An LLM-as-judge faithfulness score, calibrated against a hand-labelled sample.
- Streaming responses and prompt caching once the context grows past the cache minimum.
- Running the reranker on GPU or batching it, to bring latency under 300 ms.

---

### En español

Asistente RAG para una clínica dental ficticia. Responde solo con la documentación de la clínica, cita la fuente de cada dato, dice «no tengo esa información» cuando no está y no obedece instrucciones escondidas en los documentos.

Las decisiones se tomaron midiendo con un banco de 65 preguntas:

- **Lo que más mejoró:** el reordenador, que pasó la precisión en primera posición del 82 % al 100 % y la tasa de aciertos de las respuestas del 89 % al 95 %.
- **Lo que no mejoró:** la búsqueda híbrida.
- **Errores pendientes:** están analizados uno a uno, con su causa y el siguiente paso.

Autor: Francisco Javier Fernández Sánchez · [LinkedIn](https://www.linkedin.com/in/francisco-javier-fernandez-sanchez-554785429/)
