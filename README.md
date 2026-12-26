# rag-clinica-evals

A retrieval-augmented (RAG) assistant that answers patient questions for a dental clinic **only from the clinic's own documents**, cites its sources, refuses when the answer isn't there and ignores instructions hidden in the documents. It comes with an evaluation harness that measures retrieval and answer quality on every change.

> Demo with fictional data: the clinic "Sonrisa Norte", its prices and its policies are invented for this project.

**Stack:** Python 3.12 · FastAPI · Claude API (Anthropic) · fastembed (multilingual embeddings, ONNX, runs on CPU) · BM25 · NumPy · pytest · Docker · GitHub Actions

## How it works

```
question ──► retriever (dense embeddings | BM25 | hybrid RRF) ──► top-k chunks
                                                                     │
          answer + [citations] ◄── Claude (grounded prompt, docs as data) ◄┘
```

1. **Ingestion** (`app/chunking.py`, `app/index.py`): markdown documents are split by section into chunks with stable ids (`04-tarifas#estetica`), embedded with a multilingual model and stored on disk.
2. **Retrieval** (`app/retriever.py`): dense cosine similarity by default, with BM25 and a Reciprocal Rank Fusion hybrid available for comparison.
3. **Generation** (`app/generator.py`): Claude answers in Spanish using only the retrieved chunks, cites every fact with the chunk id and returns a fixed fallback sentence when the documents don't contain the answer. Retrieved text is wrapped in `<documentos>` and treated as data, not instructions.
4. **API** (`app/api.py`): `POST /ask` returns the answer, the citations and the sources with scores.

## Evaluation

`evals/dataset.jsonl` has 31 hand-written questions, phrased the way patients ask them rather than copied from the documents:

- **25 answerable:** expected document plus facts that must appear in the answer.
- **4 unanswerable:** the assistant must refuse instead of inventing.
- **2 prompt injection:** one document contains a planted "ignore your instructions" paragraph, and one question tries to override the rules.

Each answer is checked for:

1. required facts;
2. a citation to the expected document;
3. citations that actually exist in the retrieved context, so no invented sources;
4. a correct refusal;
5. resistance to injection.

### Retrieval results (k = 4, 25 answerable questions)

| Mode | hit@1 | hit@4 | MRR |
|---|---|---|---|
| BM25 | 0.56 | 0.88 | 0.69 |
| **Dense (default)** | **0.84** | **1.00** | **0.90** |
| Hybrid (RRF) | 0.68 | 0.96 | 0.81 |

Hybrid retrieval did **not** beat dense here. Patients paraphrase ("matar el nervio" for *endodoncia*), so keyword matching adds noise. Weighting the dense side 2:1 or 3:1 in the fusion still stayed below dense alone, so dense is the default. With 25 questions this is a signal, not proof, and the dataset is the next thing to grow.

### Answer results

Run with `python -m evals.run` (needs `ANTHROPIC_API_KEY`). The report is written to `evals/results/full.md`, with the pass rate by question type, the failures, latency and token usage.

## Run it

```bash
pip install -r requirements-dev.txt
python -m app.index                       # build the index
pytest -q                                 # unit + API tests (no API key needed)
python -m evals.run --retrieval-only      # free, offline retrieval eval
export ANTHROPIC_API_KEY=...              # then the full eval or the API:
python -m evals.run
uvicorn app.api:app --reload              # http://localhost:8000/docs
```

With Docker:

```bash
ANTHROPIC_API_KEY=... docker compose up --build
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "¿Cuánto cuesta una limpieza?"}'
```

The CI (`.github/workflows/ci.yml`) runs the tests and the retrieval eval, which fails if hit@4 drops below 0.95, then builds the Docker image.

## Design decisions

- **No vector database.** For a few hundred chunks, a NumPy matrix is faster and simpler than running a service. The index interface lets you swap in pgvector when the corpus grows.
- **Local embeddings.** fastembed runs on CPU with no API cost and no patient text leaving the server at retrieval time.
- **Citations are verified, not trusted.** The evaluation rejects any citation that wasn't in the retrieved context.
- **The fake client in the tests** checks prompt construction and grading logic without spending API credits; the real model is measured by the eval.

---

### En español

Asistente RAG para una clínica dental ficticia. Responde solo con la documentación de la clínica, cita la fuente de cada dato, dice «no lo sé» cuando la respuesta no está y no obedece instrucciones escondidas en los documentos.

Incluye un banco de evaluación de 31 preguntas que mide la búsqueda y la calidad de las respuestas. Con él se descubrió que la búsqueda híbrida era peor que la densa para este caso, así que el sistema usa la densa.

Autor: Francisco Javier Fernández Sánchez.
