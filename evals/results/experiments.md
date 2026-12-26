# Retrieval experiments (55 answerable questions, k=4)

| Embedding model | Mode | Reranker | hit@1 | hit@4 | MRR | median ms/query |
|---|---|---|---|---|---|---|
| paraphrase-multilingual-mpnet-base-v2 | dense | bge-reranker-v2-m3-int8 | 0.98 | 1.00 | 0.99 | 4772 |
| potion-multilingual-128M | dense | bge-reranker-v2-m3-int8 | 0.98 | 1.00 | 0.99 | 4968 |
| paraphrase-multilingual-MiniLM-L12-v2 | dense | bge-reranker-v2-m3-int8 | 0.96 | 1.00 | 0.98 | 4377 |
| paraphrase-multilingual-mpnet-base-v2 | dense | — | 0.89 | 0.95 | 0.92 | 25 |
| paraphrase-multilingual-mpnet-base-v2 | hybrid | — | 0.84 | 0.98 | 0.90 | 29 |
| potion-multilingual-128M | hybrid | — | 0.80 | 0.98 | 0.88 | 0 |
| paraphrase-multilingual-MiniLM-L12-v2 | dense | — | 0.82 | 0.96 | 0.87 | 10 |
| paraphrase-multilingual-MiniLM-L12-v2 | hybrid | — | 0.78 | 0.98 | 0.87 | 11 |
| potion-multilingual-128M | dense | — | 0.80 | 0.98 | 0.87 | 0 |
| paraphrase-multilingual-MiniLM-L12-v2 | bm25 | — | 0.67 | 0.95 | 0.78 | 0 |
| paraphrase-multilingual-mpnet-base-v2 | bm25 | — | 0.67 | 0.95 | 0.78 | 0 |
| potion-multilingual-128M | bm25 | — | 0.67 | 0.95 | 0.78 | 0 |
