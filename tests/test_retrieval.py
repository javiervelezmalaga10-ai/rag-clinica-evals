from evals.run import load_dataset, retrieval_metrics


def test_paraphrased_question_finds_the_right_document(retriever):
    hits = retriever.search("¿Cuánto cuesta matar el nervio de una muela?", k=4)
    assert any(h.chunk.doc == "04-tarifas" for h in hits)


def test_retrieval_quality_does_not_regress(retriever):
    metrics = retrieval_metrics(retriever, load_dataset(), k=4)
    assert metrics["dense"]["hit@4"] >= 0.95
    assert metrics["dense"]["mrr"] >= 0.85
