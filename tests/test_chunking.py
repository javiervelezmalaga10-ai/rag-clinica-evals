from app.chunking import _split_long, chunk_markdown, load_chunks
from app.index import DOCS_DIR


def test_sections_become_chunks_with_stable_ids():
    md = "# Tarifas\n\n## Estética\nBlanqueamiento: 290 €.\n\n## Implantes\nDesde 1.100 €.\n"
    chunks = chunk_markdown("04-tarifas", md)
    assert [c.id for c in chunks] == ["04-tarifas#estetica", "04-tarifas#implantes"]
    assert chunks[0].title == "Tarifas" and "290" in chunks[0].text


def test_long_sections_are_split_on_sentences():
    text = " ".join(f"Frase número {i} con algo de texto." for i in range(80))
    parts = _split_long(text, limit=300)
    assert len(parts) > 1 and all(len(p) <= 340 for p in parts)
    assert " ".join(parts).count("Frase") == 80


def test_corpus_ids_are_unique():
    ids = [c.id for c in load_chunks(DOCS_DIR)]
    assert len(ids) == len(set(ids)) > 20
