from fastapi.testclient import TestClient

from app.api import app, get_generator, get_retriever
from app.generator import Answer


class StubGenerator:
    def answer(self, question, hits):
        return Answer(
            text="Abrimos de 9:00 a 15:00 [x#y].", citations=["x#y"], model="stub", retrieved=[h.chunk.id for h in hits]
        )


def test_ask_returns_answer_and_sources(retriever):
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_generator] = lambda: StubGenerator()
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    res = client.post("/ask", json={"question": "¿A qué hora cerráis los viernes?", "k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["model"] == "stub" and len(body["sources"]) == 3
    assert res.headers["x-request-id"] == body["request_id"]
    assert client.post("/ask", json={"question": "a"}).status_code == 422
    app.dependency_overrides.clear()
