import pytest

from app.index import Index
from app.retriever import Retriever


@pytest.fixture(scope="session")
def retriever() -> Retriever:
    return Retriever(Index.build())
