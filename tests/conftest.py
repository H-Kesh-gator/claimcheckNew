import pytest

from claimcheck.embeddings import HashingEmbedder
from claimcheck.ingest import ingest_sample
from claimcheck.retrieval import Retriever
from claimcheck.store import Store


@pytest.fixture
def store(tmp_path):
    store = Store(str(tmp_path / "test.db"))
    ingest_sample(store, HashingEmbedder())
    yield store
    store.close()


@pytest.fixture
def retriever(store):
    return Retriever(store, HashingEmbedder())
