"""Hybrid search inside one drug's label."""

import numpy as np

from .embeddings import Embedder
from .models import Chunk
from .store import Store
from .text import STOPWORDS, words

RRF_K = 60  # standard constant for reciprocal rank fusion
MODES = ("keyword", "vector", "hybrid")


class Retriever:
    def __init__(self, store: Store, embedder: Embedder):
        self._store = store
        self._embedder = embedder

    def search(self, drug_id: int, query: str, k: int = 5, mode: str = "hybrid") -> list[Chunk]:
        """Search is always limited to one drug, so another label can never be cited."""
        pool = max(k * 4, 20)
        rankings: list[list[int]] = []
        if mode in ("keyword", "hybrid"):
            query_words = [w for w in words(query) if w not in STOPWORDS]
            rankings.append(self._store.keyword_ranking(drug_id, query_words, pool))
        if mode in ("vector", "hybrid"):
            rankings.append(self._vector_ranking(drug_id, query, pool))

        # BM25 scores and cosine scores have different scales, so fuse by rank.
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, chunk_id in enumerate(ranking, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        best = sorted(scores, key=lambda cid: (-scores[cid], cid))[:k]
        found = self._store.chunks(best)
        return [found[cid].model_copy(update={"score": round(scores[cid], 5)}) for cid in best]

    def _vector_ranking(self, drug_id: int, query: str, limit: int) -> list[int]:
        ids, matrix = self._store.vectors(drug_id)
        if not ids:
            return []
        query_vector = self._embedder.embed([query])[0]
        similarity = matrix @ query_vector
        return [ids[i] for i in np.argsort(-similarity, kind="stable")[:limit]]
