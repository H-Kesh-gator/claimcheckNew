"""Turns text into vectors. Both classes return L2-normalized float32 rows."""

import hashlib
from typing import Protocol

import httpx
import numpy as np

from .config import Settings
from .llm import LLMError
from .text import STOPWORDS, stem, words


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-9)).astype(np.float32)


class HashingEmbedder:
    """Hashes words and character trigrams into a fixed-size vector.

    It matches spelling, not meaning. It lets the project run with no API key
    and gives the evaluation a floor that a real embedding model should beat.
    """

    name = "hashing-512"
    dim = 512

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in words(text):
                if word in STOPWORDS:
                    continue
                self._add(out[row], "w:" + stem(word), 1.0)
                padded = f"#{word}#"
                for i in range(len(padded) - 2):
                    self._add(out[row], "c:" + padded[i : i + 3], 0.3)
        return _unit(out)

    def _add(self, vector: np.ndarray, feature: str, weight: float) -> None:
        digest = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
        vector[digest % self.dim] += weight if (digest >> 32) & 1 else -weight


class ApiEmbedder:
    """Any server with an OpenAI-style /embeddings route."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.name = settings.embed_model
        self._url = settings.llm_base_url.rstrip("/") + "/embeddings"
        headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        self._client = client or httpx.Client(timeout=60)
        self._headers = headers

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), 64):
            batch = texts[start : start + 64]
            try:
                response = self._client.post(
                    self._url, headers=self._headers, json={"model": self.name, "input": batch})
                response.raise_for_status()
            except httpx.HTTPError as error:
                raise LLMError(f"The embedding request failed: {error}") from error
            rows.extend(item["embedding"] for item in response.json()["data"])
        return _unit(np.array(rows, dtype=np.float32))


def make_embedder(settings: Settings) -> Embedder:
    return ApiEmbedder(settings) if settings.embed_model else HashingEmbedder()
