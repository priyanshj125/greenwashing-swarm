"""Embedding backends.

Uses a deterministic L2-normalized feature-hashing embedder by default so tests,
CI, and Docker demos run offline with zero model downloads. Optional neural
embeddings are enabled via EMBEDDING_BACKEND=sentence_transformers.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from app.exceptions import EmbeddingError
from app.textutil import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalized vector per text."""

    def embed_query(self, text: str) -> np.ndarray:
        """Return one L2-normalized vector for a query."""


class HashingEmbedder:
    """Feature hashing over unigrams and bigrams. Deterministic & offline."""

    def __init__(self, dim: int = 384, *, cache: bool = True) -> None:
        self.name = "hashing-embedder"
        self.dim = dim
        self._cache: dict[str, np.ndarray] = {}
        self._cache_enabled = cache

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
            for token in tokens + bigrams:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vectors[row, index] += sign
        return _l2_normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if self._cache_enabled and key in self._cache:
            return self._cache[key]
        vector = self.embed([text])[0]
        if self._cache_enabled:
            if len(self._cache) > 128:
                self._cache.clear()
            self._cache[key] = vector
        return vector


class SentenceTransformerEmbedder:
    """Optional neural embedder."""

    def __init__(self, model_name: str, *, cache: bool = True) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed; set EMBEDDING_BACKEND=hashing."
            ) from exc
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingError(f"failed to load embedding model {model_name}") from exc
        self.name = model_name
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self._cache: dict[str, np.ndarray] = {}
        self._cache_enabled = cache

    def embed(self, texts: list[str]) -> np.ndarray:
        try:
            matrix = self._model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError("embedding model failed during encode") from exc
        return _l2_normalize(np.asarray(matrix, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if self._cache_enabled and key in self._cache:
            return self._cache[key]
        vector = self.embed([text])[0]
        if self._cache_enabled:
            if len(self._cache) > 128:
                self._cache.clear()
            self._cache[key] = vector
        return vector


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def build_embedder(backend: str, model_name: str, dim: int, *, cache: bool = True) -> Embedder:
    if backend == "hashing":
        return HashingEmbedder(dim=dim, cache=cache)
    if backend == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name, cache=cache)
    if backend == "auto":
        try:
            return SentenceTransformerEmbedder(model_name, cache=cache)
        except EmbeddingError:
            return HashingEmbedder(dim=dim, cache=cache)
    raise EmbeddingError(f"unknown embedding backend: {backend}")
