"""Embedding backends.

The production path uses a local sentence-transformers model (BGE small by
default) so the project does not depend on a paid embedding API. Tests and CI
use a hashing embedder: each token votes in a fixed-width vector, so texts
that share words land near each other without downloading any weights.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from arxiv_rag.config import EmbeddingsConfig
from arxiv_rag.tokenization import tokenize


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return matrix / norms


class HashingEmbedder:
    """Deterministic bag-of-tokens hashing trick. No model download required."""

    def __init__(self, dim: int = 384, normalize: bool = True) -> None:
        self.dim = dim
        self.normalize = normalize

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            bucket = int(digest, 16) % self.dim
            # Signed hashing reduces collision bias.
            sign = 1.0 if int(digest[:2], 16) % 2 == 0 else -1.0
            vec[bucket] += sign
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.vstack([self._embed_one(text) for text in texts])
        return _l2_normalize(matrix) if self.normalize else matrix

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class SentenceTransformerEmbedder:
    def __init__(self, config: EmbeddingsConfig) -> None:
        from sentence_transformers import SentenceTransformer

        self.config = config
        self.model = SentenceTransformer(config.model_name)
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = int(self.model.get_embedding_dimension())
        else:
            self.dim = int(self.model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=len(texts) > 64,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        # BGE models expect an instruction prefix on queries, not on passages.
        query = f"{self.config.query_prefix}{text}" if self.config.query_prefix else text
        return self.embed_documents([query])[0]


def build_embedder(config: EmbeddingsConfig) -> Embedder:
    if config.backend == "hashing":
        return HashingEmbedder(dim=config.hashing_dim, normalize=config.normalize)
    if config.backend == "sentence_transformer":
        return SentenceTransformerEmbedder(config)
    raise ValueError(f"Unknown embedding backend: {config.backend}")
