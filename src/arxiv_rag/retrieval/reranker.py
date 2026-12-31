"""Cross-encoder reranking, with a lexical fallback for tests.

A bi-encoder scores query and passage independently. A cross-encoder reads
the pair together and is usually more accurate, but too slow to run over the
full corpus. We therefore rerank only the hybrid candidate shortlist.
"""

from __future__ import annotations

from typing import Protocol

from arxiv_rag.config import RerankerConfig
from arxiv_rag.models import Chunk
from arxiv_rag.tokenization import tokenize


class Reranker(Protocol):
    def score(self, query: str, chunks: list[Chunk]) -> list[float]: ...


class LexicalReranker:
    """Token-overlap reranker used when a cross-encoder is not available."""

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        query_tokens = set(tokenize(query))
        scores: list[float] = []
        for chunk in chunks:
            doc_tokens = set(tokenize(chunk.text + " " + chunk.title))
            if not query_tokens or not doc_tokens:
                scores.append(0.0)
                continue
            overlap = len(query_tokens & doc_tokens)
            scores.append(overlap / len(query_tokens))
        return scores


class CrossEncoderReranker:
    def __init__(self, config: RerankerConfig) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(config.model_name)

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        if not chunks:
            return []
        pairs = [(query, chunk.text) for chunk in chunks]
        raw = self.model.predict(pairs)
        return [float(x) for x in raw]


class IdentityReranker:
    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        return [0.0 for _ in chunks]


def build_reranker(config: RerankerConfig) -> Reranker:
    if config.backend in {"none", "identity"}:
        return IdentityReranker()
    if config.backend == "lexical":
        return LexicalReranker()
    if config.backend == "cross_encoder":
        return CrossEncoderReranker(config)
    raise ValueError(f"Unknown reranker backend: {config.backend}")
