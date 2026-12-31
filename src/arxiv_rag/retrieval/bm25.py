"""BM25 keyword retrieval over chunk text.

Dense embeddings miss rare identifiers (LoRA, BM25, d_k). BM25 catches those
exact terms. The two signals are complementary, which is why hybrid retrieval
is the default.
"""

from __future__ import annotations

import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

from arxiv_rag.models import Chunk
from arxiv_rag.tokenization import tokenize


class BM25Index:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.path = index_dir / "bm25.pkl"
        self.chunks: list[Chunk] = []
        self.tokenized: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: list[Chunk]) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunks = chunks
        self.tokenized = [
            tokenize(chunk.text + " " + chunk.title + " " + chunk.section) for chunk in chunks
        ]
        self._bm25 = BM25Okapi(self.tokenized) if self.tokenized else None
        with self.path.open("wb") as handle:
            pickle.dump(
                {"chunk_ids": [c.chunk_id for c in chunks], "tokenized": self.tokenized},
                handle,
            )

    def load(self, chunks: list[Chunk]) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"BM25 index not found at {self.path}")
        with self.path.open("rb") as handle:
            payload = pickle.load(handle)
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        missing = [cid for cid in payload["chunk_ids"] if cid not in by_id]
        if missing:
            raise ValueError(
                "BM25 index is out of date with the chunk file. Re-run indexing."
            )
        self.chunks = [by_id[cid] for cid in payload["chunk_ids"]]
        self.tokenized = payload["tokenized"]
        if len(self.chunks) != len(self.tokenized):
            raise ValueError(
                "BM25 index is out of date with the chunk file. Re-run indexing."
            )
        self._bm25 = BM25Okapi(self.tokenized) if self.tokenized else None

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        if not self._bm25 or not self.chunks:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        k = min(top_k, len(scores))
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        hits: list[tuple[Chunk, float]] = []
        for idx in ranked_idx:
            score = float(scores[idx])
            if score <= 0:
                continue
            hits.append((self.chunks[idx], score))
        return hits
