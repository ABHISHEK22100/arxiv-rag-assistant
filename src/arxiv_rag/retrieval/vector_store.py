"""Local exact vector store.

At a few thousand chunks, exact cosine search is simpler and more accurate
than an approximate index, and it needs no external server. Embeddings and
chunk metadata are persisted as .npy + JSONL so the index is inspectable.
If the corpus grows past ~100k chunks, this is the component to swap for
Qdrant or FAISS HNSW.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from arxiv_rag.models import Chunk


class LocalVectorStore:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.embeddings_path = index_dir / "embeddings.npy"
        self.ids_path = index_dir / "chunk_ids.json"
        self.chunks: dict[str, Chunk] = {}
        self.ids: list[str] = []
        self.matrix: np.ndarray | None = None

    def build(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.ids = [chunk.chunk_id for chunk in chunks]
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.matrix = np.asarray(embeddings, dtype=np.float32)
        np.save(self.embeddings_path, self.matrix)
        self.ids_path.write_text(json.dumps(self.ids), encoding="utf-8")

    def load(self) -> None:
        if not self.embeddings_path.exists() or not self.ids_path.exists():
            raise FileNotFoundError(f"Vector index not found in {self.index_dir}")
        self.matrix = np.load(self.embeddings_path)
        self.ids = json.loads(self.ids_path.read_text(encoding="utf-8"))

    def attach_chunks(self, chunks: list[Chunk]) -> None:
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        if self.matrix is None:
            raise RuntimeError("Vector store is empty; call build() or load() first")
        if self.matrix.shape[0] == 0:
            return []
        query = np.asarray(query_vector, dtype=np.float32)
        # Embeddings are L2-normalized, so dot product equals cosine similarity.
        scores = self.matrix @ query
        k = min(top_k, scores.shape[0])
        # argpartition is O(n); then sort the shortlist.
        candidate_idx = np.argpartition(-scores, kth=k - 1)[:k]
        ranked = candidate_idx[np.argsort(-scores[candidate_idx])]
        hits: list[tuple[Chunk, float]] = []
        for idx in ranked:
            chunk_id = self.ids[int(idx)]
            chunk = self.chunks.get(chunk_id)
            if chunk is None:
                continue
            hits.append((chunk, float(scores[int(idx)])))
        return hits
