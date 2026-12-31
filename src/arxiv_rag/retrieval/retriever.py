"""Hybrid retriever: vector, BM25, RRF, optional rerank. Each stage is toggleable."""

from __future__ import annotations

from arxiv_rag.config import AppConfig
from arxiv_rag.io_utils import read_jsonl
from arxiv_rag.models import Chunk, RetrievedChunk
from arxiv_rag.retrieval.bm25 import BM25Index
from arxiv_rag.retrieval.embeddings import Embedder, build_embedder
from arxiv_rag.retrieval.fusion import reciprocal_rank_fusion
from arxiv_rag.retrieval.reranker import Reranker, build_reranker
from arxiv_rag.retrieval.vector_store import LocalVectorStore


class HybridRetriever:
    def __init__(
        self,
        config: AppConfig,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder or build_embedder(config.embeddings)
        self.reranker = reranker or build_reranker(config.reranker)
        self.vector_store = LocalVectorStore(config.paths.index_dir)
        self.bm25 = BM25Index(config.paths.index_dir)
        self.chunks: list[Chunk] = []

    def build_index(self, chunks: list[Chunk] | None = None) -> None:
        if chunks is None:
            chunks = [Chunk.from_dict(row) for row in read_jsonl(self.config.paths.chunks_path)]
        if not chunks:
            raise ValueError("No chunks to index. Run ingestion first.")
        self.chunks = chunks
        embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
        self.vector_store.build(chunks, embeddings)
        self.bm25.build(chunks)

    def load_index(self) -> None:
        self.chunks = [Chunk.from_dict(row) for row in read_jsonl(self.config.paths.chunks_path)]
        if not self.chunks:
            raise FileNotFoundError(
                f"No chunks found at {self.config.paths.chunks_path}. Run ingestion first."
            )
        self.vector_store.load()
        self.vector_store.attach_chunks(self.chunks)
        self.bm25.load(self.chunks)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        cfg = self.config.retrieval
        final_k = top_k or cfg.top_k
        candidate_k = max(cfg.candidate_k, final_k)

        vector_hits: list[tuple[Chunk, float]] = []
        bm25_hits: list[tuple[Chunk, float]] = []
        if cfg.use_vector:
            query_vec = self.embedder.embed_query(query)
            vector_hits = self.vector_store.search(query_vec, candidate_k)
        if cfg.use_bm25:
            bm25_hits = self.bm25.search(query, candidate_k)

        vector_scores = {chunk.chunk_id: score for chunk, score in vector_hits}
        bm25_scores = {chunk.chunk_id: score for chunk, score in bm25_hits}
        by_id = {chunk.chunk_id: chunk for chunk, _ in vector_hits}
        by_id.update({chunk.chunk_id: chunk for chunk, _ in bm25_hits})

        sources_for: dict[str, list[str]] = {cid: [] for cid in by_id}
        ranked_lists: list[list[str]] = []
        if cfg.use_vector:
            ranking = [chunk.chunk_id for chunk, _ in vector_hits]
            ranked_lists.append(ranking)
            for cid in ranking:
                sources_for.setdefault(cid, []).append("vector")
        if cfg.use_bm25:
            ranking = [chunk.chunk_id for chunk, _ in bm25_hits]
            ranked_lists.append(ranking)
            for cid in ranking:
                sources_for.setdefault(cid, []).append("bm25")

        if not ranked_lists:
            return []

        if len(ranked_lists) == 1:
            fused = [
                (cid, 1.0 / (cfg.rrf_k + rank))
                for rank, cid in enumerate(ranked_lists[0], start=1)
            ]
        else:
            fused = reciprocal_rank_fusion(ranked_lists, k=cfg.rrf_k)

        shortlist_ids = [cid for cid, _ in fused[:candidate_k]]
        rrf_scores = {cid: score for cid, score in fused}
        candidates = [by_id[cid] for cid in shortlist_ids if cid in by_id]

        rerank_scores: dict[str, float] = {}
        if cfg.use_reranker and candidates:
            scores = self.reranker.score(query, candidates)
            rerank_scores = {
                chunk.chunk_id: score for chunk, score in zip(candidates, scores, strict=True)
            }
            order = sorted(candidates, key=lambda c: rerank_scores[c.chunk_id], reverse=True)
        else:
            order = candidates

        results: list[RetrievedChunk] = []
        for rank, chunk in enumerate(order[:final_k], start=1):
            rerank_score = rerank_scores.get(chunk.chunk_id)
            if rerank_score is not None:
                score = rerank_score
            elif chunk.chunk_id in rrf_scores and len(ranked_lists) > 1:
                score = rrf_scores[chunk.chunk_id]
            elif chunk.chunk_id in vector_scores:
                score = vector_scores[chunk.chunk_id]
            else:
                score = bm25_scores.get(chunk.chunk_id, 0.0)
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    rank=rank,
                    vector_score=vector_scores.get(chunk.chunk_id),
                    bm25_score=bm25_scores.get(chunk.chunk_id),
                    rrf_score=rrf_scores.get(chunk.chunk_id),
                    rerank_score=rerank_score,
                    sources=sources_for.get(chunk.chunk_id, []),
                )
            )
        return results

    def is_relevant_enough(self, hits: list[RetrievedChunk]) -> bool:
        """Guardrail used before generation.

        Cross-encoder scores are logits, so the threshold is not a probability.
        When the reranker is off we fall back to cosine similarity. BM25-only
        retrieval has no calibrated score, so we only require a non-empty hit.
        """
        if not hits:
            return False
        best = hits[0]
        cfg = self.config.retrieval
        if best.rerank_score is not None and self.config.retrieval.use_reranker:
            # Lexical reranker scores are in [0, 1]; cross-encoder scores are logits.
            if self.config.reranker.backend == "lexical":
                return best.rerank_score >= 0.15
            return best.rerank_score >= cfg.min_rerank_score
        if best.vector_score is not None:
            return best.vector_score >= cfg.min_vector_score
        return True
