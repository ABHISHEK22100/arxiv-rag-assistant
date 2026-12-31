"""Retrieval metrics that do not need an LLM.

A hit is paper-level: the retrieved chunk's arxiv_id is in gold_arxiv_ids.
Paper-level matching is more stable than chunk-id matching, because several
chunks from the same paper can answer the same question.
"""

from __future__ import annotations

from collections.abc import Sequence

from arxiv_rag.evaluation.dataset import QAItem
from arxiv_rag.models import RetrievedChunk
from arxiv_rag.retrieval.retriever import HybridRetriever


def first_relevant_rank(hits: Sequence[RetrievedChunk], gold_ids: set[str]) -> int | None:
    for hit in hits:
        if hit.chunk.arxiv_id in gold_ids:
            return hit.rank
    return None


def recall_at_k(hits: Sequence[RetrievedChunk], gold_ids: set[str], k: int) -> float:
    if not gold_ids:
        return 0.0
    retrieved = {hit.chunk.arxiv_id for hit in hits[:k]}
    return 1.0 if retrieved & gold_ids else 0.0


def reciprocal_rank(hits: Sequence[RetrievedChunk], gold_ids: set[str]) -> float:
    rank = first_relevant_rank(hits, gold_ids)
    return 0.0 if rank is None else 1.0 / rank


def evaluate_retrieval(
    retriever: HybridRetriever,
    items: list[QAItem],
    ks: list[int],
) -> dict:
    if not items:
        raise ValueError("No QA items to evaluate")
    max_k = max(ks)
    per_query: list[dict] = []
    recall_sums = {k: 0.0 for k in ks}
    mrr_sum = 0.0

    for item in items:
        hits = retriever.retrieve(item.question, top_k=max_k)
        gold = set(item.gold_arxiv_ids)
        row = {
            "id": item.id,
            "question": item.question,
            "gold_arxiv_ids": item.gold_arxiv_ids,
            "retrieved_arxiv_ids": [hit.chunk.arxiv_id for hit in hits],
            "mrr": reciprocal_rank(hits, gold),
        }
        for k in ks:
            value = recall_at_k(hits, gold, k)
            row[f"recall@{k}"] = value
            recall_sums[k] += value
        mrr_sum += row["mrr"]
        per_query.append(row)

    n = len(items)
    summary = {f"recall@{k}": recall_sums[k] / n for k in ks}
    summary["mrr"] = mrr_sum / n
    summary["n"] = n
    return {"summary": summary, "per_query": per_query}
