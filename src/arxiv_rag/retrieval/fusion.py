"""Reciprocal rank fusion (RRF).

RRF scores a document by sum_i 1 / (k + rank_i). It ignores raw score scales,
which matters because cosine similarities and BM25 scores are not comparable.
k=60 is the value from the original RRF paper and is a stable default.
"""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
