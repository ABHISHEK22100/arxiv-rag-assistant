"""Parse inline citations of the form [arxiv_id, p. N] or [arxiv_id, pp. N-M]."""

from __future__ import annotations

import re
from typing import Any

from arxiv_rag.models import RetrievedChunk

CITATION_RE = re.compile(
    r"\[(?P<arxiv_id>[A-Za-z0-9._/-]+),\s*p(?:p)?\.\s*(?P<page_start>\d+)(?:\s*-\s*(?P<page_end>\d+))?\]"
)


def parse_citations(text: str) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for match in CITATION_RE.finditer(text):
        arxiv_id = match.group("arxiv_id")
        page_start = int(match.group("page_start"))
        page_end = int(match.group("page_end") or page_start)
        key = (arxiv_id, page_start, page_end)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "arxiv_id": arxiv_id,
                "page_start": page_start,
                "page_end": page_end,
                "label": match.group(0),
            }
        )
    return citations


def citations_from_hits(hits: list[RetrievedChunk]) -> list[dict[str, Any]]:
    """Fallback source list when the model forgets to cite."""
    citations: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for hit in hits:
        chunk = hit.chunk
        key = (chunk.arxiv_id, chunk.page_start, chunk.page_end)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "arxiv_id": chunk.arxiv_id,
                "title": chunk.title,
                "section": chunk.section,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "chunk_id": chunk.chunk_id,
                "label": chunk.citation_label(),
            }
        )
    return citations


def enrich_citations(
    parsed: list[dict[str, Any]], hits: list[RetrievedChunk]
) -> list[dict[str, Any]]:
    by_id = {hit.chunk.arxiv_id: hit.chunk for hit in hits}
    enriched: list[dict[str, Any]] = []
    for item in parsed:
        chunk = by_id.get(item["arxiv_id"])
        row = dict(item)
        if chunk is not None:
            row["title"] = chunk.title
            row["section"] = chunk.section
            row["chunk_id"] = chunk.chunk_id
        enriched.append(row)
    return enriched
