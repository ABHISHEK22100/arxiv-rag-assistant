"""Prompt templates. Kept in one place so evaluation and serving stay aligned."""

from __future__ import annotations

from arxiv_rag.models import RetrievedChunk

SYSTEM_PROMPT = """You are a careful research assistant answering questions about machine learning and AI papers.

Rules:
- Use ONLY the provided context passages. Do not use outside knowledge.
- Cite every factual claim inline as [arxiv_id, p. N] using the identifiers in the context.
- If the context is missing, off-topic, or too weak to support an answer, reply with exactly:
  I could not find this in the indexed papers.
- Do not invent paper titles, numbers, equations, or citations.
- Prefer short, precise answers over speculation.
"""


def format_context(hits: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for hit in hits:
        chunk = hit.chunk
        page = (
            f"p. {chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"pp. {chunk.page_start}-{chunk.page_end}"
        )
        header = (
            f"[{chunk.arxiv_id}, {page}] title={chunk.title!r} section={chunk.section!r} "
            f"chunk_id={chunk.chunk_id}"
        )
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[RetrievedChunk]) -> list[dict[str, str]]:
    context = format_context(hits)
    user = (
        f"QUESTION: {question}\n\n"
        f"CONTEXT:\n{context}\n\n"
        "Answer the question using only the context. Include inline citations."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
