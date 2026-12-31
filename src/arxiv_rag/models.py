"""Shared data structures passed between ingestion, retrieval, and generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Paper:
    """Metadata for one arXiv (or sample) paper."""

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    published: str
    pdf_url: str
    categories: list[str] = field(default_factory=list)
    pdf_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Paper:
        return cls(
            arxiv_id=data["arxiv_id"],
            title=data["title"],
            authors=list(data.get("authors") or []),
            abstract=data.get("abstract") or "",
            published=data.get("published") or "",
            pdf_url=data.get("pdf_url") or "",
            categories=list(data.get("categories") or []),
            pdf_path=data.get("pdf_path"),
        )


@dataclass
class PageText:
    """Text extracted from a single PDF page."""

    page_number: int  # 1-indexed, matching how papers are cited
    text: str


@dataclass
class Section:
    """A detected paper section spanning one or more pages."""

    name: str
    page_start: int
    page_end: int
    text: str


@dataclass
class Chunk:
    """A retrieval unit: a slice of one section, with citation metadata."""

    chunk_id: str
    arxiv_id: str
    title: str
    section: str
    page_start: int
    page_end: int
    text: str
    token_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(
            chunk_id=data["chunk_id"],
            arxiv_id=data["arxiv_id"],
            title=data["title"],
            section=data["section"],
            page_start=int(data["page_start"]),
            page_end=int(data["page_end"]),
            text=data["text"],
            token_count=int(data["token_count"]),
        )

    def citation_label(self) -> str:
        page = (
            f"p. {self.page_start}"
            if self.page_start == self.page_end
            else f"pp. {self.page_start}-{self.page_end}"
        )
        return f"{self.title} ({self.arxiv_id}, {page})"


@dataclass
class RetrievedChunk:
    """A chunk returned by retrieval, with the scores used to rank it."""

    chunk: Chunk
    score: float
    rank: int
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = self.chunk.to_dict()
        payload.update(
            {
                "score": self.score,
                "rank": self.rank,
                "vector_score": self.vector_score,
                "bm25_score": self.bm25_score,
                "rrf_score": self.rrf_score,
                "rerank_score": self.rerank_score,
                "sources": self.sources,
            }
        )
        return payload


@dataclass
class Answer:
    """Final assistant response shown by the CLI, API, and UI."""

    question: str
    text: str
    found: bool
    citations: list[dict[str, Any]]
    contexts: list[RetrievedChunk]
    guardrail_triggered: bool = False
    model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "text": self.text,
            "found": self.found,
            "citations": self.citations,
            "contexts": [c.to_dict() for c in self.contexts],
            "guardrail_triggered": self.guardrail_triggered,
            "model": self.model,
        }
