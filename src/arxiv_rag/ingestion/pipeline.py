"""End-to-end ingestion: metadata -> PDFs -> sections -> chunks."""

from __future__ import annotations

from pathlib import Path

from arxiv_rag.config import AppConfig
from arxiv_rag.ingestion.arxiv_client import ArxivClient
from arxiv_rag.ingestion.chunker import chunk_paper
from arxiv_rag.ingestion.pdf_parser import parse_pdf
from arxiv_rag.ingestion.sample_corpus import build_sample_corpus
from arxiv_rag.io_utils import read_jsonl, write_jsonl
from arxiv_rag.models import Chunk, Paper


def load_papers(metadata_path: Path) -> list[Paper]:
    return [Paper.from_dict(row) for row in read_jsonl(metadata_path)]


def resolve_pdf_path(config: AppConfig, paper: Paper) -> Path:
    """Find a paper PDF even if metadata stores a stale or relative path.

    Sample fixtures are committed with repo-relative paths. Older checkouts and
    local rebuilds may still contain absolute paths from another machine, so we
    fall back to the configured PDF directory.
    """
    candidates: list[Path] = []
    if paper.pdf_path:
        stored = Path(paper.pdf_path)
        if stored.is_absolute():
            candidates.append(stored)
        else:
            candidates.append(config.root / stored)
            candidates.append(config.paths.pdf_dir / stored.name)
            candidates.append(config.paths.raw_dir / stored)
    candidates.append(config.paths.pdf_dir / f"{paper.arxiv_id}.pdf")
    candidates.append(config.paths.pdf_dir / f"{paper.arxiv_id.replace('/', '_')}.pdf")
    seen: set[Path] = set()
    for path in candidates:
        resolved = path if path.is_absolute() else (config.root / path)
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved
    return candidates[-1]


def download_corpus(config: AppConfig, max_results: int | None = None) -> list[Paper]:
    """Query arXiv, save metadata, and download PDFs."""
    config.ensure_dirs()
    papers: list[Paper] = []
    with ArxivClient(config.arxiv) as client:
        papers = client.search(max_results=max_results)
        for paper in papers:
            pdf_path = client.download_pdf(paper, config.paths.pdf_dir)
            paper.pdf_path = str(pdf_path)
    write_jsonl(config.paths.metadata_path, [p.to_dict() for p in papers])
    return papers


def prepare_sample_corpus(config: AppConfig) -> list[Paper]:
    """Materialize the committed sample PDFs if they are missing."""
    sample_dir = config.paths.raw_dir
    if not config.paths.metadata_path.exists() or not any(config.paths.pdf_dir.glob("*.pdf")):
        build_sample_corpus(sample_dir)
    papers = load_papers(config.paths.metadata_path)
    for paper in papers:
        paper.pdf_path = str(resolve_pdf_path(config, paper))
    return papers


def parse_and_chunk(config: AppConfig, papers: list[Paper] | None = None) -> list[Chunk]:
    config.ensure_dirs()
    papers = papers if papers is not None else load_papers(config.paths.metadata_path)
    chunks: list[Chunk] = []
    for paper in papers:
        pdf_path = resolve_pdf_path(config, paper)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing PDF for {paper.arxiv_id}: {pdf_path}")
        sections = parse_pdf(pdf_path)
        chunks.extend(chunk_paper(paper, sections, config.chunking))
    write_jsonl(config.paths.chunks_path, [c.to_dict() for c in chunks])
    return chunks
