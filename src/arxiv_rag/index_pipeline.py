"""Build retrieval indexes from processed chunks."""

from __future__ import annotations

from arxiv_rag.config import AppConfig
from arxiv_rag.io_utils import read_jsonl
from arxiv_rag.models import Chunk
from arxiv_rag.retrieval.retriever import HybridRetriever


def build_indexes(config: AppConfig, retriever: HybridRetriever | None = None) -> HybridRetriever:
    config.ensure_dirs()
    chunks = [Chunk.from_dict(row) for row in read_jsonl(config.paths.chunks_path)]
    retriever = retriever or HybridRetriever(config)
    retriever.build_index(chunks)
    return retriever
