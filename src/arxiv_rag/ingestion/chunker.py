"""Section-aware chunking with token overlap.

Chunks never cross section boundaries. Within a section we pack sentences
until max_tokens, then start the next chunk with the last overlap_tokens of
the previous one so a fact that sits on a boundary is still retrievable.
"""

from __future__ import annotations

import re

from arxiv_rag.config import ChunkingConfig
from arxiv_rag.models import Chunk, Paper, Section
from arxiv_rag.tokenization import count_tokens

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = SENTENCE_SPLIT.split(cleaned)
    return [part.strip() for part in parts if part.strip()]


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:40] or "section"


def _overlap_tail(sentences: list[str], overlap_tokens: int) -> list[str]:
    if overlap_tokens <= 0 or not sentences:
        return []
    tail: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        tail.append(sentence)
        total += count_tokens(sentence)
        if total >= overlap_tokens:
            break
    tail.reverse()
    return tail


def chunk_section(
    paper: Paper,
    section: Section,
    config: ChunkingConfig,
    start_index: int = 0,
) -> list[Chunk]:
    sentences = split_sentences(section.text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current: list[str] = []
    index = start_index

    def emit(units: list[str]) -> None:
        nonlocal index
        text = " ".join(units).strip()
        if not text:
            return
        chunks.append(
            Chunk(
                chunk_id=f"{paper.arxiv_id}::{_slug(section.name)}::{index:03d}",
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                section=section.name,
                page_start=section.page_start,
                page_end=section.page_end,
                text=text,
                token_count=count_tokens(text),
            )
        )
        index += 1

    for sentence in sentences:
        candidate = current + [sentence]
        candidate_tokens = count_tokens(" ".join(candidate))
        if current and candidate_tokens > config.max_tokens:
            emit(current)
            current = _overlap_tail(current, config.overlap_tokens)
            # If a single sentence is longer than max_tokens, keep it as its own chunk.
            if count_tokens(" ".join(current + [sentence])) > config.max_tokens and current:
                current = []
        current.append(sentence)

    if current:
        # Merge a tiny trailing fragment into the previous chunk when that stays
        # under max_tokens; otherwise keep it so we do not drop section endings.
        trailing_tokens = count_tokens(" ".join(current))
        if (
            chunks
            and trailing_tokens < config.min_tokens
            and chunks[-1].section == section.name
            and count_tokens(chunks[-1].text + " " + " ".join(current)) <= config.max_tokens
        ):
            merged = chunks[-1].text + " " + " ".join(current)
            chunks[-1].text = merged.strip()
            chunks[-1].token_count = count_tokens(chunks[-1].text)
        else:
            emit(current)
    return chunks


def chunk_paper(paper: Paper, sections: list[Section], config: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    next_index = 0
    for section in sections:
        # Skip bibliographies: they inflate the index and rarely answer questions.
        lowered = section.name.lower()
        if lowered.startswith("reference") or lowered.startswith("acknowledg"):
            continue
        produced = chunk_section(paper, section, config, start_index=next_index)
        chunks.extend(produced)
        next_index += len(produced)
    return chunks
