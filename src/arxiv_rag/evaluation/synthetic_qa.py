"""Build a synthetic QA set from corpus chunks.

The LLM path asks Groq to write a question that is answerable from one chunk
and to give a short reference answer. The heuristic path is for tests: it
turns a distinctive sentence into a question without calling an API.
"""

from __future__ import annotations

import json
import random
import re

from arxiv_rag.config import AppConfig
from arxiv_rag.evaluation.dataset import QAItem
from arxiv_rag.generation.llm import LLMClient, build_llm
from arxiv_rag.models import Chunk

SYNTHETIC_PROMPT = """You write evaluation questions for a retrieval-augmented QA system.

Given one passage from a paper, write ONE question that:
- can be answered using only this passage
- is specific (not "what is this paper about?")
- does not copy a full sentence from the passage

Also write a short reference answer grounded in the passage.

Return JSON only, with keys: question, reference_answer.
"""


def _parse_json_object(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def generate_synthetic_qa_llm(
    chunks: list[Chunk],
    llm: LLMClient,
    n: int,
    seed: int = 13,
) -> list[QAItem]:
    rng = random.Random(seed)
    pool = [c for c in chunks if c.token_count >= 40 and not c.section.lower().startswith("front")]
    if not pool:
        pool = list(chunks)
    sample = pool if len(pool) <= n else rng.sample(pool, n)
    items: list[QAItem] = []
    for i, chunk in enumerate(sample, start=1):
        messages = [
            {"role": "system", "content": SYNTHETIC_PROMPT},
            {
                "role": "user",
                "content": (
                    f"arxiv_id: {chunk.arxiv_id}\n"
                    f"title: {chunk.title}\n"
                    f"section: {chunk.section}\n"
                    f"pages: {chunk.page_start}-{chunk.page_end}\n\n"
                    f"PASSAGE:\n{chunk.text}"
                ),
            },
        ]
        raw = llm.complete(messages, temperature=0.2, max_tokens=400)
        payload = _parse_json_object(raw)
        items.append(
            QAItem(
                id=f"syn-{i:03d}",
                question=str(payload["question"]).strip(),
                gold_arxiv_ids=[chunk.arxiv_id],
                gold_chunk_ids=[chunk.chunk_id],
                gold_pages=list(range(chunk.page_start, chunk.page_end + 1)),
                reference_answer=str(payload.get("reference_answer") or "").strip(),
                source="synthetic",
                verified=False,
                metadata={"section": chunk.section, "title": chunk.title},
            )
        )
    return items


def generate_heuristic_qa(chunks: list[Chunk], n: int, seed: int = 13) -> list[QAItem]:
    """Offline stand-in: ask about a distinctive noun phrase from the chunk."""
    rng = random.Random(seed)
    pool = [c for c in chunks if len(c.text.split()) >= 20]
    sample = pool if len(pool) <= n else rng.sample(pool, n)
    items: list[QAItem] = []
    for i, chunk in enumerate(sample, start=1):
        sentence = chunk.text.split(".")[0].strip()
        question = f"What does {chunk.title} say about the following: {sentence[:80]}?"
        items.append(
            QAItem(
                id=f"heur-{i:03d}",
                question=question,
                gold_arxiv_ids=[chunk.arxiv_id],
                gold_chunk_ids=[chunk.chunk_id],
                gold_pages=[chunk.page_start],
                reference_answer=sentence,
                source="heuristic",
                verified=False,
            )
        )
    return items


def generate_qa_for_config(config: AppConfig, chunks: list[Chunk], use_llm: bool) -> list[QAItem]:
    n = config.evaluation.synthetic_n
    seed = config.evaluation.synthetic_seed
    if use_llm:
        llm = build_llm(config.generation)
        return generate_synthetic_qa_llm(chunks, llm, n=n, seed=seed)
    return generate_heuristic_qa(chunks, n=n, seed=seed)
