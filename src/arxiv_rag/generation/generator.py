"""Answer generation with a retrieval-score guardrail."""

from __future__ import annotations

from arxiv_rag.config import AppConfig
from arxiv_rag.generation.citations import citations_from_hits, enrich_citations, parse_citations
from arxiv_rag.generation.llm import LLMClient, build_llm
from arxiv_rag.generation.prompts import build_messages
from arxiv_rag.models import Answer, RetrievedChunk
from arxiv_rag.retrieval.retriever import HybridRetriever


class Generator:
    def __init__(self, config: AppConfig, llm: LLMClient | None = None) -> None:
        self.config = config
        self.llm = llm or build_llm(config.generation)

    def generate(self, question: str, hits: list[RetrievedChunk], relevant: bool) -> Answer:
        not_found = self.config.generation.not_found_message
        if not relevant or not hits:
            return Answer(
                question=question,
                text=not_found,
                found=False,
                citations=[],
                contexts=hits,
                guardrail_triggered=True,
                model=getattr(self.llm, "model", None),
            )

        messages = build_messages(question, hits)
        text = self.llm.complete(
            messages,
            temperature=self.config.generation.temperature,
            max_tokens=self.config.generation.max_tokens,
        ).strip()

        found = not_found.lower() not in text.lower()
        parsed = enrich_citations(parse_citations(text), hits)
        citations = parsed or (citations_from_hits(hits) if found else [])
        return Answer(
            question=question,
            text=text if found else not_found,
            found=found,
            citations=citations,
            contexts=hits,
            guardrail_triggered=False,
            model=getattr(self.llm, "model", None),
        )


def answer_question(
    question: str,
    retriever: HybridRetriever,
    generator: Generator,
    top_k: int | None = None,
) -> Answer:
    hits = retriever.retrieve(question, top_k=top_k)
    relevant = retriever.is_relevant_enough(hits)
    return generator.generate(question, hits, relevant)
