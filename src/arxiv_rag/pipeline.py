"""High-level RAG pipeline used by the CLI, API, and UI."""

from __future__ import annotations

from arxiv_rag.config import AppConfig
from arxiv_rag.generation.generator import Generator, answer_question
from arxiv_rag.generation.llm import LLMClient, MissingAPIKeyError, build_llm
from arxiv_rag.index_pipeline import build_indexes
from arxiv_rag.ingestion.pipeline import parse_and_chunk, prepare_sample_corpus
from arxiv_rag.models import Answer, RetrievedChunk
from arxiv_rag.retrieval.retriever import HybridRetriever


class RAGPipeline:
    def __init__(self, config: AppConfig, llm: LLMClient | None = None) -> None:
        self.config = config
        self.retriever = HybridRetriever(config)
        self._llm = llm
        self._generator: Generator | None = None

    def load(self) -> None:
        self.retriever.load_index()

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.retriever.retrieve(question, top_k=top_k)

    def _generator_or_raise(self) -> Generator:
        if self._generator is None:
            llm = self._llm or build_llm(self.config.generation)
            self._generator = Generator(self.config, llm=llm)
        return self._generator

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        return answer_question(
            question,
            self.retriever,
            self._generator_or_raise(),
            top_k=top_k,
        )

    def ask_or_retrieve(self, question: str, top_k: int | None = None) -> Answer:
        """Generate when an LLM is available; otherwise return retrieved sources only."""
        try:
            return self.ask(question, top_k=top_k)
        except MissingAPIKeyError:
            hits = self.retrieve(question, top_k=top_k)
            relevant = self.retriever.is_relevant_enough(hits)
            text = (
                "GROQ_API_KEY is not set, so this is retrieval-only. "
                "Copy .env.example to .env and add a free key from "
                "https://console.groq.com/keys (keys start with gsk_) to generate cited answers. "
                "Top passages are listed as sources."
                if relevant
                else self.config.generation.not_found_message
            )
            return Answer(
                question=question,
                text=text,
                found=relevant,
                citations=[],
                contexts=hits,
                guardrail_triggered=not relevant,
                model=None,
            )


def run_sample_smoke(config: AppConfig) -> dict:
    """Ingest + index the sample corpus. Used by `make smoke` and CI."""
    papers = prepare_sample_corpus(config)
    chunks = parse_and_chunk(config, papers)
    retriever = build_indexes(config)
    probe = retriever.retrieve("How does LoRA reduce trainable parameters?")
    return {
        "papers": len(papers),
        "chunks": len(chunks),
        "probe_hits": len(probe),
        "probe_top_arxiv_id": probe[0].chunk.arxiv_id if probe else None,
    }
