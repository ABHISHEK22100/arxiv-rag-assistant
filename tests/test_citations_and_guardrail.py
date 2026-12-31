from pathlib import Path

from arxiv_rag.config import load_config
from arxiv_rag.generation.citations import parse_citations
from arxiv_rag.generation.generator import Generator
from arxiv_rag.generation.llm import MockLLM
from arxiv_rag.models import Chunk, RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]


def test_parse_citations():
    text = "LoRA trains BA [sample.lora01, p. 1] and can merge weights [sample.lora01, pp. 1-2]."
    cites = parse_citations(text)
    assert cites[0]["arxiv_id"] == "sample.lora01"
    assert cites[0]["page_start"] == 1
    assert cites[1]["page_end"] == 2


def _hit() -> RetrievedChunk:
    chunk = Chunk(
        chunk_id="sample.lora01::method::000",
        arxiv_id="sample.lora01",
        title="Low-Rank Adaptation Notes for Fine-Tuning",
        section="Method",
        page_start=1,
        page_end=1,
        text="LoRA freezes W and learns BA.",
        token_count=10,
    )
    return RetrievedChunk(chunk=chunk, score=0.9, rank=1, vector_score=0.9)


def test_guardrail_returns_not_found_when_irrelevant():
    config = load_config(ROOT / "configs" / "test.yaml", root=ROOT)
    generator = Generator(config, llm=MockLLM(config.generation.not_found_message))
    answer = generator.generate("What is the capital of France?", [_hit()], relevant=False)
    assert answer.found is False
    assert answer.guardrail_triggered is True
    assert answer.text == config.generation.not_found_message
    assert answer.citations == []


def test_generator_answers_when_relevant():
    config = load_config(ROOT / "configs" / "test.yaml", root=ROOT)
    generator = Generator(config, llm=MockLLM(config.generation.not_found_message))
    answer = generator.generate("How does LoRA freeze weights?", [_hit()], relevant=True)
    assert answer.found is True
    assert answer.guardrail_triggered is False
    assert answer.text
