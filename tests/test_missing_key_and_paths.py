from pathlib import Path

import pytest

from arxiv_rag.config import GenerationConfig, load_config
from arxiv_rag.generation.llm import GroqClient, MissingAPIKeyError
from arxiv_rag.ingestion.pipeline import prepare_sample_corpus, resolve_pdf_path
from arxiv_rag.models import Paper

ROOT = Path(__file__).resolve().parents[1]


def test_groq_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="GROQ_API_KEY is not set"):
        GroqClient(GenerationConfig())


def test_groq_client_rejects_blank_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    with pytest.raises(MissingAPIKeyError, match="console.groq.com/keys"):
        GroqClient(GenerationConfig())


def test_resolve_pdf_path_falls_back_from_stale_absolute_path():
    config = load_config(ROOT / "configs" / "sample.yaml", root=ROOT)
    papers = prepare_sample_corpus(config)
    stale = Paper(
        arxiv_id=papers[0].arxiv_id,
        title=papers[0].title,
        authors=papers[0].authors,
        abstract=papers[0].abstract,
        published=papers[0].published,
        pdf_url=papers[0].pdf_url,
        categories=papers[0].categories,
        pdf_path=f"/stale/machine/data/sample/pdfs/{papers[0].arxiv_id}.pdf",
    )
    resolved = resolve_pdf_path(config, stale)
    assert resolved.exists()
    assert resolved.name == f"{papers[0].arxiv_id}.pdf"
    relative = Paper(
        arxiv_id=papers[0].arxiv_id,
        title=papers[0].title,
        authors=papers[0].authors,
        abstract=papers[0].abstract,
        published=papers[0].published,
        pdf_url=papers[0].pdf_url,
        categories=papers[0].categories,
        pdf_path=f"data/sample/pdfs/{papers[0].arxiv_id}.pdf",
    )
    assert resolve_pdf_path(config, relative).exists()
