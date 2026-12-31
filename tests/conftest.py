"""Shared fixtures. Tests never download models or call Groq."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from arxiv_rag.config import load_config
from arxiv_rag.ingestion.sample_corpus import build_sample_corpus
from arxiv_rag.pipeline import run_sample_smoke

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def _force_offline_backends() -> None:
    os.environ["ARXIV_RAG_EMBEDDER"] = "hashing"
    os.environ["ARXIV_RAG_RERANKER"] = "lexical"
    os.environ["ARXIV_RAG_LLM"] = "mock"
    os.environ.pop("GROQ_API_KEY", None)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def test_config():
    return load_config(ROOT / "configs" / "test.yaml", root=ROOT)


@pytest.fixture(scope="session")
def sample_index(test_config):
    """Build the sample corpus and indexes once for retrieval/API tests."""
    build_sample_corpus(test_config.paths.raw_dir)
    run_sample_smoke(test_config)
    return test_config
