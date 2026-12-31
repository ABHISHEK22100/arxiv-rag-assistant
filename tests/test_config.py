from pathlib import Path

from arxiv_rag.config import apply_retrieval_mode, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_load_default_config_resolves_paths():
    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)
    assert config.arxiv.max_results == 200
    assert config.chunking.min_tokens == 300
    assert config.chunking.max_tokens == 800
    assert config.paths.pdf_dir.is_absolute()
    assert config.generation.model == "openai/gpt-oss-20b"


def test_ablation_modes_toggle_retrievers():
    config = load_config(ROOT / "configs" / "test.yaml", root=ROOT)
    apply_retrieval_mode(config, "vector")
    assert config.retrieval.use_vector and not config.retrieval.use_bm25
    assert not config.retrieval.use_reranker
    apply_retrieval_mode(config, "hybrid")
    assert config.retrieval.use_vector and config.retrieval.use_bm25
    assert not config.retrieval.use_reranker
    apply_retrieval_mode(config, "hybrid_rerank")
    assert config.retrieval.use_reranker
