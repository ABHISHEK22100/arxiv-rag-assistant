"""Load YAML config and resolve paths relative to the repository root."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def find_repo_root(start: Path | None = None) -> Path:
    """Walk parents until a pyproject.toml is found; fall back to cwd."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate
    return Path.cwd().resolve()


def _as_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


@dataclass
class PathsConfig:
    raw_dir: Path
    pdf_dir: Path
    metadata_path: Path
    processed_dir: Path
    chunks_path: Path
    index_dir: Path
    eval_dir: Path
    results_dir: Path


@dataclass
class ArxivConfig:
    query: str = "cat:cs.LG OR cat:cs.AI OR cat:cs.CL"
    max_results: int = 200
    page_size: int = 50
    sort_by: str = "submittedDate"
    sort_order: str = "descending"
    request_delay_seconds: float = 3.0
    timeout_seconds: float = 60.0
    user_agent: str = "arxiv-rag/0.1"


@dataclass
class ChunkingConfig:
    min_tokens: int = 300
    max_tokens: int = 800
    overlap_tokens: int = 80


@dataclass
class EmbeddingsConfig:
    backend: str = "sentence_transformer"
    model_name: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 32
    normalize: bool = True
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    hashing_dim: int = 384


@dataclass
class RetrievalConfig:
    top_k: int = 8
    candidate_k: int = 24
    use_vector: bool = True
    use_bm25: bool = True
    use_reranker: bool = True
    rrf_k: int = 60
    min_vector_score: float = 0.25
    min_rerank_score: float = -2.0


@dataclass
class RerankerConfig:
    backend: str = "cross_encoder"
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class GenerationConfig:
    provider: str = "groq"
    model: str = "openai/gpt-oss-20b"
    temperature: float = 0.1
    max_tokens: int = 1024
    timeout_seconds: float = 60.0
    not_found_message: str = "I could not find this in the indexed papers."


@dataclass
class EvaluationConfig:
    retrieval_ks: list[int] = field(default_factory=lambda: [1, 3, 5, 10])
    synthetic_n: int = 30
    synthetic_seed: int = 13
    judge_model: str = "openai/gpt-oss-20b"
    qa_path: Path = Path("data/eval/qa.jsonl")
    hand_qa_path: Path = Path("data/eval/hand_verified.jsonl")


@dataclass
class AppConfig:
    root: Path
    paths: PathsConfig
    arxiv: ArxivConfig
    chunking: ChunkingConfig
    embeddings: EmbeddingsConfig
    retrieval: RetrievalConfig
    reranker: RerankerConfig
    generation: GenerationConfig
    evaluation: EvaluationConfig
    raw: dict[str, Any] = field(default_factory=dict)

    def ensure_dirs(self) -> None:
        for path in (
            self.paths.raw_dir,
            self.paths.pdf_dir,
            self.paths.processed_dir,
            self.paths.index_dir,
            self.paths.eval_dir,
            self.paths.results_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def _get(data: dict[str, Any], key: str, default: Any = None) -> Any:
    return data.get(key, default) if data else default


def load_config(path: str | Path | None = None, root: Path | None = None) -> AppConfig:
    """Load config from YAML. Environment variables override a few runtime knobs."""
    repo_root = root or find_repo_root()
    load_dotenv(repo_root / ".env")
    config_path = Path(
        path
        or os.environ.get("ARXIV_RAG_CONFIG")
        or (repo_root / "configs" / "default.yaml")
    )
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    paths_raw = raw.get("paths") or {}
    paths = PathsConfig(
        raw_dir=_as_path(repo_root, paths_raw.get("raw_dir", "data/raw")),
        pdf_dir=_as_path(repo_root, paths_raw.get("pdf_dir", "data/raw/pdfs")),
        metadata_path=_as_path(repo_root, paths_raw.get("metadata_path", "data/raw/papers.jsonl")),
        processed_dir=_as_path(repo_root, paths_raw.get("processed_dir", "data/processed")),
        chunks_path=_as_path(
            repo_root, paths_raw.get("chunks_path", "data/processed/chunks.jsonl")
        ),
        index_dir=_as_path(repo_root, paths_raw.get("index_dir", "data/index")),
        eval_dir=_as_path(repo_root, paths_raw.get("eval_dir", "data/eval")),
        results_dir=_as_path(repo_root, paths_raw.get("results_dir", "results")),
    )

    arxiv_raw = raw.get("arxiv") or {}
    chunk_raw = raw.get("chunking") or {}
    emb_raw = raw.get("embeddings") or {}
    ret_raw = raw.get("retrieval") or {}
    rerank_raw = raw.get("reranker") or {}
    gen_raw = raw.get("generation") or {}
    eval_raw = raw.get("evaluation") or {}

    embeddings = EmbeddingsConfig(
        backend=str(_get(emb_raw, "backend", "sentence_transformer")),
        model_name=str(_get(emb_raw, "model_name", "BAAI/bge-small-en-v1.5")),
        batch_size=int(_get(emb_raw, "batch_size", 32)),
        normalize=bool(_get(emb_raw, "normalize", True)),
        query_prefix=str(_get(emb_raw, "query_prefix", "")),
        hashing_dim=int(_get(emb_raw, "hashing_dim", 384)),
    )
    # Tests and CI force a model-free embedder without editing YAML.
    if os.environ.get("ARXIV_RAG_EMBEDDER") == "hashing":
        embeddings.backend = "hashing"
        embeddings.query_prefix = ""

    reranker = RerankerConfig(
        backend=str(_get(rerank_raw, "backend", "cross_encoder")),
        model_name=str(_get(rerank_raw, "model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
    )
    if os.environ.get("ARXIV_RAG_RERANKER") == "lexical":
        reranker.backend = "lexical"

    generation = GenerationConfig(
        provider=str(_get(gen_raw, "provider", "groq")),
        model=str(os.environ.get("GROQ_MODEL") or _get(gen_raw, "model", "openai/gpt-oss-20b")),
        temperature=float(_get(gen_raw, "temperature", 0.1)),
        max_tokens=int(_get(gen_raw, "max_tokens", 1024)),
        timeout_seconds=float(_get(gen_raw, "timeout_seconds", 60)),
        not_found_message=str(
            _get(gen_raw, "not_found_message", "I could not find this in the indexed papers.")
        ),
    )
    if os.environ.get("ARXIV_RAG_LLM") == "mock":
        generation.provider = "mock"

    evaluation = EvaluationConfig(
        retrieval_ks=list(_get(eval_raw, "retrieval_ks", [1, 3, 5, 10])),
        synthetic_n=int(_get(eval_raw, "synthetic_n", 30)),
        synthetic_seed=int(_get(eval_raw, "synthetic_seed", 13)),
        judge_model=str(_get(eval_raw, "judge_model", generation.model)),
        qa_path=_as_path(repo_root, str(_get(eval_raw, "qa_path", "data/eval/qa.jsonl"))),
        hand_qa_path=_as_path(
            repo_root, str(_get(eval_raw, "hand_qa_path", "data/eval/hand_verified.jsonl"))
        ),
    )

    return AppConfig(
        root=repo_root,
        paths=paths,
        arxiv=ArxivConfig(
            query=str(_get(arxiv_raw, "query", ArxivConfig.query)),
            max_results=int(_get(arxiv_raw, "max_results", 200)),
            page_size=int(_get(arxiv_raw, "page_size", 50)),
            sort_by=str(_get(arxiv_raw, "sort_by", "submittedDate")),
            sort_order=str(_get(arxiv_raw, "sort_order", "descending")),
            request_delay_seconds=float(_get(arxiv_raw, "request_delay_seconds", 3.0)),
            timeout_seconds=float(_get(arxiv_raw, "timeout_seconds", 60)),
            user_agent=str(_get(arxiv_raw, "user_agent", "arxiv-rag/0.1")),
        ),
        chunking=ChunkingConfig(
            min_tokens=int(_get(chunk_raw, "min_tokens", 300)),
            max_tokens=int(_get(chunk_raw, "max_tokens", 800)),
            overlap_tokens=int(_get(chunk_raw, "overlap_tokens", 80)),
        ),
        embeddings=embeddings,
        retrieval=RetrievalConfig(
            top_k=int(_get(ret_raw, "top_k", 8)),
            candidate_k=int(_get(ret_raw, "candidate_k", 24)),
            use_vector=bool(_get(ret_raw, "use_vector", True)),
            use_bm25=bool(_get(ret_raw, "use_bm25", True)),
            use_reranker=bool(_get(ret_raw, "use_reranker", True)),
            rrf_k=int(_get(ret_raw, "rrf_k", 60)),
            min_vector_score=float(_get(ret_raw, "min_vector_score", 0.25)),
            min_rerank_score=float(_get(ret_raw, "min_rerank_score", -2.0)),
        ),
        reranker=reranker,
        generation=generation,
        evaluation=evaluation,
        raw=raw,
    )


def apply_retrieval_mode(config: AppConfig, mode: str) -> AppConfig:
    """Toggle retrievers for ablation studies without rewriting YAML.

    Modes:
      vector  — dense retrieval only
      bm25    — keyword retrieval only
      hybrid  — BM25 + dense, merged with reciprocal rank fusion
      hybrid_rerank — hybrid followed by a cross-encoder (or lexical) reranker
    """
    mode = mode.replace("+", "_").replace("-", "_")
    if mode in {"vector", "vector_only"}:
        config.retrieval.use_vector = True
        config.retrieval.use_bm25 = False
        config.retrieval.use_reranker = False
    elif mode in {"bm25", "keyword"}:
        config.retrieval.use_vector = False
        config.retrieval.use_bm25 = True
        config.retrieval.use_reranker = False
    elif mode in {"hybrid"}:
        config.retrieval.use_vector = True
        config.retrieval.use_bm25 = True
        config.retrieval.use_reranker = False
    elif mode in {"hybrid_rerank", "hybrid_reranker"}:
        config.retrieval.use_vector = True
        config.retrieval.use_bm25 = True
        config.retrieval.use_reranker = True
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    return config
