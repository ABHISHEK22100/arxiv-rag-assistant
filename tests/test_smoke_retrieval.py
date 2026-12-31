from arxiv_rag.evaluation.ablation import run_ablation
from arxiv_rag.evaluation.dataset import load_qa
from arxiv_rag.evaluation.retrieval_metrics import evaluate_retrieval
from arxiv_rag.pipeline import RAGPipeline
from arxiv_rag.retrieval.retriever import HybridRetriever


def test_sample_ingest_and_retrieval(sample_index):
    retriever = HybridRetriever(sample_index)
    retriever.load_index()
    assert len(retriever.chunks) >= 4
    hits = retriever.retrieve("How does LoRA reduce trainable parameters?")
    assert hits
    assert hits[0].chunk.arxiv_id == "sample.lora01"
    # Metadata needed for citations is present.
    assert hits[0].chunk.page_start >= 1
    assert hits[0].chunk.section
    assert hits[0].chunk.title


def test_retrieval_metrics_on_hand_questions(sample_index, repo_root):
    retriever = HybridRetriever(sample_index)
    retriever.load_index()
    items = load_qa(repo_root / "data" / "sample" / "qa_hand.jsonl")
    result = evaluate_retrieval(retriever, items, sample_index.evaluation.retrieval_ks)
    summary = result["summary"]
    assert summary["n"] == len(items)
    # Hashing + BM25 should recover the right sample paper for most hand questions.
    assert summary["recall@5"] >= 0.75
    assert summary["mrr"] >= 0.5


def test_ablation_runs_three_settings(sample_index, repo_root):
    retriever = HybridRetriever(sample_index)
    retriever.load_index()
    items = load_qa(repo_root / "data" / "sample" / "qa_hand.jsonl")
    ablation = run_ablation(sample_index, retriever, items)
    modes = [row["mode"] for row in ablation["rows"]]
    assert modes == ["vector", "hybrid", "hybrid_rerank"]
    for row in ablation["rows"]:
        assert "mrr" in row
        assert "recall@1" in row


def test_pipeline_mock_answer(sample_index):
    pipeline = RAGPipeline(sample_index)
    pipeline.load()
    answer = pipeline.ask("How does LoRA reduce trainable parameters?")
    assert answer.contexts
    assert answer.text
