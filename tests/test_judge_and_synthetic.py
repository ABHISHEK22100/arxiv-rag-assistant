from arxiv_rag.evaluation.judge import HeuristicJudge, score_answer
from arxiv_rag.evaluation.synthetic_qa import generate_heuristic_qa
from arxiv_rag.models import Chunk, RetrievedChunk


def _chunk() -> Chunk:
    return Chunk(
        chunk_id="sample.lora01::method::000",
        arxiv_id="sample.lora01",
        title="Low-Rank Adaptation Notes for Fine-Tuning",
        section="Method",
        page_start=2,
        page_end=2,
        text=(
            "We apply LoRA to the query and value projections of each attention block "
            "and leave the feed-forward layers frozen. Rank r is swept over 4, 8, and 16 "
            "so the adapter stays much smaller than the frozen weight matrix."
        ),
        token_count=48,
    )


def test_heuristic_qa_has_gold_ids():
    items = generate_heuristic_qa([_chunk()], n=1, seed=1)
    assert len(items) == 1
    assert items[0].gold_arxiv_ids == ["sample.lora01"]
    assert items[0].source == "heuristic"
    assert items[0].verified is False


def test_heuristic_judge_scores_in_range():
    hit = RetrievedChunk(chunk=_chunk(), score=1.0, rank=1)
    scores = score_answer(
        HeuristicJudge(),
        question="Where is LoRA applied?",
        answer="LoRA is applied to query and value projections.",
        found=True,
        hits=[hit],
    )
    for key in ("faithfulness", "answer_relevance", "context_precision"):
        assert 0.0 <= scores[key] <= 1.0
