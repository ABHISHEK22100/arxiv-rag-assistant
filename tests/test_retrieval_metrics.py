from arxiv_rag.evaluation.retrieval_metrics import recall_at_k, reciprocal_rank
from arxiv_rag.models import Chunk, RetrievedChunk


def _hit(arxiv_id: str, rank: int) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"{arxiv_id}::0",
        arxiv_id=arxiv_id,
        title="t",
        section="s",
        page_start=1,
        page_end=1,
        text="text",
        token_count=1,
    )
    return RetrievedChunk(chunk=chunk, score=1.0, rank=rank)


def test_recall_and_mrr():
    hits = [_hit("a", 1), _hit("b", 2), _hit("c", 3)]
    gold = {"b"}
    assert recall_at_k(hits, gold, 1) == 0.0
    assert recall_at_k(hits, gold, 2) == 1.0
    assert reciprocal_rank(hits, gold) == 0.5


def test_mrr_zero_when_missing():
    hits = [_hit("a", 1)]
    assert reciprocal_rank(hits, {"z"}) == 0.0
    assert recall_at_k(hits, {"z"}, 5) == 0.0
