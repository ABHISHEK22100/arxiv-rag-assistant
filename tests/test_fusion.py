from arxiv_rag.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_prefers_documents_ranked_high_in_both_lists():
    vector = ["a", "b", "c"]
    bm25 = ["b", "d", "a"]
    fused = reciprocal_rank_fusion([vector, bm25], k=60)
    ids = [doc_id for doc_id, _ in fused]
    # b is rank 2 and rank 1; a is rank 1 and rank 3. b should win.
    assert ids[0] == "b"
    assert set(ids) == {"a", "b", "c", "d"}


def test_rrf_score_matches_formula():
    fused = dict(reciprocal_rank_fusion([["x"]], k=60))
    assert abs(fused["x"] - 1.0 / 61) < 1e-12
