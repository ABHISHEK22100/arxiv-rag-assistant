from arxiv_rag.config import ChunkingConfig
from arxiv_rag.ingestion.chunker import chunk_paper, chunk_section, split_sentences
from arxiv_rag.models import Paper, Section
from arxiv_rag.tokenization import count_tokens


def _paper() -> Paper:
    return Paper(
        arxiv_id="sample.test",
        title="Test Paper",
        authors=["A"],
        abstract="",
        published="",
        pdf_url="",
    )


def test_split_sentences_keeps_boundaries():
    text = "Attention mixes tokens. Softmax normalizes scores! Does scaling help?"
    assert split_sentences(text) == [
        "Attention mixes tokens.",
        "Softmax normalizes scores!",
        "Does scaling help?",
    ]


def test_chunks_do_not_cross_sections():
    paper = _paper()
    sections = [
        Section("Introduction", 1, 1, "Alpha sentence one. Alpha sentence two. Alpha sentence three."),
        Section("Results", 2, 2, "Beta sentence one. Beta sentence two. Beta sentence three."),
    ]
    config = ChunkingConfig(min_tokens=5, max_tokens=40, overlap_tokens=5)
    chunks = chunk_paper(paper, sections, config)
    assert chunks
    assert {c.section for c in chunks} == {"Introduction", "Results"}
    for chunk in chunks:
        if chunk.section == "Introduction":
            assert "Beta" not in chunk.text
        if chunk.section == "Results":
            assert "Alpha" not in chunk.text


def test_chunk_respects_max_tokens_and_keeps_metadata():
    paper = _paper()
    sentences = [f"This is sentence number {i} about low rank adaptation matrices." for i in range(40)]
    section = Section("Method", 3, 4, " ".join(sentences))
    config = ChunkingConfig(min_tokens=20, max_tokens=60, overlap_tokens=10)
    chunks = chunk_section(paper, section, config)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.arxiv_id == "sample.test"
        assert chunk.title == "Test Paper"
        assert chunk.section == "Method"
        assert chunk.page_start == 3
        assert chunk.page_end == 4
        # A single long sentence may exceed the cap; packed chunks should not.
        if len(split_sentences(chunk.text)) > 1:
            assert chunk.token_count <= config.max_tokens + 5
        assert count_tokens(chunk.text) == chunk.token_count


def test_references_section_is_skipped():
    paper = _paper()
    sections = [
        Section("Introduction", 1, 1, "The model uses attention over tokens in the sequence."),
        Section("References", 5, 6, "Vaswani et al. Attention is all you need. 2017."),
    ]
    chunks = chunk_paper(paper, sections, ChunkingConfig(min_tokens=5, max_tokens=80, overlap_tokens=5))
    assert all(c.section != "References" for c in chunks)
