from pathlib import Path

from arxiv_rag.ingestion.pdf_parser import is_heading, pages_to_sections, parse_pdf
from arxiv_rag.ingestion.sample_corpus import build_sample_corpus
from arxiv_rag.models import PageText


def test_heading_detector():
    assert is_heading("Abstract")
    assert is_heading("1 Introduction")
    assert is_heading("3.1 Training Details")
    assert not is_heading("This is a normal sentence about attention.")
    assert not is_heading("69.02 GiB")
    assert not is_heading("")


def test_pages_to_sections_tracks_page_span():
    pages = [
        PageText(1, "Title\n\nAbstract\nWe study attention.\n\n1 Introduction\nSequence models mix tokens."),
        PageText(2, "More introduction text continues here.\n\n2 Method\nWe train a small model."),
    ]
    sections = pages_to_sections(pages)
    names = [s.name for s in sections]
    assert "Abstract" in names
    assert "1 Introduction" in names
    intro = next(s for s in sections if s.name == "1 Introduction")
    assert intro.page_start == 1
    assert intro.page_end == 2
    method = next(s for s in sections if s.name == "2 Method")
    assert method.page_start == 2


def test_parse_sample_pdf(tmp_path: Path):
    papers = build_sample_corpus(tmp_path)
    pdf_path = Path(papers[0].pdf_path)
    if not pdf_path.is_absolute():
        pdf_path = tmp_path / pdf_path
    sections = parse_pdf(pdf_path)
    assert sections
    joined = " ".join(s.text for s in sections).lower()
    assert "attention" in joined
    assert any("introduction" in s.name.lower() or s.name == "Abstract" for s in sections)
