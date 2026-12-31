from arxiv_rag.ingestion.arxiv_client import parse_arxiv_id, parse_feed

SAMPLE_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v5</id>
    <title>Attention Is All You Need</title>
    <summary>The dominant sequence transduction models are based on complex recurrent networks.</summary>
    <published>2017-06-12T17:57:34Z</published>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <link href="https://arxiv.org/pdf/1706.03762v5" rel="related" type="application/pdf" title="pdf"/>
    <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>
"""


def test_parse_arxiv_id_strips_version():
    assert parse_arxiv_id("http://arxiv.org/abs/1706.03762v5") == "1706.03762"
    assert parse_arxiv_id("http://arxiv.org/abs/cs/0112017v1") == "cs/0112017"


def test_parse_feed_extracts_metadata():
    papers = parse_feed(SAMPLE_FEED)
    assert len(papers) == 1
    paper = papers[0]
    assert paper.arxiv_id == "1706.03762"
    assert paper.title == "Attention Is All You Need"
    assert paper.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert "recurrent" in paper.abstract
    assert paper.pdf_url.endswith("1706.03762v5")
    assert "cs.CL" in paper.categories
