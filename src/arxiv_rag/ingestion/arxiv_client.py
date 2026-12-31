"""Fetch paper metadata and PDFs from the public arXiv API.

arXiv asks clients to identify themselves and to wait a few seconds between
requests. Both are configurable; the defaults follow those guidelines.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode

import httpx

from arxiv_rag.config import ArxivConfig
from arxiv_rag.models import Paper

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
API_URL = "https://export.arxiv.org/api/query"


def _text(node: ET.Element | None) -> str:
    if node is None or node.text is None:
        return ""
    return " ".join(node.text.split())


def parse_arxiv_id(entry_id: str) -> str:
    """Turn 'http://arxiv.org/abs/1706.03762v5' into '1706.03762'.

    Old-style ids keep the archive prefix: 'http://arxiv.org/abs/cs/0112017v1'
    becomes 'cs/0112017'.
    """
    raw = entry_id.rstrip("/")
    for marker in ("/abs/", "/pdf/", "/html/"):
        if marker in raw:
            raw = raw.split(marker, 1)[1]
            break
    else:
        raw = raw.split("/")[-1]
    if raw.endswith(".pdf"):
        raw = raw[: -len(".pdf")]
    if "v" in raw:
        head, tail = raw.rsplit("v", 1)
        if tail.isdigit():
            return head
    return raw


def parse_feed(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        entry_id = _text(entry.find("atom:id", ATOM_NS))
        arxiv_id = parse_arxiv_id(entry_id)
        title = _text(entry.find("atom:title", ATOM_NS))
        abstract = _text(entry.find("atom:summary", ATOM_NS))
        published = _text(entry.find("atom:published", ATOM_NS))
        authors = [
            _text(author.find("atom:name", ATOM_NS))
            for author in entry.findall("atom:author", ATOM_NS)
        ]
        categories = [
            cat.attrib.get("term", "")
            for cat in entry.findall("atom:category", ATOM_NS)
            if cat.attrib.get("term")
        ]
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", pdf_url)
                break
        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=title,
                authors=authors,
                abstract=abstract,
                published=published,
                pdf_url=pdf_url,
                categories=categories,
            )
        )
    return papers


class ArxivClient:
    def __init__(self, config: ArxivConfig, client: httpx.Client | None = None) -> None:
        self.config = config
        self._client = client
        self._owns_client = client is None

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.config.timeout_seconds,
                headers={"User-Agent": self.config.user_agent},
                follow_redirects=True,
            )
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> ArxivClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def search(self, max_results: int | None = None) -> list[Paper]:
        target = max_results if max_results is not None else self.config.max_results
        papers: list[Paper] = []
        start = 0
        http = self._http()
        while len(papers) < target:
            page_size = min(self.config.page_size, target - len(papers))
            params = {
                "search_query": self.config.query,
                "start": start,
                "max_results": page_size,
                "sortBy": self.config.sort_by,
                "sortOrder": self.config.sort_order,
            }
            url = f"{API_URL}?{urlencode(params)}"
            response = http.get(url)
            response.raise_for_status()
            batch = parse_feed(response.text)
            if not batch:
                break
            papers.extend(batch)
            start += len(batch)
            if len(batch) < page_size:
                break
            if self.config.request_delay_seconds > 0:
                time.sleep(self.config.request_delay_seconds)
        # Deduplicate by arXiv id while preserving order.
        seen: set[str] = set()
        unique: list[Paper] = []
        for paper in papers:
            if paper.arxiv_id not in seen:
                seen.add(paper.arxiv_id)
                unique.append(paper)
        return unique[:target]

    def download_pdf(self, paper: Paper, pdf_dir: Path) -> Path:
        pdf_dir.mkdir(parents=True, exist_ok=True)
        dest = pdf_dir / f"{paper.arxiv_id.replace('/', '_')}.pdf"
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        http = self._http()
        response = http.get(paper.pdf_url)
        response.raise_for_status()
        dest.write_bytes(response.content)
        if self.config.request_delay_seconds > 0:
            time.sleep(self.config.request_delay_seconds)
        return dest
