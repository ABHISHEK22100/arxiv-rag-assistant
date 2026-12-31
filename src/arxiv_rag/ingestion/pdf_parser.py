"""Extract per-page text from PDFs and split it into sections.

Section detection is heuristic: PDF text has no reliable outline. We treat a
short line as a heading when it looks like a numbered section ("3.1 Training")
or a canonical paper heading ("Abstract", "Introduction", ...). This is good
enough to keep chunks from mixing Methods with Results, which is the point of
section-aware chunking.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from arxiv_rag.models import PageText, Section

CANONICAL_HEADINGS = {
    "abstract",
    "introduction",
    "related work",
    "background",
    "preliminaries",
    "method",
    "methods",
    "methodology",
    "approach",
    "model",
    "experiments",
    "experimental setup",
    "results",
    "evaluation",
    "discussion",
    "limitations",
    "conclusion",
    "conclusions",
    "future work",
    "references",
    "acknowledgements",
    "acknowledgments",
    "appendix",
}

NUMBERED_HEADING = re.compile(
    r"^(?P<num>\d+(?:\.\d+){0,3})\s+(?P<title>[A-Z][A-Za-z0-9 ,:/+\-]{2,80})$"
)
_CANONICAL_ALT = "|".join(
    re.escape(h) for h in sorted(CANONICAL_HEADINGS, key=len, reverse=True)
)
CANONICAL_LINE = re.compile(rf"^(?:{_CANONICAL_ALT})s?$", re.IGNORECASE)


def extract_pages(pdf_path: Path) -> list[PageText]:
    pages: list[PageText] = []
    with pymupdf.open(pdf_path) as doc:
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            pages.append(PageText(page_number=index, text=text))
    return pages


def is_heading(line: str) -> bool:
    stripped = " ".join(line.split())
    if not stripped or len(stripped) > 90:
        return False
    if CANONICAL_LINE.match(stripped):
        return True
    match = NUMBERED_HEADING.match(stripped)
    if match:
        # Reject measurements such as "69.02 GiB" that look numbered but are not sections.
        parts = [int(part) for part in match.group("num").split(".")]
        if any(part > 30 for part in parts):
            return False
        return True
    return False


def normalize_heading(line: str) -> str:
    return " ".join(line.split())


def pages_to_sections(pages: list[PageText]) -> list[Section]:
    """Group page text into sections, tracking the page span of each section."""
    sections: list[Section] = []
    current_name = "Front Matter"
    current_start = pages[0].page_number if pages else 1
    current_end = current_start
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append(
                Section(
                    name=current_name,
                    page_start=current_start,
                    page_end=current_end,
                    text=text,
                )
            )

    for page in pages:
        for raw_line in page.text.splitlines():
            line = raw_line.strip()
            if not line:
                if buffer and buffer[-1] != "":
                    buffer.append("")
                continue
            if is_heading(line):
                flush()
                current_name = normalize_heading(line)
                current_start = page.page_number
                current_end = page.page_number
                buffer = []
                continue
            buffer.append(line)
            current_end = page.page_number
        # Keep a blank line between pages so sentences do not glue together.
        if buffer and buffer[-1] != "":
            buffer.append("")

    flush()
    if not sections and pages:
        joined = "\n".join(page.text for page in pages).strip()
        if joined:
            sections.append(
                Section(
                    name="Full Text",
                    page_start=pages[0].page_number,
                    page_end=pages[-1].page_number,
                    text=joined,
                )
            )
    return sections


def parse_pdf(pdf_path: Path) -> list[Section]:
    return pages_to_sections(extract_pages(pdf_path))
