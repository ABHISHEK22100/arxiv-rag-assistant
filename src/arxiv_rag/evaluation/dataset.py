"""QA item schema used by synthetic generation, hand verification, and metrics.

Hand-verified file format (JSONL, one object per line):

{
  "id": "hand-001",
  "question": "Why is the attention score divided by sqrt(d_k)?",
  "gold_arxiv_ids": ["1706.03762"],
  "gold_chunk_ids": [],
  "gold_pages": [3],
  "reference_answer": "To keep softmax from saturating as d_k grows.",
  "source": "hand",
  "verified": true
}

`gold_arxiv_ids` is the field retrieval metrics use. Chunk ids and pages are
optional extras for error analysis. Set verified=true only after a human has
checked the question against the PDF.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from arxiv_rag.io_utils import read_jsonl, write_jsonl


@dataclass
class QAItem:
    id: str
    question: str
    gold_arxiv_ids: list[str]
    gold_chunk_ids: list[str] = field(default_factory=list)
    gold_pages: list[int] = field(default_factory=list)
    reference_answer: str = ""
    source: str = "synthetic"  # synthetic | hand | heuristic
    verified: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QAItem:
        return cls(
            id=str(data["id"]),
            question=data["question"],
            gold_arxiv_ids=list(data.get("gold_arxiv_ids") or []),
            gold_chunk_ids=list(data.get("gold_chunk_ids") or []),
            gold_pages=[int(p) for p in (data.get("gold_pages") or [])],
            reference_answer=data.get("reference_answer") or "",
            source=data.get("source") or "synthetic",
            verified=bool(data.get("verified", False)),
            metadata=dict(data.get("metadata") or {}),
        )


def load_qa(path: Path) -> list[QAItem]:
    return [QAItem.from_dict(row) for row in read_jsonl(path)]


def save_qa(path: Path, items: list[QAItem]) -> None:
    write_jsonl(path, [item.to_dict() for item in items])


def merge_qa(primary: list[QAItem], extra: list[QAItem]) -> list[QAItem]:
    """Hand-verified items win when ids collide."""
    by_id = {item.id: item for item in primary}
    for item in extra:
        by_id[item.id] = item
    return list(by_id.values())
