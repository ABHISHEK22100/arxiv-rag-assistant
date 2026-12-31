"""Compare vector-only, hybrid, and hybrid+reranker retrieval.

The ablation writes a markdown table. Retrieval metrics never need an LLM, so
this script can produce real numbers as soon as an index and a QA file exist.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from arxiv_rag.config import AppConfig, apply_retrieval_mode
from arxiv_rag.evaluation.dataset import QAItem
from arxiv_rag.evaluation.retrieval_metrics import evaluate_retrieval
from arxiv_rag.retrieval.retriever import HybridRetriever

ABLATION_MODES = [
    ("vector", "Vector only"),
    ("hybrid", "Hybrid (BM25 + vector, RRF)"),
    ("hybrid_rerank", "Hybrid + reranker"),
]


def run_ablation(
    config: AppConfig,
    retriever: HybridRetriever,
    items: list[QAItem],
) -> dict:
    rows: list[dict] = []
    details: dict[str, dict] = {}
    ks = config.evaluation.retrieval_ks
    for mode, label in ABLATION_MODES:
        mode_config = apply_retrieval_mode(deepcopy(config), mode)
        retriever.config = mode_config
        result = evaluate_retrieval(retriever, items, ks)
        summary = result["summary"]
        row = {"mode": mode, "label": label, **summary}
        rows.append(row)
        details[mode] = result
    # Restore the caller's retrieval settings.
    retriever.config = config
    return {"rows": rows, "details": details, "ks": ks}


def render_markdown_table(ablation: dict, title: str, notes: str = "") -> str:
    ks = ablation["ks"]
    headers = ["Setting", "n"] + [f"Recall@{k}" for k in ks] + ["MRR"]
    lines = [f"# {title}", ""]
    if notes:
        lines.extend([notes, ""])
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in ablation["rows"]:
        cells = [row["label"], str(row["n"])]
        for k in ks:
            cells.append(f"{row[f'recall@{k}']:.3f}")
        cells.append(f"{row['mrr']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def write_ablation_report(path: Path, markdown: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
