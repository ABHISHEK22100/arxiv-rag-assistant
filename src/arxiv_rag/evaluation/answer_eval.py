"""Run generation + LLM-as-judge over a QA set."""

from __future__ import annotations

from arxiv_rag.evaluation.dataset import QAItem
from arxiv_rag.evaluation.judge import score_answer
from arxiv_rag.generation.generator import Generator
from arxiv_rag.generation.llm import LLMClient
from arxiv_rag.retrieval.retriever import HybridRetriever


def evaluate_answers(
    retriever: HybridRetriever,
    generator: Generator,
    judge: LLMClient,
    items: list[QAItem],
) -> dict:
    per_query: list[dict] = []
    totals = {"faithfulness": 0.0, "answer_relevance": 0.0, "context_precision": 0.0}
    for item in items:
        hits = retriever.retrieve(item.question)
        relevant = retriever.is_relevant_enough(hits)
        answer = generator.generate(item.question, hits, relevant)
        scores = score_answer(judge, item.question, answer.text, answer.found, hits)
        row = {
            "id": item.id,
            "question": item.question,
            "answer": answer.text,
            "found": answer.found,
            "faithfulness": scores["faithfulness"],
            "answer_relevance": scores["answer_relevance"],
            "context_precision": scores["context_precision"],
        }
        per_query.append(row)
        for key in totals:
            totals[key] += row[key]
    n = max(len(items), 1)
    summary = {key: totals[key] / n for key in totals}
    summary["n"] = len(items)
    return {"summary": summary, "per_query": per_query}
