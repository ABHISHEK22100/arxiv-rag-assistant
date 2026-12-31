"""LLM-as-judge metrics inspired by RAGAS.

We implement the three answer metrics directly instead of depending on RAGAS,
so the scoring prompts are visible and easy to defend in an interview:

- faithfulness: fraction of answer claims supported by the retrieved context
- answer_relevance: does the answer address the question (0-1)
- context_precision: are the retrieved passages useful, with higher ranks
  weighted more (average precision over binary relevance labels)
"""

from __future__ import annotations

import json
import re
from typing import Any

from arxiv_rag.generation.llm import LLMClient
from arxiv_rag.models import RetrievedChunk

FAITHFULNESS_PROMPT = """You judge whether an answer is faithful to the context.

1. Split the answer into atomic factual claims. Ignore citations.
2. For each claim, decide if the context supports it.
3. Return JSON only: {"claims": [{"claim": "...", "supported": true}], "faithfulness": 0.0}

faithfulness = supported_claims / total_claims. If there are no claims, use 0.
"""

RELEVANCE_PROMPT = """You judge whether an answer addresses the question.

Return JSON only: {"answer_relevance": 0.0, "reason": "..."}
Score 1.0 if the answer directly answers the question, 0.5 if partial, 0.0 if off-topic or a refusal when the question was answerable.
A correct refusal to an unanswerable question can score 1.0.
"""

CONTEXT_PRECISION_PROMPT = """You judge whether each retrieved passage is useful for answering the question.

Return JSON only: {"relevant": [true, false, ...]}
The list must have one boolean per passage, in the same order as given.
A passage is relevant if it contains information that helps answer the question.
"""


def _parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Judge did not return JSON: {text[:200]}")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("Judge JSON was not an object")
    return data


def _context_block(hits: list[RetrievedChunk]) -> str:
    parts = []
    for i, hit in enumerate(hits, start=1):
        parts.append(f"[{i}] ({hit.chunk.arxiv_id} p.{hit.chunk.page_start}) {hit.chunk.text}")
    return "\n\n".join(parts)


def judge_faithfulness(llm: LLMClient, answer: str, hits: list[RetrievedChunk]) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": FAITHFULNESS_PROMPT},
        {
            "role": "user",
            "content": f"CONTEXT:\n{_context_block(hits)}\n\nANSWER:\n{answer}",
        },
    ]
    payload = _parse_json_object(llm.complete(messages, temperature=0.0, max_tokens=700))
    claims = payload.get("claims") or []
    if claims:
        supported = sum(1 for c in claims if c.get("supported"))
        score = supported / len(claims)
    else:
        score = float(payload.get("faithfulness") or 0.0)
    return {"faithfulness": float(score), "claims": claims}


def judge_answer_relevance(
    llm: LLMClient, question: str, answer: str, found: bool
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": RELEVANCE_PROMPT},
        {
            "role": "user",
            "content": (
                f"QUESTION: {question}\nANSWER: {answer}\nSYSTEM_FOUND_FLAG: {found}"
            ),
        },
    ]
    payload = _parse_json_object(llm.complete(messages, temperature=0.0, max_tokens=300))
    score = float(payload.get("answer_relevance") or 0.0)
    return {"answer_relevance": max(0.0, min(1.0, score)), "reason": payload.get("reason", "")}


def judge_context_precision(
    llm: LLMClient, question: str, hits: list[RetrievedChunk]
) -> dict[str, Any]:
    if not hits:
        return {"context_precision": 0.0, "relevant": []}
    passages = "\n\n".join(
        f"PASSAGE {i}: {hit.chunk.text}" for i, hit in enumerate(hits, start=1)
    )
    messages = [
        {"role": "system", "content": CONTEXT_PRECISION_PROMPT},
        {"role": "user", "content": f"QUESTION: {question}\n\n{passages}"},
    ]
    payload = _parse_json_object(llm.complete(messages, temperature=0.0, max_tokens=300))
    labels = [bool(x) for x in (payload.get("relevant") or [])]
    if len(labels) < len(hits):
        labels.extend([False] * (len(hits) - len(labels)))
    labels = labels[: len(hits)]
    # Average precision: mean of precision@k over ranks where the item is relevant.
    hits_so_far = 0
    precisions: list[float] = []
    for rank, flag in enumerate(labels, start=1):
        if flag:
            hits_so_far += 1
            precisions.append(hits_so_far / rank)
    score = sum(precisions) / len(precisions) if precisions else 0.0
    return {"context_precision": score, "relevant": labels}


class HeuristicJudge:
    """Offline judge for tests. Not a substitute for LLM-as-judge numbers."""

    model = "heuristic-judge"

    def complete(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        user = messages[-1]["content"]
        system = messages[0]["content"]
        if "faithfulness" in system:
            return json.dumps(
                {
                    "claims": [{"claim": "extract", "supported": "CONTEXT:" in user}],
                    "faithfulness": 1.0 if "CONTEXT:" in user else 0.0,
                }
            )
        if "answer_relevance" in system:
            return json.dumps({"answer_relevance": 0.8, "reason": "heuristic"})
        # context precision: mark a passage relevant if it shares a long token with the question
        question = ""
        if "QUESTION:" in user:
            question = user.split("QUESTION:", 1)[1].split("PASSAGE", 1)[0]
        q_tokens = {t.lower() for t in question.split() if len(t) > 4}
        labels = []
        for block in user.split("PASSAGE ")[1:]:
            text = block.lower()
            labels.append(any(tok in text for tok in q_tokens) if q_tokens else False)
        return json.dumps({"relevant": labels})


def score_answer(
    llm: LLMClient,
    question: str,
    answer: str,
    found: bool,
    hits: list[RetrievedChunk],
) -> dict[str, Any]:
    faith = judge_faithfulness(llm, answer, hits)
    rel = judge_answer_relevance(llm, question, answer, found)
    ctx = judge_context_precision(llm, question, hits)
    return {
        "faithfulness": faith["faithfulness"],
        "answer_relevance": rel["answer_relevance"],
        "context_precision": ctx["context_precision"],
        "details": {"faithfulness": faith, "answer_relevance": rel, "context_precision": ctx},
    }
