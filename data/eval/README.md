# Evaluation data

This folder holds question-answer files used by `arxiv-rag eval-retrieval`, `arxiv-rag evaluate`, and `arxiv-rag ablate`.

## Hand-verified format

Each line of a JSONL file is one question:

```json
{
  "id": "hand-001",
  "question": "Why is the attention score divided by sqrt(d_k)?",
  "gold_arxiv_ids": ["1706.03762"],
  "gold_chunk_ids": [],
  "gold_pages": [4],
  "reference_answer": "To keep the softmax from saturating when the key dimension is large.",
  "source": "hand",
  "verified": true
}
```

- `gold_arxiv_ids` is required for retrieval metrics (paper-level recall@k and MRR).
- `gold_chunk_ids` and `gold_pages` are optional and used for error analysis.
- Set `verified` to `true` only after you have checked the question against the PDF.
- See `hand_verified.example.jsonl` for a template.

## Synthetic questions

`arxiv-rag generate-qa` writes LLM-generated questions to `data/eval/qa.jsonl` (gitignored). Those items start with `"verified": false`. Promote the ones you check into `hand_verified.jsonl`.

Without a Groq key, `arxiv-rag generate-qa --heuristic` writes an offline stand-in set. Heuristic questions are useful for smoke tests; they are weaker than LLM-written questions.
