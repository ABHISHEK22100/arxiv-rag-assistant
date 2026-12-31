# arXiv RAG Assistant

**Cited question answering over machine learning and AI arXiv papers, with hybrid retrieval, reranking, and a measurement setup you can defend in an interview.**

Built by **Abhishek Kumar**, final-year B.Tech student at the University of Lucknow.

The language model is [Groq](https://console.groq.com/). The API key is read from `GROQ_API_KEY` at runtime and is never hard-coded. Tests, CI, and the sample smoke run work without a key.

## What this project does

1. **Ingest** a configurable set of arXiv papers (default 200 from `cs.LG`, `cs.AI`, and `cs.CL`), parse PDFs, and split them into section-aware chunks with title, arXiv id, section, and page metadata.
2. **Embed** chunks locally with `BAAI/bge-small-en-v1.5`.
3. **Retrieve** with BM25 + dense hybrid search, merge the ranked lists with reciprocal rank fusion, and optionally rerank the shortlist with a cross-encoder.
4. **Generate** answers with Groq, citing paper and page inline. If retrieved context is too weak, the system says the answer was not found.
5. **Evaluate** with a synthetic QA set, a hand-verified question format, retrieval metrics that need no LLM (`recall@k`, MRR), LLM-as-judge answer metrics (faithfulness, answer relevance, context precision), and an ablation of vector-only vs hybrid vs hybrid+reranker.
6. **Serve** the same pipeline through a FastAPI backend and a Streamlit UI.

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Ingestion]
    A[arXiv API] --> B[PDF download]
    B --> C[PyMuPDF parse]
    C --> D[Section-aware chunking]
    D --> E[chunks.jsonl]
  end

  subgraph index [Indexes]
    E --> F[BGE embeddings]
    E --> G[BM25]
    F --> H[Local vector store]
  end

  subgraph retrieve [Retrieval]
    Q[Question] --> I[Dense search]
    Q --> J[BM25 search]
    H --> I
    G --> J
    I --> K[Reciprocal rank fusion]
    J --> K
    K --> L[Cross-encoder rerank]
  end

  subgraph generate [Generation]
    L --> M{Context relevant?}
    M -->|no| N[Not found]
    M -->|yes| O[Groq LLM]
    O --> P[Answer with paper and page citations]
  end

  subgraph eval [Evaluation]
    E --> R[Synthetic and hand QA]
    R --> S[recall@k and MRR]
    P --> T[LLM-as-judge]
    S --> U[Ablation table]
  end
```

## Pipeline

1. **arXiv ingestion.** Query the public arXiv API, download PDFs, parse pages with PyMuPDF, and keep chunks inside detected sections.
2. **BGE embeddings.** Encode passages with `BAAI/bge-small-en-v1.5`. Queries get the BGE instruction prefix; documents do not.
3. **BM25 + dense hybrid retrieval.** Dense search captures paraphrase. BM25 captures rare names such as `LoRA` or `BM25`.
4. **Reciprocal rank fusion.** Merge the two ranked lists without calibrating incompatible score scales.
5. **Cross-encoder reranking.** `cross-encoder/ms-marco-MiniLM-L-6-v2` rescoring runs only on the fused shortlist.
6. **Groq answers with citations.** The generator must cite `[arxiv_id, p. N]` and refuse when context is weak.
7. **Evaluation.** Retrieval metrics need no LLM. Answer metrics use a transparent LLM-as-judge. Ablations compare vector-only, hybrid, and hybrid+reranker.

Design choices worth explaining:

- **Section-aware chunks (about 300-800 tokens, with overlap).** A chunk that mixes Methods and Results is hard to cite and hard to judge. Chunks stay inside one detected section. Overlap keeps facts that sit on a boundary retrievable.
- **Exact local vector search.** A few thousand chunks do not need an approximate index or a vector database server. Embeddings live in a NumPy matrix on disk. Swap in Qdrant or FAISS HNSW if the corpus grows past ~100k chunks.
- **Hybrid retrieval.** Dense search captures paraphrase. BM25 captures rare names such as `LoRA` or `BM25`. Reciprocal rank fusion merges the two lists without calibrating incompatible score scales.
- **Rerank only the shortlist.** A cross-encoder reads the query and passage together and is more accurate than a bi-encoder, but too slow to run over the full corpus.
- **Guardrail before generation.** If the best hit is below a relevance threshold, the system refuses instead of asking the LLM to improvise.
- **Paper-level retrieval metrics.** Several chunks from the same paper can answer one question, so a hit is counted when the gold arXiv id appears in the top-k.

## Tech stack

| Layer | Tools |
| --- | --- |
| Language | Python 3.10+ |
| Ingestion | arXiv API, PyMuPDF, tiktoken |
| Embeddings | `sentence-transformers`, `BAAI/bge-small-en-v1.5` |
| Retrieval | NumPy exact search, `rank-bm25`, reciprocal rank fusion |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generation | Groq Chat Completions (`openai/gpt-oss-20b`) |
| Serving | FastAPI, Uvicorn, Streamlit |
| Evaluation | recall@k, MRR, LLM-as-judge, ablation tables |
| Quality | pytest, Ruff, GitHub Actions |

## Repository layout

```
configs/                 YAML for the full corpus, the sample corpus, and tests
data/sample/             Tiny original fixture papers and hand-written questions
data/eval/               Hand-verified QA format and examples
src/arxiv_rag/
  ingestion/             arXiv download, PDF parse, chunking
  retrieval/             embeddings, vector store, BM25, RRF, reranker
  generation/            Groq client, prompts, citations, guardrail
  evaluation/            QA schema, metrics, LLM-as-judge, ablation
  serving/               FastAPI app and Streamlit UI
tests/                   Unit tests and an offline end-to-end smoke test
.github/workflows/ci.yml Tests and lint on push; no API key required
.env.example             Template for GROQ_API_KEY
```

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/ABHISHEK22100/arxiv-rag-assistant.git
cd arxiv-rag-assistant
python3 -m venv .venv
source .venv/bin/activate
make install-cpu          # CPU torch + package + dev tools
# or: make install        # if you already have a suitable torch build
cp .env.example .env
```

### Groq API key

1. Create an account at [https://console.groq.com](https://console.groq.com).
2. Open [https://console.groq.com/keys](https://console.groq.com/keys) and create a free key. The key starts with `gsk_`.
3. Put it in `.env`:

```bash
GROQ_API_KEY=gsk_your_key_here
```

The default chat model is `openai/gpt-oss-20b`. Override it with `GROQ_MODEL` if you want `openai/gpt-oss-120b`. The key is loaded from the environment (or `.env` via python-dotenv). It is never stored in source.

Without a key you can still ingest, retrieve, compute retrieval metrics, and run the ablation. Generation and LLM-as-judge need the key. The CLI prints a clear error and exits; the API and UI fall back to retrieval-only mode with the same message.

## How to run

### Sample corpus (no arXiv download, no API key)

The sample papers are original short fixtures written for this repo, not copies of real arXiv PDFs.

```bash
make smoke                 # hashing embeddings, lexical reranker, mock LLM
make sample-pipeline       # real BGE + cross-encoder on the sample papers
```

`make sample-pipeline` downloads `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` on first run.

Ask a retrieval-only question:

```bash
python -m arxiv_rag --config configs/sample.yaml query --retrieve-only \
  "How does LoRA reduce trainable parameters?"
```

With a Groq key:

```bash
python -m arxiv_rag --config configs/sample.yaml query \
  "How does LoRA reduce trainable parameters?"
```

### Full corpus

```bash
python -m arxiv_rag download --count 200
python -m arxiv_rag ingest
python -m arxiv_rag index
python -m arxiv_rag query --retrieve-only "What is reciprocal rank fusion?"
```

arXiv asks clients to wait between requests. The default delay is 3 seconds, so a 200-paper download takes a while. PDFs are cached under `data/raw/pdfs/`.

### Demo UI

In one terminal:

```bash
make api                   # FastAPI on http://127.0.0.1:8000
```

In another:

```bash
ARXIV_RAG_API_URL=http://127.0.0.1:8000 make ui
```

Or run Streamlit alone; it will load the pipeline in-process:

```bash
make ui
```

Point the demo at the sample index with `ARXIV_RAG_CONFIG=configs/sample.yaml` after `make sample-pipeline`.

Health check: `GET /health`. Ask: `POST /query` with `{"question": "..."}`.

## How to evaluate

Retrieval metrics need an index and a QA file. They do not need Groq.

```bash
# Hand-written sample questions
python -m arxiv_rag --config configs/sample.yaml eval-retrieval --qa data/sample/qa_hand.jsonl
python -m arxiv_rag --config configs/sample.yaml ablate --qa data/sample/qa_hand.jsonl \
  --out results/sample_ablation.md
```

On the full corpus:

```bash
# LLM-written questions (needs GROQ_API_KEY). Items start unverified.
python -m arxiv_rag generate-qa

# Offline stand-in if you do not have a key yet
python -m arxiv_rag generate-qa --heuristic

# Copy questions you have checked against the PDFs into data/eval/hand_verified.jsonl
# Format: data/eval/README.md

python -m arxiv_rag eval-retrieval
python -m arxiv_rag ablate --out results/ablation.md
python -m arxiv_rag evaluate          # adds faithfulness, answer relevance, context precision
```

Answer metrics use a transparent LLM-as-judge implementation inspired by RAGAS:

| Metric | What it measures |
| --- | --- |
| Faithfulness | Fraction of answer claims supported by the retrieved passages |
| Answer relevance | Whether the answer addresses the question |
| Context precision | Whether retrieved passages are useful, with higher ranks weighted more |

The judge prompts live in `src/arxiv_rag/evaluation/judge.py` so you can walk through them in an interview.

## Results

**Full-corpus numbers are pending.** They will be filled in after a real run on the downloaded arXiv set with hand-verified questions. Nothing in this table is estimated or invented. Full-corpus answer evaluation runs once `GROQ_API_KEY` is set; retrieval metrics can run without a key after the corpus is indexed.

| Setting | n | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | --- | --- | --- | --- | --- |
| Vector only | pending | pending | pending | pending | pending |
| Hybrid (BM25 + vector, RRF) | pending | pending | pending | pending | pending |
| Hybrid + reranker | pending | pending | pending | pending | pending |

| Answer metric | Score |
| --- | --- |
| Faithfulness | pending |
| Answer relevance | pending |
| Context precision | pending |

The included smoke evaluation on **4 fixture papers and 8 hand-written questions** scored **1.000**. A sample-corpus run with `BAAI/bge-small-en-v1.5`, BM25, reciprocal rank fusion, and `cross-encoder/ms-marco-MiniLM-L-6-v2` produced the table below. This is a smoke check on a tiny corpus, not a substitute for the full-corpus evaluation.

| Setting | n | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | --- | --- | --- | --- | --- |
| Vector only | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hybrid (BM25 + vector, RRF) | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hybrid + reranker | 8 | 1.000 | 1.000 | 1.000 | 1.000 |

Reproduce with `make sample-pipeline`. The same command writes `results/sample_ablation.md`.

## Tests

```bash
make test
make lint
```

Tests use a hashing embedder, a lexical reranker, and a mock LLM. They do not download models or call Groq. GitHub Actions runs lint plus the same tests and a sample ingest/retrieve/ablation smoke job, without an API key.

## CLI

```
python -m arxiv_rag download [--count N]
python -m arxiv_rag ingest [--sample]
python -m arxiv_rag index
python -m arxiv_rag query "..." [--retrieve-only] [--mode vector|hybrid|hybrid_rerank]
python -m arxiv_rag generate-qa [--heuristic]
python -m arxiv_rag eval-retrieval [--qa PATH]
python -m arxiv_rag ablate [--qa PATH] [--out PATH]
python -m arxiv_rag evaluate
python -m arxiv_rag serve
python -m arxiv_rag ui
```

`--config configs/sample.yaml` points every command at the fixture corpus.

## What I would do next

- **Tracing.** Add Langfuse or Arize Phoenix so each query records retrieved chunks, scores, prompt, and latency. That is the fastest way to debug a bad answer.
- **Agentic retrieval.** Let the model rewrite the query, retrieve again, and stop when the evidence is sufficient, instead of a single retrieve-then-read pass.
- **Table and figure QA.** PDFs store tables as jumbled text. Extract tables separately and keep figure captions as their own retrieval units.
- **Embedding fine-tuning.** Mine hard negatives from failed retrievals on the hand-verified set and fine-tune the bi-encoder on (question, gold passage) pairs.
- **Stronger section parsing.** Use the PDF outline when it exists, and GROBID or a layout model when it does not.
- **Human evaluation.** Keep expanding `hand_verified.jsonl`. Synthetic questions are cheap; verified questions are what make the metrics trustworthy.

## Author

Abhishek Kumar  
Final-year B.Tech, University of Lucknow

## License

MIT. Copyright 2026 Abhishek Kumar. Sample fixture papers in `data/sample/` are original text written for this repository.
