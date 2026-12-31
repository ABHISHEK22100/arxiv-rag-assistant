"""Build a tiny, original sample corpus for tests and smoke runs.

The papers are fictional summaries written for this repository. They are not
copies of real arXiv PDFs, so the fixtures stay small and license-clean.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

from arxiv_rag.config import find_repo_root
from arxiv_rag.io_utils import write_jsonl
from arxiv_rag.models import Paper

SAMPLE_PAPERS: list[dict] = [
    {
        "arxiv_id": "sample.attn01",
        "title": "Scaled Attention Mixers for Sequence Modeling",
        "authors": ["A. Sample"],
        "abstract": (
            "We study scaled dot-product attention as a mixer for sequence models "
            "and measure how temperature and head count change retrieval quality."
        ),
        "published": "2024-01-01T00:00:00Z",
        "pdf_url": "",
        "categories": ["cs.LG"],
        "pages": [
            (
                "Scaled Attention Mixers for Sequence Modeling\n"
                "A. Sample\n\n"
                "Abstract\n"
                "Transformer models mix token representations with scaled dot-product "
                "attention. Queries and keys are compared, scores are divided by the "
                "square root of the key dimension, and a softmax turns those scores "
                "into weights over values. This paper reviews that mixer and reports "
                "a small ablation on temperature and head count.\n\n"
                "1 Introduction\n"
                "Sequence models must decide which earlier tokens matter for the "
                "current position. Recurrent networks compress history into a state "
                "vector. Attention keeps the history addressable: each position emits "
                "a query, and the model retrieves a weighted combination of values. "
                "The scaling factor 1/sqrt(d_k) keeps softmax from saturating when "
                "the key dimension grows. Without scaling, large dot products push "
                "softmax into regions with tiny gradients.\n"
            ),
            (
                "2 Method\n"
                "We implement multi-head attention with h independent heads. Each "
                "head uses a reduced dimension d_k = d_model / h. The heads are "
                "concatenated and projected back to d_model. We compare h = 1, 4, "
                "and 8 on a synthetic copy task. Positional information is added "
                "with sinusoidal encodings so the mixer itself stays permutation "
                "sensitive only through those encodings.\n\n"
                "3 Results\n"
                "On the copy task, four heads reach 98 percent token accuracy after "
                "two thousand steps, while a single head reaches 91 percent. Raising "
                "the softmax temperature above 1.0 hurt rare-token recall. We "
                "conclude that moderate head counts and the standard square-root "
                "scale remain a strong default for small sequence models.\n\n"
                "4 Conclusion\n"
                "Scaled dot-product attention is effective because it retrieves "
                "content with a differentiable, normalized weighting. Temperature "
                "and head count are the two knobs that most affected our copy-task "
                "metrics.\n"
            ),
        ],
    },
    {
        "arxiv_id": "sample.lora01",
        "title": "Low-Rank Adaptation Notes for Fine-Tuning",
        "authors": ["B. Sample"],
        "abstract": (
            "We summarize low-rank adaptation (LoRA), which freezes base weights "
            "and trains a pair of thin matrices so fine-tuning uses far fewer "
            "parameters."
        ),
        "published": "2024-01-02T00:00:00Z",
        "pdf_url": "",
        "categories": ["cs.LG"],
        "pages": [
            (
                "Low-Rank Adaptation Notes for Fine-Tuning\n"
                "B. Sample\n\n"
                "Abstract\n"
                "Full fine-tuning of large language models updates every weight and "
                "is expensive to store per task. Low-rank adaptation, or LoRA, "
                "freezes the pretrained matrix W and learns an update BA where B "
                "and A are thin. The rank r is much smaller than the hidden size, "
                "so the number of trainable parameters drops sharply.\n\n"
                "1 Introduction\n"
                "A dense layer y = Wx can be adapted as y = Wx + BAx. If W is "
                "d by k, A is r by k and B is d by r. For r = 8 and d = k = 4096, "
                "the adapter stores about 65 thousand parameters instead of 16 "
                "million. At inference the product BA can be merged into W, so "
                "LoRA adds no extra latency after training.\n"
            ),
            (
                "2 Method\n"
                "We apply LoRA to the query and value projections of each attention "
                "block and leave the feed-forward layers frozen. Rank r is swept "
                "over 4, 8, and 16. The adapter matrices use the usual LoRA "
                "initialization: A is random Gaussian and B is zero, so training "
                "starts from the pretrained function. We compare against full "
                "fine-tuning on a small instruction dataset.\n\n"
                "3 Results\n"
                "LoRA with rank 8 recovered 97 percent of the full fine-tuning "
                "accuracy while training 0.4 percent of the parameters. Rank 4 "
                "underfit the instruction format. Rank 16 helped little beyond "
                "rank 8. Merged LoRA weights matched the unmerged adapter outputs "
                "within numerical noise.\n\n"
                "4 Conclusion\n"
                "Low-rank adaptation reduces trainable parameters by factoring the "
                "weight update. For our instruction task, rank 8 on attention "
                "query and value projections was the best trade-off.\n"
            ),
        ],
    },
    {
        "arxiv_id": "sample.rag01",
        "title": "Retrieval-Augmented Answering over Scientific Papers",
        "authors": ["C. Sample"],
        "abstract": (
            "We describe a retrieval-augmented generation pipeline that grounds "
            "answers in paper passages and refuses when retrieved context is weak."
        ),
        "published": "2024-01-03T00:00:00Z",
        "pdf_url": "",
        "categories": ["cs.CL"],
        "pages": [
            (
                "Retrieval-Augmented Answering over Scientific Papers\n"
                "C. Sample\n\n"
                "Abstract\n"
                "Language models hallucinate paper titles, numbers, and citations "
                "when they answer from parametric memory alone. Retrieval-augmented "
                "generation, or RAG, first fetches passages from a corpus and then "
                "asks the generator to answer using only those passages. This note "
                "describes a small RAG setup for scientific question answering.\n\n"
                "1 Introduction\n"
                "A RAG system has three stages. An indexer stores chunk embeddings "
                "and a keyword index. A retriever returns the passages most related "
                "to the question. A generator writes an answer with citations to "
                "paper identifiers and page numbers. If the retriever returns "
                "unrelated passages, the generator should say that the answer was "
                "not found rather than invent a citation.\n"
            ),
            (
                "2 Method\n"
                "We chunk papers by section, embed chunks with a sentence encoder, "
                "and also build a BM25 index. Hybrid retrieval merges the two "
                "ranked lists with reciprocal rank fusion. A cross-encoder then "
                "reranks the fused candidates. The generator is instructed to cite "
                "sources inline as [arxiv_id, p. N] and to refuse when the context "
                "does not support an answer.\n\n"
                "3 Results\n"
                "On a hand-built question set, hybrid retrieval raised paper-level "
                "recall at 5 compared with dense retrieval alone, because rare "
                "method names such as reciprocal rank fusion are easier to match "
                "with BM25. The refusal guardrail blocked answers for questions "
                "about topics absent from the corpus, including questions about "
                "city capitals and cooking recipes.\n\n"
                "4 Conclusion\n"
                "Grounding answers in retrieved passages, citing paper and page, "
                "and refusing when context is weak are the three behaviors that "
                "make a scientific QA assistant usable.\n"
            ),
        ],
    },
    {
        "arxiv_id": "sample.bert01",
        "title": "Bidirectional Encoder Pretraining with Masked Tokens",
        "authors": ["D. Sample"],
        "abstract": (
            "We review masked language modeling, the pretraining task that lets "
            "an encoder read both left and right context."
        ),
        "published": "2024-01-04T00:00:00Z",
        "pdf_url": "",
        "categories": ["cs.CL"],
        "pages": [
            (
                "Bidirectional Encoder Pretraining with Masked Tokens\n"
                "D. Sample\n\n"
                "Abstract\n"
                "Left-to-right language models cannot condition on future tokens. "
                "Masked language modeling hides a subset of input tokens and asks "
                "the encoder to recover them from both directions. BERT-style "
                "pretraining uses this objective, plus a next-sentence prediction "
                "loss in the original recipe.\n\n"
                "1 Introduction\n"
                "Bidirectional context matters for tasks such as question answering, "
                "where the answer span is constrained by words on both sides. A "
                "masked encoder produces a contextual vector for every token. Those "
                "vectors can be pooled for classification or scored per token for "
                "span extraction. The mask token is used during pretraining and is "
                "absent at fine-tuning time, which is a known mismatch.\n"
            ),
            (
                "2 Method\n"
                "We mask 15 percent of WordPiece tokens. Of those, 80 percent are "
                "replaced with [MASK], 10 percent with a random token, and 10 "
                "percent stay unchanged. The encoder is a 6-layer transformer with "
                "hidden size 256, trained on a small Wikipedia shard. Fine-tuning "
                "adds a linear head for a binary topic classification task.\n\n"
                "3 Results\n"
                "Masked pretraining improved topic classification F1 from 0.71 for "
                "a randomly initialized encoder to 0.84. Removing the random-token "
                "and unchanged-token branches of the masking recipe dropped F1 to "
                "0.81. Next-sentence prediction had little effect on this single-"
                "sentence classification task.\n\n"
                "4 Conclusion\n"
                "Masked language modeling gives the encoder bidirectional context "
                "and is the main reason BERT-style models transfer well to token "
                "and sentence classification.\n"
            ),
        ],
    },
]


def _write_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        rect = pymupdf.Rect(54, 54, 558, 738)
        page.insert_textbox(rect, text, fontsize=11, fontname="helv", align=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()


def _portable_pdf_path(pdf_path: Path) -> str:
    """Store repo-relative paths so the committed sample metadata stays portable."""
    resolved = pdf_path.resolve()
    try:
        return str(resolved.relative_to(find_repo_root()))
    except ValueError:
        return str(Path("pdfs") / pdf_path.name)


def build_sample_corpus(sample_dir: Path) -> list[Paper]:
    """Write sample PDFs and papers.jsonl. Safe to call repeatedly."""
    pdf_dir = sample_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    papers: list[Paper] = []
    for item in SAMPLE_PAPERS:
        pdf_path = pdf_dir / f"{item['arxiv_id']}.pdf"
        _write_pdf(pdf_path, item["pages"])
        paper = Paper(
            arxiv_id=item["arxiv_id"],
            title=item["title"],
            authors=list(item["authors"]),
            abstract=item["abstract"],
            published=item["published"],
            pdf_url=item["pdf_url"],
            categories=list(item["categories"]),
            pdf_path=_portable_pdf_path(pdf_path),
        )
        papers.append(paper)
    write_jsonl(sample_dir / "papers.jsonl", [p.to_dict() for p in papers])
    return papers
