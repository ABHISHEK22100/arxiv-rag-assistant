"""Command-line interface for ingestion, retrieval, evaluation, and serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from arxiv_rag.config import apply_retrieval_mode, load_config
from arxiv_rag.evaluation.ablation import render_markdown_table, run_ablation, write_ablation_report
from arxiv_rag.evaluation.answer_eval import evaluate_answers
from arxiv_rag.evaluation.dataset import load_qa, merge_qa, save_qa
from arxiv_rag.evaluation.judge import HeuristicJudge
from arxiv_rag.evaluation.retrieval_metrics import evaluate_retrieval
from arxiv_rag.evaluation.synthetic_qa import generate_qa_for_config
from arxiv_rag.generation.llm import MissingAPIKeyError, build_llm
from arxiv_rag.index_pipeline import build_indexes
from arxiv_rag.ingestion.pipeline import download_corpus, parse_and_chunk, prepare_sample_corpus
from arxiv_rag.ingestion.sample_corpus import build_sample_corpus
from arxiv_rag.io_utils import read_jsonl
from arxiv_rag.models import Chunk
from arxiv_rag.pipeline import RAGPipeline, run_sample_smoke
from arxiv_rag.retrieval.retriever import HybridRetriever


def _config(args: argparse.Namespace):
    return load_config(args.config)


def cmd_download(args: argparse.Namespace) -> int:
    config = _config(args)
    papers = download_corpus(config, max_results=args.count)
    print(f"Downloaded {len(papers)} papers to {config.paths.pdf_dir}")
    return 0


def cmd_build_sample(args: argparse.Namespace) -> int:
    config = _config(args)
    papers = build_sample_corpus(config.paths.raw_dir)
    print(f"Wrote {len(papers)} sample papers to {config.paths.raw_dir}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    config = _config(args)
    if args.sample:
        papers = prepare_sample_corpus(config)
    else:
        papers = None
    chunks = parse_and_chunk(config, papers)
    print(f"Wrote {len(chunks)} chunks to {config.paths.chunks_path}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    config = _config(args)
    retriever = build_indexes(config)
    print(f"Indexed {len(retriever.chunks)} chunks in {config.paths.index_dir}")
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    config = _config(args)
    result = run_sample_smoke(config)
    print(json.dumps(result, indent=2))
    if result["probe_top_arxiv_id"] != "sample.lora01":
        print("Warning: probe question did not rank the LoRA sample paper first.", file=sys.stderr)
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    config = _config(args)
    if args.mode:
        apply_retrieval_mode(config, args.mode)
    pipeline = RAGPipeline(config)
    pipeline.load()
    if args.retrieve_only:
        hits = pipeline.retrieve(args.question, top_k=args.top_k)
        for hit in hits:
            print(
                f"{hit.rank:2d}  {hit.score:7.3f}  {hit.chunk.arxiv_id}  "
                f"p.{hit.chunk.page_start}  {hit.chunk.section}"
            )
            print(f"    {hit.chunk.text[:220].replace(chr(10), ' ')}")
        return 0
    try:
        answer = pipeline.ask(args.question, top_k=args.top_k)
    except MissingAPIKeyError as exc:
        print(str(exc), file=sys.stderr)
        print("Re-run with --retrieve-only to inspect retrieval without an LLM.", file=sys.stderr)
        return 2
    print(answer.text)
    if answer.citations:
        print("\nCitations:")
        for cite in answer.citations:
            print(f"  - {cite.get('label')}")
    return 0


def cmd_generate_qa(args: argparse.Namespace) -> int:
    config = _config(args)
    chunks = [Chunk.from_dict(row) for row in read_jsonl(config.paths.chunks_path)]
    use_llm = not args.heuristic
    if use_llm:
        try:
            build_llm(config.generation)
        except MissingAPIKeyError as exc:
            print(str(exc), file=sys.stderr)
            print("Use --heuristic to build an offline QA set without Groq.", file=sys.stderr)
            return 2
    items = generate_qa_for_config(config, chunks, use_llm=use_llm)
    out = Path(args.out) if args.out else config.evaluation.qa_path
    if not out.is_absolute():
        out = config.root / out
    save_qa(out, items)
    print(f"Wrote {len(items)} QA items to {out}")
    return 0


def _load_eval_items(config, path: str | None):
    qa_path = Path(path) if path else config.evaluation.qa_path
    if not qa_path.is_absolute():
        qa_path = config.root / qa_path
    items = load_qa(qa_path)
    hand_path = config.evaluation.hand_qa_path
    if hand_path.exists() and hand_path != qa_path:
        items = merge_qa(items, load_qa(hand_path))
    if not items:
        raise FileNotFoundError(
            f"No QA items found at {qa_path}. Run generate-qa or add hand-verified questions."
        )
    return items


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    config = _config(args)
    if args.mode:
        apply_retrieval_mode(config, args.mode)
    retriever = HybridRetriever(config)
    retriever.load_index()
    items = _load_eval_items(config, args.qa)
    result = evaluate_retrieval(retriever, items, config.evaluation.retrieval_ks)
    print(json.dumps(result["summary"], indent=2))
    out = config.paths.results_dir / "retrieval_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    config = _config(args)
    retriever = HybridRetriever(config)
    retriever.load_index()
    items = _load_eval_items(config, args.qa)
    ablation = run_ablation(config, retriever, items)
    notes = (
        f"Corpus index: `{config.paths.index_dir}`. "
        f"QA file: `{args.qa or config.evaluation.qa_path}`. "
        "These numbers are computed by this run; they are not placeholders."
    )
    markdown = render_markdown_table(ablation, title="Retrieval ablation", notes=notes)
    out = Path(args.out) if args.out else config.paths.results_dir / "ablation.md"
    if not out.is_absolute():
        out = config.root / out
    write_ablation_report(out, markdown)
    json_out = out.with_suffix(".json")
    json_out.write_text(json.dumps(ablation["rows"], indent=2), encoding="utf-8")
    print(markdown)
    print(f"Wrote {out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    config = _config(args)
    retriever = HybridRetriever(config)
    retriever.load_index()
    items = _load_eval_items(config, args.qa)
    retrieval = evaluate_retrieval(retriever, items, config.evaluation.retrieval_ks)
    print("Retrieval:", json.dumps(retrieval["summary"], indent=2))

    pipeline = RAGPipeline(config)
    pipeline.retriever = retriever
    try:
        generator = pipeline._generator_or_raise()
        judge = HeuristicJudge() if args.heuristic_judge else build_llm(config.generation)
        answers = evaluate_answers(retriever, generator, judge, items)
        print("Answers:", json.dumps(answers["summary"], indent=2))
    except MissingAPIKeyError as exc:
        print(str(exc), file=sys.stderr)
        print(
            "Skipped answer metrics. Retrieval metrics above do not need an LLM.",
            file=sys.stderr,
        )
        answers = None

    payload = {"retrieval": retrieval, "answers": answers}
    out = config.paths.results_dir / "evaluation.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    os.environ.setdefault("ARXIV_RAG_CONFIG", args.config)
    uvicorn.run("arxiv_rag.serving.api:app", host=args.host, port=args.port, reload=False)
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    import subprocess

    env = os.environ.copy()
    env.setdefault("ARXIV_RAG_CONFIG", args.config)
    ui_path = Path(__file__).resolve().parent / "serving" / "ui.py"
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(ui_path), "--server.headless", "true"],
        env=env,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arxiv-rag", description=__doc__)
    parser.add_argument(
        "--config",
        default=os.environ.get("ARXIV_RAG_CONFIG", "configs/default.yaml"),
        help="Path to YAML config",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="Download arXiv metadata and PDFs")
    p.add_argument("--count", type=int, default=None, help="Override arxiv.max_results")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("build-sample", help="Write the tiny sample PDF corpus")
    p.set_defaults(func=cmd_build_sample)

    p = sub.add_parser("ingest", help="Parse PDFs and write section-aware chunks")
    p.add_argument("--sample", action="store_true", help="Use the sample corpus")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("index", help="Build vector and BM25 indexes")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("smoke", help="Ingest and index the sample corpus")
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("query", help="Ask a question or inspect retrieval")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--retrieve-only", action="store_true")
    p.add_argument("--mode", choices=["vector", "hybrid", "hybrid_rerank", "bm25"])
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("generate-qa", help="Create a synthetic QA set")
    p.add_argument("--heuristic", action="store_true", help="Do not call Groq")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_generate_qa)

    p = sub.add_parser("eval-retrieval", help="Compute recall@k and MRR")
    p.add_argument("--qa", default=None)
    p.add_argument("--mode", choices=["vector", "hybrid", "hybrid_rerank", "bm25"])
    p.set_defaults(func=cmd_eval_retrieval)

    p = sub.add_parser("ablate", help="Compare vector vs hybrid vs hybrid+reranker")
    p.add_argument("--qa", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("evaluate", help="Retrieval metrics plus optional LLM-as-judge")
    p.add_argument("--qa", default=None)
    p.add_argument("--heuristic-judge", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("serve", help="Run the FastAPI backend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("ui", help="Run the Streamlit UI")
    p.set_defaults(func=cmd_ui)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code = args.func(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    raise SystemExit(code)
