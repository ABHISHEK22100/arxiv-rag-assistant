"""FastAPI backend for the RAG assistant."""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from arxiv_rag.config import load_config
from arxiv_rag.generation.llm import MissingAPIKeyError
from arxiv_rag.pipeline import RAGPipeline

app = FastAPI(
    title="arXiv RAG Assistant",
    description="Question answering over indexed ML/AI papers with citations.",
    version="0.1.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int | None = Field(default=None, ge=1, le=20)
    retrieve_only: bool = False


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    config_path = os.environ.get("ARXIV_RAG_CONFIG", "configs/default.yaml")
    config = load_config(config_path)
    pipeline = RAGPipeline(config)
    pipeline.load()
    return pipeline


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict:
    try:
        pipeline = get_pipeline()
    except Exception as exc:  # index missing or unloadable
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "chunks": len(pipeline.retriever.chunks),
        "config": os.environ.get("ARXIV_RAG_CONFIG", "configs/default.yaml"),
        "retrieval": {
            "use_vector": pipeline.config.retrieval.use_vector,
            "use_bm25": pipeline.config.retrieval.use_bm25,
            "use_reranker": pipeline.config.retrieval.use_reranker,
        },
    }


@app.post("/query")
def query(request: QueryRequest) -> dict:
    try:
        pipeline = get_pipeline()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if request.retrieve_only:
        try:
            hits = pipeline.retrieve(request.question, top_k=request.top_k)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Retrieval failed: {exc}") from exc
        return {
            "question": request.question,
            "hits": [hit.to_dict() for hit in hits],
        }
    try:
        answer = pipeline.ask_or_retrieve(request.question, top_k=request.top_k)
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Query failed: {exc}") from exc
    return answer.to_dict()
