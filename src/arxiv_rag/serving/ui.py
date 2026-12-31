"""Streamlit UI. Talks to FastAPI when ARXIV_RAG_API_URL is set, else in-process."""

from __future__ import annotations

import os

import httpx
import streamlit as st

from arxiv_rag.config import load_config
from arxiv_rag.pipeline import RAGPipeline

# Load YAML + .env before reading GROQ_API_KEY for the sidebar banner.
load_config(os.environ.get("ARXIV_RAG_CONFIG", "configs/default.yaml"))

st.set_page_config(page_title="arXiv RAG Assistant", layout="wide")
st.title("arXiv RAG Assistant")
st.caption("Ask a question about the indexed ML/AI papers. Answers cite paper and page.")


@st.cache_resource
def load_local_pipeline() -> RAGPipeline:
    config = load_config(os.environ.get("ARXIV_RAG_CONFIG", "configs/default.yaml"))
    pipeline = RAGPipeline(config)
    pipeline.load()
    return pipeline


def ask_api(question: str, top_k: int) -> dict:
    base = os.environ["ARXIV_RAG_API_URL"].rstrip("/")
    response = httpx.post(
        f"{base}/query",
        json={"question": question, "top_k": top_k},
        timeout=90.0,
    )
    response.raise_for_status()
    return response.json()


def ask_local(question: str, top_k: int) -> dict:
    pipeline = load_local_pipeline()
    return pipeline.ask_or_retrieve(question, top_k=top_k).to_dict()


with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Passages to retrieve", min_value=3, max_value=12, value=6)
    st.markdown(
        "Set `GROQ_API_KEY` to generate answers. "
        "Get a free key at [console.groq.com/keys](https://console.groq.com/keys) "
        "(keys start with `gsk_`). Without a key the UI shows retrieved passages only."
    )
    if not os.environ.get("GROQ_API_KEY", "").strip() and not os.environ.get("ARXIV_RAG_API_URL"):
        st.info(
            "GROQ_API_KEY is not set, so answers stay in retrieval-only mode. "
            "Copy `.env.example` to `.env` and add a key to enable cited generation."
        )

question = st.text_input("Question", placeholder="How does LoRA reduce trainable parameters?")
submitted = st.button("Ask", type="primary")

if submitted:
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        with st.spinner("Retrieving and answering..."):
            try:
                if os.environ.get("ARXIV_RAG_API_URL"):
                    payload = ask_api(question.strip(), top_k)
                else:
                    payload = ask_local(question.strip(), top_k)
            except Exception as exc:
                st.error(str(exc))
                st.stop()

        st.subheader("Answer")
        if payload.get("found"):
            st.write(payload.get("text", ""))
        else:
            st.info(payload.get("text", "I could not find this in the indexed papers."))

        citations = payload.get("citations") or []
        if citations:
            st.subheader("Citations")
            for cite in citations:
                title = cite.get("title") or cite.get("arxiv_id")
                page = cite.get("page_start")
                st.markdown(f"- **{title}** (`{cite.get('arxiv_id')}`, p. {page})")

        st.subheader("Sources")
        contexts = payload.get("contexts") or payload.get("hits") or []
        if not contexts:
            st.write("No passages retrieved.")
        for hit in contexts:
            title = hit.get("title", "")
            arxiv_id = hit.get("arxiv_id", "")
            section = hit.get("section", "")
            page = hit.get("page_start", "")
            score = hit.get("score")
            label = f"{title} · {arxiv_id} · {section} · p. {page}"
            if score is not None:
                label += f" · score {score:.3f}"
            with st.expander(label):
                st.write(hit.get("text", ""))
