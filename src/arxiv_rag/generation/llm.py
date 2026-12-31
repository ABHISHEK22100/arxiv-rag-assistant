"""LLM clients. Groq is the production provider; MockLLM keeps tests offline."""

from __future__ import annotations

import os
from typing import Protocol

import httpx

from arxiv_rag.config import GenerationConfig

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class MissingAPIKeyError(RuntimeError):
    """Raised when Groq is requested but GROQ_API_KEY is not set."""


class LLMClient(Protocol):
    model: str

    def complete(
        self, messages: list[dict[str, str]], temperature: float, max_tokens: int
    ) -> str: ...


class GroqClient:
    """Minimal Groq chat client. The API key is read from the environment only."""

    def __init__(self, config: GenerationConfig, api_key: str | None = None) -> None:
        self.config = config
        self.model = config.model
        raw_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        self.api_key = (raw_key or "").strip()
        if not self.api_key:
            raise MissingAPIKeyError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add a free key from "
                "https://console.groq.com/keys (keys start with gsk_)."
            )

    def complete(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            response = client.post(GROQ_CHAT_URL, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
        return data["choices"][0]["message"]["content"]


class MockLLM:
    """Deterministic stand-in used by tests and by smoke runs without a key.

    If the question shares tokens with the context, it returns a short extractive
    answer plus a citation. Otherwise it returns the configured not-found string.
    """

    def __init__(self, not_found_message: str) -> None:
        self.model = "mock"
        self.not_found_message = not_found_message

    def complete(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        if "CONTEXT:" not in user:
            return self.not_found_message
        context = user.split("CONTEXT:", 1)[1]
        question = ""
        if "QUESTION:" in user:
            question = user.split("QUESTION:", 1)[1].split("CONTEXT:", 1)[0]
        q_tokens = {t for t in question.lower().split() if len(t) > 3}
        c_tokens = set(context.lower().split())
        if q_tokens and len(q_tokens & c_tokens) == 0:
            return self.not_found_message
        # Pull the first citation marker we stuffed into the prompt, if present.
        citation = ""
        for line in context.splitlines():
            if line.startswith("[") and "]" in line:
                citation = line.split("]", 1)[0] + "]"
                break
        snippet = " ".join(context.split()[:40])
        if citation:
            return f"{snippet} {citation}"
        return snippet or self.not_found_message


def build_llm(config: GenerationConfig) -> LLMClient:
    if config.provider == "mock":
        return MockLLM(config.not_found_message)
    if config.provider == "groq":
        return GroqClient(config)
    raise ValueError(f"Unknown generation provider: {config.provider}")
