"""Token counting for chunk size limits.

We use tiktoken's cl100k_base as a stable, model-agnostic length estimate.
It will not match BGE WordPiece counts exactly, but it keeps 300-800 token
chunks in the range the generation prompt expects and is deterministic.
"""

from __future__ import annotations

from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_encoder().encode(text))


def tokenize(text: str) -> list[str]:
    """Whitespace/punctuation tokenizer used by BM25 and the hashing embedder."""
    tokens: list[str] = []
    current: list[str] = []
    for char in text.lower():
        if char.isalnum():
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens
