"""Text normalization, tokenization, and lightweight slug helpers."""

from __future__ import annotations

import re

_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9%.-]*")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "to", "in", "for", "on", "with", "at", "by", "from", "as",
        "and", "or", "but", "if", "then", "than", "that", "this", "these",
        "those", "it", "its", "their", "our", "we", "they", "has", "have",
        "had", "do", "does", "did", "can", "could", "will", "would", "should",
        "may", "might", "not", "no", "about", "into", "over", "after", "before",
    }
)


def normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.casefold())
    if remove_stopwords:
        return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]
    return [t for t in tokens if len(t) > 1]


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(round(len(text.split()) * 1.3)))


def slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().casefold()).strip("-")
    return cleaned or "unknown"
