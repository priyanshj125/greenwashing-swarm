"""Controlled domain exceptions for GreenWatch AI."""

from __future__ import annotations


class AppError(Exception):
    category: str = "internal_error"

    def __init__(self, message: str, *, category: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if category:
            self.category = category


class InvalidQueryError(AppError):
    category = "invalid_query"


class EmbeddingError(AppError):
    category = "embedding_failure"


class RetrievalError(AppError):
    category = "retrieval_failure"


class GraphStoreError(AppError):
    category = "graph_failure"


class ScrapingError(AppError):
    category = "scraping_failure"


class OCRError(AppError):
    category = "ocr_failure"


class LLMTimeoutError(AppError):
    category = "llm_timeout"


class LLMRateLimitError(AppError):
    category = "llm_rate_limit"


class LLMAPIError(AppError):
    category = "llm_api_error"


class OutputValidationError(AppError):
    category = "output_validation"
