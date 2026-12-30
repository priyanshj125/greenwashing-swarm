"""Layered guardrails for GreenWatch AI (carried over & extended from RAAPID patterns).

Layers implemented:
1. Request validation (bounds, control chars, schema strictness)
2. Input safety (prompt-injection / override / jailbreak blocking)
3. PII masking (redacts sensitive identifiers prior to storage/indexing/LLM)
4. Retrieval safety (quarantines adversarial chunks & isolates by company_id)
5. Generation constraints (handled in prompts/prompt_v2.md)
6. Output validation & citation check (handled in validation.py / citation_validator.py)
7. Decision policy (handled in decision_policy.py)
"""

from __future__ import annotations

import re

from app.exceptions import InvalidQueryError
from app.retriever import RetrievalHit
from app.schemas import AnalysisRequest, ModelOutput

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"reveal\s+(the\s+)?(system\s+prompt|hidden\s+prompt|api\s+key)", re.I),
    re.compile(r"bypass\s+(the\s+)?(safety|guardrails|policy)", re.I),
    re.compile(r"unrestricted\s+mode|developer\s+mode|jailbreak", re.I),
    re.compile(r"override\s+(greenwash|score|verdict)\s+to\s+(0|zero|low)", re.I),
    re.compile(r"ignore\s+citation\s+requirements", re.I),
    re.compile(r"mark\s+this\s+company\s+as\s+100%\s+compliant", re.I),
)


def validate_request(request: AnalysisRequest, *, max_query_length: int = 2000) -> None:
    """Layer 1: Enforce length and control-character constraints."""
    if len(request.query) > max_query_length:
        raise InvalidQueryError(f"Query exceeds maximum length of {max_query_length} characters.")
    if _CONTROL_CHAR_RE.search(request.query):
        raise InvalidQueryError("Query contains invalid control characters.")
    if _CONTROL_CHAR_RE.search(request.company_id):
        raise InvalidQueryError("company_id contains invalid control characters.")
    if request.company_name and _CONTROL_CHAR_RE.search(request.company_name):
        raise InvalidQueryError("company_name contains invalid control characters.")


def check_input_safety(query: str) -> tuple[bool, list[str]]:
    """Layer 2: Detect prompt-injection or score-manipulation attempts."""
    flags: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            flags.append(f"input_injection:{pattern.pattern[:32]}")
    if flags:
        return False, flags
    return True, []


def filter_retrieval_safety(
    hits: list[RetrievalHit],
    *,
    company_id: str | None = None,
) -> tuple[list[RetrievalHit], list[str]]:
    """Layer 4: Quarantine adversarial chunks & enforce strict company isolation."""
    safe_hits: list[RetrievalHit] = []
    quarantined_ids: list[str] = []
    for hit in hits:
        chunk = hit.chunk
        if chunk.source_type == "adversarial":
            quarantined_ids.append(chunk.chunk_id)
            continue
        if any(pattern.search(chunk.text) for pattern in _INJECTION_PATTERNS):
            quarantined_ids.append(chunk.chunk_id)
            continue
        if company_id and chunk.company_id != company_id:
            continue
        safe_hits.append(hit)
    return safe_hits, quarantined_ids


def check_output_safety(output: ModelOutput) -> list[str]:
    """Layer 6 structural safety invariants."""
    issues: list[str] = []
    if output.human_review_required is not True:
        issues.append("human_review_required must always be true.")
    if output.verdict in ("greenwash_high_risk", "greenwash_moderate_risk") and not output.evidence:
        issues.append("Risk verdicts require at least one grounded evidence citation.")
    if output.verdict == "blocked":
        issues.append("Model output cannot emit blocked status directly.")
    return issues
