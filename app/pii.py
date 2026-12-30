"""PII detection and masking module.

Masks sensitive personal and credential entities before storage, indexing,
logging, or LLM calls. Supports global and India/SEBI identifiers (PAN, Aadhaar,
IFSC) alongside emails, phone numbers, SSNs, credit cards, API keys, IPv4, and
labeled contact names.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field


class PIIMaskingReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    masking_applied: bool = False
    total_redactions: int = 0
    entity_counts: dict[str, int] = Field(default_factory=dict)
    redacted_tokens: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _Rule:
    entity_type: str
    pattern: re.Pattern[str]
    group: int = 0
    validator: str | None = None


_RULES: tuple[_Rule, ...] = (
    # Credentials & secrets first (highest priority)
    _Rule(
        "API_KEY",
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,})\b"),
    ),
    _Rule(
        "BEARER_TOKEN",
        re.compile(r"(?i)\bBearer\s+([A-Za-z0-9._\-]{20,})"),
        group=1,
    ),
    # Email
    _Rule(
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ),
    # US SSN
    _Rule(
        "SSN",
        re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    ),
    # Indian PAN (e.g., ABCDE1234F)
    _Rule(
        "PAN",
        re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    ),
    # Indian Aadhaar (12 digits formatted as 4-4-4)
    _Rule(
        "AADHAAR",
        re.compile(r"\b[2-9]\d{3}[\s\-]\d{4}[\s\-]\d{4}\b"),
    ),
    # Credit cards (Luhn validated)
    _Rule(
        "CREDIT_CARD",
        re.compile(r"\b(?:\d[ \-]*?){13,16}\b"),
        validator="luhn",
    ),
    # International / Indian / US phone numbers
    _Rule(
        "PHONE",
        re.compile(
            r"(?<!\w)(?:\+\d{1,3}[\s\-]?)?(?:\(\d{2,4}\)[\s\-]?)?\d{3,5}[\s\-]\d{3,5}[\s\-]?\d{0,4}(?!\w)"
        ),
        validator="phone",
    ),
    # IPv4 addresses
    _Rule(
        "IP_ADDRESS",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ),
    # Labeled contact / signatory names
    _Rule(
        "PERSON_NAME",
        re.compile(
            r"(?i)(?:contact\s*person|compliance\s*officer|prepared\s*by|approved\s*by|"
            r"authorized\s*signatory|chief\s*sustainability\s*officer|signed\s*by|attn)"
            r"\s*[:\-]\s*([A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+)"
        ),
        group=1,
    ),
)


def _luhn_ok(raw: str) -> bool:
    digits = [int(ch) for ch in raw if ch.isdigit()]
    if not (13 <= len(digits) <= 16):
        return False
    checksum = 0
    reverse = digits[::-1]
    for idx, d in enumerate(reverse):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


def _phone_ok(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    # Reject short numbers, years like 2024-2025, or ISO dates (8 digits starting with 19/20)
    if len(digits) < 10 or len(digits) > 13:
        return False
    if re.fullmatch(r"(?:19|20)\d{2}-\d{2}-\d{2}", raw.strip()):
        return False
    return True


def _stable_token(entity_type: str, value: str) -> str:
    digest = hashlib.sha256(f"{entity_type}:{value.strip().casefold()}".encode("utf-8")).hexdigest()[:6]
    return f"[{entity_type}_{digest}]"


@dataclass
class MaskResult:
    masked_text: str
    report: PIIMaskingReport = field(default_factory=PIIMaskingReport)


def mask_pii(text: str, *, enabled: bool = True) -> MaskResult:
    """Mask PII in text using deterministic hash-tagged placeholders.

    Never stores or exposes raw PII values in the returned report.
    """
    if not enabled or not text:
        return MaskResult(masked_text=text, report=PIIMaskingReport(masking_applied=False))

    masked = text
    entity_counts: dict[str, int] = {}
    redacted_tokens: list[str] = []

    for rule in _RULES:
        def _replace(match: re.Match[str], _rule: _Rule = rule) -> str:
            target = match.group(_rule.group)
            # Avoid double-masking already redacted placeholders
            if target.startswith("[") and target.endswith("]"):
                return match.group(0)
            if _rule.validator == "luhn" and not _luhn_ok(target):
                return match.group(0)
            if _rule.validator == "phone" and not _phone_ok(target):
                return match.group(0)

            token = _stable_token(_rule.entity_type, target)
            entity_counts[_rule.entity_type] = entity_counts.get(_rule.entity_type, 0) + 1
            if token not in redacted_tokens:
                redacted_tokens.append(token)

            if _rule.group == 0:
                return token
            start, end = match.span(_rule.group)
            full_start = match.start(0)
            rel_start = start - full_start
            rel_end = end - full_start
            full = match.group(0)
            return f"{full[:rel_start]}{token}{full[rel_end:]}"

        masked = rule.pattern.sub(_replace, masked)

    total = sum(entity_counts.values())
    return MaskResult(
        masked_text=masked,
        report=PIIMaskingReport(
            masking_applied=True,
            total_redactions=total,
            entity_counts=entity_counts,
            redacted_tokens=redacted_tokens,
        ),
    )


def merge_pii_reports(reports: list[PIIMaskingReport]) -> PIIMaskingReport:
    """Aggregate multiple PIIMaskingReport instances without leaking raw values."""
    counts: dict[str, int] = {}
    tokens: list[str] = []
    applied = any(r.masking_applied for r in reports)
    for report in reports:
        for key, value in report.entity_counts.items():
            counts[key] = counts.get(key, 0) + value
        for tok in report.redacted_tokens:
            if tok not in tokens:
                tokens.append(tok)
    return PIIMaskingReport(
        masking_applied=applied,
        total_redactions=sum(counts.values()),
        entity_counts=counts,
        redacted_tokens=tokens,
    )
