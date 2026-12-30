"""Code gate between the evidence judge and the scorer.

Stance, relevance, source tier, and severity are taken only from the judge's
JSON. Search queries, tool names, domains, and keywords such as "penalty" never
set those fields. The gate then checks the judge against the fetched document.
"""

from __future__ import annotations

import json
import logging
from datetime import date
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from app.logging_config import get_logger

logger = get_logger("greenwatch.evidence_gate")

_JUDGE_KEYS = (
    "stance",
    "relevance",
    "quote",
    "source_type",
    "respondent",
    "subject",
    "decided",
    "published_date",
    "cluster_id",
)
_SOURCE_TYPES = {"regulator", "verified", "news", "company", "social"}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_WS_RE = re.compile(r"\s+")

# Display names only. The host never assigns the evidence tier.
_AUTHORITIES: tuple[tuple[str, str], ...] = (
    ("sebi.gov.in", "Securities and Exchange Board of India"),
    ("nseindia.com", "National Stock Exchange of India"),
    ("bseindia.com", "BSE Limited"),
    ("sec.gov", "U.S. Securities and Exchange Commission"),
    ("epa.gov", "U.S. Environmental Protection Agency"),
    ("cpcb.nic.in", "Central Pollution Control Board"),
    ("moef.gov.in", "Ministry of Environment, Forest and Climate Change"),
    ("gov.uk", "GOV.UK"),
    ("ec.europa.eu", "European Commission"),
)

_MARKET_WORDS: tuple[tuple[str, str], ...] = (
    ("india", "IN"),
    ("united states", "US"),
    ("u.s.", "US"),
    ("europe", "EU"),
    ("united kingdom", "UK"),
    ("uk", "UK"),
)


@dataclass
class CompanyFootprint:
    listings: list[str]
    operations: list[str]
    aliases: list[str]


@dataclass
class GatedJudgment:
    stance: int
    relevance: float
    quote: str
    source_type: str
    respondent: str | None
    subject: str
    decided: bool
    published_date: str | None
    cluster_id: str
    accepted: bool
    reason: str


@dataclass
class ScreenResult:
    """One searched document after fetch, jurisdiction check, and the code gate."""

    source_status: str
    high: bool
    judged: bool
    reason: str
    evidence: dict[str, Any] | None
    authority_name: str = ""
    quote: str = ""
    url: str = ""
    published_date: str | None = None
    regulator_applicable: bool = False
    rejection_reason: str = ""
    gated: GatedJudgment | None = None
    details: dict[str, Any] = field(default_factory=dict)


def normalize_text(value: str) -> str:
    """Case-fold and collapse whitespace so a quote can be checked against the fetch."""
    return _WS_RE.sub(" ", (value or "")).casefold().strip()


def quote_in_text(quote: str, fetched_text: str) -> bool:
    needle = normalize_text(quote)
    return bool(needle) and needle in normalize_text(fetched_text)


def _loose(value: str) -> str:
    text = (value or "").casefold().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return _WS_RE.sub(" ", text).strip()


def appears_in_text(needle: str, fetched_text: str) -> bool:
    token = _loose(needle)
    if len(token) < 3:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", _loose(fetched_text)) is not None


def respondent_matches(respondent: str | None, aliases: list[str]) -> bool:
    if not respondent:
        return False
    folded = _loose(respondent)
    if not folded:
        return False
    for alias in aliases:
        token = _loose(alias)
        if len(token) < 3:
            continue
        if token == folded:
            return True
    return False


def authority_name_for(url: str, *, fallback: str = "") -> str:
    """Name the agency that published the page. Never the search tool."""
    host = urlparse(url or "").netloc.casefold()
    if host.startswith("www."):
        host = host[4:]
    for domain, name in _AUTHORITIES:
        if host == domain or host.endswith("." + domain):
            return name
    cleaned = (fallback or "").strip()
    if cleaned and "tavily" not in cleaned.casefold():
        return cleaned
    return host or "Source"


def applicable_regulators(listings: list[str], operations: list[str]) -> dict[str, str]:
    """Regulators that can apply where the company is listed and where it operates.

    Every other regulator is `na` and is left out of coverage.
    """
    listed = {item.strip().upper() for item in listings if item and item.strip()}
    operates = {item.strip().upper() for item in operations if item and item.strip()}
    markets = listed | operates

    def mark(ok: bool) -> str:
        return "applicable" if ok else "na"

    return {
        "sebi": mark("IN" in listed),
        "sec": mark("US" in listed),
        "epa": mark("US" in operates),
        "cpcb": mark("IN" in operates),
        "moefcc": mark("IN" in operates),
        "eu": mark("EU" in markets),
        "uk": mark("UK" in markets),
    }


def channel_applicability(listings: list[str], operations: list[str]) -> dict[str, str]:
    """Map fine-grained regulators onto the sebi / sec / govt fetch channels."""
    regs = applicable_regulators(listings, operations)
    govt_ok = any(regs[key] == "applicable" for key in ("epa", "cpcb", "moefcc", "eu", "uk"))
    return {
        "sebi": regs["sebi"],
        "sec": regs["sec"],
        "govt": "applicable" if govt_ok else "na",
    }


def _infer_markets(region: str) -> list[str]:
    folded = (region or "").casefold()
    found: list[str] = []
    for word, code in _MARKET_WORDS:
        if word in folded and code not in found:
            found.append(code)
    return found


def _expand_aliases(company_name: str, extra: list[str]) -> list[str]:
    aliases: list[str] = []
    suffix = re.compile(
        r"\s+(ltd|limited|inc|incorporated|corp|corporation|plc|holdings)\.?$",
        re.I,
    )
    for raw in [company_name, *extra]:
        name = (raw or "").strip()
        if not name:
            continue
        if name not in aliases:
            aliases.append(name)
        stripped = suffix.sub("", name).strip(" ,")
        if stripped and stripped not in aliases:
            aliases.append(stripped)
    return aliases


def footprint_from_company(company: Any, company_name: str) -> CompanyFootprint:
    listings = list(getattr(company, "listings", None) or [])
    operations = list(getattr(company, "operations", None) or [])
    aliases = list(getattr(company, "aliases", None) or [])
    if _loose(company_name) in {"amazon", "amazon com inc", "amazon com"}:
        if not listings and not operations:
            listings, operations = ["US"], ["US", "IN", "EU", "UK"]
        aliases.extend(["Amazon", "Amazon.com, Inc.", "Amazon.com"])
    return CompanyFootprint(
        listings=listings,
        operations=operations,
        aliases=_expand_aliases(company_name, aliases),
    )


def parse_judge_output(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    """Accept only the judge object. Anything else rejects the item."""
    text = (raw or "").strip()
    if not text:
        return None, "invalid JSON: empty judge output"
    try:
        def unique_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key")
                result[key] = value
            return result
        parsed = json.loads(text, object_pairs_hook=unique_pairs)
    except (ValueError, TypeError):
        return None, "invalid JSON: judge output is not JSON"
    if not isinstance(parsed, dict):
        return None, "invalid JSON: judge output must be an object"
    if set(parsed.keys()) != set(_JUDGE_KEYS):
        return None, "invalid JSON: judge output keys do not match the required schema"

    stance = parsed["stance"]
    if type(stance) is not int or stance not in (-1, 0, 1):
        return None, "invalid JSON: stance must be -1, 0, or 1"
    relevance = parsed["relevance"]
    if isinstance(relevance, bool) or not isinstance(relevance, (int, float)):
        return None, "invalid JSON: relevance must be a number from 0 to 1"
    if not 0.0 <= float(relevance) <= 1.0:
        return None, "invalid JSON: relevance must be a number from 0 to 1"
    if not isinstance(parsed["quote"], str):
        return None, "invalid JSON: quote must be a string"
    if not isinstance(parsed["source_type"], str) or parsed["source_type"] not in _SOURCE_TYPES:
        return None, "invalid JSON: source_type is not an allowed tier"
    respondent = parsed["respondent"]
    if respondent is not None and not isinstance(respondent, str):
        return None, "invalid JSON: respondent must be a string or null"
    if parsed["subject"] not in ("environmental", "other"):
        return None, "invalid JSON: subject must be environmental or other"
    if type(parsed["decided"]) is not bool:
        return None, "invalid JSON: decided must be a boolean"
    published = parsed["published_date"]
    if published is not None and (not isinstance(published, str) or not _DATE_RE.match(published)):
        return None, "invalid JSON: published_date must be YYYY-MM-DD or null"
    if published is not None:
        try:
            date.fromisoformat(published)
        except ValueError:
            return None, "invalid JSON: invalid published_date"
    cluster = parsed["cluster_id"]
    if not isinstance(cluster, str) or not cluster.strip():
        return None, "invalid JSON: cluster_id must be a non-empty string"
    return parsed, None


def _reject(parsed: dict[str, Any] | None, reason: str) -> GatedJudgment:
    logger.info("evidence item rejected: %s", reason, extra={"details": {"reason": reason}})
    return GatedJudgment(
        stance=0,
        relevance=0.0,
        quote=str((parsed or {}).get("quote") or ""),
        source_type="news",
        respondent=(parsed or {}).get("respondent") if parsed else None,
        subject=str((parsed or {}).get("subject") or "other"),
        decided=False,
        published_date=None,
        cluster_id=str((parsed or {}).get("cluster_id") or "rejected"),
        accepted=False,
        reason=reason,
    )


def gate_judgment(
    parsed: dict[str, Any],
    fetched_text: str,
    aliases: list[str],
) -> GatedJudgment:
    """Apply the document checks. Rejected items cannot move the score."""
    if not quote_in_text(str(parsed["quote"]), fetched_text):
        return _reject(parsed, "quote does not appear in the fetched document")

    source_type = str(parsed["source_type"])
    decided = bool(parsed["decided"])
    stance = int(parsed["stance"])
    relevance = float(parsed["relevance"])
    respondent = parsed["respondent"]
    subject = str(parsed["subject"])
    reason = "accepted"

    if source_type == "regulator":
        if not respondent or not appears_in_text(str(respondent), fetched_text):
            return _reject(parsed, "regulator respondent does not appear in the fetched document")
        if not respondent_matches(str(respondent), aliases):
            return _reject(parsed, "regulator respondent does not match the company")
        if subject != "environmental":
            return _reject(parsed, "regulator matter is not environmental")
        if not decided:
            source_type = "news"
            reason = "undecided regulator matter recorded as news"
    elif stance != 0 and respondent:
        if not appears_in_text(str(respondent), fetched_text) or not respondent_matches(str(respondent), aliases):
            return _reject(parsed, "respondent does not match the company")

    return GatedJudgment(
        stance=stance,
        relevance=relevance,
        quote=str(parsed["quote"]),
        source_type=source_type,
        respondent=respondent if isinstance(respondent, str) else None,
        subject=subject,
        decided=decided and source_type == "regulator",
        published_date=parsed["published_date"],
        cluster_id=str(parsed["cluster_id"]),
        accepted=True,
        reason=reason,
    )


def triggers_high(gated: GatedJudgment, materiality: int) -> bool:
    """HIGH override: gated, decided, environmental regulator finding on an m=3 claim."""
    return (
        gated.accepted
        and gated.source_type == "regulator"
        and gated.decided
        and gated.subject == "environmental"
        and gated.stance < 0
        and gated.relevance >= 0.7
        and materiality == 3
    )


def judgment_from_raw(
    raw: str,
    fetched_text: str,
    aliases: list[str],
) -> GatedJudgment:
    parsed, error = parse_judge_output(raw)
    if parsed is None:
        return _reject(None, error or "invalid JSON")
    return gate_judgment(parsed, fetched_text, aliases)


def screen_enforcement(
    *,
    listings: list[str],
    operations: list[str],
    aliases: list[str],
    regulator: str,
    fetched_text: str | None,
    fetch_error: str | None,
    judge_output: str | None,
    materiality: int,
    url: str = "",
    snippet: str = "",
) -> ScreenResult:
    """Fetch status, jurisdiction, and the judge gate for one searched order.

    `snippet` is accepted so callers can pass the search blurb through, and it
    is never read. A failed fetch does not fall back to that blurb.
    """
    del snippet  # snippets are not evidence
    regs = applicable_regulators(listings, operations)
    applicable = regs.get(regulator, "na") == "applicable"
    authority = authority_name_for(url)

    if fetch_error or not (fetched_text and fetched_text.strip()):
        reason = fetch_error or "full document fetch failed"
        logger.info(
            "source fetch failed: %s",
            reason,
            extra={"details": {"reason": reason, "url": url, "regulator": regulator}},
        )
        return ScreenResult(
            source_status="failed",
            high=False,
            judged=False,
            reason=reason,
            evidence=None,
            authority_name=authority,
            url=url,
            regulator_applicable=applicable,
        )

    gated = judgment_from_raw(judge_output or "", fetched_text, aliases)
    if not applicable:
        return ScreenResult(
            source_status="na",
            high=False,
            judged=True,
            reason="regulator not applicable",
            evidence=None,
            authority_name=authority,
            quote=gated.quote,
            url=url,
            published_date=gated.published_date,
            regulator_applicable=False,
            rejection_reason=gated.reason if not gated.accepted else "",
            gated=gated,
        )

    evidence = {
        "source_type": gated.source_type if gated.accepted else "news",
        "stance": gated.stance,
        "relevance": gated.relevance,
        "age_years": max(0, (date.today() - date.fromisoformat(gated.published_date)).days) / 365.25 if gated.published_date else 3.0,
        "cluster_id": gated.cluster_id,
        "gated": gated.accepted, "decided": gated.decided, "subject": gated.subject,
    }
    return ScreenResult(
        source_status="ok",
        high=triggers_high(gated, materiality),
        judged=True,
        reason=gated.reason,
        evidence=evidence,
        authority_name=authority,
        quote=gated.quote,
        url=url,
        published_date=gated.published_date,
        regulator_applicable=True,
        rejection_reason="" if gated.accepted else gated.reason,
        gated=gated,
    )


def document_body(text: str) -> str:
    """Drop the pipeline metadata header so a stamped company name is not evidence."""
    lines = (text or "").splitlines()
    if lines and re.match(r"^\[.*\]$", lines[0].strip()):
        return "\n".join(lines[1:]).strip()
    return (text or "").strip()


def configure_gate_logging(level: int = logging.INFO) -> None:
    logger.setLevel(level)
