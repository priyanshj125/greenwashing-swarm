"""System Prompt 1 compliant ESG claim extractor with 5-item vagueness checklist.

Extracts environmental claims with:
- `claim_type`: emissions | energy | water | waste | product | biodiversity | general
- `materiality`: 3 (emissions/net zero), 2 (product/operations/energy/water/waste), 1 (general)
- `present`: {number, baseline, target_year, scope, verification}
- `missing_items`: count of False entries in `present` (0–5)
- `search_queries`: 3 neutral queries including at least one contrary-evidence query
"""

from __future__ import annotations

import hashlib
import re

from app.schemas import ChunkRecord, ClaimType, ESGClaim

_CATEGORY_KEYWORDS: list[tuple[str, ClaimType, int, tuple[str, ...]]] = [
    ("net_zero_carbon", "emissions", 3, ("net zero", "net-zero", "carbon neutral", "carbon-neutral", "zero carbon", "decarboniz", "emissions", "scope 1", "scope 2")),
    ("renewable_energy", "energy", 2, ("100% renewable", "renewable energy", "solar", "wind power", "clean energy", "green power", "fossil")),
    ("circular_packaging", "product", 2, ("100% recyclable", "biodegradable", "plastic-free", "zero waste", "circular", "compostable", "packaging")),
    ("water_stewardship", "water", 2, ("water positive", "water neutral", "wastewater", "effluent", "groundwater", "water usage")),
    ("green_finance", "general", 1, ("green bond", "sustainability-linked", "esg fund", "sustainable investment")),
    ("supply_chain_scope3", "emissions", 3, ("scope 3", "supply chain", "value chain", "ethical sourcing")),
    ("biodiversity", "biodiversity", 2, ("deforestation-free", "biodiversity", "reforestation", "habitat", "nature-positive")),
]

_VAGUE_BUZZWORDS: tuple[str, ...] = (
    "eco-friendly", "greenest", "planet-positive", "earth-friendly", "sustainable future",
    "cleanest", "nature-positive", "climate champion", "100% green", "zero impact",
    "responsible leader", "world-leading sustainability", "carbon-free future", "guilt-free",
)

_QUANT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%(?!\w)|(?:percent|tco2e?|mtco2e?|mw|gw|million|billion|tons?|tonnes?|kl|mwh|gwh)\b)", re.I)
_BASELINE_RE = re.compile(r"\b(baseline|versus\s+(?:19|20)\d{2}|vs\.?\s+(?:19|20)\d{2}|compared to\s+(?:19|20)\d{2}|against\s+(?:the\s+)?(?:19|20)\d{2})\b", re.I)
_YEAR_RE = re.compile(r"\b20[2-5]\d\b")
_SCOPE_RE = re.compile(r"\b(scope\s*[123]|gross generation|manufacturing sites|processing facilities|operational electricity|supply chain|value chain|packaging volume|across operations|fy\s*20\d{2})\b", re.I)
_VERIFY_RE = re.compile(r"\b(audited by|assured by|iso\s*14064|sbti|science based targets|limited assurance|reasonable assurance|independent audit|third-party verified|independently audited)\b", re.I)
_PERIOD_RE = re.compile(r"\b(FY\s*20\d{2}(?:-\d{2})?|20[2-5]\d)\b", re.I)
_ASSERTION_RE = re.compile(r"\b(?:is|are|was|were|has|have|had|will|can|aims?|targets?|plans?|commits?|committed|reduce[ds]?|reduc(?:ing|tion)|increas(?:e[ds]?|ing)|achiev(?:e[ds]?|ing)|deliver(?:s|ed)?|operate[sd]?|disclos(?:e[ds]?|ing)|report(?:s|ed)?|return(?:s|ed)?|reach(?:es|ed)?|account(?:s|ed)?|match(?:es|ed)?|stand[sz]?|stood|contribut(?:e[ds]?|ing)|declin(?:e[ds]?|ing)|measure[ds]?|pass(?:es|ed)?|run|relies|exceeded|issued|continue[ds]?|noted|cover(?:s|ed)?|made|set|use[ds]?|purchased|generated|invest(?:s|ed)?|recycled|saved|replenished)\b", re.I)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_claims(chunks: list[ChunkRecord]) -> list[ESGClaim]:
    """Extract structured ESG claims from safe retrieved chunks."""
    claims: list[ESGClaim] = []
    seen_hashes: set[str] = set()

    for chunk in chunks:
        if chunk.source_type == "adversarial":
            continue
        text=chunk.text
        if not chunk.synthetic:
            lines=text.splitlines()
            if lines and lines[0].startswith("["): lines=lines[1:]
            # PDF text often inserts line breaks inside sentences; rejoin wraps.
            text=" ".join(line.strip() for line in lines if line.strip() and not re.fullmatch(r"\d+",line.strip()))
        raw_sentences = _SENTENCE_SPLIT_RE.split(text)
        for sent in raw_sentences:
            s = sent.strip(" -•*\t")
            if len(s) < 28 or s.startswith("["):
                continue
            low = s.casefold()
            if not chunk.synthetic and (not _ASSERTION_RE.search(s) or not re.search(r"[.!?]$",s)):
                continue
            # Skip pure penalty lines (handled by contradiction/regulatory detector)
            if any(k in low for k in ("penalty", "fined", "show-cause", "notice of violation", "enforcement order")):
                continue

            cat_match = _detect_category(low)
            vague_found = [b for b in _VAGUE_BUZZWORDS if b in low]
            if not cat_match and not vague_found:
                continue
            if cat_match:
                category, claim_type, materiality = cat_match
            else:
                category, claim_type, materiality = "general_sustainability", "general", 1

            digest = hashlib.sha256(f"{chunk.document_id}:{low[:120]}".encode("utf-8")).hexdigest()[:8]
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            present = {
                "number": bool(_QUANT_RE.search(s)),
                "baseline": bool(_BASELINE_RE.search(s)),
                "target_year": bool(_YEAR_RE.search(s)),
                "scope": bool(_SCOPE_RE.search(s)),
                "verification": bool(_VERIFY_RE.search(s)),
            }
            missing_items = sum(1 for v in present.values() if not v)
            period_m = _PERIOD_RE.search(s)
            period = period_m.group(1) if period_m else None

            # Claims to verify come from the company's uploaded ESG report PDF, LinkedIn, or press/news
            is_marketing = chunk.source_type in ("uploaded_pdf", "linkedin", "news")

            status: str = "unverified"
            if vague_found and not present["number"]:
                status = "vague"

            queries = _build_search_queries(chunk.company_name, claim_type, period)

            claims.append(
                ESGClaim(
                    claim_id=f"CLM-{digest}",
                    category=category,
                    claim_type=claim_type,
                    materiality=materiality,  # type: ignore[arg-type]
                    page=chunk.page,
                    entity=chunk.company_name,
                    period=period,
                    statement=s,
                    source_type=chunk.source_type,
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    present=present,
                    missing_items=missing_items,
                    search_queries=queries,
                    has_quantified_metric=present["number"],
                    has_target_year=present["target_year"],
                    has_third_party_verification=present["verification"],
                    vague_terms=vague_found,
                    is_marketing_claim=is_marketing,
                    status=status,  # type: ignore[arg-type]
                )
            )
    return claims


def _detect_category(text_lower: str) -> tuple[str, ClaimType, int] | None:
    for cat, ctype, mat, keywords in _CATEGORY_KEYWORDS:
        if any(kw in text_lower for kw in keywords):
            return cat, ctype, mat
    return None


def _build_search_queries(entity: str, claim_type: str, period: str | None) -> list[str]:
    yr = f" {period}" if period else ""
    return [
        f'"{entity}" {claim_type} disclosure SEBI BRSR SEC{yr}',
        f'"{entity}" {claim_type} independent assurance ISO 14064 SBTi{yr}',
        f'"{entity}" {claim_type} violation penalty contradiction greenwashing{yr}',
    ]
