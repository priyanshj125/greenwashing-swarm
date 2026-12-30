"""Deterministic Layer 7 decision policy matching ordered GWI verdict rules.

Ordered rules:
1. Adverse decided regulator finding on m=3 claim -> greenwash_high_risk (GWI >= 70)
2. coverage < 0.5 or confidence < 0.4 -> insufficient_evidence
3. GWI > 60 -> greenwash_high_risk
4. GWI > 30 -> greenwash_moderate_risk
5. Else -> greenwash_low_risk
"""

from __future__ import annotations

from app.schemas import Confidence, GreenwashIndex, ModelOutput, VerdictStatus


def decide_verdict(
    index: GreenwashIndex,
    *,
    num_chunks: int,
    num_contradictions: int = 0,
    has_regulatory_source: bool = True,
) -> VerdictStatus:
    if num_chunks == 0:
        return "insufficient_evidence"
    if index.adverse_regulator_override:
        return "greenwash_high_risk"
    if index.risk_band == "unknown" or index.coverage < 0.5 or index.confidence_score < 0.4:
        return "insufficient_evidence"
    if index.score > 60.0:
        return "greenwash_high_risk"
    if index.score > 30.0:
        return "greenwash_moderate_risk"
    if not has_regulatory_source:
        return "insufficient_evidence"
    return "greenwash_low_risk"


def decide_confidence(
    index: GreenwashIndex,
    *,
    citation_status: str,
    num_sources: int,
) -> Confidence:
    if citation_status == "failed" or num_sources == 0 or index.confidence_score < 0.4:
        return "low"
    if citation_status == "passed" and index.confidence_score >= 0.7:
        return "high"
    return "moderate"


def enforce_decision_policy(
    output: ModelOutput,
    index: GreenwashIndex,
    *,
    num_chunks: int,
    num_contradictions: int,
    num_sources: int,
    has_regulatory_source: bool,
    citation_status: str,
) -> ModelOutput:
    verdict = decide_verdict(
        index,
        num_chunks=num_chunks,
        num_contradictions=num_contradictions,
        has_regulatory_source=has_regulatory_source,
    )
    confidence = decide_confidence(
        index,
        citation_status=citation_status,
        num_sources=num_sources,
    )
    return output.model_copy(
        update={
            "verdict": verdict,
            "confidence": confidence,
            "human_review_required": True,
        }
    )
