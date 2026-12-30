"""Deterministic Greenwashing Index (GWI) scoring engine.

Implements the exact evidence-weighted methodology:
- Evidence weight: `w = tier × relevance × 0.5^(age_years / 3)`
- Tiers: regulator 1.0 | verified 0.9 | news 0.7 | company 0.3 (contradiction only) | social 0.2 (max 1/claim/stance)
- Cluster deduplication: repeated copies of one `cluster_id` count once via `max(w)`
- Contradiction probability: `p = (C + 0.5) / (S + C + 1)`
- Vagueness: `V = missing_items / 5` over {number, baseline, target_year, scope, verification}
- Claim risk: `R = 100 × (0.7p + 0.3V)`
- Greenwashing Index: `GWI = Σ(m × R) / Σm` (m=3 emissions/net zero, m=2 product/ops, m=1 general)
- Coverage weights: regulator 0.35 | verified 0.30 | news 0.25 | social 0.10 (NA removed & rescaled)
- Confidence: `0.5 × coverage + 0.5 × strength`, where `strength = min(1, (S + C) / 2)`
- Ordered verdict rules:
  1. Adverse decided regulator finding (relevance >= 0.7) on m=3 -> High risk (GWI >= 70)
  2. coverage < 0.5 or confidence < 0.4 -> Insufficient evidence
  3. GWI > 60 -> High risk | GWI > 30 -> Moderate risk | else -> Low risk
"""

from __future__ import annotations

from typing import Any

from app.contradiction_detector import AuditResult
from app.schemas import CategoryStatus, ESGClaim, GreenwashFactorScore, GreenwashIndex, RiskBand

TIER: dict[str, float] = {
    "regulator": 1.0,
    "verified": 0.9,
    "news": 0.7,
    "company": 0.3,
    "social": 0.2,
}

CAT: dict[str, float] = {
    "regulator": 0.35,
    "verified": 0.30,
    "news": 0.25,
    "social": 0.10,
}

DISCLAIMER = "Automated screening, not a legal or audit determination."


def score_claim_dict(c: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    """Pure deterministic claim scorer matching the reference formula.

    Returns `(R, cov, strength, p, V, S_plus_C)`.
    """
    best: dict[tuple[str, int], float] = {}
    for e in c.get("evidence", []):
        t = e["source_type"]
        st = int(e["stance"])
        if st == 0 or (t == "company" and st > 0):
            continue
        w = TIER[t] * float(e["relevance"]) * (0.5 ** (float(e.get("age_years", 3.0)) / 3.0))
        key = ("social" if t == "social" else str(e.get("cluster_id", "default")), st)
        best[key] = max(w, best.get(key, 0.0))

    S = sum(w for (_, st), w in best.items() if st > 0)
    C = sum(w for (_, st), w in best.items() if st < 0)
    p = (C + 0.5) / (S + C + 1.0)
    V = float(c.get("missing_items", 5)) / 5.0

    status_map = c.get("status", {"regulator": "ok", "verified": "ok", "news": "ok", "social": "ok"})
    applicable = {k: v for k, v in CAT.items() if status_map.get(k, "failed") != "na"}
    total_cat = sum(applicable.values())
    cov = (sum(v for k, v in applicable.items() if status_map.get(k) == "ok") / total_cat) if total_cat > 0 else 0.0

    risk = 100.0 * (0.7 * p + 0.3 * V)
    strength = min(1.0, (S + C) / 2.0)
    return risk, cov, strength, p, V, (S + C)


def score_report_dict(claims: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure deterministic report scorer matching the reference formula."""
    if not claims:
        return {
            "gwi": None,
            "coverage": 0.0,
            "strength": 0.0,
            "confidence": 0.0,
            "adverse_override": False,
            "verdict": "Insufficient evidence",
        }
    M = sum(int(c["materiality"]) for c in claims)
    rows = [(c, *score_claim_dict(c)) for c in claims]
    gwi = sum(r[0]["materiality"] * r[1] for r in rows) / M
    cov = sum(r[0]["materiality"] * r[2] for r in rows) / M
    strength = sum(r[0]["materiality"] * r[3] for r in rows) / M
    conf = 0.5 * cov + 0.5 * strength

    adverse = any(
        int(c["materiality"]) == 3
        and any(
            e["source_type"] == "regulator" and int(e["stance"]) < 0 and float(e["relevance"]) >= 0.7
            and e.get("gated", False) and e.get("decided", False) and e.get("subject") == "environmental"
            for e in c.get("evidence", [])
        )
        for c in claims
    )
    if adverse:
        gwi = max(gwi, 70.0)
        verdict = "High risk"
    elif cov < 0.5 or conf < 0.4:
        verdict = "Insufficient evidence"
    else:
        verdict = "High risk" if gwi > 60 else "Moderate risk" if gwi > 30 else "Low risk"

    return {
        "gwi": round(gwi),
        "coverage": round(cov, 2),
        "strength": round(strength, 2),
        "confidence": round(conf, 2),
        "adverse_override": adverse,
        "verdict": verdict,
    }


def compute_greenwash_index(
    claims: list[ESGClaim],
    audit: AuditResult,
    *,
    available_source_types: set[str],
    source_status: dict[str, CategoryStatus] | None = None,
) -> tuple[GreenwashIndex, list[ESGClaim]]:
    """Compute the deterministic Greenwash Index and return enriched claims with per-claim metrics."""
    status_map: dict[str, CategoryStatus] = source_status or {
        "regulator": "ok" if (available_source_types & {"sebi", "sec", "govt"}) else "failed",
        "verified": "ok" if (available_source_types & {"sebi", "sec", "govt"}) else "failed",
        "news": "ok" if "news" in available_source_types else "failed",
        "social": "ok" if "linkedin" in available_source_types else "failed",
    }

    # Prioritize claims from company reports / marketing when present
    target_claims = [c for c in claims if c.is_marketing_claim] or list(claims)

    scored_payloads: list[dict[str, Any]] = []
    updated_map: dict[str, ESGClaim] = {}

    for cl in target_claims:
        ev_dicts = [
            {
                "source_type": e.source_type,
                "stance": e.stance if e.gated else 0,
                "relevance": e.relevance if e.gated else 0.0,
                "age_years": e.age_years,
                "cluster_id": e.cluster_id,
                "gated": e.gated, "decided": e.decided, "subject": e.subject,
            }
            for e in cl.judged_evidence
        ]
        c_dict = {
            "materiality": cl.materiality,
            "missing_items": cl.missing_items,
            "evidence": ev_dicts,
            "status": cl.source_status or status_map,
        }
        risk, cov, strength, p, V, _ = score_claim_dict(c_dict)
        scored_payloads.append(c_dict)

        # Update effective weights on each judged evidence item for UI transparency
        updated_ev = [
            e.model_copy(
                update={
                    "effective_weight": round(
                        0.0
                        if (not e.gated or e.stance == 0 or (e.source_type == "company" and e.stance > 0))
                        else TIER[e.source_type] * e.relevance * (0.5 ** (e.age_years / 3.0)),
                        3,
                    )
                }
            )
            for e in cl.judged_evidence
        ]

        new_status = cl.status
        if any(e.gated and e.stance < 0 for e in updated_ev):
            new_status = "contradicted"
        elif any(e.gated and e.stance > 0 for e in updated_ev) and p < 0.4:
            new_status = "supported"

        updated_map[cl.claim_id] = cl.model_copy(
            update={
                "judged_evidence": updated_ev,
                "contradiction_prob": round(p, 3),
                "vagueness_score": round(V, 3),
                "risk_score": round(risk, 1),
                "coverage": round(cov, 2),
                "evidence_strength": round(strength, 2),
                "status": new_status,
            }
        )

    all_updated = [updated_map.get(c.claim_id, c) for c in claims]

    res = score_report_dict(scored_payloads)
    if res["gwi"] is None:
        return (
            GreenwashIndex(
                score=0.0,
                risk_band="unknown",
                coverage=0.0,
                evidence_strength=0.0,
                confidence_score=0.0,
                adverse_regulator_override=False,
                source_status=status_map,
                disclaimer=DISCLAIMER,
            ),
            all_updated,
        )

    total = float(res["gwi"])
    cov = float(res["coverage"])
    strength = float(res["strength"])
    conf = float(res["confidence"])
    adverse = bool(res["adverse_override"])
    band = score_to_band(total, verdict_label=res["verdict"])
    if not adverse and not any(e.gated and e.stance != 0 and e.relevance > 0 for cl in target_claims for e in cl.judged_evidence):
        band = "unknown"
        conf = 0.0

    # Compute transparent weighted factor averages for the dashboard breakdown
    M = sum(c.materiality for c in updated_map.values()) or 1
    avg_p = sum(c.materiality * c.contradiction_prob for c in updated_map.values()) / M
    avg_v = sum(c.materiality * c.vagueness_score for c in updated_map.values()) / M
    reg_hits = sum(
        1 for c in updated_map.values() for e in c.judged_evidence if e.source_type == "regulator" and e.stance < 0
    )

    reg_cids = list(
        dict.fromkeys(
            e.chunk_id
            for c in updated_map.values()
            for e in c.judged_evidence
            if e.source_type == "regulator" and e.stance < 0 and e.chunk_id
        )
    )
    all_ctr_cids = list(
        dict.fromkeys(
            e.chunk_id
            for c in updated_map.values()
            for e in c.judged_evidence
            if e.stance < 0 and e.chunk_id
        )
    )
    all_sup_cids = list(
        dict.fromkeys(
            e.chunk_id
            for c in updated_map.values()
            for e in c.judged_evidence
            if e.stance > 0 and e.chunk_id
        )
    )

    def _cite(cids: list[str]) -> str:
        return f" [Sources: {', '.join(cids[:4])}]" if cids else ""

    factors = [
        _factor(
            "Contradiction Posterior (70% × p)",
            "contradiction_posterior",
            0.70,
            avg_p * 100.0,
            f"Materiality-weighted p = {avg_p:.2f} using Laplace prior (C+0.5)/(S+C+1).{_cite(all_ctr_cids or all_sup_cids)}",
        ),
        _factor(
            "Claim Vagueness (30% × V)",
            "vagueness",
            0.30,
            avg_v * 100.0,
            f"Avg missing items = {avg_v * 5:.1f}/5 (number, baseline, target_year, scope, verification).",
        ),
        _factor(
            "Source Coverage (info)",
            "coverage",
            0.0,
            cov * 100.0,
            f"Coverage = {cov:.2f} (regulator 35%, verified 30%, news 25%, social 10%).",
        ),
        _factor(
            "Evidence Strength (info)",
            "strength",
            0.0,
            strength * 100.0,
            f"Strength = {strength:.2f}; Confidence = 0.5×cov + 0.5×strength = {conf:.2f}.",
        ),
        _factor(
            "Decided Regulator Penalties (override)",
            "regulator_override",
            0.0,
            min(100.0, reg_hits * 50.0),
            (
                f"Adverse decided regulator finding on m=3 claim triggered GWI floor ≥ 70.{_cite(reg_cids)}"
                if adverse
                else f"{reg_hits} decided adverse regulator finding(s).{_cite(reg_cids)}"
            ),
        ),
    ]

    red_flags: list[str] = []
    if band == "unknown":
        red_flags.append("Insufficient judged evidence; numeric heuristic is not an assessed risk.")
    if adverse:
        red_flags.append(
            f"OVERRIDE: Adverse decided regulator/court finding on a material (m=3) claim (GWI floor ≥ 70).{_cite(reg_cids)}"
        )
    for c in audit.contradictions[:4]:
        red_flags.append(
            f"[{c.severity.upper()}] {c.summary} "
            f"[Claim: {c.claim_chunk_id} ({c.claim_source_type}) vs Evidence: {c.evidence_chunk_id} ({c.authority_source})]"
        )
    if audit.scope3_omitted:
        red_flags.append("Scope 3 supply-chain emissions are omitted or not disclosed.")
    failed_cats = [k for k, v in status_map.items() if v == "failed"]
    if failed_cats:
        red_flags.append(f"Sources that could not be checked (failed): {', '.join(failed_cats)}.")

    positive_signals: list[str] = []
    supported_count = sum(1 for c in updated_map.values() if c.status == "supported")
    if supported_count:
        positive_signals.append(f"{supported_count} claim(s) supported by independent/verified disclosures.{_cite(all_sup_cids)}")
    if not audit.contradictions and cov >= 0.5 and band != "unknown":
        positive_signals.append(f"No cross-source contradictions found across checked sources.{_cite(all_sup_cids)}")
    if not reg_hits and status_map.get("regulator") == "ok" and band != "unknown":
        positive_signals.append("No decided adverse regulator orders detected in checked regulatory sources.")

    return (
        GreenwashIndex(
            score=round(total, 1),
            risk_band=band,
            coverage=round(cov, 2),
            evidence_strength=round(strength, 2),
            confidence_score=round(conf, 2),
            adverse_regulator_override=adverse,
            source_status=status_map,
            disclaimer=DISCLAIMER,
            factors=factors,
            top_red_flags=red_flags[:6],
            positive_signals=positive_signals[:4],
        ),
        all_updated,
    )


def score_to_band(score: float, *, verdict_label: str = "") -> RiskBand:
    if verdict_label == "Insufficient evidence":
        return "unknown"
    if score > 60.0:
        return "high"
    if score > 30.0:
        return "moderate"
    return "low"


def _factor(name: str, key: str, weight: float, raw: float, explanation: str) -> GreenwashFactorScore:
    r = round(max(0.0, min(100.0, raw)), 1)
    return GreenwashFactorScore(
        name=name,
        key=key,
        weight=weight,
        raw_score=r,
        weighted_score=round(r * weight, 2),
        explanation=explanation,
    )
