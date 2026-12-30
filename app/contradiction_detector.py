"""Create audit findings exclusively from gated evidence judgments."""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from app.schemas import ChunkRecord, Contradiction, ESGClaim

@dataclass
class AuditResult:
    contradictions: list[Contradiction]
    penalty_signals: list[str]
    scope3_omitted: bool
    updated_claims: list[ESGClaim]

def audit_contradictions(claims: list[ESGClaim], chunks: list[ChunkRecord]) -> AuditResult:
    by_doc = {c.document_id:c for c in chunks}
    contradictions=[]; penalties=[]; updated=[]
    for claim in claims:
        adverse=False
        for item in claim.judged_evidence:
            if not item.gated or item.stance != -1 or item.relevance <= 0: continue
            ch=by_doc.get(item.document_id)
            if ch is None: continue
            adverse=True
            regulator = item.source_type=="regulator" and item.decided and item.subject=="environmental"
            high = regulator and item.relevance>=0.7 and claim.materiality==3
            authority=item.authority_name
            category="regulatory_enforcement_conflict" if regulator else "evidence_conflict"
            summary=(f"{authority} issued an enforcement/penalty action contradicting sustainability claims."
                     if regulator else f"Evidence from {authority} contradicts this claim.")
            key=hashlib.sha256(f"{claim.claim_id}:{item.document_id}:{item.cluster_id}".encode()).hexdigest()[:8]
            contradictions.append(Contradiction(contradiction_id=f"CTR-{key}",severity="high" if high else "moderate",
                category=category, summary=summary, claim_document_id=claim.document_id,claim_chunk_id=claim.chunk_id,
                claim_source_type=claim.source_type,claim_quote=claim.statement,evidence_document_id=item.document_id,
                evidence_chunk_id=item.chunk_id,evidence_source_type=item.source_type,evidence_quote=item.quote,
                authority_source=authority,evidence_url=item.url,published_date=item.published_date))
            if regulator: penalties.append(item.quote)
        updated.append(claim.model_copy(update={"status":"contradicted"}) if adverse else claim)
    return AuditResult(contradictions[:10],list(dict.fromkeys(penalties))[:8],False,updated)
