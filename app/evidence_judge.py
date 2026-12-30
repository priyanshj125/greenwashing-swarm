"""Full-document evidence judge. No search-result or keyword-derived judgments."""
from __future__ import annotations
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable
import httpx
from app.evidence_gate import judgment_from_raw, quote_in_text, authority_name_for, document_body
from app.schemas import CategoryStatus, ChunkRecord, ClaimEvidence, ESGClaim, SourceFetchSummary, DocumentRecord

def compute_age_years(published_date, *, reference_date=None):
    try:
        pub = date.fromisoformat(published_date)
        return round(max(0, ((reference_date or datetime.now(timezone.utc).date())-pub).days)/365.25, 3)
    except (ValueError, TypeError):
        return 3.0

def build_source_status_map(summaries, available_chunks, *, company_has_us_filing=True):
    def status(keys):
        rows = [s.status for s in summaries if s.source_type in keys]
        if any(s in ("ok", "fallback_demo") for s in rows): return "ok"
        if rows and all(s == "na" for s in rows): return "na"
        return "failed"
    reg = status(["sebi","sec","govt"])
    return {"regulator":reg,"verified":reg,"news":status(["news"]),"social":status(["linkedin"])}

def make_judge(settings):
    prompt = (Path(__file__).resolve().parents[1]/"prompts/evidence_judge.md").read_text()
    blocked_reason = None
    def judge(claim, doc):
        nonlocal blocked_reason
        if blocked_reason:
            raise RuntimeError(blocked_reason)
        if doc.synthetic and doc.fetch_mode == "curated_demo":
            # Only explicit, human-labelled synthetic fixtures are permitted offline.
            for row in doc.metadata.get("judge_fixtures", []):
                if claim.statement == row["claim"]:
                    return json.dumps(row["judgment"])
            return ""
        if not settings.llm_api_key or settings.llm_mode != "live":
            blocked_reason = "Evidence judge unavailable: configure live LLM credentials"
            raise RuntimeError(blocked_reason)
        try:
            with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
                response = client.post(settings.llm_base_url.rstrip("/")+"/chat/completions",
                    headers={"Authorization":f"Bearer {settings.llm_api_key}"},
                    json={"model":settings.llm_model,"temperature":0,"response_format":{"type":"json_object"},
                    "messages":[{"role":"system","content":prompt},{"role":"user","content":json.dumps({
                    "company":claim.entity,"claim":claim.statement,"document":doc.text})}]})
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401,403,429):
                blocked_reason = f"Evidence judge unavailable: HTTP {status}"
                try:
                    code=exc.response.json().get("error",{}).get("code")
                    if code in ("credit_balance_exhausted","insufficient_quota","rate_limit_exceeded"): blocked_reason += f" ({code})"
                except Exception: pass
            raise RuntimeError(blocked_reason or f"Evidence judge failed: HTTP {status}") from None
        except Exception:
            raise RuntimeError("Evidence judge request failed") from None
    return judge

def judge_claims_evidence(claims, chunks, contradictions, source_status, *,
                         documents=(), aliases=(), judge=None, reference_date=None, max_judgments=None, require_judged_coverage=False):
    by_doc = {}
    for ch in chunks:
        by_doc.setdefault(ch.document_id, []).append(ch)
    enriched = []
    # Give the finite live budget to high-materiality, quantified claims distributed across pages.
    ordered = sorted(claims, key=lambda c: (-c.materiality, not c.has_quantified_metric, c.page)) if max_judgments is not None else claims
    permitted = None
    if max_judgments is not None:
        eligible=[d for d in documents if d.source_type != "adversarial" and d.document_id in by_doc]
        groups={}
        for doc in eligible: groups.setdefault(doc.source_type,[]).append(doc)
        interleaved=[group[i] for i in range(max(map(len,groups.values()),default=0)) for group in groups.values() if i<len(group)]
        candidates=[]
        for c_idx,c in enumerate(ordered):
            rotated=interleaved[c_idx%len(interleaved):]+interleaved[:c_idx%len(interleaved)] if interleaved else []
            candidates.extend((c.claim_id,d.document_id) for d in rotated if c.document_id!=d.document_id)
        permitted=set(candidates[:max_judgments])
    for claim in claims:
        items=[]
        for doc in documents:
            if doc.document_id == claim.document_id or doc.source_type == "adversarial" or doc.document_id not in by_doc:
                continue
            if doc.fetch_mode == "live" and not doc.metadata.get("full_document"):
                continue
            if not doc.text.strip() or not judge: continue
            if permitted is not None and (claim.claim_id,doc.document_id) not in permitted: continue
            failure=None
            try:
                raw = judge(claim, doc)
            except Exception as exc:
                raw = ""
                failure = str(exc) if isinstance(exc,RuntimeError) and str(exc).startswith("Evidence judge") else "Evidence judge failed"
            gated = judgment_from_raw(raw, doc.text, list(aliases) or [claim.entity])
            # Never allow an unsupported quote to appear as a citation. Full-text
            # quote is authoritative; a matching chunk is optional for long quotes.
            chunk = next((ch for ch in by_doc[doc.document_id] if quote_in_text(gated.quote, document_body(ch.text))), None)
            items.append(ClaimEvidence(source_type=gated.source_type, stance=gated.stance,
                relevance=gated.relevance, quote=gated.quote if gated.accepted else "",
                published_date=gated.published_date, age_years=compute_age_years(gated.published_date, reference_date=reference_date),
                cluster_id=gated.cluster_id, reason=failure or gated.reason, url=doc.url, document_id=doc.document_id,
                chunk_id=chunk.chunk_id if chunk else "", is_allegation=gated.reason.startswith("undecided"),
                gated=gated.accepted, decided=gated.decided, respondent=gated.respondent, subject=gated.subject,
                authority_name=authority_name_for(doc.url, fallback=doc.source_name)))
        actual=dict(source_status)
        if require_judged_coverage:
            for tier in actual:
                if actual[tier] != "na":
                    actual[tier] = "ok" if any(e.gated and e.source_type==tier for e in items) else "failed"
        enriched.append(claim.model_copy(update={"source_status":actual,"judged_evidence":items}))
    return enriched
