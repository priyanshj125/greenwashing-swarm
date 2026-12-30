"""Multi-source ESG data collectors: LinkedIn, News, SEBI, SEC EDGAR, and Government sites.

Design principle: never silently pretend a live scrape succeeded. Every returned
`SourceFetchSummary` records whether data came from `live` network fetching or
`curated_demo` fallback (synthetic illustrative records).
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

import httpx

from app.pii import mask_pii, merge_pii_reports
from app.schemas import DocumentRecord, SourceFetchSummary

from app.evidence_gate import CompanyFootprint, channel_applicability, applicable_regulators, authority_name_for, footprint_from_company
from app.logging_config import get_logger
from urllib.parse import urlparse

log = get_logger("greenwatch.sources")

def fetch_company_sources(*, company_id, company_name, requested_sources, scrape_mode,
                          existing_docs, settings, mask_pii_enabled=True, footprint=None):
    footprint = footprint or footprint_from_company(None, company_name)
    channels = channel_applicability(footprint.listings, footprint.operations)
    regs = applicable_regulators(footprint.listings, footprint.operations)
    docs, summaries, reports = [], [], []
    for src in dict.fromkeys(requested_sources):
        if src in channels and not footprint.listings and not footprint.operations:
            summaries.append(SourceFetchSummary(source_type=src,status="failed",fetch_mode="none",note="Unknown company jurisdiction; supply listing and operating markets"))
            continue
        if src in channels and channels[src] == "na":
            summaries.append(SourceFetchSummary(source_type=src,status="na",fetch_mode="none",note="Not applicable to company footprint"))
            continue
        if scrape_mode != "live":
            selected = [d for d in existing_docs if d.company_id==company_id and d.source_type==src]
            docs.extend(selected)
            summaries.append(SourceFetchSummary(source_type=src,status="ok" if selected else "skipped",
                fetch_mode="curated_demo" if selected else "none",document_count=len(selected)))
            continue
        try:
            if not settings.tavily_api_key:
                raise RuntimeError("Full-document search requires Tavily API key")
            fetched, statuses = _fetch_tavily_source(src=src, company_id=company_id, company_name=company_name,
                now_date=datetime.now(timezone.utc).date().isoformat(), timeout=settings.scrape_timeout_seconds,
                api_key=settings.tavily_api_key, regulators=regs)
            for doc in fetched:
                masked=mask_pii(doc.text, enabled=mask_pii_enabled)
                reports.append(masked.report)
                docs.append(doc.model_copy(update={"text":masked.masked_text,"pii_redactions":masked.report.total_redactions}))
            summaries.extend(statuses)
        except Exception:
            log.info("full-document fetch failed",extra={"details":{"source":src}})
            summaries.append(SourceFetchSummary(source_type=src,status="failed",fetch_mode="none",note="Full-document search/fetch failed"))
    # Keep per-regulator coverage visible even when aggregated Govt channel applies.
    for reg, state in regs.items():
        if state=="na" and (footprint.listings or footprint.operations) and reg not in requested_sources:
            summaries.append(SourceFetchSummary(source_type=reg,status="na",fetch_mode="none",note="Not applicable to company footprint"))
    docs.extend(d for d in existing_docs if d.company_id==company_id and d.source_type in ("uploaded_pdf","adversarial") and d not in docs)
    return docs,summaries,merge_pii_reports(reports)

# Targeted domains per source when using Tavily AI search engine scraping
_TAVILY_SOURCE_CONFIG: dict[str, dict[str, Any]] = {
    "linkedin": {
        "include_domains": ["linkedin.com"],
        "query_tpl": '"{company}" ESG OR sustainability OR carbon OR net zero site:linkedin.com/company',
    },
    "news": {
        "include_domains": [],
        "query_tpl": '"{company}" greenwashing OR ESG OR emissions OR sustainability controversy news',
    },
    "sebi": {
        "include_domains": ["sebi.gov.in", "nseindia.com", "bseindia.com"],
        "query_tpl": '"{company}" SEBI OR BRSR OR ESG disclosure OR adjudication order',
    },
    "sec": {
        "include_domains": ["sec.gov"],
        "query_tpl": '"{company}" 10-K OR ESG OR climate risk OR emissions site:sec.gov',
    },
    "govt": {
        "include_domains": ["epa.gov", "cpcb.nic.in", "moef.gov.in", "gov.uk", "ec.europa.eu"],
        "query_tpl": '"{company}" enforcement OR violation OR penalty OR emissions OR effluent',
    },
}


def _fetch_tavily_source(*, src, company_id, company_name, now_date, timeout, api_key, regulators=None):
    """Discovery only; extract each original URL's full document separately."""
    cfg = _TAVILY_SOURCE_CONFIG.get(src)
    if not cfg:
        return [], [SourceFetchSummary(source_type=src,status="failed",fetch_mode="none",note="Unsupported search channel")]
    domains = list(cfg["include_domains"])
    if src=="govt" and regulators is not None:
        mapping={"epa":"epa.gov","cpcb":"cpcb.nic.in","moefcc":"moef.gov.in","uk":"gov.uk","eu":"ec.europa.eu"}
        domains=[domain for reg,domain in mapping.items() if regulators.get(reg)=="applicable"]
    payload={"api_key":api_key,"query":cfg["query_tpl"].format(company=company_name),
             "search_depth":"advanced","max_results":5,"include_answer":False,"include_raw_content":False}
    if domains: payload["include_domains"]=domains
    docs=[]; statuses=[]
    with httpx.Client(timeout=max(timeout,10.0)) as client:
        response=client.post("https://api.tavily.com/search",json=payload)
        response.raise_for_status()
        candidates=response.json().get("results",[]) or []
        seen=set()
        for candidate in candidates[:5]:
            url=candidate.get("url","")
            if not isinstance(url,str) or urlparse(url).scheme not in ("https","http") or not urlparse(url).hostname or url in seen: continue
            seen.add(url)
            try:
                response=client.post("https://api.tavily.com/extract",json={"api_key":api_key,"urls":[url],"extract_depth":"advanced"})
                response.raise_for_status()
                extracted=response.json()
                matches=[item for item in extracted.get("results",[]) if item.get("url")==url]
                text=matches[0].get("raw_content","") if matches else ""
                if not isinstance(text,str) or not text.strip() or matches[0].get("truncated") or extracted.get("truncated"):
                    raise ValueError("Empty or incomplete full document")
                name=authority_name_for(url)
                docs.append(DocumentRecord(document_id=_make_doc_id("LIVE-"+src.upper(),company_id,url+hashlib.sha256(text.encode()).hexdigest()),
                    company_id=company_id,company_name=company_name,source_type=src,
                    title=candidate.get("title") or name,date="",source_name=name,url=url,text=text,
                    authority_weight=0.5,fetch_mode="live",synthetic=False,metadata={"full_document":True}))
                statuses.append(SourceFetchSummary(source_type=src,status="ok",fetch_mode="live",document_count=1,note=f"Full document fetched from {name}",url=url))
            except Exception:
                log.info("full-document fetch failed",extra={"details":{"url":url,"source":src}})
                statuses.append(SourceFetchSummary(source_type=src,status="failed",fetch_mode="none",note="Full-document fetch failed; snippet discarded",url=url))
    if not statuses: statuses.append(SourceFetchSummary(source_type=src,status="failed",fetch_mode="none",note="No full documents found"))
    return docs,statuses

def _make_doc_id(prefix: str, company_id: str, seed: str) -> str:
    digest = hashlib.sha256(f"{company_id}:{seed}".encode("utf-8")).hexdigest()[:8]
    return f"{prefix}-{digest}"


