import json
from dataclasses import replace
import pytest
from app.schemas import DocumentRecord, ChunkRecord, ESGClaim
from app.evidence_judge import judge_claims_evidence
from app.contradiction_detector import audit_contradictions
from app.greenwash_index import compute_greenwash_index
from app.sources import _fetch_tavily_source, fetch_company_sources
from app.evidence_gate import judgment_from_raw, footprint_from_company

CLAIM=ESGClaim(claim_id="claim",category="net_zero_carbon",claim_type="emissions",materiality=3,
    entity="Amazon",statement="Amazon targets net zero emissions by 2040.",source_type="uploaded_pdf",
    document_id="claimdoc",chunk_id="claimchunk",is_marketing_claim=True,missing_items=1)
STATUS={"regulator":"ok","verified":"failed","news":"failed","social":"failed"}
BASE=dict(stance=-1,relevance=0.9,source_type="regulator",respondent="Amazon.com, Inc.",
          subject="environmental",decided=True,published_date="2026-01-01",cluster_id="one")

@pytest.mark.parametrize("body,changes,expected",[
 ("SEBI adjudication order: penalty imposed.",{"respondent":None,"subject":"other"},"rejected"),
 ("The EPA fined Other Corp for unlawful emissions.",{"respondent":"Other Corp"},"rejected"),
 ("The SEC fined Amazon.com, Inc. for financial reporting.",{"subject":"other"},"rejected"),
 ("The EPA issued a pending notice to Amazon.com, Inc. for emissions.",{"decided":False},"news"),
 ("The EPA found Amazon.com, Inc. had unlawfully increased emissions and imposed a final penalty.",{},"high"),
],ids=["header-only","other-company","non-environmental","pending","valid"])
def test_judge_gate_auditor_scorer(body,changes,expected):
    doc=DocumentRecord(document_id="fetched",company_id="amazon",company_name="Amazon",source_type="govt",
        title="Document",date="",source_name="Tavily Search",url="https://epa.gov/order",text=body,
        synthetic=False,fetch_mode="live",metadata={"full_document":True})
    chunk=ChunkRecord(chunk_id="c",document_id=doc.document_id,company_id="amazon",company_name="Amazon",
        source_type="govt",source_name=doc.source_name,title=doc.title,date="",url=doc.url,text="[GOVT | Amazon]\n"+body)
    raw=json.dumps(dict(BASE,**changes,quote=body))
    judged=judge_claims_evidence([CLAIM],[chunk],[],STATUS,documents=[doc],aliases=["Amazon","Amazon.com, Inc."],judge=lambda *_:raw)
    ev=judged[0].judged_evidence[0]
    audit=audit_contradictions(judged,[chunk])
    index,_=compute_greenwash_index(audit.updated_claims,audit,available_source_types={"govt"},source_status=STATUS)
    assert index.adverse_regulator_override==(expected=="high")
    assert any(c.severity=="high" for c in audit.contradictions)==(expected=="high")
    if expected=="rejected":
        assert (ev.stance,ev.relevance,ev.gated)==(0,0,False)
        assert not audit.contradictions
    if expected=="news": assert ev.source_type=="news" and not ev.decided
    if expected=="high":
        assert audit.contradictions[0].authority_source=="U.S. Environmental Protection Agency"
        assert audit.contradictions[0].evidence_url==doc.url
        assert audit.contradictions[0].published_date==BASE["published_date"]

def test_failed_fetch_never_judges_search_snippet(monkeypatch):
    import app.sources as sources
    class FakeResponse:
        def __init__(self,data): self.data=data
        def raise_for_status(self): pass
        def json(self): return self.data
    class FakeClient:
        def __init__(self,**kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def post(self,url,json):
            if url.endswith("/search"): return FakeResponse({"results":[{"url":"https://epa.gov/order","content":"Amazon penalty emissions"}]})
            return FakeResponse({"results":[],"failed_results":[{"url":"https://epa.gov/order"}]})
    monkeypatch.setattr(sources.httpx,"Client",FakeClient)
    docs,statuses=_fetch_tavily_source(src="govt",company_id="a",company_name="Amazon",now_date="",timeout=1,api_key="mock")
    assert docs==[] and statuses[0].status=="failed"
    judged=judge_claims_evidence([CLAIM],[],[],STATUS,documents=docs,judge=lambda *_:pytest.fail("called judge"))
    assert not judged[0].judged_evidence
    audit=audit_contradictions(judged,[])
    index,_=compute_greenwash_index(judged,audit,available_source_types=set(),source_status=STATUS)
    assert not index.adverse_regulator_override

def test_invalid_json_and_fabricated_quote():
    body="The EPA fined Amazon.com, Inc. for emissions."
    for raw in ("not JSON",json.dumps(dict(BASE,quote="Not in document")),json.dumps(dict(BASE,quote=body,source_type=[]))):
        e=judgment_from_raw(raw,body,["Amazon.com, Inc."])
        assert not e.accepted and e.stance==e.relevance==0

def test_amazon_sebi_not_applicable(settings):
    _, statuses,_=fetch_company_sources(company_id="a",company_name="Amazon",requested_sources=["sebi"],scrape_mode="live",existing_docs=[],settings=settings)
    assert next(s for s in statuses if s.source_type=="sebi").status=="na"

@pytest.mark.parametrize("materiality,relevance",[(2,.95),(3,.69)])
def test_override_thresholds(materiality,relevance):
    from app.evidence_gate import triggers_high
    body="The EPA fined Amazon.com, Inc. for emissions."
    ev=judgment_from_raw(json.dumps(dict(BASE,quote=body,relevance=relevance)),body,["Amazon.com, Inc."])
    assert ev.accepted and not triggers_high(ev,materiality)

def test_tavily_extract_separates_documents_and_discards_snippets(monkeypatch):
    import app.sources as sources
    class FakeResponse:
        def __init__(self,data): self.data=data
        def raise_for_status(self): pass
        def json(self): return self.data
    class FakeClient:
        def __init__(self,**kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def post(self,url,json):
            if url.endswith("/search"):
                assert json["include_answer"] is False
                return FakeResponse({"answer":"fabricated answer","results":[{"url":"https://epa.gov/a","content":"snippet A"},{"url":"https://epa.gov/b","content":"snippet B"}]})
            target=json["urls"][0]
            return FakeResponse({"results":[{"url":target,"raw_content":"Body for "+target}]})
    monkeypatch.setattr(sources.httpx,"Client",FakeClient)
    docs,statuses=_fetch_tavily_source(src="govt",company_id="a",company_name="Amazon",now_date="",timeout=1,api_key="mock")
    assert len(docs)==2 and len({d.document_id for d in docs})==2
    assert all(d.text=="Body for "+d.url and d.metadata["full_document"] for d in docs)
    assert all(s.status=="ok" for s in statuses)
