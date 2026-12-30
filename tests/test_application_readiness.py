from app.claim_extractor import extract_claims
from app.schemas import ChunkRecord,DocumentRecord,ESGClaim
from app.evidence_judge import judge_claims_evidence
from app.greenwash_index import compute_greenwash_index
from app.contradiction_detector import audit_contradictions
from app.decision_policy import decide_verdict

def test_no_24_claim_cap_and_headings_filtered():
    chunks=[ChunkRecord(chunk_id=f"c{i}",document_id="d",company_id="co",company_name="Co",source_type="uploaded_pdf",
        source_name="Report",title="Report",date="",page=i+1,synthetic=False,
        text=f"Responsible Supply Chain\nWe reduced total plastic packaging by {i+1}% in 2024.") for i in range(35)]
    claims=extract_claims(chunks)
    assert len(claims)==35
    assert claims[-1].page==35
    assert all(c.has_quantified_metric for c in claims)

def test_failed_judge_no_high_even_if_fetch_succeeded():
    stat={"regulator":"ok","verified":"ok","news":"ok","social":"ok"}
    claim=ESGClaim(claim_id="c",category="net_zero_carbon",claim_type="emissions",materiality=3,
        entity="Amazon",statement="Amazon targets net zero by 2040.",source_type="uploaded_pdf",document_id="claim",chunk_id="c",is_marketing_claim=True)
    doc=DocumentRecord(document_id="d",company_id="co",company_name="Amazon",source_type="govt",source_name="EPA",title="Order",date="",text="EPA document",synthetic=False,fetch_mode="live",metadata={"full_document":True})
    ch=ChunkRecord(chunk_id="d1",document_id="d",company_id="co",company_name="Amazon",source_type="govt",source_name="EPA",title="Order",date="",text=doc.text,synthetic=False)
    def unavailable(*_): raise RuntimeError("Evidence judge unavailable: HTTP 429 (credit_balance_exhausted)")
    judged=judge_claims_evidence([claim],[ch],[],stat,documents=[doc],judge=unavailable,require_judged_coverage=True)
    assert "429" in judged[0].judged_evidence[0].reason
    assert all(s=="failed" for s in judged[0].source_status.values())
    audit=audit_contradictions(judged,[ch])
    index,_=compute_greenwash_index(judged,audit,available_source_types={"govt"},source_status=stat)
    assert index.risk_band=="unknown" and index.coverage==0 and not index.adverse_regulator_override
    assert decide_verdict(index,num_chunks=1)=="insufficient_evidence"

def test_live_judgment_budget_explicit():
    stat={"regulator":"ok","verified":"ok","news":"ok","social":"ok"}
    doc=DocumentRecord(document_id="d",company_id="co",company_name="Co",source_type="news",source_name="News",title="Article",date="",text="Article text.",synthetic=False,fetch_mode="live",metadata={"full_document":True})
    ch=ChunkRecord(chunk_id="d1",document_id="d",company_id="co",company_name="Co",source_type="news",source_name="News",title="Article",date="",text=doc.text)
    claims=[ESGClaim(claim_id=str(i),category="net_zero_carbon",entity="Co",statement=f"Claim {i}",source_type="uploaded_pdf",document_id="claim",chunk_id="c") for i in range(10)]
    calls=[]
    judged=judge_claims_evidence(claims,[ch],[],stat,documents=[doc],judge=lambda *a:(calls.append(a) or ""),max_judgments=3,require_judged_coverage=True)
    assert len(judged)==10 and len(calls)==3
