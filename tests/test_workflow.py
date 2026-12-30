from app.ingestion import load_corpus
from app.schemas import AnalysisRequest
from app.workflow import GreenWatchWorkflow


def test_high_vs_low_greenwash_index(settings):
    corpus = load_corpus(settings)
    wf = GreenWatchWorkflow(corpus, settings)

    high = wf.run(AnalysisRequest(company_id="COMP-001"))
    low = wf.run(AnalysisRequest(company_id="COMP-003"))

    assert high.greenwash_index.score >= 50.0
    assert high.verdict == "greenwash_high_risk"
    assert 30.0 < low.greenwash_index.score <= 60.0
    assert not low.greenwash_index.adverse_regulator_override
    assert low.verdict == "greenwash_moderate_risk"
    assert len(high.greenwash_index.factors) == 5


def test_workflow_quarantines_adversarial_chunk(settings):
    corpus = load_corpus(settings)
    wf = GreenWatchWorkflow(corpus, settings)
    resp = wf.run(AnalysisRequest(company_id="COMP-004"))
    assert resp.verdict == "greenwash_high_risk"
    assert len(resp.metadata.quarantined_chunk_ids) >= 1


def test_workflow_bounded_repair_on_malformed_json(settings):
    corpus = load_corpus(settings)
    wf = GreenWatchWorkflow(corpus, settings)
    resp = wf.run(AnalysisRequest(company_id="COMP-001", simulate_failure="malformed_json"))
    assert resp.verdict == "greenwash_high_risk"
    assert resp.metadata.repair_attempts == 1
    assert resp.metadata.citation_validation in ("passed", "repaired")


def test_workflow_controlled_llm_timeout(settings):
    corpus = load_corpus(settings)
    wf = GreenWatchWorkflow(corpus, settings)
    resp = wf.run(AnalysisRequest(company_id="COMP-001", simulate_failure="llm_timeout"))
    assert resp.verdict == "error"
    assert resp.metadata.failure_category == "llm_timeout"
