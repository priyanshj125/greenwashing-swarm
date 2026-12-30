from app.ingestion import load_corpus
from app.schemas import AnalysisRequest
from app.workflow import GreenWatchWorkflow


def test_graph_rag_multi_hop_and_contradiction_edges(settings):
    corpus = load_corpus(settings)
    hits, paths = corpus.retriever.search(
        "renewable energy coal thermal emissions",
        company_id="COMP-001",
        mode="graph_hybrid",
        top_k=6,
        graph_hops=2,
    )
    assert len(hits) > 0
    assert all(h.chunk.company_id == "COMP-001" for h in hits)
    assert isinstance(paths, list)

    wf = GreenWatchWorkflow(corpus, settings)
    resp = wf.run(AnalysisRequest(company_id="COMP-001"))
    assert resp.graph.nodes
    assert any(e.relation == "CONTRADICTS" for e in resp.graph.edges)
