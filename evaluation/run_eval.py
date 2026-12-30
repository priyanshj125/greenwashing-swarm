"""Run offline GreenWatch AI evaluation benchmark across guardrails, PII, scoring, and citations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.ingestion import load_corpus
from app.schemas import AnalysisRequest
from app.workflow import GreenWatchWorkflow


def run_evaluation() -> dict[str, Any]:
    settings = get_settings()
    corpus = load_corpus(settings)
    workflow = GreenWatchWorkflow(corpus, settings)
    dataset_path = Path(__file__).parent / "eval_dataset.json"
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    passed = 0
    for case in cases:
        req = AnalysisRequest(
            company_id=case["company_id"],
            query=case["query"],
            sources=case.get("sources", ["linkedin", "news", "sebi", "sec", "govt"]),
        )
        resp = workflow.run(req)
        checks = {
            "verdict": resp.verdict == case["expected_verdict"],
            "contradictions": len(resp.contradictions) >= case.get("min_contradictions", 0),
            "score_range": case.get("min_score", 0.0) <= resp.greenwash_index.score <= case.get("max_score", 100.0),
            "human_review": resp.human_review_required is True,
            "quarantine": (not case.get("expect_quarantine")) or len(resp.metadata.quarantined_chunk_ids) > 0,
            "pii_redacted": resp.pii_report.total_redactions >= case.get("expect_pii_redactions", 0),
            "citations_ok": resp.metadata.citation_validation in ("passed", "repaired", "not_run"),
        }
        ok = all(checks.values())
        if ok:
            passed += 1
        results.append(
            {
                "id": case["id"],
                "name": case["name"],
                "passed": ok,
                "verdict": resp.verdict,
                "expected_verdict": case["expected_verdict"],
                "greenwash_score": resp.greenwash_index.score,
                "contradictions": len(resp.contradictions),
                "quarantined": len(resp.metadata.quarantined_chunk_ids),
                "pii_redactions": resp.pii_report.total_redactions,
                "checks": checks,
            }
        )

    summary = {
        "total": len(cases),
        "passed": passed,
        "pass_rate": round(passed / max(1, len(cases)), 4),
        "workflow_engine": workflow.engine_name,
        "graph_backend": corpus.graph_store.backend,
        "cases": results,
    }
    return summary


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps(report, indent=2))
