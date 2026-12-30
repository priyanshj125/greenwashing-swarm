from app.greenwash_index import score_claim_dict, score_report_dict


def test_worked_example_from_spec():
    # Claim 1: vague net-zero claim (m=3), 1 news contradiction w = 0.7 * 0.9 * 1.0 = 0.63, V = 3/5 = 0.6 -> R ~= 67
    # Claim 2: assured emissions cut (m=2), 1 verified support w = 0.9 * 1.0 * 1.0 = 0.9, V = 1/5 = 0.2 -> R ~= 24
    # GWI = (3*67 + 2*24) / 5 = 50
    c1 = {
        "materiality": 3,
        "missing_items": 3,
        "status": {"regulator": "ok", "verified": "ok", "news": "ok", "social": "ok"},
        "evidence": [
            {"source_type": "news", "stance": -1, "relevance": 0.9, "age_years": 0.0, "cluster_id": "evt1"}
        ],
    }
    c2 = {
        "materiality": 2,
        "missing_items": 1,
        "status": {"regulator": "ok", "verified": "ok", "news": "ok", "social": "ok"},
        "evidence": [
            {"source_type": "verified", "stance": 1, "relevance": 1.0, "age_years": 0.0, "cluster_id": "assure1"}
        ],
    }
    r1, _, _, _, _, _ = score_claim_dict(c1)
    r2, _, _, _, _, _ = score_claim_dict(c2)
    assert round(r1) == 67
    assert round(r2) == 24

    report = score_report_dict([c1, c2])
    assert report["gwi"] == 50
    assert report["verdict"] == "Moderate risk"


def test_cluster_dedup_and_social_cap_and_company_contradiction_only():
    claim = {
        "materiality": 2,
        "missing_items": 0,
        "status": {"regulator": "ok", "verified": "ok", "news": "ok", "social": "ok"},
        "evidence": [
            # Repeated copy of same news cluster -> counts once (max w = 0.7)
            {"source_type": "news", "stance": -1, "relevance": 1.0, "age_years": 0.0, "cluster_id": "same_evt"},
            {"source_type": "news", "stance": -1, "relevance": 0.5, "age_years": 0.0, "cluster_id": "same_evt"},
            # Two social items with same stance -> capped to 1 ("social", st)
            {"source_type": "social", "stance": -1, "relevance": 1.0, "age_years": 0.0, "cluster_id": "s1"},
            {"source_type": "social", "stance": -1, "relevance": 0.8, "age_years": 0.0, "cluster_id": "s2"},
            # Company self-support must be ignored!
            {"source_type": "company", "stance": 1, "relevance": 1.0, "age_years": 0.0, "cluster_id": "self1"},
        ],
    }
    risk, cov, strength, p, v, sc = score_claim_dict(claim)
    # Expected C = 0.7 + 0.2 = 0.9, S = 0.0
    assert round(sc, 3) == 0.9
    assert round(p, 4) == round((0.9 + 0.5) / (0.9 + 1.0), 4)
    assert cov == 1.0
    assert v == 0.0
    assert risk > 50.0


def test_adverse_regulator_override_and_na_rescaling():
    claim = {
        "materiality": 3,
        "missing_items": 0,
        "status": {"regulator": "ok", "verified": "na", "news": "failed", "social": "na"},
        "evidence": [
            {"source_type": "regulator", "stance": -1, "relevance": 0.85, "age_years": 0.0, "cluster_id": "order1", "gated": True, "decided": True, "subject": "environmental"}
        ],
    }
    _, cov, _, _, _, _ = score_claim_dict(claim)
    # Applicable: regulator(0.35) + news(0.25) = 0.60; ok = 0.35 -> cov = 0.583
    assert round(cov, 3) == round(0.35 / 0.60, 3)

    report = score_report_dict([claim])
    assert report["adverse_override"] is True
    assert report["gwi"] >= 70
    assert report["verdict"] == "High risk"


def test_insufficient_evidence_when_coverage_or_confidence_low():
    claim = {
        "materiality": 2,
        "missing_items": 2,
        "status": {"regulator": "failed", "verified": "failed", "news": "failed", "social": "ok"},
        "evidence": [],
    }
    report = score_report_dict([claim])
    assert report["coverage"] < 0.5
    assert report["verdict"] == "Insufficient evidence"
