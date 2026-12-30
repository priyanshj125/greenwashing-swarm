# Regulatory false-positive fix

## Original cause (from supplied archive)
- `app/sources.py::_fetch_tavily_source`: requested snippets and a generated answer, combined up to five unrelated pages into a single document, stamped the search channel as the source type and used the first URL for all results.
- `app/contradiction_detector.py::audit_contradictions`, original lines 175–189: `_PENALTY_RE` matched "penalty"/"adjudication order"; a SEBI/SEC/Govt channel and net-zero claim were sufficient. No respondent, environmental subject or final decision verification. Original lines 182 and 184 set HIGH (critical for govt) and emitted the "issued an enforcement/penalty action" message.
- `app/evidence_judge.py::judge_claims_evidence` converted that heuristic contradiction to stance -1 and relevance 0.85/0.95. `_classify_evidence_tier` classified SEBI/SEC/Govt as regulator even without a valid finding.
- `app/greenwash_index.py::score_report_dict` accepted that inferred tier, negative stance and relevance >= 0.7 at materiality 3 for the override. The existing `evidence_gate.py` was not called by the workflow.

## Changes
Discovery uses Tavily Search; Tavily Extract retrieves each original URL separately. Empty, failed or explicitly truncated extraction is failed; there is no snippet, search answer, RSS heading or silent demo fallback. Extract returns full available extracted text, but access barriers and undetected extraction incompleteness are limitations of the service.
The evidence judge reads document bodies (after project PII masking), not injected chunk headers; strict JSON is checked before use. The gate rejects absent quotations, mismatched respondents and nonenvironmental regulator findings. Pending findings are downgraded. The auditor uses gated results only. Scoring weights/formula are unchanged, but ungated inputs are neutral and the override additionally requires gated/decided/environmental. Normal score-based HIGH is still possible (it is not the enforcement override).
Live mode needs TAVILY_API_KEY, LLM_API_KEY, and LLM_MODE=live; no credentials are included. Custom company footprint can be supplied through listing/operating market codes and explicit legal aliases. Amazon has predefined example coverage (US listing; US/IN/EU/UK operations), which can be overridden; geography is not a verified exhaustive corporate registry. Unknown footprints fail rather than querying all regulators. UI displays authority, quote, URL and date. Known authority hosts are used for display only, not for evidence classification. Dates absent from document are unknown.

Offline mode uses explicit synthetic fixture judgments rather than classifying search channels or keywords. The legacy demo assertions for Verdant (unassured evidence does not establish independent support) and PetroNova (unnamed order excluded) were updated; the existing mathematical score tests retain their expected values. The demo is not a real company audit.

## Validation
`python -m pytest -q -o addopts=''`: 38 passed, 2 dependency deprecation warnings.
`evaluation.run_eval.run_evaluation()`: 7/7.
JavaScript syntax verified with node --check.
The regression cases use synthetic text and mocked API extraction/judge results; no live Tavily/LLM/Neo4j verification was performed. Default offline fallback workflow/graph backends used.
