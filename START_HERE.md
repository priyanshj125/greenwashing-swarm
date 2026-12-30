# GreenWatch AI

## Run
Unpack the archive, open the greenwatch directory, then run:
```sh
./run.sh
```
Open http://127.0.0.1:8000 in a browser. This creates an isolated Python environment on first launch; dependencies need an internet connection. Alternatively, use your existing Python environment: `python -m pip install -r requirements-core.txt` then `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.

The core environment uses compatible LangGraph orchestration and NetworkX graph storage when optional packages/services are unavailable. To use real LangGraph, Neo4j, LlamaIndex and OCR integrations, install `requirements.txt` and configure your existing services. A real graph backend is not required for the local demo.

## Record a demo
1. Select a synthetic demo company (AeroVeda Energy is a high-risk example).
2. Keep audit mode **Demo — synthetic fixtures** and click Run audit.
3. Show the verdict, claim counts, and the **Verification** details beneath claims. Expand an evidence item to show the gate, quotation, relevance, decision and source.
4. Show Sources, Workflow, and Knowledge graph. Export the JSON if needed.
5. For a real PDF, enter company name, upload and index the report, then select Live mode. Demo labels must not be presented as verified real-company findings.

## Live setup
Copy your original local .env into this folder (do not share it). Or copy .env.example to .env and set:
- TAVILY_API_KEY
- LLM_API_KEY
- LLM_MODE=live
- LLM_MODEL and LLM_BASE_URL for an OpenAI-compatible model with available credit.

Use company listing/operating market codes and legal aliases under Advanced settings when required. Live evidence judgment has an explicit 40-call default budget, adjustable up to 500. All extracted claim candidates remain visible; candidates not judged are explicitly unverified. The extraction is heuristic, scans all pages, and can still include imperfect candidates from complex PDF layouts. This is not exhaustive document verification.

## Verified scope and limitations
- All 41 offline tests pass; the seven-case synthetic evaluation passes.
- The uploaded Amazon PDF was re-tested offline: 57 pages, 212 chunks, 265 candidates across 38 pages having matches. The earlier fixed 24-item limit is removed.
- Previous live pilot fetched 10 Tavily documents; OpenAI chat completions returned HTTP 429 credit_balance_exhausted. That account needs credits or a working authorized compatible key before a verified live audit. The new app fails closed, displays the cause, and hides unassessed risk scores. Mock/demo does not pretend to verify real-world claims.
- Numeric scoring formula is unchanged; applicability, validation and evidence coverage rules prevent an unverified score from being presented as an assessment.
- Frontend JavaScript syntax and HTTP/API integration tested. Browser rendering could not be visually verified in this workspace because the Chromium executable was unavailable.
- No .env credentials, API keys, or original Amazon PDF are included.
