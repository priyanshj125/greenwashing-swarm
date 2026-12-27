# GreenWatch AI — Multi-Agent ESG Greenwashing Detection Platform

A production-style GenAI / Agentic AI platform that detects misleading ESG claims using a **multi-agent LangGraph workflow**, **GraphRAG (Neo4j + Hybrid Search + Multi-Hop Traversal)**, **LlamaIndex OCR & Document Parsing**, **Tavily AI multi-source scraping**, **PII masking**, **7-layer guardrails**, a transparent **Greenwash Index (0–100)**, and a built-in **interactive dashboard**.

> **Disclaimer**: Demo records in `data/demo_companies.json` are 100% synthetic/illustrative (`synthetic: true`). All verdicts enforce `human_review_required: true`.

## Key Features

- **Multi-Agent LangGraph Workflow (`app/workflow.py`)**: Orchestrates `guardrail_pii_agent` → `source_harvester_agent` → `graph_rag_agent` → `claim_auditor_agent` → `scoring_agent` → `synthesis_citation_agent` → `policy_output_agent` with conditional safety routing. Uses real `langgraph` when installed, with a compatible offline fallback runner.
- **GraphRAG Pipeline (`app/graph_store.py`, `app/retriever.py`, `app/llamaindex_pipeline.py`)**:
  - **LlamaIndex Integration**: Supports `LlamaParse` OCR, `PDFReader`/`ImageReader`, and `SentenceSplitter` metadata-aware node parsing (with local `pytesseract` + `pypdf` + `BeautifulSoup4` fallback).
  - **Neo4j Knowledge Graph**: Models `Company`, `Document`, `Chunk`, `Claim`, `Authority`, and `CONTRADICTS` edges for multi-hop retrieval (with automatic in-memory NetworkX fallback when Neo4j isn't running).
  - **Hybrid Retrieval**: Dense cosine (`HashingEmbedder` offline default) + `BM25Okapi` + Reciprocal Rank Fusion (`k=60`) + multi-hop graph boost + reranker.
- **Tavily AI Multi-Source Scraping (`app/sources.py`)**: Fetches ESG intelligence from **LinkedIn**, **News**, **SEBI / BRSR**, **SEC EDGAR**, and **Government Authority sites** (EPA/CPCB/MoEFCC/EU). Uses **Tavily AI** when `TAVILY_API_KEY` is configured, transparently falling back to direct SEC EDGAR / Google News RSS / curated demo snapshots.
- **Greenwash Index (0–100) (`app/greenwash_index.py`)**: Weighted deterministic score across Claim Vagueness (20%), Quantitative Evidence Gap (25%), Cross-Source Contradictions (25%), Regulatory Penalties (20%), and Selective Disclosure / Scope 3 (10%).
- **PII Masking & 7-Layer Guardrails (`app/pii.py`, `app/guardrails.py`)**: Redacts emails, phones, SSNs, Indian PANs, Aadhaar, credit cards, API keys, IPv4, and labeled contacts; blocks prompt injections; quarantines adversarial chunks; validates verbatim citations outside the LLM with bounded repair.
- **Interactive Dashboard (`/dashboard`)**: Zero-build single-page dashboard featuring the Greenwash Index gauge, 5-factor breakdown, LangGraph execution trace, contradiction viewer, Knowledge Graph SVG visualization, PII tester, OCR document uploader, and observability metrics.

## Quickstart

```bash
cd greenwatch
cp .env.example .env
pip install -r requirements.txt

# Run automated tests
pytest -v

# Run evaluation benchmark
python3 -m evaluation.run_eval

# Start FastAPI server + Dashboard
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:
- Dashboard: `http://127.0.0.1:8000/dashboard`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

## Docker (API + Neo4j)

```bash
docker compose up --build
```

## Optional API Keys (`.env`)

| Variable | Purpose | Fallback when unset |
|---|---|---|
| `TAVILY_API_KEY` | Live search-engine scraping across LinkedIn, News, SEBI, SEC, Govt | Direct SEC EDGAR / RSS / curated demo |
| `LLAMA_CLOUD_API_KEY` | LlamaParse cloud OCR for scanned ESG PDFs & tables | Local Tesseract OCR + `pypdf` |
| `LLM_API_KEY` (`LLM_MODE=live`) | Live OpenAI-compatible LLM synthesis | Deterministic offline mock LLM |
| `NEO4J_PASSWORD` (`NEO4J_MODE=neo4j`) | Persistent Neo4j Knowledge Graph | In-memory NetworkX multi-hop graph |
