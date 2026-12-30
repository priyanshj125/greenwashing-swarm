# GreenWatch AI Architecture

```mermaid
flowchart TD
    U[User / Dashboard / API] --> G1[guardrail_pii_agent<br/>Layer 1-3: Validation, Prompt Injection, PII Masking]
    G1 -->|Blocked| P[policy_output_agent<br/>Layer 7: Deterministic Policy & Audit Logs]
    G1 -->|Safe & Masked| S[source_harvester_agent<br/>Tavily AI + LinkedIn + News + SEBI + SEC EDGAR + Govt]
    S --> O[LlamaIndex / Tesseract OCR<br/>+ Metadata-Aware Chunking]
    O --> R[graph_rag_agent<br/>Neo4j / NetworkX Multi-Hop + Dense/BM25/RRF Hybrid<br/>+ Layer 4 Adversarial Quarantine]
    R --> A[claim_auditor_agent<br/>ESG Claim Extraction & Cross-Source Contradictions]
    A --> IDX[scoring_agent<br/>Deterministic Greenwash Index 0-100]
    IDX --> SYN[synthesis_citation_agent<br/>LLM v2 Prompt + Strict Pydantic JSON<br/>+ Verbatim CitationValidator + Bounded Repair]
    SYN --> P
    P --> OUT[FastAPI Response & Interactive Dashboard]
```

## Key Subsystems

- **Multi-Agent LangGraph Workflow (`app/workflow.py`)**: Compiled `StateGraph` with conditional routing on guardrail trip; automatically falls back to a compatible state runner if `langgraph` is not installed offline.
- **GraphRAG Pipeline (`app/graph_store.py`, `app/retriever.py`, `app/llamaindex_pipeline.py`)**:
  - **OCR & Parsing**: LlamaParse / LlamaIndex File Readers when configured, falling back to `pytesseract` + `pypdf` + `BeautifulSoup4`.
  - **Chunking**: Metadata-aware splitting (`metadata_context` / `llamaindex` `SentenceSplitter`) preserving company, source type, date, section, authority weight, and neighbor chunk links.
  - **Knowledge Graph**: Neo4j (`Company -> HAS_DOCUMENT -> Document -> ISSUED_BY -> Authority`, `CONTRADICTS`, `MADE_CLAIM`, `EVIDENCES`) with automatic NetworkX multi-hop fallback.
  - **Hybrid Search**: Dense cosine (`HashingEmbedder` default, optional SentenceTransformers) + BM25Okapi + Reciprocal Rank Fusion (`k=60`) + multi-hop graph boost + reranker.
- **Multi-Source Scraping (`app/sources.py`)**: Prefers **Tavily AI Search API** when `TAVILY_API_KEY` is configured, with direct fallbacks for SEC EDGAR, Google News RSS, and curated demo snapshots.
- **Greenwash Index (`app/greenwash_index.py`)**: Deterministic weighted 0–100 score across 5 auditable factors.
