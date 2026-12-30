"""Strict Pydantic v2 schemas for GreenWatch AI."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.pii import PIIMaskingReport

SourceType = Literal["linkedin", "news", "sebi", "sec", "govt", "uploaded_pdf", "adversarial"]
RetrievalMode = Literal["dense", "bm25", "hybrid", "graph_hybrid"]
ScrapeMode = Literal["demo", "live"]
RiskBand = Literal["low", "moderate", "elevated", "high", "unknown"]
VerdictStatus = Literal[
    "greenwash_high_risk",
    "greenwash_moderate_risk",
    "greenwash_low_risk",
    "insufficient_evidence",
    "contradictory_evidence",
    "blocked",
    "error",
]
Confidence = Literal["low", "moderate", "high"]
CitationStatus = Literal["passed", "repaired", "failed", "not_run"]


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    company_id: str
    company_name: str
    source_type: SourceType
    title: str
    date: str
    source_name: str
    url: str = ""
    text: str
    authority_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    fetch_mode: Literal["curated_demo", "live", "uploaded"] = "curated_demo"
    ocr_used: bool = False
    synthetic: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
    pii_redactions: int = 0


class ChunkRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    company_id: str
    company_name: str
    source_type: SourceType
    source_name: str
    title: str
    date: str
    url: str = ""
    section: str = "General"
    page: int = 1
    authority_weight: float = 0.5
    text: str
    token_count: int = 0
    chunk_strategy: str = "metadata_context"
    neighbor_chunk_ids: list[str] = Field(default_factory=list)
    synthetic: bool = True


EvidenceTier = Literal["regulator", "verified", "news", "company", "social"]
CategoryStatus = Literal["ok", "failed", "na"]
ClaimType = Literal["emissions", "energy", "water", "waste", "product", "biodiversity", "general"]


class ClaimEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: EvidenceTier
    stance: Literal[-1, 0, 1]
    relevance: float = Field(ge=0.0, le=1.0)
    quote: str = ""
    published_date: str | None = None
    age_years: float = 3.0
    cluster_id: str = "default"
    reason: str = ""
    url: str = ""
    document_id: str = ""
    chunk_id: str = ""
    effective_weight: float = 0.0
    is_allegation: bool = False
    gated: bool = False
    decided: bool = False
    respondent: str | None = None
    subject: str = "other"
    authority_name: str = ""


class ESGClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    category: str
    claim_type: ClaimType = "general"
    materiality: Literal[1, 2, 3] = 2
    page: int = 1
    entity: str = ""
    period: str | None = None
    statement: str
    source_type: SourceType
    document_id: str
    chunk_id: str
    present: dict[str, bool] = Field(
        default_factory=lambda: {
            "number": False,
            "baseline": False,
            "target_year": False,
            "scope": False,
            "verification": False,
        }
    )
    missing_items: int = 5
    search_queries: list[str] = Field(default_factory=list)
    has_quantified_metric: bool = False
    has_target_year: bool = False
    has_third_party_verification: bool = False
    vague_terms: list[str] = Field(default_factory=list)
    is_marketing_claim: bool = False
    status: Literal["unverified", "supported", "contradicted", "vague"] = "unverified"
    source_status: dict[str, CategoryStatus] = Field(
        default_factory=lambda: {
            "regulator": "ok",
            "verified": "ok",
            "news": "ok",
            "social": "ok",
        }
    )
    judged_evidence: list[ClaimEvidence] = Field(default_factory=list)
    contradiction_prob: float = 0.5
    vagueness_score: float = 1.0
    risk_score: float = 50.0
    coverage: float = 1.0
    evidence_strength: float = 0.0


class Contradiction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contradiction_id: str
    severity: Literal["low", "moderate", "high", "critical"]
    category: str
    summary: str
    claim_document_id: str
    claim_chunk_id: str
    claim_source_type: SourceType
    claim_quote: str
    evidence_document_id: str
    evidence_chunk_id: str
    evidence_source_type: EvidenceTier
    evidence_quote: str
    authority_source: str = ""
    evidence_url: str = ""
    published_date: str | None = None


class EvidenceCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    chunk_id: str
    source_type: str = ""
    source_name: str = ""
    url: str = ""
    page: int | None = None
    quote: str
    stance: Literal["supports", "contradicts", "context", "regulatory_penalty"] = "context"


class GreenwashFactorScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    key: str
    weight: float
    raw_score: float = Field(ge=0.0, le=100.0)
    weighted_score: float = Field(ge=0.0, le=100.0)
    explanation: str


class GreenwashIndex(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=100.0)
    risk_band: RiskBand
    coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    adverse_regulator_override: bool = False
    source_status: dict[str, CategoryStatus] = Field(default_factory=dict)
    formula_note: str = (
        "GWI = Σ(m × R) / Σm where R = 100 × (0.7p + 0.3V), p = (C + 0.5)/(S + C + 1), "
        "V = missing_items/5, w = tier × relevance × 0.5^(age_years/3)."
    )
    disclaimer: str = "Automated screening, not a legal or audit determination."
    factors: list[GreenwashFactorScore] = Field(default_factory=list)
    top_red_flags: list[str] = Field(default_factory=list)
    positive_signals: list[str] = Field(default_factory=list)


class SourceFetchSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: str
    status: Literal["ok", "fallback_demo", "skipped", "error", "failed", "na"]
    fetch_mode: Literal["live", "curated_demo", "uploaded", "none"]
    document_count: int = 0
    note: str = ""
    url: str = ""


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    relation: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphSubgraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str
    company_id: str
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    multi_hop_paths: list[list[str]] = Field(default_factory=list)


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: VerdictStatus
    summary: str
    key_findings: list[str] = Field(default_factory=list)
    evidence: list[EvidenceCitation] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    confidence: Confidence = "low"
    missing_information: list[str] = Field(default_factory=list)
    human_review_required: bool = True


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    usage_source: Literal["provider", "estimated"] = "estimated"
    model: str = "mock"


class WorkflowStepTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node: str
    status: Literal["completed", "skipped", "blocked", "error"]
    latency_ms: float = 0.0
    summary: str = ""


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company_id: str = Field(default="COMP-001", min_length=2, max_length=64)
    company_name: str | None = Field(default=None, max_length=120)
    listings: list[str] = Field(default_factory=list)
    operations: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    query: str = Field(
        default="Audit ESG sustainability claims against SEBI, SEC, news, and government enforcement disclosures.",
        min_length=3,
        max_length=2500,
    )
    sources: list[SourceType] = Field(
        default_factory=lambda: ["linkedin", "news", "sebi", "sec", "govt"]
    )
    scrape_mode: ScrapeMode = "demo"
    retrieval_mode: RetrievalMode | None = None
    prompt_version: Literal["v1", "v2"] | None = None
    top_k: int = Field(default=6, ge=1, le=20)
    graph_hops: int = Field(default=2, ge=1, le=4)
    max_judgments: int = Field(default=40, ge=1, le=500)
    use_reranker: bool | None = None
    mask_pii: bool = True
    simulate_failure: Literal[
        "embedding_failure",
        "retrieval_failure",
        "llm_timeout",
        "llm_rate_limit",
        "malformed_json",
    ] | None = None

    @field_validator("sources")
    @classmethod
    def _filter_allowed_sources(cls, v: list[SourceType]) -> list[SourceType]:
        if not v:
            return ["linkedin", "news", "sebi", "sec", "govt"]
        return v


class PIIMaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=20000)


class ResponseMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    workflow_engine: str
    graph_backend: str
    embedding_backend: str
    retrieval_mode: str
    prompt_version: str
    mock_mode: bool
    provider: str
    model: str
    scrape_mode: str
    latency_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost: float = 0.0
    cost_basis: str = "illustrative_unverified_small_model_placeholder"
    citation_validation: CitationStatus = "not_run"
    repair_attempts: int = 0
    quarantined_chunk_ids: list[str] = Field(default_factory=list)
    guardrail_flags: list[str] = Field(default_factory=list)
    failure_category: str | None = None
    synthetic_data_present: bool = True


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company_id: str
    company_name: str
    masked_query: str
    verdict: VerdictStatus
    summary: str
    key_findings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    confidence: Confidence = "low"
    missing_information: list[str] = Field(default_factory=list)
    human_review_required: bool = True
    greenwash_index: GreenwashIndex
    claims: list[ESGClaim] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    evidence: list[EvidenceCitation] = Field(default_factory=list)
    source_summaries: list[SourceFetchSummary] = Field(default_factory=list)
    pii_report: PIIMaskingReport = Field(default_factory=PIIMaskingReport)
    graph: GraphSubgraph
    workflow_trace: list[WorkflowStepTrace] = Field(default_factory=list)
    retrieval_details: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_articles: list[dict[str, Any]] = Field(default_factory=list)
    verification_errors: list[str] = Field(default_factory=list)
    judge_evaluation: dict[str, Any] | None = None
    metadata: ResponseMetadata


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    version: str
    workflow_engine: str
    graph_backend: str
    llm_mode: str
    mock_mode: bool
    provider: str
    model: str
    embedding_backend: str
    retrieval_mode: str
    prompt_version: str
    ocr_available: bool
    llamaindex_backend: str = "llamaindex-compat"
    ocr_engine: str = "tesseract_pypdf_fallback"
    tavily_configured: bool = False
    llama_cloud_configured: bool = False
    pii_masking_enabled: bool
    corpus_companies: int
    corpus_documents: int
    corpus_chunks: int
    synthetic_demo_only: bool = True
