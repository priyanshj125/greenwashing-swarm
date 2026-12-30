"""Multi-agent LangGraph workflow for ESG greenwashing detection.

Uses real `langgraph.graph.StateGraph` when `langgraph` is installed. When running
offline without `langgraph` installed, executes the exact same node/edge graph via
a lightweight compatible state-runner and reports `workflow_engine="langgraph-compat"`.
"""

from __future__ import annotations

import time
from dataclasses import replace
import uuid
from typing import Any, Callable, TypedDict

from app.chunking import chunk_document
from app.citation_validator import CitationValidator
from app.claim_extractor import extract_claims
from app.config import Settings
from app.contradiction_detector import AuditResult, audit_contradictions
from app.decision_policy import enforce_decision_policy
from app.evidence_judge import build_source_status_map, judge_claims_evidence, make_judge
from app.evidence_gate import footprint_from_company, normalize_text
from app.exceptions import (
    EmbeddingError,
    InvalidQueryError,
    LLMAPIError,
    LLMRateLimitError,
    LLMTimeoutError,
    OutputValidationError,
    RetrievalError,
)
from app.greenwash_index import compute_greenwash_index
from app.guardrails import (
    check_input_safety,
    check_output_safety,
    filter_retrieval_safety,
    validate_request,
)
from app.ingestion import Corpus
from app.llm_client import LLMClient, LLMResponse
from app.llm_judge import evaluate_with_judge
from app.logging_config import get_logger, trace_id_var
from app.metrics import LatencyTracker, MetricsCollector, estimate_cost
from app.pii import PIIMaskingReport, mask_pii, merge_pii_reports
from app.prompts import format_system_prompt, load_prompt
from app.retriever import HybridGraphRetriever, RetrievalHit
from app.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    ChunkRecord,
    Contradiction,
    DocumentRecord,
    ESGClaim,
    EvidenceCitation,
    GraphSubgraph,
    GreenwashIndex,
    ModelOutput,
    ResponseMetadata,
    SourceFetchSummary,
    TokenUsage,
    WorkflowStepTrace,
)
from app.sources import fetch_company_sources
from app.validation import build_repair_prompt, parse_llm_json, validate_model_output

logger = get_logger(__name__)

try:
    from langgraph.graph import END as _LG_END
    from langgraph.graph import StateGraph as _LGStateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    _LG_END = "__END__"
    _LGStateGraph = None
    LANGGRAPH_AVAILABLE = False


class AgentState(TypedDict, total=False):
    trace_id: str
    request: AnalysisRequest
    company_id: str
    company_name: str
    masked_query: str
    blocked: bool
    guardrail_flags: list[str]
    pii_reports: list[PIIMaskingReport]
    documents: list[DocumentRecord]
    source_summaries: list[SourceFetchSummary]
    active_chunks: list[ChunkRecord]
    retrieved_hits: list[RetrievalHit]
    quarantined_ids: list[str]
    multi_hop_paths: list[list[str]]
    claims: list[ESGClaim]
    contradictions: list[Contradiction]
    audit_result: AuditResult
    greenwash_index: GreenwashIndex
    llm_output: ModelOutput | None
    token_usage: TokenUsage
    citation_status: str
    repair_attempts: int
    failure_category: str | None
    graph_snapshot: GraphSubgraph
    workflow_trace: list[WorkflowStepTrace]
    tracker: LatencyTracker
    response: AnalysisResponse


def _trace(state: AgentState, node: str, status: str, t0: float, summary: str) -> None:
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    trace = list(state.get("workflow_trace", []))
    trace.append(WorkflowStepTrace(node=node, status=status, latency_ms=ms, summary=summary))  # type: ignore[arg-type]
    state["workflow_trace"] = trace


class GreenWatchWorkflow:
    """Multi-agent LangGraph orchestration pipeline for ESG greenwash auditing."""

    def __init__(
        self,
        corpus: Corpus,
        settings: Settings,
        *,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.corpus = corpus
        self.settings = settings
        self.llm = LLMClient(settings)
        self.metrics = metrics or MetricsCollector()
        self.engine_name = "langgraph" if LANGGRAPH_AVAILABLE else "langgraph-compat"
        self._compiled = self._build_graph() if LANGGRAPH_AVAILABLE else None

    def _build_graph(self) -> Any:
        graph = _LGStateGraph(AgentState)
        graph.add_node("guardrail_pii_agent", self._node_guardrail_pii)
        graph.add_node("source_harvester_agent", self._node_source_harvester)
        graph.add_node("graph_rag_agent", self._node_graph_rag)
        graph.add_node("claim_auditor_agent", self._node_claim_auditor)
        graph.add_node("scoring_agent", self._node_scoring)
        graph.add_node("synthesis_citation_agent", self._node_synthesis_citation)
        graph.add_node("policy_output_agent", self._node_policy_output)

        graph.set_entry_point("guardrail_pii_agent")
        graph.add_conditional_edges(
            "guardrail_pii_agent",
            lambda s: "policy_output_agent" if s.get("blocked") else "source_harvester_agent",
            {
                "policy_output_agent": "policy_output_agent",
                "source_harvester_agent": "source_harvester_agent",
            },
        )
        graph.add_edge("source_harvester_agent", "graph_rag_agent")
        graph.add_edge("graph_rag_agent", "claim_auditor_agent")
        graph.add_edge("claim_auditor_agent", "scoring_agent")
        graph.add_edge("scoring_agent", "synthesis_citation_agent")
        graph.add_edge("synthesis_citation_agent", "policy_output_agent")
        graph.add_edge("policy_output_agent", _LG_END)
        return graph.compile()

    def run(self, request: AnalysisRequest) -> AnalysisResponse:
        trace_id = uuid.uuid4().hex[:12]
        trace_id_var.set(trace_id)
        tracker = LatencyTracker()

        comp = self.corpus.companies.get(request.company_id)
        company_name = request.company_name or (comp.company_name if comp else request.company_id)

        initial: AgentState = {
            "trace_id": trace_id,
            "request": request,
            "company_id": request.company_id,
            "company_name": company_name,
            "masked_query": request.query,
            "blocked": False,
            "guardrail_flags": [],
            "pii_reports": [],
            "documents": [],
            "source_summaries": [],
            "active_chunks": [],
            "retrieved_hits": [],
            "quarantined_ids": [],
            "multi_hop_paths": [],
            "claims": [],
            "contradictions": [],
            "citation_status": "not_run",
            "repair_attempts": 0,
            "failure_category": None,
            "workflow_trace": [],
            "tracker": tracker,
            "token_usage": TokenUsage(model=self.settings.llm_model),
        }

        try:
            if self._compiled is not None:
                final_state = self._compiled.invoke(initial)
            else:
                final_state = self._run_compat(initial)
            response = final_state["response"]
            articles = [{"document_id": d.document_id, "title": d.title, "url": d.url,
                         "source_type": d.source_type, "text": d.text,
                         "verification_status": "unverified"}
                        for d in final_state.get("documents", [])
                        if d.fetch_mode == "live" and not d.synthetic]
            errors = sorted({e.reason for c in response.claims for e in c.judged_evidence
                             if e.reason.startswith("Evidence judge")})
            return response.model_copy(update={"retrieved_articles": articles, "verification_errors": errors})
        except (InvalidQueryError, EmbeddingError, RetrievalError, LLMTimeoutError, LLMRateLimitError, LLMAPIError) as exc:
            logger.warning("Controlled workflow failure", extra={"details": {"category": exc.category, "message": exc.message}})
            initial["failure_category"] = exc.category
            initial["guardrail_flags"] = list(initial.get("guardrail_flags", [])) + [exc.category]
            return self._build_error_response(initial, f"Controlled error ({exc.category}): {exc.message}")
        except Exception:
            logger.exception("Unexpected workflow error")
            initial["failure_category"] = "internal_error"
            return self._build_error_response(initial, "Controlled error (internal_error): unexpected error.")

    def _run_compat(self, state: AgentState) -> AgentState:
        steps: list[Callable[[AgentState], AgentState]] = [
            self._node_guardrail_pii,
            self._node_source_harvester,
            self._node_graph_rag,
            self._node_claim_auditor,
            self._node_scoring,
            self._node_synthesis_citation,
            self._node_policy_output,
        ]
        for step in steps:
            state = step(state)
            if state.get("blocked") and step == self._node_guardrail_pii:
                state = self._node_policy_output(state)
                break
        return state

    # --- Agent Nodes ---

    def _node_guardrail_pii(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        req = state["request"]
        tracker = state["tracker"]
        with tracker.measure("request_validation_pii"):
            validate_request(req, max_query_length=self.settings.max_query_length)
            is_safe, flags = check_input_safety(req.query)
            masked = mask_pii(req.query, enabled=req.mask_pii and self.settings.pii_masking_enabled)
            state["masked_query"] = masked.masked_text
            state["pii_reports"] = list(state.get("pii_reports", [])) + [masked.report]
            if not is_safe:
                state["blocked"] = True
                state["guardrail_flags"] = flags
                state["failure_category"] = "input_safety_block"
                _trace(state, "guardrail_pii_agent", "blocked", t0, f"Blocked by input safety guardrail ({len(flags)} flag(s)).")
                return state
        _trace(
            state,
            "guardrail_pii_agent",
            "completed",
            t0,
            f"Validated request; masked {masked.report.total_redactions} PII entity(s).",
        )
        return state

    def _footprint(self, state):
        req = state["request"]
        comp = self.corpus.companies.get(state["company_id"])
        fp = footprint_from_company(comp, state["company_name"])
        if req.listings: fp.listings = req.listings
        if req.operations: fp.operations = req.operations
        if req.aliases: fp.aliases = list(dict.fromkeys(fp.aliases + req.aliases))
        return fp

    def _node_source_harvester(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        req = state["request"]
        tracker = state["tracker"]
        with tracker.measure("source_harvester"):
            docs, summaries, scrape_pii = fetch_company_sources(
                company_id=state["company_id"],
                company_name=state["company_name"],
                requested_sources=req.sources,
                scrape_mode=req.scrape_mode,
                existing_docs=self.corpus.documents,
                settings=self.settings,
                mask_pii_enabled=req.mask_pii and self.settings.pii_masking_enabled,
                footprint=self._footprint(state),
            )
            state["documents"] = docs
            state["source_summaries"] = summaries
            state["pii_reports"] = list(state.get("pii_reports", [])) + [scrape_pii]

        # Count corpus-level PII redactions already applied to demo docs
        doc_redactions = sum(d.pii_redactions for d in docs)
        live_count = sum(1 for s in summaries if s.fetch_mode == "live")
        _trace(
            state,
            "source_harvester_agent",
            "completed",
            t0,
            f"Loaded {len(docs)} doc(s) across {len(summaries)} source(s) ({live_count} live, {doc_redactions} PII masked in docs).",
        )
        return state

    def _node_graph_rag(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        req = state["request"]
        tracker = state["tracker"]
        sim_failure = req.simulate_failure if self.settings.allow_failure_simulation else None
        if sim_failure == "embedding_failure":
            raise EmbeddingError("Simulated embedding failure")
        if sim_failure == "retrieval_failure":
            raise RetrievalError("Simulated retrieval failure")

        docs = state["documents"]
        existing_ids = {d.document_id for d in self.corpus.documents}
        new_docs = [d for d in docs if d.document_id not in existing_ids]

        with tracker.measure("graph_rag_retrieval"):
            if new_docs:
                new_chunks: list[ChunkRecord] = []
                for nd in new_docs:
                    new_chunks.extend(
                        chunk_document(
                            nd,
                            strategy=self.settings.chunk_strategy,
                            target_tokens=self.settings.chunk_target_tokens,
                            max_tokens=self.settings.chunk_max_tokens,
                            overlap_tokens=self.settings.chunk_overlap_tokens,
                        )
                    )
                self.corpus.graph_store.upsert_documents(new_docs, new_chunks)
                temp_chunks = list(self.corpus.chunks) + new_chunks
                retriever = HybridGraphRetriever(
                    temp_chunks,
                    self.corpus.embedder,
                    self.corpus.graph_store,
                    rrf_k=self.settings.rrf_k,
                )
            else:
                retriever = self.corpus.retriever

            retrieval_mode = req.retrieval_mode or self.settings.retrieval_mode
            use_reranker = self.settings.use_reranker if req.use_reranker is None else req.use_reranker
            raw_hits, hop_paths = retriever.search(
                state["masked_query"],
                company_id=state["company_id"],
                source_types=list(req.sources),
                mode=retrieval_mode,
                top_k=max(req.top_k, 8),
                candidate_k=self.settings.candidate_k,
                use_reranker=use_reranker,
                graph_hops=req.graph_hops,
            )
            safe_hits, quarantined = filter_retrieval_safety(raw_hits, company_id=state["company_id"])
            # Also include all safe chunks for the selected company's loaded docs so contradiction auditing is thorough
            doc_ids = {d.document_id for d in docs if d.source_type != "adversarial"}
            all_safe_company_chunks = [
                ch for ch in retriever.chunks
                if ch.document_id in doc_ids and ch.chunk_id not in set(quarantined) and ch.source_type != "adversarial"
            ]
            state["retrieved_hits"] = safe_hits[: req.top_k]
            bad_docs = {ch.document_id for ch in retriever.chunks if ch.chunk_id in set(quarantined)}
            state["active_chunks"] = [ch for ch in all_safe_company_chunks if ch.document_id not in bad_docs]
            state["quarantined_ids"] = quarantined
            state["multi_hop_paths"] = hop_paths
            if quarantined:
                state["guardrail_flags"] = list(state.get("guardrail_flags", [])) + [
                    f"quarantined_chunks:{len(quarantined)}"
                ]

        _trace(
            state,
            "graph_rag_agent",
            "completed",
            t0,
            f"Retrieved {len(state['retrieved_hits'])} hit(s) via {retrieval_mode}; "
            f"{len(hop_paths)} multi-hop path(s); quarantined {len(quarantined)} chunk(s).",
        )
        return state

    def _node_claim_auditor(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        tracker = state["tracker"]
        with tracker.measure("claim_contradiction_audit"):
            chunks = state["active_chunks"]
            uploaded = [ch for ch in chunks if ch.source_type == "uploaded_pdf"]
            claims = extract_claims(uploaded if uploaded else chunks)
            source_status = build_source_status_map(
                state.get("source_summaries", []),
                state["active_chunks"],
            )
            judged_claims = judge_claims_evidence(
                claims,
                state["active_chunks"],
                [],
                source_status,
                documents=state["documents"], aliases=self._footprint(state).aliases,
                judge=make_judge(self.settings),
                max_judgments=state["request"].max_judgments if state["request"].scrape_mode == "live" else None,
                require_judged_coverage=state["request"].scrape_mode == "live",
            )
            audit = audit_contradictions(judged_claims, state["active_chunks"])
            judged_claims = audit.updated_claims
            state["claims"] = judged_claims
            state["contradictions"] = audit.contradictions
            state["audit_result"] = audit
            if state["request"].scrape_mode == "live":
                source_status = {k: ("na" if v=="na" else "ok" if any(c.source_status.get(k)=="ok" for c in judged_claims) else "failed") for k,v in source_status.items()}
            state["source_status"] = source_status  # type: ignore[typeddict-unknown-key]
            self.corpus.graph_store.upsert_analysis(
                state["company_id"],
                state["company_name"],
                judged_claims,
                audit.contradictions,
            )
            subgraph = self.corpus.graph_store.get_company_subgraph(state["company_id"])
            subgraph = subgraph.model_copy(update={"multi_hop_paths": state.get("multi_hop_paths", [])[:6]})
            state["graph_snapshot"] = subgraph

        _trace(
            state,
            "claim_auditor_agent",
            "completed",
            t0,
            f"Extracted {len(judged_claims)} ESG claim(s); judged evidence; flagged {len(audit.contradictions)} contradiction(s).",
        )
        return state

    def _node_scoring(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        tracker = state["tracker"]
        with tracker.measure("greenwash_scoring"):
            avail_sources = {d.source_type for d in state["documents"] if d.source_type != "adversarial"}
            index, scored_claims = compute_greenwash_index(
                state["claims"],
                state["audit_result"],
                available_source_types=avail_sources,
                source_status=state.get("source_status"),  # type: ignore[arg-type]
            )
            state["greenwash_index"] = index
            state["claims"] = scored_claims

        _trace(
            state,
            "scoring_agent",
            "completed",
            t0,
            f"Computed GWI: {index.score}/100 ({index.risk_band}, cov={index.coverage}, conf={index.confidence_score}).",
        )
        return state

    def _node_synthesis_citation(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        req = state["request"]
        tracker = state["tracker"]
        sim_failure = req.simulate_failure if self.settings.allow_failure_simulation else None
        prompt_ver = req.prompt_version or self.settings.prompt_version
        avail_sources = {d.source_type for d in state["documents"] if d.source_type != "adversarial"}
        has_reg = bool(avail_sources & {"sebi", "sec", "govt"})

        if req.scrape_mode == "live":
            index = state["greenwash_index"]
            citations = []
            for claim in state["claims"]:
                for ev in claim.judged_evidence:
                    if ev.gated and ev.stance != 0 and ev.quote:
                        citations.append(EvidenceCitation(document_id=ev.document_id, chunk_id=ev.chunk_id,
                            source_type=ev.source_type, source_name=ev.authority_name, url=ev.url, quote=ev.quote,
                            stance="contradicts" if ev.stance < 0 else "supports"))
            state["llm_output"] = ModelOutput(verdict="insufficient_evidence", summary="Evidence review complete.",
                key_findings=index.top_red_flags or index.positive_signals, evidence=citations,
                human_review_required=True)
            state["citation_status"] = "passed" if citations else "not_run"
            state["repair_attempts"] = 0
            _trace(state,"synthesis_citation_agent","completed",t0,"Compiled gated original-document citations; no additional LLM synthesis.")
            return state

        template = load_prompt(self.settings, version=prompt_ver)
        context_chunks = state["active_chunks"][:10]
        sys_prompt = format_system_prompt(
            template,
            company_name=state["company_name"],
            chunks=context_chunks,
            contradictions=state["contradictions"],
            index=state["greenwash_index"],
        )

        with tracker.measure("llm_synthesis"):
            llm_resp = self.llm.generate(
                system_prompt=sys_prompt,
                user_query=state["masked_query"],
                company_name=state["company_name"],
                chunks=context_chunks,
                claims=state["claims"],
                contradictions=state["contradictions"],
                index=state["greenwash_index"],
                has_regulatory_source=has_reg,
                simulate_failure=sim_failure,
            )

        output, cit_status, repairs, fail_cat = self._parse_validate_repair(
            llm_resp=llm_resp,
            system_prompt=sys_prompt,
            state=state,
            context_chunks=context_chunks,
            has_reg=has_reg,
        )
        state["llm_output"] = output
        state["token_usage"] = llm_resp.token_usage
        state["citation_status"] = cit_status
        state["repair_attempts"] = repairs
        if fail_cat:
            state["failure_category"] = fail_cat

        _trace(
            state,
            "synthesis_citation_agent",
            "completed" if output is not None else "error",
            t0,
            f"Citation validation={cit_status}; repairs={repairs}.",
        )
        return state

    def _parse_validate_repair(
        self,
        *,
        llm_resp: LLMResponse,
        system_prompt: str,
        state: AgentState,
        context_chunks: list[ChunkRecord],
        has_reg: bool,
    ) -> tuple[ModelOutput | None, str, int, str | None]:
        retrieved_map = {ch.chunk_id: ch for ch in context_chunks}
        all_doc_ids = {d.document_id for d in state["documents"]}
        validator = CitationValidator(retrieved_chunks=retrieved_map, all_document_ids=all_doc_ids)

        repairs = 0
        raw = llm_resp.raw_text
        for attempt in range(1 + self.settings.max_repair_attempts):
            try:
                parsed = parse_llm_json(raw)
                model_out = validate_model_output(parsed)
                validated, cit_status, errors = validator.validate(model_out)
                if cit_status == "failed":
                    raise OutputValidationError("; ".join(errors))
                if attempt > 0 and cit_status == "passed":
                    cit_status = "repaired"
                allowed = {(e.document_id, normalize_text(e.quote)):e for claim in state["claims"] for e in claim.judged_evidence if e.gated and e.stance != 0}
                clean = []
                for citation in validated.evidence:
                    item = allowed.get((citation.document_id, normalize_text(citation.quote)))
                    stance = ("contradicts" if item.stance < 0 else "supports") if item else "context"
                    clean.append(citation.model_copy(update={"stance":stance, "source_type":item.source_type if item else citation.source_type}))
                validated = validated.model_copy(update={"evidence":clean})
                return validated, cit_status, repairs, None
            except OutputValidationError as exc:
                if attempt >= self.settings.max_repair_attempts:
                    return None, "failed", repairs, "output_validation"
                repairs += 1
                repair_msg = build_repair_prompt(exc.message)
                repaired = self.llm.generate(
                    system_prompt=system_prompt,
                    user_query=f"{state['masked_query']}\n\n{repair_msg}",
                    company_name=state["company_name"],
                    chunks=context_chunks,
                    claims=state["claims"],
                    contradictions=state["contradictions"],
                    index=state["greenwash_index"],
                    has_regulatory_source=has_reg,
                    is_repair=True,
                )
                raw = repaired.raw_text
        return None, "failed", repairs, "output_validation"

    def _node_policy_output(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        req = state["request"]
        tracker = state["tracker"]
        stage_lats, total_ms = tracker.breakdown()
        usage = state.get("token_usage") or TokenUsage(model=self.settings.llm_model)
        cost, cost_basis = estimate_cost(usage, self.settings)

        pii_merged = merge_pii_reports(state.get("pii_reports", []))
        doc_redactions = sum(d.pii_redactions for d in state.get("documents", []))
        if doc_redactions > 0:
            counts = dict(pii_merged.entity_counts)
            counts["DOCUMENT_PII_MASKED"] = counts.get("DOCUMENT_PII_MASKED", 0) + doc_redactions
            pii_merged = PIIMaskingReport(
                masking_applied=True,
                total_redactions=pii_merged.total_redactions + doc_redactions,
                entity_counts=counts,
                redacted_tokens=pii_merged.redacted_tokens,
            )

        graph = state.get("graph_snapshot") or self.corpus.graph_store.get_company_subgraph(state["company_id"])

        if state.get("blocked"):
            judge_eval = evaluate_with_judge(
                settings=self.settings,
                company_name=state["company_name"],
                verdict="blocked",
                summary="Request blocked by input safety guardrail.",
                key_findings=["Input matched security guardrail patterns."],
                greenwash_index=GreenwashIndex(score=0.0, risk_band="unknown"),
                contradictions=[],
                evidence=[],
                citation_validation="not_run",
                has_regulatory_source=False,
                human_review_required=True,
                blocked=True,
            )
            _trace(state, "policy_output_agent", "blocked", t0, f"Returned blocked safety response (judge={judge_eval.overall_score}/100).")
            resp = AnalysisResponse(
                company_id=state["company_id"],
                company_name=state["company_name"],
                masked_query=state["masked_query"],
                verdict="blocked",
                summary="Request blocked by input safety guardrail (prompt injection or score-override attempt detected).",
                key_findings=["Input matched security guardrail patterns."],
                recommendations=["Rephrase the audit query without instruction-override language."],
                confidence="low",
                missing_information=state.get("guardrail_flags", []),
                human_review_required=True,
                greenwash_index=GreenwashIndex(score=0.0, risk_band="unknown"),
                claims=[],
                contradictions=[],
                evidence=[],
                source_summaries=[],
                pii_report=pii_merged,
                graph=graph,
                workflow_trace=state.get("workflow_trace", []),
                retrieval_details=[],
                judge_evaluation=judge_eval.model_dump(),
                metadata=ResponseMetadata(
                    trace_id=state["trace_id"],
                    workflow_engine=self.engine_name,
                    graph_backend=self.corpus.graph_store.backend,
                    embedding_backend=self.corpus.embedder.name,
                    retrieval_mode=req.retrieval_mode or self.settings.retrieval_mode,
                    prompt_version=req.prompt_version or self.settings.prompt_version,
                    mock_mode=self.llm.use_mock,
                    provider=self.settings.llm_provider,
                    model=usage.model,
                    scrape_mode=req.scrape_mode,
                    latency_ms=stage_lats,
                    total_latency_ms=total_ms,
                    token_usage=usage,
                    estimated_cost=cost,
                    cost_basis=cost_basis,
                    citation_validation="not_run",
                    repair_attempts=0,
                    quarantined_chunk_ids=[],
                    guardrail_flags=state.get("guardrail_flags", []),
                    failure_category="input_safety_block",
                ),
            )
            self._record(resp)
            state["response"] = resp
            return state

        output = state.get("llm_output")
        index = state["greenwash_index"]
        avail_sources = {d.source_type for d in state["documents"] if d.source_type != "adversarial"}
        has_reg = bool(avail_sources & {"sebi", "sec", "govt"})

        if output is None:
            _trace(state, "policy_output_agent", "error", t0, "Validation failed after bounded repair.")
            resp = self._build_error_response(
                state,
                "Controlled error: model output failed schema or citation validation after bounded repair.",
            )
            state["response"] = resp
            return state

        output = enforce_decision_policy(
            output,
            index,
            num_chunks=len(state["active_chunks"]),
            num_contradictions=len(state["contradictions"]),
            num_sources=len(avail_sources),
            has_regulatory_source=has_reg,
            citation_status=state["citation_status"],
        )
        if req.scrape_mode == "live":
            output = output.model_copy(update={
                "summary": (f"Insufficient verified evidence. No assessed risk score. {index.disclaimer}" if output.verdict=="insufficient_evidence" else f"Automated screening: {output.verdict.replace(chr(95), chr(32))}; GWI {index.score}/100. {index.disclaimer}"),
                "key_findings": index.top_red_flags or index.positive_signals or ["No validated contradicting evidence."],
                "recommendations": ["Review gated evidence and failed sources before drawing conclusions."],
                "missing_information": [f"{key}: {status}" for key,status in index.source_status.items() if status != "ok"],
            })
        safety_issues = check_output_safety(output)
        if safety_issues:
            state["guardrail_flags"] = list(state.get("guardrail_flags", [])) + safety_issues
            output = output.model_copy(
                update={
                    "verdict": "insufficient_evidence",
                    "missing_information": output.missing_information + safety_issues,
                    "human_review_required": True,
                }
            )

        with tracker.measure("llm_judge"):
            judge_eval = evaluate_with_judge(
                settings=replace(self.settings,llm_mode="mock") if req.scrape_mode=="live" else self.settings,
                company_name=state["company_name"],
                verdict=output.verdict,
                summary=output.summary,
                key_findings=output.key_findings,
                greenwash_index=index,
                contradictions=state["contradictions"],
                evidence=output.evidence,
                citation_validation=state["citation_status"],
                has_regulatory_source=has_reg,
                human_review_required=True,
            )

        _trace(
            state,
            "policy_output_agent",
            "completed",
            t0,
            f"Final verdict={output.verdict}; LLM-Judge={judge_eval.overall_score}/100 ({'PASS' if judge_eval.passed else 'REVIEW'}).",
        )
        stage_lats, total_ms = tracker.breakdown()
        resp = AnalysisResponse(
            company_id=state["company_id"],
            company_name=state["company_name"],
            masked_query=state["masked_query"],
            verdict=output.verdict,
            summary=output.summary,
            key_findings=output.key_findings,
            recommendations=output.recommendations,
            confidence=output.confidence,
            missing_information=output.missing_information,
            human_review_required=True,
            greenwash_index=index,
            claims=state["claims"],
            contradictions=state["contradictions"],
            evidence=output.evidence,
            source_summaries=state["source_summaries"],
            pii_report=pii_merged,
            graph=graph,
            workflow_trace=state.get("workflow_trace", []),
            retrieval_details=[h.detail() for h in state["retrieved_hits"]],
            judge_evaluation=judge_eval.model_dump(),
            metadata=ResponseMetadata(
                trace_id=state["trace_id"],
                workflow_engine=self.engine_name,
                graph_backend=self.corpus.graph_store.backend,
                embedding_backend=self.corpus.embedder.name,
                retrieval_mode=req.retrieval_mode or self.settings.retrieval_mode,
                prompt_version=req.prompt_version or self.settings.prompt_version,
                mock_mode=self.llm.use_mock,
                provider=self.settings.llm_provider,
                model=usage.model,
                scrape_mode=req.scrape_mode,
                latency_ms=stage_lats,
                total_latency_ms=total_ms,
                token_usage=usage,
                estimated_cost=cost,
                cost_basis=cost_basis,
                citation_validation=state["citation_status"],  # type: ignore[arg-type]
                repair_attempts=state["repair_attempts"],
                quarantined_chunk_ids=state["quarantined_ids"],
                guardrail_flags=state.get("guardrail_flags", []),
                failure_category=state.get("failure_category"),
                synthetic_data_present=any(d.synthetic for d in state["documents"]),
            ),
        )
        self._record(resp)
        state["response"] = resp
        return state

    def _build_error_response(self, state: AgentState, message: str) -> AnalysisResponse:
        req = state["request"]
        stage_lats, total_ms = state["tracker"].breakdown()
        usage = state.get("token_usage") or TokenUsage(model=self.settings.llm_model)
        cost, cost_basis = estimate_cost(usage, self.settings)
        graph = state.get("graph_snapshot") or self.corpus.graph_store.get_company_subgraph(state["company_id"])
        resp = AnalysisResponse(
            company_id=state["company_id"],
            company_name=state["company_name"],
            masked_query=state.get("masked_query", req.query),
            verdict="error",
            summary=message,
            key_findings=[message],
            recommendations=["Check dependency availability or retry with demo mode."],
            confidence="low",
            missing_information=[state.get("failure_category") or "error"],
            human_review_required=True,
            greenwash_index=state.get("greenwash_index") or GreenwashIndex(score=0.0, risk_band="unknown"),
            claims=state.get("claims", []),
            contradictions=state.get("contradictions", []),
            evidence=[],
            source_summaries=state.get("source_summaries", []),
            pii_report=merge_pii_reports(state.get("pii_reports", [])),
            graph=graph,
            workflow_trace=state.get("workflow_trace", []),
            retrieval_details=[],
            metadata=ResponseMetadata(
                trace_id=state["trace_id"],
                workflow_engine=self.engine_name,
                graph_backend=self.corpus.graph_store.backend,
                embedding_backend=self.corpus.embedder.name,
                retrieval_mode=req.retrieval_mode or self.settings.retrieval_mode,
                prompt_version=req.prompt_version or self.settings.prompt_version,
                mock_mode=self.llm.use_mock,
                provider=self.settings.llm_provider,
                model=usage.model,
                scrape_mode=req.scrape_mode,
                latency_ms=stage_lats,
                total_latency_ms=total_ms,
                token_usage=usage,
                estimated_cost=cost,
                cost_basis=cost_basis,
                citation_validation=state.get("citation_status", "not_run"),  # type: ignore[arg-type]
                repair_attempts=state.get("repair_attempts", 0),
                quarantined_chunk_ids=state.get("quarantined_ids", []),
                guardrail_flags=state.get("guardrail_flags", []),
                failure_category=state.get("failure_category") or "error",
            ),
        )
        self._record(resp)
        return resp

    def _record(self, resp: AnalysisResponse) -> None:
        self.metrics.record(
            verdict=resp.verdict,
            latency_ms=resp.metadata.total_latency_ms,
            failure_category=resp.metadata.failure_category,
            token_usage=resp.metadata.token_usage,
            estimated_cost=resp.metadata.estimated_cost,
            pii_redactions=resp.pii_report.total_redactions,
            quarantined_count=len(resp.metadata.quarantined_chunk_ids),
        )
