"""FastAPI backend for GreenWatch AI — serves API endpoints and built-in dashboard."""

from __future__ import annotations

import hashlib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app import __version__
from app.config import Settings, get_settings
from app.exceptions import OCRError
from app.ingestion import Corpus, load_corpus
from app.llamaindex_pipeline import get_llamaindex_status
from app.logging_config import configure_logging, get_logger
from app.metrics import MetricsCollector
from app.ocr import extract_text_from_bytes, is_ocr_available
from app.pii import PIIMaskingReport, mask_pii
from app.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    DocumentRecord,
    HealthResponse,
    PIIMaskRequest,
    SourceType,
)
from app.workflow import GreenWatchWorkflow

logger = get_logger(__name__)


class AppState:
    def __init__(
        self,
        settings: Settings,
        corpus: Corpus,
        workflow: GreenWatchWorkflow,
        metrics: MetricsCollector,
    ) -> None:
        self.settings = settings
        self.corpus = corpus
        self.workflow = workflow
        self.metrics = metrics


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    metrics = MetricsCollector()
    corpus = load_corpus(cfg)
    workflow = GreenWatchWorkflow(corpus, cfg, metrics=metrics)
    state = AppState(cfg, corpus, workflow, metrics)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info(
            "GreenWatch AI started",
            extra={
                "details": {
                    "workflow_engine": workflow.engine_name,
                    "graph_backend": corpus.graph_store.backend,
                    "companies": len(corpus.companies),
                }
            },
        )
        yield
        corpus.graph_store.close()

    application = FastAPI(
        title="GreenWatch AI — ESG Greenwashing Detection Platform",
        description=(
            "Multi-agent LangGraph workflow with GraphRAG (Neo4j + Hybrid Search), "
            "LlamaIndex OCR pipeline, Tavily AI multi-source scraping (LinkedIn, News, SEBI, SEC, Govt), "
            "PII masking, 7-layer guardrails, and Greenwash Index dashboard."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    application.state.gw = state

    @application.exception_handler(Exception)
    async def _unhandled(_req: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Secrets and stack traces are withheld."},
        )

    @application.get("/", tags=["system"])
    def root() -> dict[str, Any]:
        return {
            "service": "GreenWatch AI",
            "version": __version__,
            "dashboard": "/dashboard",
            "docs": "/docs",
            "endpoints": {
                "health": "/health",
                "companies": "/companies",
                "analyze": "/analyze",
                "ingest_document": "/ingest/document",
                "graph": "/graph/{company_id}",
                "pii_mask": "/pii/mask",
                "documents": "/documents",
                "metrics": "/metrics",
            },
        }

    @application.get("/dashboard", include_in_schema=False)
    def dashboard() -> FileResponse:
        html_path = cfg.static_dir / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI file not found.")
        return FileResponse(html_path, media_type="text/html")

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        s: AppState = application.state.gw
        li = get_llamaindex_status()
        return HealthResponse(
            status="ok",
            version=__version__,
            workflow_engine=s.workflow.engine_name,
            graph_backend=s.corpus.graph_store.backend,
            llm_mode=s.settings.llm_mode,
            mock_mode=s.workflow.llm.use_mock,
            provider=s.settings.llm_provider,
            model=s.settings.llm_model,
            embedding_backend=s.corpus.embedder.name,
            retrieval_mode=s.settings.retrieval_mode,
            prompt_version=s.settings.prompt_version,
            ocr_available=is_ocr_available(),
            llamaindex_backend=li.backend_name,
            ocr_engine=li.ocr_engine,
            tavily_configured=bool(s.settings.tavily_api_key),
            llama_cloud_configured=bool(s.settings.llama_cloud_api_key),
            pii_masking_enabled=s.settings.pii_masking_enabled,
            corpus_companies=len(s.corpus.companies),
            corpus_documents=len(s.corpus.documents),
            corpus_chunks=len(s.corpus.chunks),
            synthetic_demo_only=True,
        )

    @application.get("/companies", tags=["corpus"])
    def list_companies() -> dict[str, Any]:
        s: AppState = application.state.gw
        items = []
        for cid, info in s.corpus.companies.items():
            docs = [d for d in s.corpus.documents if d.company_id == cid]
            items.append(
                {
                    "company_id": cid,
                    "company_name": info.company_name,
                    "sector": info.sector,
                    "region": info.region,
                    "description": info.description,
                    "document_count": len(docs),
                    "sources": sorted({d.source_type for d in docs if d.source_type != "adversarial"}),
                }
            )
        return {"count": len(items), "companies": items}

    @application.post("/analyze", response_model=AnalysisResponse, tags=["audit"])
    def analyze_company(request: AnalysisRequest) -> AnalysisResponse:
        s: AppState = application.state.gw
        return s.workflow.run(request)

    @application.post("/ingest/document", tags=["ingestion"])
    async def ingest_document(
        file: UploadFile = File(...),
        company_id: str = Form("COMP-001"),
        company_name: str = Form("Uploaded Company"),
        source_type: SourceType = Form("uploaded_pdf"),
    ) -> dict[str, Any]:
        s: AppState = application.state.gw
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(data) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File exceeds 10 MB upload limit.")

        filename = file.filename or "document.txt"
        try:
            extraction = extract_text_from_bytes(
                data,
                filename,
                enable_ocr=s.settings.enable_ocr,
            )
        except OCRError as exc:
            raise HTTPException(status_code=422, detail=exc.message) from exc

        if not extraction.text.strip():
            return {
                "status": "no_text_extracted",
                "filename": filename,
                "method": extraction.method,
                "warnings": extraction.warnings,
            }

        digest = hashlib.sha256(data).hexdigest()[:8]
        doc = DocumentRecord(
            document_id=f"UPL-{digest}",
            company_id=company_id.strip(),
            company_name=company_name.strip(),
            source_type=source_type,
            title=filename,
            date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            source_name=f"Upload ({extraction.method})",
            text=extraction.text,
            authority_weight=0.85 if source_type in ("sebi", "sec", "govt") else 0.70,
            fetch_mode="uploaded",
            ocr_used=extraction.ocr_used,
            synthetic=False,
        )
        clean_doc, new_chunks, pii_report = s.corpus.add_document(doc, s.settings)
        return {
            "status": "indexed",
            "document_id": clean_doc.document_id,
            "company_id": clean_doc.company_id,
            "filename": filename,
            "extraction_method": extraction.method,
            "ocr_used": extraction.ocr_used,
            "pages": extraction.pages,
            "chunks_created": len(new_chunks),
            "pii_report": pii_report.model_dump(),
            "preview_masked_text": clean_doc.text[:600],
            "warnings": extraction.warnings,
        }

    @application.get("/graph/{company_id}", tags=["graph"])
    def get_graph(company_id: str) -> dict[str, Any]:
        s: AppState = application.state.gw
        return s.corpus.graph_store.get_company_subgraph(company_id).model_dump()

    @application.post("/pii/mask", response_model=dict[str, Any], tags=["guardrails"])
    def pii_mask_endpoint(request: PIIMaskRequest) -> dict[str, Any]:
        res = mask_pii(request.text, enabled=True)
        report: PIIMaskingReport = res.report
        return {
            "masked_text": res.masked_text,
            "report": report.model_dump(),
        }

    @application.get("/documents", tags=["corpus"])
    def list_documents(company_id: str | None = None) -> dict[str, Any]:
        s: AppState = application.state.gw
        docs = [d for d in s.corpus.documents if company_id is None or d.company_id == company_id]
        return {
            "count": len(docs),
            "corpus_pii_report": s.corpus.pii_report.model_dump(),
            "documents": [
                {
                    "document_id": d.document_id,
                    "company_id": d.company_id,
                    "company_name": d.company_name,
                    "source_type": d.source_type,
                    "source_name": d.source_name,
                    "title": d.title,
                    "date": d.date,
                    "authority_weight": d.authority_weight,
                    "fetch_mode": d.fetch_mode,
                    "ocr_used": d.ocr_used,
                    "pii_redactions": d.pii_redactions,
                    "synthetic": d.synthetic,
                }
                for d in docs
            ],
        }

    @application.get("/metrics", tags=["observability"])
    def get_metrics() -> dict[str, Any]:
        s: AppState = application.state.gw
        return s.metrics.snapshot(s.settings)

    return application


app = create_app()
