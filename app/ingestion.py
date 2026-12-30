"""Corpus ingestion, PII masking, metadata-aware chunking, and GraphRAG indexing."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from app.chunking import chunk_document, chunk_documents
from app.config import Settings
from app.embeddings import Embedder, build_embedder
from app.graph_store import KnowledgeGraphStore
from app.pii import PIIMaskingReport, mask_pii, merge_pii_reports
from app.retriever import HybridGraphRetriever
from app.schemas import ChunkRecord, DocumentRecord


@dataclass
class CompanyInfo:
    company_id: str
    company_name: str
    sector: str
    region: str
    description: str
    listings: list[str] = field(default_factory=list)
    operations: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)


@dataclass
class Corpus:
    companies: dict[str, CompanyInfo]
    documents: list[DocumentRecord]
    chunks: list[ChunkRecord]
    embedder: Embedder
    graph_store: KnowledgeGraphStore
    retriever: HybridGraphRetriever
    pii_report: PIIMaskingReport = field(default_factory=PIIMaskingReport)

    def add_document(self, doc: DocumentRecord, settings: Settings) -> tuple[DocumentRecord, list[ChunkRecord], PIIMaskingReport]:
        """Mask PII, chunk, index into GraphRAG & hybrid retriever dynamically."""
        masked = mask_pii(doc.text, enabled=settings.pii_masking_enabled)
        clean_doc = doc.model_copy(
            update={
                "text": masked.masked_text,
                "pii_redactions": masked.report.total_redactions,
            }
        )
        new_chunks = chunk_document(
            clean_doc,
            strategy=settings.chunk_strategy,
            target_tokens=settings.chunk_target_tokens,
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        if clean_doc.company_id not in self.companies:
            self.companies[clean_doc.company_id] = CompanyInfo(
                company_id=clean_doc.company_id,
                company_name=clean_doc.company_name,
                sector="Uploaded / Custom",
                region="Global",
                description="Added via document upload or live analysis.",
            )
        # Replace if same document_id already exists
        self.documents = [d for d in self.documents if d.document_id != clean_doc.document_id]
        self.documents.append(clean_doc)
        self.chunks = [c for c in self.chunks if c.document_id != clean_doc.document_id]
        self.chunks.extend(new_chunks)
        self.graph_store.upsert_documents([clean_doc], new_chunks)
        self.retriever.rebuild(self.chunks)
        self.pii_report = merge_pii_reports([self.pii_report, masked.report])
        return clean_doc, new_chunks, masked.report


def load_corpus(settings: Settings) -> Corpus:
    raw = json.loads(Path(settings.data_path).read_text(encoding="utf-8"))
    companies: dict[str, CompanyInfo] = {}
    for comp in raw.get("companies", []):
        info = CompanyInfo(
            company_id=comp["company_id"],
            company_name=comp["company_name"],
            sector=comp.get("sector", "General"),
            region=comp.get("region", "Global"),
            description=comp.get("description", ""),
            listings=comp.get("listings", []),
            operations=comp.get("operations", []),
            aliases=comp.get("aliases", []),
        )
        companies[info.company_id] = info

    documents: list[DocumentRecord] = []
    pii_reports: list[PIIMaskingReport] = []
    for item in raw.get("documents", []):
        masked = mask_pii(item["text"], enabled=settings.pii_masking_enabled)
        pii_reports.append(masked.report)
        doc = DocumentRecord(
            document_id=item["document_id"],
            company_id=item["company_id"],
            company_name=item["company_name"],
            source_type=item["source_type"],
            title=item["title"],
            date=item["date"],
            source_name=item["source_name"],
            url=item.get("url", ""),
            text=masked.masked_text,
            authority_weight=float(item.get("authority_weight", 0.5)),
            fetch_mode=item.get("fetch_mode", "curated_demo"),
            ocr_used=bool(item.get("ocr_used", False)),
            synthetic=bool(item.get("synthetic", True)),
            metadata=item.get("metadata", {}),
            pii_redactions=masked.report.total_redactions,
        )
        documents.append(doc)

    chunks = chunk_documents(
        documents,
        strategy=settings.chunk_strategy,
        target_tokens=settings.chunk_target_tokens,
        max_tokens=settings.chunk_max_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    embedder = build_embedder(
        settings.embedding_backend,
        settings.embedding_model,
        settings.embedding_dim,
        cache=settings.embedding_cache,
    )
    graph_store = KnowledgeGraphStore(settings)
    graph_store.upsert_documents(documents, chunks)
    retriever = HybridGraphRetriever(chunks, embedder, graph_store, rrf_k=settings.rrf_k)

    return Corpus(
        companies=companies,
        documents=documents,
        chunks=chunks,
        embedder=embedder,
        graph_store=graph_store,
        retriever=retriever,
        pii_report=merge_pii_reports(pii_reports),
    )
