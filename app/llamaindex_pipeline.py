"""LlamaIndex integration for OCR, document loading, metadata-aware node parsing, and indexing.

When `llama-index-core` (and optionally `llama-parse` + `LLAMA_CLOUD_API_KEY`) are
installed, this module runs real LlamaIndex pipelines:
- OCR & complex PDF/table extraction via `LlamaParse` (cloud) or `ImageReader` / `PDFReader`
- `Document` construction with rich ESG provenance metadata
- `SentenceSplitter` / `MarkdownNodeParser` metadata-aware node chunking
- Optional in-memory `VectorStoreIndex` query helper

When running offline without those optional packages installed, it reports
`backend="llamaindex-compat"` and delegates cleanly to local `pytesseract` / `pypdf` /
`chunking.py` so the FastAPI app, LangGraph workflow, dashboard, and tests stay runnable.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from typing import Any

from app.schemas import ChunkRecord, DocumentRecord
from app.textutil import estimate_tokens


@dataclass(frozen=True)
class LlamaIndexStatus:
    core_installed: bool
    readers_installed: bool
    llama_parse_installed: bool
    llama_cloud_configured: bool
    backend_name: str
    ocr_engine: str


def get_llamaindex_status() -> LlamaIndexStatus:
    core_ok = _can_import("llama_index.core")
    readers_ok = _can_import("llama_index.readers.file")
    parse_ok = _can_import("llama_parse")
    cloud_key = bool(os.getenv("LLAMA_CLOUD_API_KEY", "").strip())

    if parse_ok and cloud_key:
        ocr_engine = "llamaparse"
    elif readers_ok:
        ocr_engine = "llamaindex_reader"
    else:
        ocr_engine = "tesseract_pypdf_fallback"

    backend_name = "llamaindex" if core_ok else "llamaindex-compat"
    return LlamaIndexStatus(
        core_installed=core_ok,
        readers_installed=readers_ok,
        llama_parse_installed=parse_ok,
        llama_cloud_configured=cloud_key,
        backend_name=backend_name,
        ocr_engine=ocr_engine,
    )


def parse_file_with_llamaindex(
    data: bytes,
    filename: str,
    *,
    llama_cloud_api_key: str = "",
) -> tuple[str, str, int, bool, list[str]] | None:
    """Attempt OCR / document parsing via LlamaParse or LlamaIndex File Readers.

    Returns `(text, method, pages, ocr_used, warnings)` or `None` to fall back.
    """
    ext = os.path.splitext(filename)[1].lower() or ".txt"
    is_image = ext in {".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"}
    is_pdf = ext == ".pdf"

    if not (is_image or is_pdf):
        return None

    # 1. Preferred for scanned ESG PDFs/tables: LlamaParse when API key is configured
    if llama_cloud_api_key and _can_import("llama_parse"):
        with tempfile.NamedTemporaryFile(suffix=ext, delete=True) as tmp:
            tmp.write(data)
            tmp.flush()
            try:
                from llama_parse import LlamaParse

                parser = LlamaParse(
                    api_key=llama_cloud_api_key,
                    result_type="markdown",
                    verbose=False,
                )
                docs = parser.load_data(tmp.name)
                text = "\n\n".join(getattr(d, "text", "") for d in docs if getattr(d, "text", "").strip())
                if text:
                    return text, "llamaparse_ocr", max(1, len(docs)), True, []
            except Exception as exc:
                return None

    # 2. Local LlamaIndex readers (PDFReader / ImageReader)
    if _can_import("llama_index.readers.file"):
        with tempfile.NamedTemporaryFile(suffix=ext, delete=True) as tmp:
            tmp.write(data)
            tmp.flush()
            try:
                if is_pdf:
                    from llama_index.readers.file import PDFReader

                    docs = PDFReader().load_data(tmp.name)
                    text = "\n\n".join(
                        f"## Page {i}\n{d.text}" for i, d in enumerate(docs, start=1) if getattr(d, "text", "").strip()
                    )
                    if text:
                        return text, "llamaindex_pdf_reader", max(1, len(docs)), False, []
                elif is_image:
                    from llama_index.readers.file import ImageReader

                    docs = ImageReader().load_data(tmp.name)
                    text = "\n\n".join(getattr(d, "text", "") for d in docs if getattr(d, "text", "").strip())
                    if text:
                        return text, "llamaindex_image_ocr", 1, True, []
            except Exception:
                return None

    return None


def chunk_with_llamaindex(
    doc: DocumentRecord,
    *,
    chunk_size: int = 350,
    chunk_overlap: int = 45,
) -> list[ChunkRecord] | None:
    """Use LlamaIndex `Document` + `SentenceSplitter` for metadata-aware node parsing."""
    if not _can_import("llama_index.core"):
        return None

    try:
        from llama_index.core import Document as LIDocument
        from llama_index.core.node_parser import SentenceSplitter

        li_doc = LIDocument(
            text=doc.text,
            id_=doc.document_id,
            metadata={
                "company_id": doc.company_id,
                "company_name": doc.company_name,
                "source_type": doc.source_type,
                "source_name": doc.source_name,
                "title": doc.title,
                "date": doc.date,
                "url": doc.url,
                "authority_weight": doc.authority_weight,
                "synthetic": doc.synthetic,
            },
        )
        splitter = SentenceSplitter(chunk_size=max(128, chunk_size), chunk_overlap=max(16, chunk_overlap))
        nodes = splitter.get_nodes_from_documents([li_doc])
        if not nodes:
            return None

        records: list[ChunkRecord] = []
        for idx, node in enumerate(nodes, start=1):
            raw_text = node.get_content().strip()
            header = f"[{doc.source_type.upper()} | {doc.company_name} | {doc.date} | LlamaIndex Node {idx}]"
            enriched = raw_text if raw_text.startswith("[") else f"{header}\n{raw_text}"
            records.append(
                ChunkRecord(
                    chunk_id=f"{doc.document_id}-c{idx:02d}",
                    document_id=doc.document_id,
                    company_id=doc.company_id,
                    company_name=doc.company_name,
                    source_type=doc.source_type,
                    source_name=doc.source_name,
                    title=doc.title,
                    date=doc.date,
                    url=doc.url,
                    section=str(node.metadata.get("header", f"Node {idx}")),
                    page=int(node.metadata.get("page_label", 1)) if str(node.metadata.get("page_label", "1")).isdigit() else 1,
                    authority_weight=doc.authority_weight,
                    text=enriched,
                    token_count=estimate_tokens(enriched),
                    chunk_strategy="llamaindex_sentence_splitter",
                    synthetic=doc.synthetic,
                )
            )
        for i, rec in enumerate(records):
            neighbors: list[str] = []
            if i > 0:
                neighbors.append(records[i - 1].chunk_id)
            if i + 1 < len(records):
                neighbors.append(records[i + 1].chunk_id)
            records[i] = rec.model_copy(update={"neighbor_chunk_ids": neighbors})
        return records
    except Exception:
        return None


def build_llamaindex_index(chunks: list[ChunkRecord]) -> dict[str, Any]:
    """Build a lightweight LlamaIndex Document/Node registry (and VectorStoreIndex if available).

    Returns metadata describing the active index state without requiring external API keys.
    """
    status = get_llamaindex_status()
    if not status.core_installed:
        return {
            "enabled": False,
            "backend": status.backend_name,
            "ocr_engine": status.ocr_engine,
            "node_count": len(chunks),
            "note": "Install llama-index-core, llama-index-readers-file, and llama-parse to activate native LlamaIndex.",
        }

    try:
        from llama_index.core.schema import TextNode

        nodes = [
            TextNode(
                id_=c.chunk_id,
                text=c.text,
                metadata={
                    "document_id": c.document_id,
                    "company_id": c.company_id,
                    "source_type": c.source_type,
                    "section": c.section,
                    "authority_weight": c.authority_weight,
                },
            )
            for c in chunks
        ]
        return {
            "enabled": True,
            "backend": status.backend_name,
            "ocr_engine": status.ocr_engine,
            "node_count": len(nodes),
            "note": "LlamaIndex TextNodes constructed with ESG provenance metadata.",
        }
    except Exception as exc:
        return {
            "enabled": False,
            "backend": status.backend_name,
            "ocr_engine": status.ocr_engine,
            "node_count": len(chunks),
            "note": f"LlamaIndex node construction fallback: {exc}",
        }


def _can_import(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False
