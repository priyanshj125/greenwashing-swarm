"""Metadata-aware chunking for ESG documents, filings, and scraped pages.

Strategies:
- `fixed`: Token-bounded sliding windows with overlap.
- `section`: Splits on markdown/section headings while respecting max tokens.
- `metadata_context` (default): Section-aware splitting enriched with structured
  source metadata header (`source_type`, `company`, `date`, `section`, `page`)
  and `neighbor_chunk_ids` for context expansion.
"""

from __future__ import annotations

import re

from app.schemas import ChunkRecord, DocumentRecord
from app.textutil import estimate_tokens

_HEADING_RE = re.compile(r"^(?:#{1,3}\s+(.+)|([A-Z][A-Za-z0-9 &/\-]{2,45}):)\s*$")
_PAGE_RE = re.compile(r"^##\s*Page\s+(\d+)\s*$", re.I)


def chunk_documents(
    documents: list[DocumentRecord],
    *,
    strategy: str = "metadata_context",
    target_tokens: int = 350,
    max_tokens: int = 480,
    overlap_tokens: int = 45,
) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    for doc in documents:
        chunks.extend(
            chunk_document(
                doc,
                strategy=strategy,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
        )
    return chunks


def chunk_document(
    doc: DocumentRecord,
    *,
    strategy: str = "metadata_context",
    target_tokens: int = 350,
    max_tokens: int = 480,
    overlap_tokens: int = 45,
) -> list[ChunkRecord]:
    if strategy == "llamaindex":
        from app.llamaindex_pipeline import chunk_with_llamaindex

        li_chunks = chunk_with_llamaindex(doc, chunk_size=target_tokens, chunk_overlap=overlap_tokens)
        if li_chunks is not None:
            return li_chunks

    if strategy == "fixed":
        raw_parts = _fixed_windows(doc.text, target_tokens=target_tokens, overlap_tokens=overlap_tokens)
        segments = [("Full Document", 1, p) for p in raw_parts]
    else:
        segments = _section_segments(doc.text, max_tokens=max_tokens, target_tokens=target_tokens, overlap_tokens=overlap_tokens)

    records: list[ChunkRecord] = []
    for idx, (section, page, body) in enumerate(segments, start=1):
        chunk_id = f"{doc.document_id}-c{idx:02d}"
        text = body.strip()
        if strategy == "metadata_context":
            header = f"[{doc.source_type.upper()} | {doc.company_name} | {doc.date} | {section}]"
            if not text.startswith("["):
                text = f"{header}\n{text}"
        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                document_id=doc.document_id,
                company_id=doc.company_id,
                company_name=doc.company_name,
                source_type=doc.source_type,
                source_name=doc.source_name,
                title=doc.title,
                date=doc.date,
                url=doc.url,
                section=section,
                page=page,
                authority_weight=doc.authority_weight,
                text=text,
                token_count=estimate_tokens(text),
                chunk_strategy=strategy,
                synthetic=doc.synthetic,
            )
        )

    # Link adjacent chunks for multi-chunk context expansion
    for i, rec in enumerate(records):
        neighbors: list[str] = []
        if i > 0:
            neighbors.append(records[i - 1].chunk_id)
        if i + 1 < len(records):
            neighbors.append(records[i + 1].chunk_id)
        records[i] = rec.model_copy(update={"neighbor_chunk_ids": neighbors})

    return records


def _section_segments(
    text: str,
    *,
    max_tokens: int,
    target_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, int, list[str]]] = []
    current_section = "Overview"
    current_page = 1
    buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        page_match = _PAGE_RE.match(stripped)
        if page_match:
            if buffer:
                sections.append((current_section, current_page, buffer))
                buffer = []
            current_page = int(page_match.group(1))
            current_section = f"Page {current_page}"
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            if buffer:
                sections.append((current_section, current_page, buffer))
                buffer = []
            current_section = (heading_match.group(1) or heading_match.group(2) or "Section").strip()
            continue

        if stripped:
            buffer.append(stripped)

    if buffer:
        sections.append((current_section, current_page, buffer))

    if not sections:
        cleaned = text.strip()
        return [("Overview", 1, cleaned)] if cleaned else []

    out: list[tuple[str, int, str]] = []
    for sec_name, page, sec_lines in sections:
        joined = "\n".join(sec_lines)
        if estimate_tokens(joined) <= max_tokens:
            out.append((sec_name, page, joined))
        else:
            for part in _sentence_windows(joined, target_tokens=target_tokens, overlap_tokens=overlap_tokens):
                out.append((sec_name, page, part))
    return out


def _fixed_windows(text: str, *, target_tokens: int, overlap_tokens: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    words_per_chunk = max(40, int(target_tokens / 1.3))
    overlap_words = max(0, min(words_per_chunk // 3, int(overlap_tokens / 1.3)))
    step = max(1, words_per_chunk - overlap_words)

    windows: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + words_per_chunk)
        windows.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return windows


def _sentence_windows(text: str, *, target_tokens: int, overlap_tokens: int) -> list[str]:
    """Prefer whole sentences for large sections; word windows only for oversized sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    result, window = [], []
    def tokens(items): return estimate_tokens(" ".join(items))
    for sentence in sentences:
        if not sentence.strip(): continue
        if estimate_tokens(sentence) > target_tokens:
            if window: result.append(" ".join(window)); window=[]
            result.extend(_fixed_windows(sentence,target_tokens=target_tokens,overlap_tokens=overlap_tokens))
            continue
        if window and tokens(window+[sentence]) > target_tokens:
            result.append(" ".join(window))
            previous=window[-1]
            window=[previous] if estimate_tokens(previous)<=overlap_tokens and tokens([previous,sentence])<=target_tokens else []
        window.append(sentence)
    if window: result.append(" ".join(window))
    return result
