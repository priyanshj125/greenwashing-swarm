"""Deterministic citation and verbatim quote verification outside the LLM."""

from __future__ import annotations

from app.schemas import ChunkRecord, EvidenceCitation, ModelOutput
from app.textutil import normalize_ws


class CitationValidator:
    """Verifies every cited document_id, chunk_id, and verbatim quote against retrieved chunks."""

    def __init__(
        self,
        *,
        retrieved_chunks: dict[str, ChunkRecord],
        all_document_ids: set[str],
    ) -> None:
        self.retrieved_chunks = retrieved_chunks
        self.all_document_ids = all_document_ids

    def validate(self, output: ModelOutput) -> tuple[ModelOutput, str, list[str]]:
        errors: list[str] = []
        valid: list[EvidenceCitation] = []

        for item in output.evidence:
            if item.document_id not in self.all_document_ids:
                errors.append(f"fabricated document_id: {item.document_id}")
                continue
            chunk = self.retrieved_chunks.get(item.chunk_id)
            if chunk is None:
                errors.append(f"chunk_id not in retrieved context: {item.chunk_id}")
                continue
            if chunk.document_id != item.document_id:
                errors.append(f"chunk_id {item.chunk_id} does not belong to {item.document_id}")
                continue
            if not _quote_matches(item.quote, chunk.text):
                errors.append(f"quote mismatch for chunk_id {item.chunk_id}")
                continue
            valid.append(item)

        if not errors:
            return output.model_copy(update={"evidence": valid}), "passed", []

        if output.verdict in ("greenwash_high_risk", "greenwash_moderate_risk") and not valid:
            return output.model_copy(update={"evidence": []}), "failed", errors

        return (
            output.model_copy(update={"evidence": valid}),
            "repaired" if valid or output.verdict == "insufficient_evidence" else "failed",
            errors,
        )


def _quote_matches(quote: str, chunk_text: str) -> bool:
    nq = normalize_ws(quote).casefold().strip("\"'")
    nc = normalize_ws(chunk_text).casefold()
    if not nq:
        return False
    return nq in nc
