"""Hybrid GraphRAG retriever: Dense + BM25 + RRF (k=60) + Reranker + Multi-Hop Graph expansion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from app.embeddings import Embedder
from app.graph_store import KnowledgeGraphStore
from app.schemas import ChunkRecord
from app.textutil import tokenize


@dataclass
class RetrievalHit:
    chunk: ChunkRecord
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    graph_boost: float = 0.0
    rerank_score: float = 0.0
    hop_source: str = "direct"

    def detail(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "document_id": self.chunk.document_id,
            "source_type": self.chunk.source_type,
            "section": self.chunk.section,
            "score": round(self.score, 4),
            "dense_score": round(self.dense_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "graph_boost": round(self.graph_boost, 4),
            "authority_weight": self.chunk.authority_weight,
            "hop_source": self.hop_source,
        }


class HybridGraphRetriever:
    """Combines dense vectors, BM25 lexical search, RRF fusion, and multi-hop graph traversal."""

    def __init__(
        self,
        chunks: list[ChunkRecord],
        embedder: Embedder,
        graph_store: KnowledgeGraphStore,
        *,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder
        self.graph_store = graph_store
        self.rrf_k = rrf_k
        self.chunks: list[ChunkRecord] = []
        self.chunk_by_id: dict[str, ChunkRecord] = {}
        self._matrix: np.ndarray = np.zeros((0, embedder.dim), dtype=np.float32)
        self._bm25: BM25Okapi | None = None
        self.rebuild(chunks)

    def rebuild(self, chunks: list[ChunkRecord]) -> None:
        self.chunks = list(chunks)
        self.chunk_by_id = {c.chunk_id: c for c in self.chunks}
        if not self.chunks:
            self._matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)
            self._bm25 = None
            return
        texts = [c.text for c in self.chunks]
        self._matrix = self.embedder.embed(texts)
        tokenized = [tokenize(t) or ["empty"] for t in texts]
        self._bm25 = BM25Okapi(tokenized)

    def search(
        self,
        query: str,
        *,
        company_id: str | None = None,
        source_types: list[str] | None = None,
        mode: str = "graph_hybrid",
        top_k: int = 6,
        candidate_k: int = 14,
        use_reranker: bool = True,
        graph_hops: int = 2,
    ) -> tuple[list[RetrievalHit], list[list[str]]]:
        if not self.chunks:
            return [], []

        allowed_sources = set(source_types) if source_types else None
        eligible_indices = [
            idx
            for idx, ch in enumerate(self.chunks)
            if (company_id is None or ch.company_id == company_id)
            and (allowed_sources is None or ch.source_type in allowed_sources or ch.source_type == "adversarial")
        ]
        if not eligible_indices:
            return [], []

        q_vec = self.embedder.embed_query(query)
        dense_all = self._matrix @ q_vec
        q_tokens = tokenize(query) or ["esg"]
        bm25_all = self._bm25.get_scores(q_tokens) if self._bm25 is not None else np.zeros(len(self.chunks))

        dense_ranked = sorted(eligible_indices, key=lambda i: float(dense_all[i]), reverse=True)[:candidate_k]
        bm25_ranked = sorted(eligible_indices, key=lambda i: float(bm25_all[i]), reverse=True)[:candidate_k]

        rrf_scores: dict[int, float] = {}
        if mode in ("dense", "hybrid", "graph_hybrid"):
            for rank, idx in enumerate(dense_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
        if mode in ("bm25", "hybrid", "graph_hybrid"):
            for rank, idx in enumerate(bm25_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        hits_map: dict[str, RetrievalHit] = {}
        for idx, rrf in rrf_scores.items():
            ch = self.chunks[idx]
            d_s = max(0.0, float(dense_all[idx]))
            b_s = max(0.0, float(bm25_all[idx]))
            if mode == "dense":
                base = d_s
            elif mode == "bm25":
                base = b_s
            else:
                base = rrf
            hits_map[ch.chunk_id] = RetrievalHit(
                chunk=ch,
                score=base,
                dense_score=d_s,
                bm25_score=b_s,
                rrf_score=rrf,
                hop_source="direct",
            )

        multi_hop_paths: list[list[str]] = []
        if mode == "graph_hybrid" and hits_map:
            seed_ids = [
                h.chunk.chunk_id
                for h in sorted(hits_map.values(), key=lambda x: x.score, reverse=True)[:4]
            ]
            related_ids, multi_hop_paths = self.graph_store.multi_hop_related_chunks(
                seed_ids,
                company_id=company_id,
                hops=graph_hops,
                limit=6,
            )
            for rid in related_ids:
                ch = self.chunk_by_id.get(rid)
                if ch is None:
                    continue
                if allowed_sources and ch.source_type not in allowed_sources:
                    continue
                if rid in hits_map:
                    hits_map[rid].graph_boost = 0.015 * (0.6 + ch.authority_weight)
                    hits_map[rid].score += hits_map[rid].graph_boost
                else:
                    boost = 0.012 * (0.6 + ch.authority_weight)
                    hits_map[rid] = RetrievalHit(
                        chunk=ch,
                        score=boost,
                        graph_boost=boost,
                        hop_source=f"graph_{graph_hops}hop",
                    )

        hits = list(hits_map.values())
        if use_reranker:
            q_set = set(q_tokens)
            for hit in hits:
                c_tokens = set(tokenize(hit.chunk.text))
                overlap = len(q_set & c_tokens) / max(1, len(q_set))
                # Lightly reward authoritative regulatory evidence alongside lexical relevance
                hit.rerank_score = 0.55 * overlap + 0.25 * min(1.0, hit.score * 25) + 0.20 * hit.chunk.authority_weight
                hit.score = round(hit.score + 0.02 * hit.rerank_score, 6)

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k], multi_hop_paths
