"""Neo4j Knowledge Graph store with automatic NetworkX multi-hop fallback.

Graph schema:
  (:Company {id, name})
    -[:HAS_DOCUMENT]-> (:Document {id, source_type, authority_weight, date, title})
    -[:HAS_CHUNK]-> (:Chunk {id, section, text_preview})
  (:Company)-[:MADE_CLAIM]-> (:Claim {id, category, status, is_marketing})
  (:Chunk)-[:EVIDENCES]-> (:Claim)
  (:Document)-[:SUPPORTS|CONTRADICTS]-> (:Claim)
  (:Document)-[:ISSUED_BY]-> (:Authority {id, name, category})
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from app.config import Settings
from app.logging_config import get_logger
from app.schemas import (
    ChunkRecord,
    Contradiction,
    DocumentRecord,
    ESGClaim,
    GraphEdge,
    GraphNode,
    GraphSubgraph,
)

logger = get_logger(__name__)


class KnowledgeGraphStore:
    """Dual-backend graph store: Neo4j when configured & reachable, else NetworkX."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.backend: str = "networkx-memory"
        self._driver: Any = None
        self._graph = nx.MultiDiGraph()
        self._init_neo4j_if_available()

    def _init_neo4j_if_available(self) -> None:
        mode = self.settings.neo4j_mode
        if mode in ("memory", "networkx", "off"):
            return
        if mode == "auto" and not self.settings.neo4j_password:
            return
        try:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
                connection_timeout=2.5,
            )
            driver.verify_connectivity()
            self._driver = driver
            self.backend = "neo4j"
            logger.info("Connected to Neo4j knowledge graph", extra={"details": {"uri": self.settings.neo4j_uri}})
        except Exception as exc:
            if mode == "neo4j":
                logger.warning("Neo4j requested but unreachable; falling back to NetworkX", extra={"details": {"error": str(exc)}})
            self._driver = None
            self.backend = "networkx-memory"

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass

    def upsert_documents(self, documents: list[DocumentRecord], chunks: list[ChunkRecord]) -> None:
        for doc in documents:
            company_node = f"company:{doc.company_id}"
            doc_node = f"doc:{doc.document_id}"
            auth_node = f"authority:{doc.source_type}"

            self._add_node(company_node, doc.company_name, "Company", {"company_id": doc.company_id})
            self._add_node(
                doc_node,
                doc.title[:60],
                "Document",
                {
                    "document_id": doc.document_id,
                    "source_type": doc.source_type,
                    "source_name": doc.source_name,
                    "date": doc.date,
                    "authority_weight": doc.authority_weight,
                    "synthetic": doc.synthetic,
                },
            )
            self._add_node(
                auth_node,
                doc.source_name if doc.source_type in ("sebi", "sec", "govt") else doc.source_type.upper(),
                "Authority",
                {"source_type": doc.source_type},
            )
            self._add_edge(company_node, doc_node, "HAS_DOCUMENT")
            self._add_edge(doc_node, auth_node, "ISSUED_BY")

        for chunk in chunks:
            if chunk.source_type == "adversarial":
                continue
            doc_node = f"doc:{chunk.document_id}"
            chunk_node = f"chunk:{chunk.chunk_id}"
            self._add_node(
                chunk_node,
                f"{chunk.section[:36]} ({chunk.chunk_id[-3:]})",
                "Chunk",
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "company_id": chunk.company_id,
                    "source_type": chunk.source_type,
                    "section": chunk.section,
                    "authority_weight": chunk.authority_weight,
                },
            )
            self._add_edge(doc_node, chunk_node, "HAS_CHUNK")

        if self._driver is not None:
            self._sync_documents_neo4j(documents, chunks)

    def upsert_analysis(
        self,
        company_id: str,
        company_name: str,
        claims: list[ESGClaim],
        contradictions: list[Contradiction],
    ) -> None:
        company_node = f"company:{company_id}"
        self._add_node(company_node, company_name, "Company", {"company_id": company_id})

        for claim in claims:
            claim_node = f"claim:{claim.claim_id}"
            self._add_node(
                claim_node,
                f"{claim.category}: {claim.statement[:45]}",
                "Claim",
                {
                    "claim_id": claim.claim_id,
                    "category": claim.category,
                    "status": claim.status,
                    "is_marketing": claim.is_marketing_claim,
                    "source_type": claim.source_type,
                },
            )
            self._add_edge(company_node, claim_node, "MADE_CLAIM")
            self._add_edge(f"chunk:{claim.chunk_id}", claim_node, "EVIDENCES")

        for c in contradictions:
            ev_doc = f"doc:{c.evidence_document_id}"
            cl_doc = f"doc:{c.claim_document_id}"
            ev_chunk = f"chunk:{c.evidence_chunk_id}"
            cl_chunk = f"chunk:{c.claim_chunk_id}"
            self._add_edge(
                ev_doc,
                cl_doc,
                "CONTRADICTS",
                {"severity": c.severity, "category": c.category, "summary": c.summary[:120]},
            )
            self._add_edge(
                ev_chunk,
                cl_chunk,
                "CONTRADICTS_CHUNK",
                {"severity": c.severity, "category": c.category},
            )

        if self._driver is not None:
            self._sync_analysis_neo4j(company_id, company_name, claims, contradictions)

    def multi_hop_related_chunks(
        self,
        seed_chunk_ids: list[str],
        *,
        company_id: str | None = None,
        hops: int = 2,
        limit: int = 8,
    ) -> tuple[list[str], list[list[str]]]:
        """Traverse the knowledge graph up to `hops` hops to surface linked evidence chunks."""
        if self._driver is not None:
            neo_ids, neo_paths = self._neo4j_multi_hop(seed_chunk_ids, company_id=company_id, hops=hops, limit=limit)
            if neo_ids:
                return neo_ids, neo_paths

        undirected = self._graph.to_undirected(as_view=True)
        seed_nodes = [f"chunk:{cid}" for cid in seed_chunk_ids if f"chunk:{cid}" in undirected]
        related: list[str] = []
        paths: list[list[str]] = []
        visited_chunks = set(seed_chunk_ids)

        for seed in seed_nodes:
            lengths = nx.single_source_shortest_path_length(undirected, seed, cutoff=max(1, hops))
            for node, dist in lengths.items():
                if dist == 0 or not node.startswith("chunk:"):
                    continue
                data = self._graph.nodes.get(node, {})
                props = data.get("properties", {})
                if company_id and props.get("company_id") != company_id:
                    continue
                cid = props.get("chunk_id")
                if not cid or cid in visited_chunks:
                    continue
                visited_chunks.add(cid)
                related.append(cid)
                try:
                    path = nx.shortest_path(undirected, seed, node)
                    paths.append(path)
                except nx.NetworkXNoPath:
                    pass
                if len(related) >= limit:
                    return related, paths
        return related, paths

    def get_company_subgraph(self, company_id: str, *, max_nodes: int = 40) -> GraphSubgraph:
        company_node = f"company:{company_id}"
        if company_node not in self._graph:
            return GraphSubgraph(backend=self.backend, company_id=company_id)

        undirected = self._graph.to_undirected(as_view=True)
        # Collect up to 2 hops around company node, excluding other companies' docs
        reachable = nx.single_source_shortest_path_length(undirected, company_node, cutoff=3)
        selected: list[str] = [company_node]
        for node, dist in sorted(reachable.items(), key=lambda x: (x[1], x[0])):
            if node == company_node:
                continue
            node_type = self._graph.nodes[node].get("type", "")
            props = self._graph.nodes[node].get("properties", {})
            if node_type == "Company":
                continue
            if node_type == "Chunk" and props.get("company_id") != company_id:
                continue
            if node_type == "Document":
                # Keep only docs directly linked to this company
                if not self._graph.has_edge(company_node, node):
                    continue
            selected.append(node)
            if len(selected) >= max_nodes:
                break

        selected_set = set(selected)
        nodes = [
            GraphNode(
                id=n,
                label=str(self._graph.nodes[n].get("label", n)),
                type=str(self._graph.nodes[n].get("type", "Node")),
                properties=dict(self._graph.nodes[n].get("properties", {})),
            )
            for n in selected
        ]
        edges: list[GraphEdge] = []
        seen_edges: set[tuple[str, str, str]] = set()
        for u, v, data in self._graph.edges(data=True):
            if u in selected_set and v in selected_set:
                rel = str(data.get("relation", "RELATED_TO"))
                key = (u, v, rel)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                edges.append(GraphEdge(source=u, target=v, relation=rel, properties=dict(data.get("properties", {}))))

        return GraphSubgraph(
            backend=self.backend,
            company_id=company_id,
            nodes=nodes,
            edges=edges,
        )

    def _add_node(self, node_id: str, label: str, node_type: str, properties: dict[str, Any] | None = None) -> None:
        self._graph.add_node(node_id, label=label, type=node_type, properties=properties or {})

    def _add_edge(self, source: str, target: str, relation: str, properties: dict[str, Any] | None = None) -> None:
        if source not in self._graph or target not in self._graph:
            return
        for _, v, data in self._graph.out_edges(source, data=True):
            if v == target and data.get("relation") == relation:
                return
        self._graph.add_edge(source, target, relation=relation, properties=properties or {})

    def _sync_documents_neo4j(self, documents: list[DocumentRecord], chunks: list[ChunkRecord]) -> None:
        try:
            with self._driver.session(database=self.settings.neo4j_database) as session:
                for doc in documents:
                    session.run(
                        """
                        MERGE (c:Company {id: $company_id})
                        SET c.name = $company_name
                        MERGE (d:Document {id: $doc_id})
                        SET d.title = $title, d.source_type = $source_type, d.date = $date,
                            d.authority_weight = $weight, d.synthetic = $synthetic
                        MERGE (a:Authority {id: $auth_id})
                        SET a.name = $auth_name
                        MERGE (c)-[:HAS_DOCUMENT]->(d)
                        MERGE (d)-[:ISSUED_BY]->(a)
                        """,
                        company_id=doc.company_id,
                        company_name=doc.company_name,
                        doc_id=doc.document_id,
                        title=doc.title,
                        source_type=doc.source_type,
                        date=doc.date,
                        weight=doc.authority_weight,
                        synthetic=doc.synthetic,
                        auth_id=doc.source_type,
                        auth_name=doc.source_name,
                    )
                for chunk in chunks:
                    if chunk.source_type == "adversarial":
                        continue
                    session.run(
                        """
                        MATCH (d:Document {id: $doc_id})
                        MERGE (ch:Chunk {id: $chunk_id})
                        SET ch.company_id = $company_id, ch.section = $section,
                            ch.source_type = $source_type
                        MERGE (d)-[:HAS_CHUNK]->(ch)
                        """,
                        doc_id=chunk.document_id,
                        chunk_id=chunk.chunk_id,
                        company_id=chunk.company_id,
                        section=chunk.section,
                        source_type=chunk.source_type,
                    )
        except Exception as exc:
            logger.warning("Neo4j document sync failed; keeping NetworkX copy", extra={"details": {"error": str(exc)}})

    def _sync_analysis_neo4j(
        self,
        company_id: str,
        company_name: str,
        claims: list[ESGClaim],
        contradictions: list[Contradiction],
    ) -> None:
        try:
            with self._driver.session(database=self.settings.neo4j_database) as session:
                for claim in claims:
                    session.run(
                        """
                        MERGE (c:Company {id: $company_id})
                        SET c.name = $company_name
                        MERGE (cl:Claim {id: $claim_id})
                        SET cl.category = $category, cl.status = $status, cl.statement = $statement
                        MERGE (c)-[:MADE_CLAIM]->(cl)
                        WITH cl
                        MATCH (ch:Chunk {id: $chunk_id})
                        MERGE (ch)-[:EVIDENCES]->(cl)
                        """,
                        company_id=company_id,
                        company_name=company_name,
                        claim_id=claim.claim_id,
                        category=claim.category,
                        status=claim.status,
                        statement=claim.statement,
                        chunk_id=claim.chunk_id,
                    )
                for c in contradictions:
                    session.run(
                        """
                        MATCH (d1:Document {id: $ev_doc})
                        MATCH (d2:Document {id: $cl_doc})
                        MERGE (d1)-[r:CONTRADICTS {category: $category}]->(d2)
                        SET r.severity = $severity, r.summary = $summary
                        """,
                        ev_doc=c.evidence_document_id,
                        cl_doc=c.claim_document_id,
                        category=c.category,
                        severity=c.severity,
                        summary=c.summary,
                    )
        except Exception as exc:
            logger.warning("Neo4j analysis sync failed", extra={"details": {"error": str(exc)}})

    def _neo4j_multi_hop(
        self,
        seed_chunk_ids: list[str],
        *,
        company_id: str | None,
        hops: int,
        limit: int,
    ) -> tuple[list[str], list[list[str]]]:
        try:
            with self._driver.session(database=self.settings.neo4j_database) as session:
                hop_bound = max(1, min(4, hops))
                result = session.run(
                    f"""
                    UNWIND $seeds AS sid
                    MATCH p = (s:Chunk {{id: sid}})-[*1..{hop_bound}]-(t:Chunk)
                    WHERE t.id <> sid AND ($company_id IS NULL OR t.company_id = $company_id)
                    RETURN DISTINCT t.id AS chunk_id, [n IN nodes(p) | coalesce(n.id, '')] AS path
                    LIMIT $limit
                    """,
                    seeds=seed_chunk_ids,
                    company_id=company_id,
                    limit=limit,
                )
                ids: list[str] = []
                paths: list[list[str]] = []
                for row in result:
                    cid = row["chunk_id"]
                    if cid not in ids and cid not in seed_chunk_ids:
                        ids.append(cid)
                        paths.append(list(row["path"]))
                return ids, paths
        except Exception as exc:
            logger.warning("Neo4j multi-hop query failed; using NetworkX", extra={"details": {"error": str(exc)}})
            return [], []
