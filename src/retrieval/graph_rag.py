"""
Lightweight Entity-Relationship Graph Index for Finance & Logistics multi-hop RAG.

Links Vendor <-> PurchaseOrder <-> GoodsReceipt <-> Invoice <-> Shipment
so multi-hop queries can traverse related entities without full LLM graph-building cost.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from src.storage.models import GoodsReceipt, Invoice, PurchaseOrder, Shipment, Vendor

_ENTITY_ID_RE = re.compile(r"\b(?:VND|PO|INV|SHP|GRN|SKU|CAR)-[A-Z0-9-]+\b")


@dataclass(frozen=True)
class GraphEdge:
    src: str
    relation: str
    dst: str


class EntityGraphIndex:
    def __init__(self) -> None:
        self._adj: dict[str, list[GraphEdge]] = defaultdict(list)

    def add_edge(self, src: str, relation: str, dst: str) -> None:
        if not src or not dst:
            return
        self._adj[src].append(GraphEdge(src=src, relation=relation, dst=dst))
        self._adj[dst].append(GraphEdge(src=dst, relation=f"rev_{relation}", dst=src))

    def build_from_db(self, db_url: str, org_id: str = "default") -> int:
        engine = create_engine(db_url, future=True)
        edge_count = 0
        with Session(engine) as session:
            for po in session.execute(
                select(PurchaseOrder).where(PurchaseOrder.org_id == org_id)
            ).scalars():
                self.add_edge(po.vendor_id, "issued_po", po.id)
                self.add_edge(po.id, "for_sku", po.sku_id)
                edge_count += 2

            for grn in session.execute(
                select(GoodsReceipt).where(GoodsReceipt.org_id == org_id)
            ).scalars():
                self.add_edge(grn.po_id, "received_grn", grn.id)
                edge_count += 1

            for inv in session.execute(select(Invoice).where(Invoice.org_id == org_id)).scalars():
                self.add_edge(inv.vendor_id, "billed_invoice", inv.id)
                if inv.po_id:
                    self.add_edge(inv.po_id, "matched_invoice", inv.id)
                edge_count += 2

            for shp in session.execute(select(Shipment).where(Shipment.org_id == org_id)).scalars():
                self.add_edge(shp.carrier_id, "carried_shipment", shp.id)
                if shp.po_id:
                    self.add_edge(shp.po_id, "shipped_via", shp.id)
                edge_count += 2

            for vnd in session.execute(select(Vendor).where(Vendor.org_id == org_id)).scalars():
                if not vnd.is_verified:
                    self.add_edge(vnd.id, "status", "UNVERIFIED_VENDOR")
                    edge_count += 1
        engine.dispose()
        return edge_count

    def neighbors(self, entity_id: str, max_hops: int = 2) -> list[GraphEdge]:
        visited: set[str] = {entity_id}
        frontier: list[str] = [entity_id]
        collected: list[GraphEdge] = []

        for _ in range(max_hops):
            next_frontier: list[str] = []
            for node in frontier:
                for edge in self._adj.get(node, []):
                    collected.append(edge)
                    if edge.dst not in visited:
                        visited.add(edge.dst)
                        next_frontier.append(edge.dst)
            frontier = next_frontier
            if not frontier:
                break
        return collected

    def query_context(self, query_text: str, max_hops: int = 2) -> str:
        entities = _ENTITY_ID_RE.findall(query_text.upper())
        if not entities:
            return ""
        lines: list[str] = []
        for ent in entities[:5]:
            edges = self.neighbors(ent, max_hops=max_hops)[:12]
            for e in edges:
                lines.append(f"{e.src} --[{e.relation}]--> {e.dst}")
        return "\n".join(dict.fromkeys(lines))
