"""
Supplier Graph Model
NetworkX-based supply network analysis: risk scoring, alternate supplier ranking,
resilience metrics, and community detection.
"""
import json
import os
import numpy as np
import pandas as pd
import networkx as nx
from typing import Dict, List, Tuple, Optional

DATA_DIR = os.path.join(os.path.dirname(__file__), "../data")


class SupplierGraph:
    """
    Bipartite supply chain graph: Supplier nodes ↔ SKU nodes.
    Computes centrality, risk propagation, and alternate-path recommendations.
    """

    def __init__(self):
        self.G: nx.DiGraph = nx.DiGraph()
        self.suppliers: Dict = {}
        self.edges: List[Dict] = []
        self.loaded = False

    def load(self, path: Optional[str] = None):
        path = path or os.path.join(DATA_DIR, "supplier_graph.json")
        if not os.path.exists(path):
            self._build_minimal_graph()
            return
        with open(path) as f:
            data = json.load(f)
        self.suppliers = {s["id"]: s for s in data["nodes"]}
        self.edges     = data["edges"]

        # Add supplier nodes
        for sup in data["nodes"]:
            self.G.add_node(
                sup["id"],
                node_type="supplier",
                **{k: v for k, v in sup.items() if k != "id"}
            )
        # Add SKU nodes
        skus = set(e["to"] for e in data["edges"])
        for sku in skus:
            self.G.add_node(sku, node_type="sku")

        # Add edges
        for edge in data["edges"]:
            self.G.add_edge(
                edge["from"], edge["to"],
                edge_type=edge["type"],
                annual_volume=edge.get("annual_volume", 0),
                active=edge.get("active", True),
            )
        self.loaded = True
        self._compute_metrics()

    def _build_minimal_graph(self):
        """Fallback minimal graph if data file missing."""
        self.G.add_node("SUP-001", node_type="supplier", name="Demo Supplier",
                        reliability=0.9, risk_score=0.2, tier=1)
        self.G.add_node("SKU-ELEC-001", node_type="sku")
        self.G.add_edge("SUP-001", "SKU-ELEC-001", edge_type="primary",
                        annual_volume=5000, active=True)
        self.loaded = True

    def _compute_metrics(self):
        """Pre-compute centrality and risk metrics."""
        # In-degree centrality for SKUs (how many suppliers feed them)
        self.in_degree  = dict(self.G.in_degree())
        # PageRank as supply importance
        try:
            self.pagerank = nx.pagerank(self.G, alpha=0.85, max_iter=200)
        except Exception:
            self.pagerank = {n: 1.0 / len(self.G) for n in self.G.nodes()}
        # Betweenness centrality (undirected for path analysis)
        try:
            ug = self.G.to_undirected()
            self.betweenness = nx.betweenness_centrality(ug, normalized=True)
        except Exception:
            self.betweenness = {n: 0.0 for n in self.G.nodes()}

    def get_supplier_risk(self, supplier_id: str) -> Dict:
        """Composite risk score for a supplier node."""
        if supplier_id not in self.G.nodes:
            return {"risk_score": 1.0, "reason": "Unknown supplier"}
        sup   = self.suppliers.get(supplier_id, {})
        base  = sup.get("risk_score", 0.5)
        rel   = 1 - sup.get("reliability", 0.85)
        tier  = (sup.get("tier", 2) - 1) * 0.1
        # How many SKUs does this supplier feed? More = higher criticality
        out_deg  = self.G.out_degree(supplier_id)
        crit     = min(out_deg * 0.05, 0.3)
        composite = min(base + rel * 0.3 + tier + crit, 1.0)
        return {
            "supplier_id": supplier_id,
            "name": sup.get("name", supplier_id),
            "risk_score": round(composite, 3),
            "base_risk": round(base, 3),
            "reliability_factor": round(rel, 3),
            "criticality": round(crit, 3),
            "tier": sup.get("tier", 2),
            "country": sup.get("country", "Unknown"),
        }

    def get_alternate_suppliers(self, sku: str,
                                exclude_suppliers: List[str] = None,
                                top_k: int = 3) -> List[Dict]:
        """
        Find and rank alternate suppliers for a SKU.
        Ranking: composite score of reliability, lead time, cost, risk.
        """
        exclude = set(exclude_suppliers or [])
        candidates = []
        for pred in self.G.predecessors(sku):
            if pred in exclude:
                continue
            edge_data = self.G.edges[pred, sku]
            sup       = self.suppliers.get(pred, {})
            risk      = self.get_supplier_risk(pred)
            # Composite score (lower = better)
            score = (
                (1 - sup.get("reliability", 0.85)) * 0.35 +
                risk["risk_score"] * 0.30 +
                min(sup.get("lead_time_days", 14) / 30, 1.0) * 0.20 +
                min(sup.get("cost_index", 1.0) / 3.0, 1.0) * 0.15
            )
            candidates.append({
                "supplier_id": pred,
                "name": sup.get("name", pred),
                "country": sup.get("country", "Unknown"),
                "reliability": sup.get("reliability", 0.85),
                "lead_time_days": sup.get("lead_time_days", 14),
                "cost_index": sup.get("cost_index", 1.0),
                "capacity": sup.get("capacity", 1000),
                "tier": sup.get("tier", 2),
                "risk_score": risk["risk_score"],
                "composite_score": round(score, 4),
                "relationship": edge_data.get("edge_type", "alternate"),
                "annual_volume": edge_data.get("annual_volume", 0),
            })
        candidates.sort(key=lambda x: x["composite_score"])
        return candidates[:top_k]

    def get_network_resilience(self) -> Dict:
        """Overall supply network resilience metrics."""
        if not self.loaded or len(self.G) == 0:
            return {}
        sku_nodes = [n for n, d in self.G.nodes(data=True)
                     if d.get("node_type") == "sku"]
        sup_nodes = [n for n, d in self.G.nodes(data=True)
                     if d.get("node_type") == "supplier"]
        # Single-source SKUs (most vulnerable)
        single_source = [s for s in sku_nodes
                         if self.G.in_degree(s) == 1]
        # Geographic concentration
        countries = [self.suppliers[s]["country"]
                     for s in sup_nodes if s in self.suppliers]
        country_counts = pd.Series(countries).value_counts()
        top_country_pct = (country_counts.iloc[0] / len(countries) * 100
                           if len(countries) > 0 else 0)
        # Average supplier reliability
        reliabilities = [self.suppliers[s].get("reliability", 0.85)
                         for s in sup_nodes if s in self.suppliers]
        avg_reliability = np.mean(reliabilities) if reliabilities else 0.85

        return {
            "total_suppliers": len(sup_nodes),
            "total_skus": len(sku_nodes),
            "total_edges": self.G.number_of_edges(),
            "single_source_skus": len(single_source),
            "single_source_skus_list": single_source,
            "single_source_pct": round(len(single_source) / max(len(sku_nodes), 1) * 100, 1),
            "avg_suppliers_per_sku": round(np.mean([
                self.G.in_degree(s) for s in sku_nodes]) if sku_nodes else 0, 2),
            "top_country": country_counts.index[0] if len(countries) > 0 else "N/A",
            "top_country_pct": round(top_country_pct, 1),
            "avg_reliability": round(avg_reliability, 3),
            "network_density": round(nx.density(self.G), 4),
        }

    def get_graph_dataframe(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Return node and edge dataframes for visualization."""
        nodes_data = []
        for node, data in self.G.nodes(data=True):
            nodes_data.append({
                "id": node,
                "type": data.get("node_type", "unknown"),
                "label": data.get("name", node),
                "pagerank": self.pagerank.get(node, 0),
                "risk": data.get("risk_score", 0) if data.get("node_type") == "supplier" else 0,
                "country": data.get("country", ""),
                "tier": data.get("tier", 0),
            })
        edges_data = []
        for u, v, data in self.G.edges(data=True):
            edges_data.append({
                "from": u, "to": v,
                "type": data.get("edge_type", ""),
                "volume": data.get("annual_volume", 0),
            })
        return pd.DataFrame(nodes_data), pd.DataFrame(edges_data)

    def impact_analysis(self, disrupted_supplier_ids: List[str]) -> Dict:
        """Given a list of disrupted suppliers, find all impacted SKUs."""
        impacted_skus = set()
        for sup_id in disrupted_supplier_ids:
            if sup_id in self.G:
                for sku in self.G.successors(sup_id):
                    impacted_skus.add(sku)
        # For each impacted SKU, find available alternates
        recoverable = {}
        for sku in impacted_skus:
            alts = self.get_alternate_suppliers(
                sku, exclude_suppliers=disrupted_supplier_ids)
            recoverable[sku] = {
                "alternate_count": len(alts),
                "best_alternate": alts[0]["name"] if alts else "None",
                "best_lead_time": alts[0]["lead_time_days"] if alts else 999,
                "recoverable": len(alts) > 0,
            }
        return {
            "disrupted_suppliers": disrupted_supplier_ids,
            "impacted_skus": list(impacted_skus),
            "impacted_count": len(impacted_skus),
            "sku_recovery": recoverable,
        }


# Global singleton
supplier_graph = SupplierGraph()
