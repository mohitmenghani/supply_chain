"""
RAG Pipeline
ChromaDB-backed retrieval-augmented generation for supply chain knowledge.
Ingests disruption events, best-practice docs, and supplier data.
"""
import os
import json
from typing import List, Dict, Optional
from loguru import logger

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

DATA_DIR   = os.path.join(os.path.dirname(__file__), "../data")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "../data/chromadb")

# Read embedding model from settings — patched to all-mpnet-base-v2 for MI300X
try:
    import sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from config.settings import EMBEDDING_MODEL as _EMBEDDING_MODEL, RAG_TOP_K as _RAG_TOP_K
    _DEFAULT_EMBED_MODEL = _EMBEDDING_MODEL
    _DEFAULT_TOP_K       = _RAG_TOP_K
except ImportError:
    _DEFAULT_EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
    _DEFAULT_TOP_K       = 8


class SupplyChainRAG:
    """
    RAG pipeline for supply chain disruption detection and knowledge retrieval.
    Uses ChromaDB as vector store with sentence-transformers embeddings.
    Falls back to keyword search when ChromaDB unavailable.
    """

    def __init__(self):
        self.collection = None
        self.embedder   = None
        self._docs: List[Dict] = []   # fallback in-memory store
        self._initialized = False

    def initialize(self):
        """Load embedding model and connect to / create ChromaDB collection."""
        if self._initialized:
            return
        # Try sentence-transformers
        if ST_AVAILABLE:
            try:
                self.embedder = SentenceTransformer(_DEFAULT_EMBED_MODEL)
                logger.info(f"Embedder loaded: {_DEFAULT_EMBED_MODEL}")
            except Exception as e:
                logger.warning(f"SentenceTransformer failed: {e}")
        # Try ChromaDB
        if CHROMA_AVAILABLE:
            try:
                os.makedirs(CHROMA_DIR, exist_ok=True)
                client = chromadb.PersistentClient(path=CHROMA_DIR)
                self.collection = client.get_or_create_collection(
                    name="supply_chain",
                    metadata={"hnsw:space": "cosine"},
                )
                logger.info(f"ChromaDB connected. Documents: {self.collection.count()}")
            except Exception as e:
                logger.warning(f"ChromaDB failed: {e}")
        self._initialized = True

    def ingest_documents(self):
        """Ingest all supply chain documents into the vector store."""
        self.initialize()
        docs = self._load_all_documents()
        if not docs:
            logger.warning("No documents to ingest.")
            return

        if self.collection is not None:
            # ChromaDB ingestion
            ids      = [d["id"] for d in docs]
            texts    = [d["text"] for d in docs]
            metas    = [d["metadata"] for d in docs]
            if self.embedder:
                embeddings = self.embedder.encode(texts).tolist()
                self.collection.upsert(
                    ids=ids, documents=texts,
                    metadatas=metas, embeddings=embeddings
                )
            else:
                self.collection.upsert(
                    ids=ids, documents=texts, metadatas=metas)
            logger.info(f"Ingested {len(docs)} docs into ChromaDB.")
        else:
            # In-memory fallback
            self._docs = docs
            logger.info(f"Ingested {len(docs)} docs into memory.")

    def _load_all_documents(self) -> List[Dict]:
        docs = []
        # 1. Disruption events
        evts_path = os.path.join(DATA_DIR, "disruption_events.jsonl")
        if os.path.exists(evts_path):
            with open(evts_path) as f:
                for i, line in enumerate(f):
                    ev = json.loads(line.strip())
                    text = (
                        f"DISRUPTION EVENT: {ev['title']}\n"
                        f"Type: {ev['type']} | Severity: {ev['severity']}\n"
                        f"Details: {ev['description']}\n"
                        f"Affected SKUs: {', '.join(ev.get('affected_skus', []))}\n"
                        f"Affected Suppliers: {', '.join(ev.get('affected_suppliers', []))}\n"
                        f"Delay: {ev.get('estimated_delay_days', 0)} days | "
                        f"Impact: ${ev.get('financial_impact_usd', 0):,}"
                    )
                    docs.append({
                        "id": f"evt_{ev['id']}",
                        "text": text,
                        "metadata": {
                            "source": "disruption_events",
                            "type": ev["type"],
                            "severity": ev["severity"],
                            "event_id": ev["id"],
                        }
                    })
        # 2. Knowledge base
        kb_path = os.path.join(DATA_DIR, "supply_chain_knowledge.txt")
        if os.path.exists(kb_path):
            with open(kb_path) as f:
                content = f.read()
            # Chunk by double newline
            chunks = [c.strip() for c in content.split("\n\n") if len(c.strip()) > 50]
            for i, chunk in enumerate(chunks):
                docs.append({
                    "id": f"kb_{i:04d}",
                    "text": chunk,
                    "metadata": {"source": "knowledge_base", "chunk": i}
                })
        # 3. Supplier info
        graph_path = os.path.join(DATA_DIR, "supplier_graph.json")
        if os.path.exists(graph_path):
            with open(graph_path) as f:
                graph = json.load(f)
            for sup in graph.get("nodes", []):
                text = (
                    f"Supplier: {sup['name']} (ID: {sup['id']})\n"
                    f"Country: {sup['country']} | Tier: {sup['tier']}\n"
                    f"Reliability: {sup['reliability']*100:.0f}% | "
                    f"Lead time: {sup['lead_time_days']} days\n"
                    f"Risk score: {sup['risk_score']} | "
                    f"Capacity: {sup['capacity']:,} units/month"
                )
                docs.append({
                    "id": f"sup_{sup['id']}",
                    "text": text,
                    "metadata": {
                        "source": "supplier_graph",
                        "supplier_id": sup["id"],
                        "country": sup["country"],
                        "tier": str(sup["tier"]),
                    }
                })
        return docs

    def retrieve(self, query: str, top_k: int = _DEFAULT_TOP_K,
                 filter_type: Optional[str] = None) -> List[Dict]:
        """Retrieve most relevant documents for a query."""
        self.initialize()
        if self.collection is not None and self.collection.count() > 0:
            return self._chroma_retrieve(query, top_k, filter_type)
        else:
            return self._keyword_retrieve(query, top_k)

    def _chroma_retrieve(self, query: str, top_k: int,
                         filter_type: Optional[str]) -> List[Dict]:
        where = {"source": filter_type} if filter_type else None
        if self.embedder:
            q_embed = self.embedder.encode([query]).tolist()
            results = self.collection.query(
                query_embeddings=q_embed, n_results=min(top_k, self.collection.count()),
                where=where,
            )
        else:
            results = self.collection.query(
                query_texts=[query], n_results=min(top_k, self.collection.count()),
                where=where,
            )
        docs = []
        for i, doc in enumerate(results["documents"][0]):
            docs.append({
                "text": doc,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if "distances" in results else 0,
                "id": results["ids"][0][i],
            })
        return docs

    def _keyword_retrieve(self, query: str, top_k: int) -> List[Dict]:
        """Simple keyword overlap search as fallback."""
        query_terms = set(query.lower().split())
        scored = []
        source = self._docs if self._docs else self._get_mock_docs()
        for doc in source:
            doc_terms = set(doc["text"].lower().split())
            score     = len(query_terms & doc_terms) / max(len(query_terms), 1)
            scored.append((score, doc))
        scored.sort(reverse=True, key=lambda x: x[0])
        return [d for _, d in scored[:top_k]]

    def _get_mock_docs(self) -> List[Dict]:
        return [
            {"text": "Shanghai Port closure affects electronics supply chain. High severity disruption. Alternate routing via Ningbo available.",
             "metadata": {"source": "disruption_events", "type": "port_closure", "severity": "high"}, "id": "mock_1"},
            {"text": "EOQ formula: sqrt(2*D*S/H). Safety stock = Z * sigma_LT * avg_demand. Reorder point = avg_demand * lead_time + safety_stock.",
             "metadata": {"source": "knowledge_base"}, "id": "mock_2"},
            {"text": "Supplier SUP-003 FastShip Logistics, USA, reliability 95%, lead time 7 days, cost index 1.8.",
             "metadata": {"source": "supplier_graph", "supplier_id": "SUP-003"}, "id": "mock_3"},
        ]

    def build_context(self, query: str, top_k: int = _DEFAULT_TOP_K) -> str:
        """Build a formatted context string from retrieved documents."""
        docs = self.retrieve(query, top_k=top_k)
        if not docs:
            return "No relevant supply chain knowledge found."
        parts = ["=== RETRIEVED SUPPLY CHAIN KNOWLEDGE ===\n"]
        for i, doc in enumerate(docs, 1):
            src = doc.get("metadata", {}).get("source", "unknown")
            parts.append(f"[{i}] Source: {src}\n{doc['text']}\n")
        return "\n".join(parts)


# Global singleton
rag_pipeline = SupplyChainRAG()
