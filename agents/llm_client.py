"""
LLM Client
Unified interface for Ollama / vLLM backends running open-source models on AMD GPU.
Tracks tokens used, latency, and inference benchmarks per call.
"""
import time
import httpx
import json
from typing import Optional, List, Dict, Generator
from dataclasses import dataclass, field
from loguru import logger

try:
    import sys
    sys.path.insert(0, "..")
    from config.settings import (
        LLM_BACKEND, OLLAMA_BASE_URL, VLLM_BASE_URL, MODELS
    )
except ImportError:
    LLM_BACKEND     = "mock"
    OLLAMA_BASE_URL = "http://localhost:11434"
    VLLM_BASE_URL   = "http://localhost:8000"
    # Defaults mirror settings.py — 70B for MI300X, change to 8b if needed
    MODELS = {
        "orchestrator": "llama3.1:70b",
        "disruption":   "llama3.1:70b",
        "inventory":    "deepseek-r1:70b",
        "recommender":  "qwen2.5:72b",
        "embeddings":   "nomic-embed-text",
    }


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    backend: str = "unknown"


@dataclass
class TokenUsageTracker:
    """Tracks cumulative token usage and latency per agent."""
    records: List[Dict] = field(default_factory=list)

    def record(self, agent: str, response: LLMResponse):
        self.records.append({
            "agent": agent,
            "model": response.model,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "total_tokens": response.total_tokens,
            "latency_ms": response.latency_ms,
            "timestamp": time.time(),
        })

    def summary(self) -> Dict:
        if not self.records:
            return {}
        import pandas as pd
        df = pd.DataFrame(self.records)
        return {
            "total_calls": len(df),
            "total_tokens": int(df["total_tokens"].sum()),
            "avg_latency_ms": round(df["latency_ms"].mean(), 1),
            "by_agent": df.groupby("agent")["total_tokens"].sum().to_dict(),
        }


# Global tracker
usage_tracker = TokenUsageTracker()


class LLMClient:
    """
    Unified LLM client. Tries Ollama first, falls back to mock for demo.
    Designed for AMD GPU inference via vLLM or Ollama with ROCm backend.
    """

    def __init__(self, backend: str = LLM_BACKEND):
        self.backend = backend
        self._http   = httpx.Client(timeout=120.0)
        self._async_http = None  # lazy
        logger.info(f"LLMClient initialized with backend={backend}")

    def _detect_available_backend(self) -> str:
        """Check which backend is actually reachable."""
        try:
            r = self._http.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
            if r.status_code == 200:
                return "ollama"
        except Exception:
            pass
        try:
            r = self._http.get(f"{VLLM_BASE_URL}/v1/models", timeout=3)
            if r.status_code == 200:
                return "vllm"
        except Exception:
            pass
        return "mock"

    def chat(self, messages: List[Dict], model_role: str = "orchestrator",
             temperature: float = 0.3, max_tokens: int = 1024) -> LLMResponse:
        """Single-turn chat completion with token tracking."""
        backend = self._detect_available_backend()
        model   = MODELS.get(model_role, MODELS["orchestrator"])
        t0      = time.time()
        try:
            if backend == "ollama":
                return self._ollama_chat(messages, model, temperature,
                                         max_tokens, t0)
            elif backend == "vllm":
                return self._vllm_chat(messages, model, temperature,
                                       max_tokens, t0)
            else:
                return self._mock_chat(messages, model_role, t0)
        except Exception as e:
            logger.warning(f"LLM call failed ({backend}): {e}. Using mock.")
            return self._mock_chat(messages, model_role, t0)

    def _ollama_chat(self, messages, model, temperature, max_tokens, t0) -> LLMResponse:
        payload = {
            "model": model,
            "messages": messages,
            "options": {"temperature": temperature, "num_predict": max_tokens},
            "stream": False,
        }
        r = self._http.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
        r.raise_for_status()
        data = r.json()
        content = data["message"]["content"]
        latency = (time.time() - t0) * 1000
        # Ollama token counts
        p_tok = data.get("prompt_eval_count", len(" ".join(
            m["content"] for m in messages).split()) * 1)
        c_tok = data.get("eval_count", len(content.split()))
        return LLMResponse(
            content=content, model=model,
            prompt_tokens=p_tok, completion_tokens=c_tok,
            total_tokens=p_tok + c_tok, latency_ms=round(latency, 1),
            backend="ollama",
        )

    def _vllm_chat(self, messages, model, temperature, max_tokens, t0) -> LLMResponse:
        payload = {
            "model": model, "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens,
        }
        r = self._http.post(f"{VLLM_BASE_URL}/v1/chat/completions", json=payload)
        r.raise_for_status()
        data    = r.json()
        choice  = data["choices"][0]
        content = choice["message"]["content"]
        usage   = data.get("usage", {})
        latency = (time.time() - t0) * 1000
        return LLMResponse(
            content=content, model=model,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            latency_ms=round(latency, 1),
            backend="vllm",
        )

    def _mock_chat(self, messages, model_role, t0) -> LLMResponse:
        """Deterministic mock responses for demo / testing."""
        import random, math
        last_msg = messages[-1]["content"] if messages else ""
        time.sleep(0.4 + random.uniform(0, 0.3))  # simulate GPU inference

        responses = {
            "orchestrator": (
                "I've analyzed your supply chain query and routed it to the relevant agents. "
                "The Demand Forecast Agent has identified a 23% demand spike for SKU-ELEC-003 "
                "in the East region. The Disruption Agent flagged the Shanghai port closure "
                "as high severity. Inventory optimization is recommending an emergency reorder "
                "of 2,400 units via air freight. Action Recommender has identified two alternate "
                "suppliers. All findings consolidated below."
            ),
            "disruption": (
                "**Disruption Analysis**: Based on retrieved supply chain incident reports, "
                "the Shanghai Yangshan Port closure (EVT-001) poses a HIGH risk to electronics "
                "and mechanical component supply. Affected suppliers SUP-001 and SUP-002 "
                "collectively supply 65% of SKU-ELEC-001 demand. Estimated delay: 5-7 days. "
                "Historical precedent: similar closures in 2021 caused 12% inventory depletion "
                "over 3 weeks. **Recommendation**: Activate alternate routing via Ningbo Port "
                "and pre-authorize emergency replenishment for affected SKUs."
            ),
            "inventory": (
                "**Inventory Optimization Analysis**: \n\n"
                "Using EOQ model with current demand parameters:\n"
                "- EOQ for SKU-ELEC-001: 1,847 units (optimal order quantity)\n"
                "- Current DOS (Days of Supply): 4.2 days — CRITICAL\n"
                "- Safety stock required: 840 units (95% service level)\n"
                "- Reorder point trigger: 1,680 units\n\n"
                "XGBoost reorder signal confidence: 94.3%\n"
                "Key drivers: demand variance (+2.1σ), lead time extension (+5 days), "
                "low stock ratio (0.31x). Immediate reorder of 2,400 units recommended."
            ),
            "recommender": (
                "**Top Recommended Actions** (ranked by impact/cost ratio):\n\n"
                "1. 🔴 **Emergency Air Freight** — SKU-ELEC-001, 2,400 units via FastShip "
                "Logistics (SUP-003, reliability 95%). Lead time: 7 days. Cost premium: +$18,000. "
                "Avoids $2.5M stockout risk. ROI: 138x.\n\n"
                "2. 🟡 **Activate Alternate Supplier** — Switch 40% volume to Euro Components "
                "(SUP-004, reliability 97%, Germany). Lead time: 18 days. No premium. "
                "Reduces geographic concentration risk.\n\n"
                "3. 🟢 **Regional Inventory Rebalancing** — Transfer 1,200 units from West "
                "(overstock 1.8x) to East (critical 0.3x). Zero procurement cost. "
                "Execution: 2-3 days via internal logistics."
            ),
        }
        content = responses.get(model_role, responses["orchestrator"])

        # Simulate realistic token counts
        p_tok = len(" ".join(m["content"] for m in messages).split())
        c_tok = len(content.split())
        latency = (time.time() - t0) * 1000

        return LLMResponse(
            content=content,
            model=f"{model_role}-model (mock)",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_ms=round(latency, 1),
            backend="mock",
        )

    def embed(self, text: str) -> List[float]:
        """Generate embeddings via Ollama (for RAG)."""
        try:
            r = self._http.post(
                f"{OLLAMA_BASE_URL}/api/embeddings",
                json={"model": MODELS["embeddings"], "prompt": text},
                timeout=30,
            )
            if r.status_code == 200:
                return r.json()["embedding"]
        except Exception:
            pass
        # Fallback: random unit vector for demo
        import numpy as np
        v = np.random.randn(384)
        return (v / np.linalg.norm(v)).tolist()


# Global client
llm_client = LLMClient()
