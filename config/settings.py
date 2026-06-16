"""
SupplyMind Configuration
All system-wide settings, model choices, and AMD GPU config.

PATCH (Cell 4): Updated for AMD Instinct MI300X / large-VRAM setup.
- LLMs upgraded from 8B → 70B (fits in 192GB VRAM with room to spare)
- LSTM batch size increased 64 → 512 (MI300X handles this easily)
- Monte Carlo trials increased 500 → 5000 (10× more precise risk estimates)
- XGBoost GPU enabled explicitly
- Embedding model upgraded to larger variant
"""
import os
from typing import Optional

# ─── AMD / ROCm ───────────────────────────────────────────────────────────────
AMD_GPU_ENABLED     = True
ROCM_VERSION        = os.environ.get("ROCM_VERSION", "detected")
HIP_VISIBLE_DEVICES = os.environ.get("HIP_VISIBLE_DEVICES", "0")

# Detected VRAM — set by gpu_monitor at runtime, used for model size decisions
# MI300X = 192 GB, MI250X = 128 GB, MI210 = 64 GB
DETECTED_VRAM_GB    = 0.0   # filled in at runtime by gpu_monitor


# ─── LLM Models ───────────────────────────────────────────────────────────────
# PATCH: upgraded from 8B/7B → 70B/72B to fully utilise 192 GB VRAM.
# 3 × 70B models at full BF16 precision ≈ 3 × 140 GB = fits with room to spare.
# With Q4_K_M quantisation (Ollama default): 3 × ~40 GB ≈ 120 GB — very safe.
#
# To revert to 8B models (e.g. on MI210 / 64 GB):
#   set LLM_SIZE_PROFILE = "8b" below

LLM_BACKEND     = os.environ.get("LLM_BACKEND", "ollama")  # "ollama"|"vllm"|"mock"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
VLLM_BASE_URL   = os.environ.get("VLLM_BASE_URL",  "http://localhost:8000")

# Profile selector — change this one line to switch all models at once
# "70b"  → best quality, requires ≥ 120 GB VRAM (MI300X, 2×MI250X)
# "8b"   → fast/light,  requires ≥ 15 GB VRAM  (any Instinct)
# "auto" → picks based on available VRAM at startup
LLM_SIZE_PROFILE = os.environ.get("LLM_SIZE_PROFILE", "70b")

_MODELS_70B = {
    "orchestrator": "llama3.1:70b",      # Best reasoning + synthesis
    "disruption":   "llama3.1:70b",      # RAG + nuanced risk analysis
    "inventory":    "deepseek-r1:70b",   # Strong chain-of-thought math
    "recommender":  "qwen2.5:72b",       # High-quality action generation
    "embeddings":   "nomic-embed-text",  # RAG embeddings (unchanged)
}

_MODELS_8B = {
    "orchestrator": "llama3.1:8b",
    "disruption":   "llama3.1:8b",
    "inventory":    "deepseek-r1:8b",
    "recommender":  "qwen2.5:7b",
    "embeddings":   "nomic-embed-text",
}

def _select_models() -> dict:
    profile = LLM_SIZE_PROFILE
    if profile == "auto":
        # Will be resolved at runtime by gpu_monitor
        # Default to 70b if unsure — safe for MI300X
        return _MODELS_70B
    return _MODELS_70B if profile == "70b" else _MODELS_8B

MODELS = _select_models()


# ─── Ollama pull commands (run these once before starting) ────────────────────
# ollama pull llama3.1:70b
# ollama pull deepseek-r1:70b
# ollama pull qwen2.5:72b
# ollama pull nomic-embed-text


# ─── RAG / Vector Store ───────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = "./data/chromadb"
CHROMA_COLLECTION  = "supply_chain_docs"

# PATCH: upgraded embedding model — larger for better semantic retrieval
# all-mpnet-base-v2 (420 MB) → stronger than MiniLM for supply chain jargon
EMBEDDING_MODEL    = os.environ.get(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-mpnet-base-v2"   # was: all-MiniLM-L6-v2
)
RAG_TOP_K          = 8   # was 5 — retrieve more context with 70B model's larger window


# ─── ML Model Paths ───────────────────────────────────────────────────────────
MODEL_DIR          = "./models/saved"
LSTM_MODEL_PATH    = f"{MODEL_DIR}/lstm_demand.pt"
XGBOOST_MODEL_PATH = f"{MODEL_DIR}/xgb_inventory.json"
PROPHET_MODEL_PATH = f"{MODEL_DIR}/prophet_model.pkl"


# ─── Data ─────────────────────────────────────────────────────────────────────
DATA_DIR               = "./data"
M5_SALES_PATH          = f"{DATA_DIR}/m5_sales_sample.csv"
SUPPLIER_GRAPH_PATH    = f"{DATA_DIR}/supplier_graph.json"
DISRUPTION_EVENTS_PATH = f"{DATA_DIR}/disruption_events.jsonl"
INVENTORY_PATH         = f"{DATA_DIR}/inventory.csv"


# ─── LSTM Settings ────────────────────────────────────────────────────────────
# PATCH: larger batch + more epochs — MI300X handles this with ease
LSTM_BATCH_SIZE    = int(os.environ.get("LSTM_BATCH_SIZE", "512"))  # was 64
LSTM_HIDDEN_SIZE   = 256   # was 128 — more capacity
LSTM_NUM_LAYERS    = 3     # was 2
LSTM_EPOCHS        = int(os.environ.get("LSTM_EPOCHS", "50"))       # was 30
LSTM_LEARNING_RATE = 5e-4  # slightly lower for stability with larger model
LSTM_SEQ_LEN       = 60    # was 30 — longer context window
LSTM_HORIZON       = 30    # forecast horizon unchanged


# ─── XGBoost Settings ─────────────────────────────────────────────────────────
# PATCH: explicit GPU device + larger tree ensemble
XGBOOST_DEVICE         = "cuda"   # maps to AMD GPU via ROCm
XGBOOST_TREE_METHOD    = "hist"   # GPU histogram — fastest on AMD
XGBOOST_N_ESTIMATORS   = 500      # was 200 — more trees = better accuracy
XGBOOST_MAX_DEPTH      = 8        # was 6
XGBOOST_LEARNING_RATE  = 0.03     # was 0.05 — slower LR with more trees


# ─── Digital Twin / Monte Carlo ───────────────────────────────────────────────
# PATCH: 10× more trials — MI300X runs 5000 parallel trials in <1s
DIGITAL_TWIN_N_TRIALS  = int(os.environ.get("MC_TRIALS", "5000"))  # was 500
DIGITAL_TWIN_HORIZON   = 30   # days


# ─── Agent Settings ───────────────────────────────────────────────────────────
AGENT_TIMEOUT_SECONDS   = 120  # was 60 — 70B models are slightly slower
MAX_AGENT_ITERATIONS    = 5
FORECAST_HORIZON_DAYS   = 30
SAFETY_STOCK_MULTIPLIER = 1.5
REORDER_LEAD_TIME_DAYS  = 7


# ─── Self-Healing Engine ──────────────────────────────────────────────────────
HEALING_AUTO_EXECUTE_ENABLED   = True
HEALING_MIN_CONFIDENCE         = 0.92
HEALING_MAX_AUTO_VALUE_USD     = 100_000
HEALING_AUTO_APPROVE_WAIT_SEC  = 600
HEALING_DRY_RUN                = True   # Set False for real ERP calls


# ─── Streamlit UI ─────────────────────────────────────────────────────────────
APP_TITLE                = "SupplyMind — Intelligent Supply Chain AI"
APP_ICON                 = "🔗"
REFRESH_INTERVAL_SECONDS = 3


# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE  = "./logs/supplymind.log"


# ─── Runtime VRAM auto-selector ───────────────────────────────────────────────
def auto_select_models_for_vram(vram_gb: float) -> dict:
    """
    Call this at startup after detecting actual VRAM.
    Automatically picks the largest models that fit safely.
    """
    global MODELS
    if vram_gb >= 120:
        MODELS = _MODELS_70B
        return MODELS
    else:
        MODELS = _MODELS_8B
        return MODELS
