#!/usr/bin/env bash
# SupplyMind — AMD Jupyter / ROCm Launch Script
# Run: bash run.sh
# Or step by step: see STEPS below
set -e

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║     SupplyMind — Intelligent Supply Chain AI        ║"
echo "║     AMD Instinct MI300X · ROCm · Hackathon          ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# ── STEP 1: AMD ROCm check ────────────────────────────────────────────────────
echo "─── Step 1: AMD ROCm environment ───────────────────────"
if command -v rocm-smi &>/dev/null; then
    rocm-smi --showproductname 2>/dev/null | head -5 || true
    echo "✅ rocm-smi found"
else
    echo "⚠️  rocm-smi not in PATH — GPU monitor will use /sys fallback"
fi

python3 -c "
import torch, subprocess, json, glob
available = torch.cuda.is_available()
print(f'PyTorch:      {torch.__version__}')
print(f'ROCm visible: {available}')
if available:
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    # Patched name detection
    name = torch.cuda.get_device_name(0).strip()
    if not name:
        try:
            r = subprocess.run(['rocm-smi','--showproductname','--json'],
                capture_output=True,text=True,timeout=3)
            data = json.loads(r.stdout)
            for info in data.values():
                n = (info.get('Card series') or info.get('Card model','')).strip()
                if n: name=n; break
        except: pass
    if not name:
        paths = sorted(glob.glob('/sys/class/drm/card*/device/product_name'))
        if paths: name = open(paths[0]).read().strip()
    print(f'GPU:          {name or \"AMD Instinct GPU\"}')
    print(f'VRAM:         {vram:.0f} GB')
    print('✅ GPU ready for training and inference')
" 2>/dev/null || echo "⚠️  PyTorch check failed — is ROCm wheel installed?"
echo ""

# ── STEP 2: Install dependencies ─────────────────────────────────────────────
echo "─── Step 2: Dependencies ────────────────────────────────"
if python3 -c "import streamlit, pandas, networkx" 2>/dev/null; then
    echo "✅ Core dependencies already installed"
else
    echo "Installing dependencies..."
    pip install -q -r requirements.txt
    echo "✅ Dependencies installed"
fi
echo ""

# ── STEP 3: Generate data ─────────────────────────────────────────────────────
echo "─── Step 3: Generate supply chain data ─────────────────"
if [ -f "data/m5_sales_sample.csv" ]; then
    rows=$(python3 -c "import pandas as pd; print(f\"{len(pd.read_csv('data/m5_sales_sample.csv')):,}\")" 2>/dev/null || echo "?")
    echo "✅ Data already exists ($rows rows)"
else
    echo "Generating synthetic data..."
    python3 data/generate_data.py
    echo "✅ Data generated"
fi
echo ""

# ── STEP 4: RAG init ─────────────────────────────────────────────────────────
echo "─── Step 4: RAG pipeline ────────────────────────────────"
if [ -d "data/chromadb" ] && [ "$(ls -A data/chromadb 2>/dev/null)" ]; then
    echo "✅ ChromaDB already initialised"
else
    echo "Initialising RAG pipeline..."
    python3 -c "
from rag.pipeline import rag_pipeline
rag_pipeline.ingest_documents()
print('✅ RAG ready')
"
fi
echo ""

# ── STEP 5: LLM backend check ────────────────────────────────────────────────
echo "─── Step 5: LLM backend ─────────────────────────────────"
if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "✅ Ollama running on localhost:11434"
    echo "   Models available:"
    curl -s http://localhost:11434/api/tags | python3 -c "
import json,sys
data=json.load(sys.stdin)
for m in data.get('models',[]): print(f'   · {m[\"name\"]}')
" 2>/dev/null || true
else
    echo "⚠️  Ollama not running — app will use mock LLM mode"
    echo "   To enable real LLMs:"
    echo "     ollama serve &"
    echo "     ollama pull llama3.1:70b"
    echo "     ollama pull deepseek-r1:70b"
    echo "     ollama pull qwen2.5:72b"
    echo "   (or set LLM_BACKEND=mock to continue without LLMs)"
    export LLM_BACKEND=mock
fi
echo ""

# ── STEP 6: Launch Streamlit ──────────────────────────────────────────────────
echo "─── Step 6: Launching SupplyMind ────────────────────────"
echo "   URL: http://localhost:8501"
echo "   For remote AMD server: ssh -L 8501:localhost:8501 user@server"
echo ""
mkdir -p logs

streamlit run ui/app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --theme.base light \
    --theme.backgroundColor "#f8f9fb" \
    --theme.secondaryBackgroundColor "#ffffff" \
    --theme.primaryColor "#ef4444" \
    --theme.textColor "#111827"
