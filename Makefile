# SupplyMind — Makefile
# One-command operations for hackathon day
#
# Usage:
#   make setup       → install deps + generate data + init RAG
#   make run         → launch Streamlit dashboard
#   make train       → pre-train all ML models on AMD GPU
#   make demo        → run CLI narrated demo
#   make test        → run test suite
#   make docker      → build + launch with Docker (AMD ROCm)
#   make clean       → remove generated data + model weights

PYTHON     := python3
STREAMLIT  := streamlit
PORT       := 8501
DATA_DIR   := data
MODEL_DIR  := models/saved
LOG_DIR    := logs

.PHONY: all setup data rag train run demo test docker docker-amd clean lint benchmark

# ── Default ───────────────────────────────────────────────────────────────────
all: setup run

# ── Setup ─────────────────────────────────────────────────────────────────────
setup: deps data rag
	@echo ""
	@echo "✅ SupplyMind ready. Run: make run"
	@echo ""

deps:
	@echo "📦 Installing dependencies..."
	@$(PYTHON) -m pip install -q --upgrade pip
	@$(PYTHON) -m pip install -q \
		streamlit plotly pandas numpy scikit-learn xgboost \
		langchain langchain-community langchain-core \
		chromadb sentence-transformers networkx \
		httpx pydantic loguru psutil joblib tqdm
	@echo "✅ Core deps installed"

deps-gpu:
	@echo "📦 Installing PyTorch for AMD ROCm..."
	@$(PYTHON) -m pip install torch torchvision \
		--index-url https://download.pytorch.org/whl/rocm6.0
	@echo "✅ PyTorch-ROCm installed"

deps-llm:
	@echo "📦 Installing LLM deps..."
	@$(PYTHON) -m pip install transformers accelerate prophet shap
	@echo "✅ LLM deps installed"

deps-all: deps deps-gpu deps-llm
	@echo "✅ All deps installed"

# ── Data ──────────────────────────────────────────────────────────────────────
data:
	@echo "🗄️  Generating synthetic supply chain data..."
	@mkdir -p $(DATA_DIR) $(MODEL_DIR) $(LOG_DIR)
	@$(PYTHON) data/generate_data.py
	@echo "✅ Data generated"

# ── RAG ───────────────────────────────────────────────────────────────────────
rag:
	@echo "🔍 Initializing RAG pipeline (ChromaDB)..."
	@$(PYTHON) -c "from rag.pipeline import rag_pipeline; rag_pipeline.ingest_documents(); print('✅ RAG ready')"

# ── Training ──────────────────────────────────────────────────────────────────
train:
	@echo "🧠 Training all models on AMD GPU..."
	@$(PYTHON) train_models.py
	@echo "✅ Training complete. See logs/training_report.json"

train-lstm:
	@$(PYTHON) -c "
import pandas as pd
from models.lstm_demand import DemandForecaster
df = pd.read_csv('data/m5_sales_sample.csv', parse_dates=['date'])
df = df[df['sku']=='SKU-ELEC-001'].groupby('date')['demand'].sum().reset_index()
df.columns = ['date','demand']
fc = DemandForecaster(); losses = fc.train(df, epochs=20)
print(f'LSTM trained: final loss={losses[-1]:.4f}')
"

train-xgboost:
	@$(PYTHON) -c "
import pandas as pd
from models.inventory_model import reorder_predictor
sales = pd.read_csv('data/m5_sales_sample.csv', parse_dates=['date'])
inv   = pd.read_csv('data/inventory.csv')
result = reorder_predictor.train(inv, sales)
print(f'XGBoost trained: MAE={result[\"mae\"]}')
"

# ── Run ───────────────────────────────────────────────────────────────────────
run:
	@echo "🚀 Launching SupplyMind dashboard on http://localhost:$(PORT)"
	@$(STREAMLIT) run ui/app.py \
		--server.port $(PORT) \
		--server.address 0.0.0.0 \
		--theme.base dark \
		--theme.backgroundColor "\#0a0e17" \
		--theme.primaryColor "\#ED1C24" \
		--theme.secondaryBackgroundColor "\#0d1421" \
		--theme.textColor "\#e6edf3"

run-dev:
	@STREAMLIT_SERVER_RUN_ON_SAVE=true $(MAKE) run

# ── Demo ──────────────────────────────────────────────────────────────────────
demo:
	@echo "🎬 Running SupplyMind demo..."
	@$(PYTHON) demo.py

# ── Tests ─────────────────────────────────────────────────────────────────────
test:
	@echo "🧪 Running test suite..."
	@$(PYTHON) -m pytest tests/ -v --tb=short 2>/dev/null || \
		$(PYTHON) tests/run_tests.py

test-quick:
	@$(PYTHON) tests/run_tests.py --quick

# ── Benchmark ─────────────────────────────────────────────────────────────────
benchmark:
	@echo "⚡ Running AMD GPU benchmark..."
	@$(PYTHON) -c "
from amd.gpu_monitor import monitor
stats = monitor.get_stats()
bench = monitor.get_inference_benchmark()
g = stats.gpus[0] if stats.gpus else None
if g:
    print(f'GPU:       {g.name}')
    print(f'ROCm:      {g.rocm_version}')
    print(f'Util:      {g.utilization_pct:.0f}%')
    print(f'VRAM:      {g.vram_used_mb:.0f}/{g.vram_total_mb:.0f} MB')
    print(f'Temp:      {g.temperature_c:.0f}°C')
    print(f'Speedup:   {bench[\"speedup\"]:.1f}x vs CPU')
else:
    print('No GPU detected (simulation mode)')
"

# ── Ollama ────────────────────────────────────────────────────────────────────
ollama-pull:
	@echo "📥 Pulling LLM models via Ollama..."
	@ollama pull llama3.1:8b
	@ollama pull qwen2.5:7b
	@ollama pull nomic-embed-text
	@echo "✅ Models pulled"

ollama-start:
	@ollama serve &>/tmp/ollama.log & echo "✅ Ollama started (PID: $$!)"

ollama-status:
	@curl -s http://localhost:11434/api/tags | python3 -m json.tool 2>/dev/null || echo "Ollama not running"

# ── Docker ────────────────────────────────────────────────────────────────────
docker:
	@echo "🐳 Building SupplyMind Docker image..."
	@docker build -t supplymind:latest .
	@echo "✅ Image built. Run: make docker-run"

docker-run:
	@docker compose up -d
	@echo "✅ SupplyMind running at http://localhost:$(PORT)"
	@echo "   Ollama at http://localhost:11434"

docker-amd:
	@echo "🔴 Building AMD ROCm Docker image..."
	@docker build -t supplymind:rocm \
		--build-arg BASE_IMAGE=rocm/pytorch:rocm6.0_ubuntu22.04_py3.10_pytorch_2.1.1 .

docker-stop:
	@docker compose down
	@echo "✅ Stopped"

docker-logs:
	@docker compose logs -f supplymind

# ── Lint ──────────────────────────────────────────────────────────────────────
lint:
	@echo "🔍 Checking syntax on all Python files..."
	@$(PYTHON) -c "
import ast, os, sys
errors = []
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in ['__pycache__','.git']]
    for f in files:
        if f.endswith('.py'):
            path = os.path.join(root, f)
            try:
                ast.parse(open(path).read())
                print(f'  ✅ {path}')
            except SyntaxError as e:
                errors.append(f'  ❌ {path}: {e}')
                print(errors[-1])
if errors:
    print(f'\n{len(errors)} error(s) found')
    sys.exit(1)
else:
    print(f'\nAll files OK')
"

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:
	@echo "🧹 Cleaning generated files..."
	@rm -f $(DATA_DIR)/m5_sales_sample.csv \
		$(DATA_DIR)/inventory.csv \
		$(DATA_DIR)/supplier_graph.json \
		$(DATA_DIR)/disruption_events.jsonl \
		$(DATA_DIR)/supply_chain_knowledge.txt
	@rm -rf $(DATA_DIR)/chromadb
	@rm -f $(MODEL_DIR)/*.pt $(MODEL_DIR)/*.json $(MODEL_DIR)/*.pkl
	@rm -f $(LOG_DIR)/*.json $(LOG_DIR)/*.log
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@echo "✅ Cleaned"

clean-all: clean
	@rm -rf .venv venv
	@echo "✅ Full clean done"

# ── Info ──────────────────────────────────────────────────────────────────────
info:
	@echo ""
	@echo "  SupplyMind — Intelligent Supply Chain AI"
	@echo "  AMD Hackathon Project"
	@echo ""
	@echo "  Commands:"
	@echo "    make setup     → Full setup (deps + data + RAG)"
	@echo "    make run       → Launch dashboard (port $(PORT))"
	@echo "    make train     → Train all ML models on AMD GPU"
	@echo "    make demo      → CLI narrated demo for judges"
	@echo "    make test      → Run test suite"
	@echo "    make benchmark → AMD GPU performance report"
	@echo "    make docker    → Docker build + launch"
	@echo "    make lint      → Syntax check all files"
	@echo "    make clean     → Remove generated files"
	@echo ""
	@echo "  Stack: Llama 3.1 · Deepseek-R1 · Qwen2.5 · LSTM · XGBoost · Prophet"
	@echo "         NetworkX · ChromaDB · ROCm · Streamlit"
	@echo ""
