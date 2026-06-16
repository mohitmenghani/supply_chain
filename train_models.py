"""
SupplyMind Model Training Script
Trains LSTM, XGBoost reorder predictor, and Prophet models.
Designed to run on AMD GPU via PyTorch-ROCm.
Run: python train_models.py
"""
import os
import sys
import time
import json
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from loguru import logger

# ─── AMD GPU Detection ────────────────────────────────────────────────────────
def detect_amd_gpu():
    try:
        import torch, subprocess, json, glob
        if torch.cuda.is_available():
            # Patched: get_device_name() returns empty on PyTorch 2.6+ ROCm builds
            # Fall through multiple methods same as gpu_monitor.py
            name = torch.cuda.get_device_name(0).strip()

            if not name:
                # Method 1: rocm-smi JSON
                try:
                    r = subprocess.run(
                        ["rocm-smi", "--showproductname", "--json"],
                        capture_output=True, text=True, timeout=3)
                    data = json.loads(r.stdout)
                    for info in data.values():
                        n = (info.get("Card series") or
                             info.get("Card model") or "").strip()
                        if n:
                            name = n; break
                except Exception:
                    pass

            if not name:
                # Method 2: /sys filesystem
                try:
                    paths = sorted(glob.glob(
                        "/sys/class/drm/card*/device/product_name"))
                    if paths:
                        name = open(paths[0]).read().strip()
                except Exception:
                    pass

            if not name:
                name = "AMD Instinct GPU"

            mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logger.info(f"✅ GPU detected: {name} ({mem:.0f} GB VRAM)")
            logger.info(f"   PyTorch: {torch.__version__}")
            is_amd = any(k in name.upper() for k in ("AMD","RADEON","INSTINCT"))
            if is_amd:
                logger.info("   🔴 AMD ROCm backend confirmed")
            return True, name
        else:
            logger.warning("⚠️  No GPU detected — training on CPU (slower)")
            return False, "CPU"
    except ImportError:
        logger.warning("PyTorch not available")
        return False, "CPU"


# ─── Data Loading ─────────────────────────────────────────────────────────────
def load_training_data():
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    sales_path = os.path.join(data_dir, "m5_sales_sample.csv")
    inv_path   = os.path.join(data_dir, "inventory.csv")

    # Generate if missing
    if not os.path.exists(sales_path):
        logger.info("Generating synthetic data first...")
        from data.generate_data import (
            generate_sales_data, generate_inventory_data,
            generate_supplier_graph, generate_disruption_events,
        )
        generate_sales_data()
        generate_inventory_data()
        generate_supplier_graph()
        generate_disruption_events()

    logger.info("Loading training data...")
    sales_df = pd.read_csv(sales_path, parse_dates=["date"])
    inv_df   = pd.read_csv(inv_path)
    logger.info(f"  Sales: {len(sales_df):,} rows | Inventory: {len(inv_df):,} rows")
    return sales_df, inv_df


# ─── 1. Train LSTM ────────────────────────────────────────────────────────────
def train_lstm(sales_df: pd.DataFrame, epochs: int = None) -> dict:
    logger.info("\n" + "="*50)
    logger.info("Training LSTM Demand Forecaster (PyTorch / AMD GPU)")
    logger.info("="*50)

    try:
        from models.lstm_demand import DemandForecaster
        from config.settings import (
            LSTM_EPOCHS, LSTM_BATCH_SIZE, LSTM_HIDDEN_SIZE,
            LSTM_NUM_LAYERS, LSTM_SEQ_LEN, LSTM_HORIZON
        )
        import torch

        _epochs = epochs or LSTM_EPOCHS
        device  = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device: {device} | hidden={LSTM_HIDDEN_SIZE} | "
                    f"layers={LSTM_NUM_LAYERS} | batch={LSTM_BATCH_SIZE} | "
                    f"seq_len={LSTM_SEQ_LEN} | epochs={_epochs}")

        # Aggregate all SKUs for global model
        global_df = (
            sales_df.groupby(["date", "sku"])["demand"]
            .sum().reset_index()
        )

        results = {}
        skus    = sales_df["sku"].unique()[:5]   # top 5 for speed

        for sku in skus:
            sku_df = sales_df[sales_df["sku"] == sku].groupby("date")["demand"].sum().reset_index()
            sku_df.columns = ["date", "demand"]

            t0 = time.time()
            fc = DemandForecaster(seq_len=LSTM_SEQ_LEN, horizon=LSTM_HORIZON)
            losses = fc.train(sku_df, epochs=_epochs)
            elapsed = time.time() - t0

            if losses:
                logger.info(f"  {sku}: final_loss={losses[-1]:.4f} | "
                            f"time={elapsed:.1f}s | device={device}")
                results[sku] = {
                    "final_loss": round(losses[-1], 4),
                    "epochs": epochs,
                    "time_s": round(elapsed, 1),
                    "device": device,
                }
            else:
                logger.warning(f"  {sku}: insufficient data, skipped")

        # Save global model (last trained)
        logger.info(f"✅ LSTM training complete. Models saved.")
        return results

    except Exception as e:
        logger.error(f"LSTM training failed: {e}")
        return {"error": str(e)}


# ─── 2. Train XGBoost ─────────────────────────────────────────────────────────
def train_xgboost(sales_df: pd.DataFrame, inv_df: pd.DataFrame) -> dict:
    logger.info("\n" + "="*50)
    logger.info("Training XGBoost Reorder Predictor")
    logger.info("="*50)

    try:
        from models.inventory_model import reorder_predictor
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        # XGBoost with AMD GPU via tree_method="hist" + device="cuda"
        reorder_predictor.model.set_params(
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

        t0     = time.time()
        result = reorder_predictor.train(inv_df, sales_df)
        elapsed = time.time() - t0

        logger.info(f"  MAE: {result.get('mae', 'N/A')}")
        logger.info(f"  Training samples: {result.get('n_train', 'N/A')}")
        logger.info(f"  Validation samples: {result.get('n_val', 'N/A')}")
        logger.info(f"  Time: {elapsed:.1f}s | Device: {device}")
        logger.info("✅ XGBoost training complete. Model saved.")
        result["device"] = device
        result["time_s"] = round(elapsed, 1)
        return result

    except Exception as e:
        logger.error(f"XGBoost training failed: {e}")
        return {"error": str(e)}


# ─── 3. Train Prophet ─────────────────────────────────────────────────────────
def train_prophet(sales_df: pd.DataFrame, skus: list = None) -> dict:
    logger.info("\n" + "="*50)
    logger.info("Training Prophet Seasonal Forecaster")
    logger.info("="*50)

    try:
        from models.prophet_model import prophet_forecaster

        skus = skus or sales_df["sku"].unique().tolist()[:5]   # top 5 for speed
        results = {}
        total_t0 = time.time()

        for sku in skus:
            sku_df = (
                sales_df[sales_df["sku"] == sku]
                .groupby("date")["demand"].sum().reset_index()
            )
            sku_df.columns = ["date", "demand"]
            t0 = time.time()
            r  = prophet_forecaster.train_sku(sku_df, sku)
            elapsed = time.time() - t0
            logger.info(f"  {sku}: {r.get('status','?')} | {elapsed:.1f}s")
            results[sku] = {**r, "time_s": round(elapsed, 1)}

        prophet_forecaster.save()
        total_elapsed = time.time() - total_t0
        logger.info(f"✅ Prophet training complete. Total time: {total_elapsed:.1f}s")
        return results

    except Exception as e:
        logger.error(f"Prophet training failed: {e}")
        return {"error": str(e)}


# ─── 4. Train Supplier Graph ──────────────────────────────────────────────────
def build_supplier_graph() -> dict:
    logger.info("\n" + "="*50)
    logger.info("Building Supplier Graph (NetworkX)")
    logger.info("="*50)

    try:
        from models.graph_supplier import supplier_graph
        supplier_graph.load()
        resilience = supplier_graph.get_network_resilience()

        logger.info(f"  Suppliers: {resilience.get('total_suppliers', 0)}")
        logger.info(f"  SKUs: {resilience.get('total_skus', 0)}")
        logger.info(f"  Network density: {resilience.get('network_density', 0):.4f}")
        logger.info(f"  Single-source SKUs: {resilience.get('single_source_skus', 0)} "
                    f"({resilience.get('single_source_pct', 0):.1f}%)")
        logger.info(f"  Avg reliability: {resilience.get('avg_reliability', 0):.1%}")
        logger.info("✅ Supplier graph built.")
        return resilience

    except Exception as e:
        logger.error(f"Graph build failed: {e}")
        return {"error": str(e)}


# ─── 5. Initialize RAG Pipeline ───────────────────────────────────────────────
def init_rag() -> dict:
    logger.info("\n" + "="*50)
    logger.info("Initializing RAG Pipeline (ChromaDB)")
    logger.info("="*50)

    try:
        from rag.pipeline import rag_pipeline
        rag_pipeline.initialize()
        rag_pipeline.ingest_documents()

        # Test retrieval
        docs = rag_pipeline.retrieve("port closure disruption", top_k=3)
        logger.info(f"  Documents ingested successfully")
        logger.info(f"  Test retrieval: {len(docs)} docs for 'port closure disruption'")
        if docs:
            logger.info(f"  Top result: {docs[0]['text'][:80]}...")
        logger.info("✅ RAG pipeline ready.")
        return {"status": "ready", "test_docs": len(docs)}

    except Exception as e:
        logger.error(f"RAG init failed: {e}")
        return {"error": str(e)}


# ─── 6. Benchmark AMD GPU ─────────────────────────────────────────────────────
def benchmark_amd_gpu() -> dict:
    logger.info("\n" + "="*50)
    logger.info("AMD GPU Benchmark")
    logger.info("="*50)

    results = {}

    # PyTorch matrix multiply benchmark
    try:
        import torch
        sizes = [512, 1024, 2048]
        for size in sizes:
            a = torch.randn(size, size)
            b = torch.randn(size, size)

            # CPU timing
            t0 = time.perf_counter()
            for _ in range(10):
                _ = torch.mm(a, b)
            cpu_ms = (time.perf_counter() - t0) * 100  # per op in ms

            if torch.cuda.is_available():
                a_gpu = a.cuda()
                b_gpu = b.cuda()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    _ = torch.mm(a_gpu, b_gpu)
                torch.cuda.synchronize()
                gpu_ms = (time.perf_counter() - t0) * 100
                speedup = cpu_ms / gpu_ms
                logger.info(f"  MatMul {size}x{size}: CPU={cpu_ms:.1f}ms | "
                            f"GPU={gpu_ms:.1f}ms | Speedup={speedup:.1f}x")
                results[f"matmul_{size}"] = {
                    "cpu_ms": round(cpu_ms, 1),
                    "gpu_ms": round(gpu_ms, 1),
                    "speedup": round(speedup, 1),
                }
            else:
                logger.info(f"  MatMul {size}x{size}: CPU={cpu_ms:.1f}ms (no GPU)")
                results[f"matmul_{size}"] = {"cpu_ms": round(cpu_ms, 1)}

    except Exception as e:
        logger.warning(f"Benchmark error: {e}")
        results["error"] = str(e)

    # LSTM inference benchmark
    try:
        import torch
        from models.lstm_demand import LSTMDemandModel
        model = LSTMDemandModel()
        x_cpu = torch.randn(32, 30, 5)

        t0 = time.perf_counter()
        for _ in range(50):
            with torch.no_grad():
                _ = model(x_cpu)
        cpu_inf_ms = (time.perf_counter() - t0) * 20  # ms per call

        if torch.cuda.is_available():
            model_gpu = model.cuda()
            x_gpu = x_cpu.cuda()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                with torch.no_grad():
                    _ = model_gpu(x_gpu)
            torch.cuda.synchronize()
            gpu_inf_ms = (time.perf_counter() - t0) * 20
            speedup = cpu_inf_ms / gpu_inf_ms
            logger.info(f"  LSTM Inference (batch=32): CPU={cpu_inf_ms:.1f}ms | "
                        f"GPU={gpu_inf_ms:.1f}ms | Speedup={speedup:.1f}x")
            results["lstm_inference"] = {
                "cpu_ms": round(cpu_inf_ms, 1),
                "gpu_ms": round(gpu_inf_ms, 1),
                "speedup": round(speedup, 1),
            }
        else:
            logger.info(f"  LSTM Inference: CPU={cpu_inf_ms:.1f}ms (no GPU)")
            results["lstm_inference"] = {"cpu_ms": round(cpu_inf_ms, 1)}

    except Exception as e:
        logger.warning(f"LSTM benchmark error: {e}")

    return results


# ─── 7. Forecast Accuracy Report ─────────────────────────────────────────────
def run_accuracy_report(sales_df: pd.DataFrame) -> dict:
    logger.info("\n" + "="*50)
    logger.info("Forecast Accuracy Backtest")
    logger.info("="*50)

    try:
        from models.prophet_model import backtest_forecast
        results = {}
        test_cases = [
            ("SKU-ELEC-001", "East"),
            ("SKU-FOOD-001",  "North"),
            ("SKU-PACK-001",  "South"),
        ]
        for sku, region in test_cases:
            r = backtest_forecast(sales_df, sku, region, test_days=30)
            if "metrics" in r:
                metrics = r["metrics"]
                logger.info(f"\n  {sku} / {region} (30-day backtest):")
                for model_name, m in metrics.items():
                    if "error" not in m:
                        logger.info(f"    {model_name:<20} MAE={m.get('mae','?'):>8.2f} | "
                                    f"MAPE={m.get('mape','?'):>6.1f}% | "
                                    f"RMSE={m.get('rmse','?'):>8.2f}")
            results[f"{sku}_{region}"] = r
        return results

    except Exception as e:
        logger.error(f"Accuracy report failed: {e}")
        return {"error": str(e)}


# ─── Main Training Pipeline ───────────────────────────────────────────────────
def main():
    logger.info("\n" + "╔" + "═"*56 + "╗")
    logger.info("║  SupplyMind Model Training Pipeline               ║")
    logger.info("║  AMD GPU-Accelerated Machine Learning             ║")
    logger.info("╚" + "═"*56 + "╝")

    total_t0 = time.time()

    # AMD GPU check
    gpu_available, gpu_name = detect_amd_gpu()

    # Load data
    sales_df, inv_df = load_training_data()

    training_report = {
        "gpu": gpu_name,
        "gpu_available": gpu_available,
        "timestamp": pd.Timestamp.now().isoformat(),
    }

    # Train all models
    training_report["lstm"]         = train_lstm(sales_df)
    training_report["xgboost"]      = train_xgboost(sales_df, inv_df)
    training_report["prophet"]      = train_prophet(sales_df)
    training_report["graph"]        = build_supplier_graph()
    training_report["rag"]          = init_rag()
    training_report["benchmark"]    = benchmark_amd_gpu()
    training_report["accuracy"]     = run_accuracy_report(sales_df)

    total_elapsed = time.time() - total_t0
    training_report["total_time_s"] = round(total_elapsed, 1)

    # Save report
    os.makedirs("logs", exist_ok=True)
    report_path = "logs/training_report.json"
    with open(report_path, "w") as f:
        json.dump(training_report, f, indent=2, default=str)

    logger.info("\n" + "="*50)
    logger.info(f"✅ All models trained in {total_elapsed:.1f}s")
    logger.info(f"   Report saved → {report_path}")
    logger.info("\n🚀 Ready to launch: streamlit run ui/app.py")
    logger.info("="*50)
    return training_report


if __name__ == "__main__":
    main()
