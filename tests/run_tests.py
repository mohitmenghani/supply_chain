"""
SupplyMind — Test Suite
========================
Validates all components: data pipeline, ML models, agents, tools, RAG.
Designed to run in < 60s without GPU or external LLM server.

Run:
    python tests/run_tests.py
    python tests/run_tests.py --quick   # skip slow model tests
"""
import os
import sys
import time
import json
import unittest
import argparse
import traceback
from io import StringIO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

QUICK_MODE = False


# ─── Utilities ────────────────────────────────────────────────────────────────

def ok(msg):   print(f"    ✅ {msg}")
def fail(msg): print(f"    ❌ {msg}")
def skip(msg): print(f"    ⏭  {msg}")
def info(msg): print(f"    ℹ  {msg}")


# ─── Test: Data Pipeline ──────────────────────────────────────────────────────

class TestDataPipeline(unittest.TestCase):
    """Verify synthetic data generation produces correct schema and shape."""

    def test_sales_data_generation(self):
        from data.generate_data import generate_sales_data
        import pandas as pd
        df = generate_sales_data(days=30)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 0)
        for col in ["date","sku","category","region","demand"]:
            self.assertIn(col, df.columns, f"Missing column: {col}")
        self.assertTrue((df["demand"] >= 0).all(), "Negative demand found")
        ok(f"Sales data: {len(df):,} rows, {df['sku'].nunique()} SKUs")

    def test_inventory_data_generation(self):
        from data.generate_data import generate_inventory_data
        import pandas as pd
        df = generate_inventory_data()
        self.assertIsInstance(df, pd.DataFrame)
        for col in ["sku","region","current_stock","reorder_point","status"]:
            self.assertIn(col, df.columns)
        self.assertTrue(df["current_stock"].notna().all())
        ok(f"Inventory data: {len(df)} rows, statuses: {df['status'].unique().tolist()}")

    def test_supplier_graph_generation(self):
        from data.generate_data import generate_supplier_graph
        data = generate_supplier_graph()
        self.assertIn("nodes", data)
        self.assertIn("edges", data)
        self.assertGreater(len(data["nodes"]), 5)
        self.assertGreater(len(data["edges"]), 5)
        ok(f"Supplier graph: {len(data['nodes'])} nodes, {len(data['edges'])} edges")

    def test_disruption_events_generation(self):
        from data.generate_data import generate_disruption_events
        events = generate_disruption_events()
        self.assertIsInstance(events, list)
        self.assertGreater(len(events), 0)
        for ev in events:
            self.assertIn("id", ev)
            self.assertIn("severity", ev)
            self.assertIn("financial_impact_usd", ev)
        ok(f"Disruption events: {len(events)}")


# ─── Test: Models ─────────────────────────────────────────────────────────────

class TestInventoryModel(unittest.TestCase):
    """Test EOQ calculator and XGBoost predictor."""

    def test_eoq_calculator(self):
        from models.inventory_model import calculate_eoq
        result = calculate_eoq(annual_demand=43800, ordering_cost=50,
                               unit_cost=45, holding_cost_pct=0.25)
        self.assertIn("eoq", result)
        self.assertGreater(result["eoq"], 0)
        self.assertIn("total_cost", result)
        ok(f"EOQ: {result['eoq']:.0f} units, total cost ${result['total_cost']:,.0f}")

    def test_safety_stock_calculator(self):
        from models.inventory_model import calculate_safety_stock
        result = calculate_safety_stock(
            avg_daily_demand=120, demand_std=18,
            avg_lead_time=14, service_level=0.95)
        self.assertIn("safety_stock", result)
        self.assertGreater(result["safety_stock"], 0)
        self.assertIn("reorder_point", result)
        ok(f"Safety stock: {result['safety_stock']:.0f} units, ROP: {result['reorder_point']:.0f}")

    def test_days_of_supply(self):
        from models.inventory_model import days_of_supply
        dos = days_of_supply(current_stock=1200, avg_daily_demand=80)
        self.assertAlmostEqual(dos, 15.0, places=0)
        ok(f"Days of supply: {dos:.1f} days")

    @unittest.skipIf(QUICK_MODE, "Skipping XGBoost train in quick mode")
    def test_xgboost_train_predict(self):
        import pandas as pd
        from data.generate_data import generate_sales_data, generate_inventory_data
        from models.inventory_model import ReorderPredictor
        sales = generate_sales_data(days=60)
        inv   = generate_inventory_data()
        pred  = ReorderPredictor()
        result= pred.train(inv, sales)
        self.assertIn("mae", result)
        preds = pred.predict(inv, sales)
        self.assertIn("reorder_signal", preds.columns)
        self.assertIn("reorder_probability", preds.columns)
        n_signals = int(preds["reorder_signal"].sum())
        ok(f"XGBoost: MAE={result['mae']:.4f}, signals={n_signals}/{len(preds)}")


class TestGraphModel(unittest.TestCase):
    """Test supplier graph loading and analysis."""

    def setUp(self):
        from data.generate_data import generate_supplier_graph
        generate_supplier_graph()

    def test_graph_load(self):
        from models.graph_supplier import SupplierGraph
        g = SupplierGraph()
        g.load()
        self.assertTrue(g.loaded)
        self.assertGreater(len(g.G.nodes), 0)
        ok(f"Graph: {g.G.number_of_nodes()} nodes, {g.G.number_of_edges()} edges")

    def test_alternate_suppliers(self):
        from models.graph_supplier import SupplierGraph
        g = SupplierGraph(); g.load()
        alts = g.get_alternate_suppliers("SKU-ELEC-001", top_k=3)
        self.assertIsInstance(alts, list)
        ok(f"Alternates for SKU-ELEC-001: {[a['name'] for a in alts]}")

    def test_resilience_metrics(self):
        from models.graph_supplier import SupplierGraph
        g = SupplierGraph(); g.load()
        res = g.get_network_resilience()
        self.assertIn("total_suppliers", res)
        self.assertIn("avg_reliability", res)
        self.assertGreater(res["avg_reliability"], 0)
        ok(f"Resilience: {res['total_suppliers']} suppliers, avg reliability {res['avg_reliability']:.1%}")

    def test_impact_analysis(self):
        from models.graph_supplier import SupplierGraph
        g = SupplierGraph(); g.load()
        impact = g.impact_analysis(["SUP-001"])
        self.assertIn("impacted_skus", impact)
        self.assertIsInstance(impact["impacted_skus"], list)
        ok(f"Impact of SUP-001 failure: {impact['impacted_count']} SKUs affected")


class TestLSTMModel(unittest.TestCase):
    """Test LSTM demand forecaster (CPU mode)."""

    @unittest.skipIf(QUICK_MODE, "Skipping LSTM in quick mode")
    def test_lstm_train_predict(self):
        import pandas as pd
        from data.generate_data import generate_sales_data
        from models.lstm_demand import DemandForecaster
        df = generate_sales_data(days=90)
        df = df[df["sku"]=="SKU-ELEC-001"].groupby("date")["demand"].sum().reset_index()
        df.columns = ["date","demand"]
        fc = DemandForecaster(seq_len=14, horizon=14)
        losses = fc.train(df, epochs=3)
        self.assertTrue(fc.trained)
        pred = fc.predict(df)
        self.assertIsNotNone(pred)
        self.assertGreater(len(pred), 0)
        self.assertIn("forecast", pred.columns)
        self.assertTrue((pred["forecast"] >= 0).all())
        ok(f"LSTM: trained {len(losses)} epochs, forecast shape {pred.shape}")


# ─── Test: Carbon Scorer ──────────────────────────────────────────────────────

class TestCarbonScorer(unittest.TestCase):
    """Test carbon scoring and tradeoff analysis."""

    def test_score_single_action(self):
        from models.carbon_scorer import CarbonScorer
        cs = CarbonScorer()
        score = cs.score_action(
            action_id="TEST-001", sku="SKU-ELEC-001",
            supplier_country="China", quantity=1000,
            freight_mode="sea", lead_time_days=21,
        )
        self.assertGreater(score.total_emissions_kg, 0)
        self.assertGreaterEqual(score.carbon_score, 0)
        self.assertLessEqual(score.carbon_score, 100)
        self.assertIn(score.carbon_label,
                      ["excellent","good","fair","poor","critical"])
        ok(f"Carbon score (sea/China): {score.total_emissions_kg:.1f} kg CO₂e, "
           f"label={score.carbon_label}")

    def test_air_vs_sea_emissions(self):
        from models.carbon_scorer import CarbonScorer
        cs = CarbonScorer()
        sea = cs.score_action("S","SKU-ELEC-001","China",1000,"sea",25)
        air = cs.score_action("A","SKU-ELEC-001","China",1000,"air",3)
        self.assertGreater(air.transport_emissions, sea.transport_emissions)
        ratio = air.transport_emissions / max(sea.transport_emissions, 0.001)
        ok(f"Air vs Sea transport emissions ratio: {ratio:.0f}× (expected ~30-40×)")

    def test_freight_comparison(self):
        from models.carbon_scorer import CarbonScorer
        cs = CarbonScorer()
        results = cs.freight_comparison("SKU-ELEC-001","China",500)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 3)
        # Sea should have lowest emissions
        self.assertIn(results[0]["mode"].lower(), ["sea bulk","sea"])
        ok(f"Freight comparison: {len(results)} modes, cheapest CO₂: {results[0]['mode']}")

    def test_score_alternatives(self):
        from models.carbon_scorer import CarbonScorer
        cs = CarbonScorer()
        alts = [
            {"supplier_id":"SUP-003","name":"FastShip","country":"USA",
             "lead_time_days":7,"cost_index":1.8,"reliability":0.95},
            {"supplier_id":"SUP-004","name":"Euro Comp","country":"Germany",
             "lead_time_days":18,"cost_index":2.1,"reliability":0.97},
            {"supplier_id":"SUP-001","name":"Acme","country":"China",
             "lead_time_days":14,"cost_index":1.0,"reliability":0.92},
        ]
        ranked = cs.score_alternatives("SKU-ELEC-001", 1000, alts)
        self.assertEqual(len(ranked), 3)
        self.assertTrue(all(a.rank_overall > 0 for a in ranked))
        ok(f"Ranked {len(ranked)} suppliers: {[a.action['name'] for a in ranked]}")


# ─── Test: RAG Pipeline ───────────────────────────────────────────────────────

class TestRAGPipeline(unittest.TestCase):
    """Test document ingestion and retrieval."""

    def setUp(self):
        from data.generate_data import generate_disruption_events
        generate_disruption_events()

    def test_ingest_and_retrieve(self):
        from rag.pipeline import SupplyChainRAG
        rag = SupplyChainRAG()
        rag.initialize()
        rag.ingest_documents()
        docs = rag.retrieve("port closure electronics disruption", top_k=3)
        self.assertIsInstance(docs, list)
        self.assertGreater(len(docs), 0)
        self.assertIn("text", docs[0])
        ok(f"RAG: retrieved {len(docs)} docs for test query")

    def test_build_context(self):
        from rag.pipeline import SupplyChainRAG
        rag = SupplyChainRAG()
        rag.initialize()
        rag.ingest_documents()
        ctx = rag.build_context("safety stock formula")
        self.assertIsInstance(ctx, str)
        self.assertGreater(len(ctx), 10)
        ok(f"RAG context built: {len(ctx)} chars")


# ─── Test: LLM Client ─────────────────────────────────────────────────────────

class TestLLMClient(unittest.TestCase):
    """Test LLM client in mock mode."""

    def test_mock_chat(self):
        from agents.llm_client import LLMClient
        client = LLMClient(backend="mock")
        resp = client.chat(
            [{"role":"user","content":"What is the reorder point for SKU-ELEC-001?"}],
            model_role="inventory",
        )
        self.assertIsInstance(resp.content, str)
        self.assertGreater(len(resp.content), 10)
        self.assertGreater(resp.total_tokens, 0)
        self.assertGreater(resp.latency_ms, 0)
        ok(f"Mock LLM: {resp.total_tokens} tokens, {resp.latency_ms:.0f}ms, "
           f"backend={resp.backend}")

    def test_token_tracker(self):
        from agents.llm_client import LLMClient, TokenUsageTracker
        client  = LLMClient(backend="mock")
        tracker = TokenUsageTracker()
        resp = client.chat([{"role":"user","content":"test"}], model_role="demand")
        tracker.record("DemandAgent", resp)
        summary = tracker.summary()
        self.assertIn("total_calls", summary)
        self.assertEqual(summary["total_calls"], 1)
        ok(f"Token tracker: {summary}")


# ─── Test: Agent Tools ────────────────────────────────────────────────────────

class TestAgentTools(unittest.TestCase):
    """Test all 7 LangChain tools."""

    def setUp(self):
        from data.generate_data import (generate_sales_data, generate_inventory_data,
            generate_supplier_graph, generate_disruption_events)
        generate_sales_data(days=60)
        generate_inventory_data()
        generate_supplier_graph()
        generate_disruption_events()

    def test_eoq_tool(self):
        from agents.tools import EOQCalculatorTool
        tool = EOQCalculatorTool()
        result = json.loads(tool._run(annual_demand=43800, unit_cost=45))
        self.assertIn("eoq_units", result)
        self.assertGreater(result["eoq_units"], 0)
        ok(f"EOQ tool: {result['eoq_units']:.0f} units")

    def test_inventory_status_tool(self):
        from agents.tools import InventoryStatusTool
        tool   = InventoryStatusTool()
        result = json.loads(tool._run(sku="SKU-ELEC-001"))
        self.assertIn("status_summary", result)
        ok(f"Inventory tool: {result['status_summary']}")

    def test_demand_forecast_tool(self):
        from agents.tools import DemandForecastTool
        tool   = DemandForecastTool()
        result = json.loads(tool._run(sku="SKU-ELEC-001", region="East"))
        self.assertIn("recent_avg_demand", result)
        self.assertIn("pct_change", result)
        ok(f"Demand tool: avg={result['recent_avg_demand']:.0f}, Δ={result['pct_change']:+.1f}%")

    def test_alternate_supplier_tool(self):
        from agents.tools import AlternateSupplierTool
        tool   = AlternateSupplierTool()
        result = json.loads(tool._run(sku="SKU-ELEC-001"))
        self.assertIn("alternates_found", result)
        ok(f"Alternate supplier tool: found {result['alternates_found']}")

    def test_anomaly_tool(self):
        from agents.tools import AnomalyDetectionTool
        tool   = AnomalyDetectionTool()
        result = json.loads(tool._run(sku="SKU-ELEC-001", region="East"))
        self.assertIn("anomalies_detected", result)
        self.assertIn("status", result)
        ok(f"Anomaly tool: {result['anomalies_detected']} anomalies, status={result['status']}")

    def test_supplier_impact_tool(self):
        from agents.tools import SupplierImpactTool
        tool   = SupplierImpactTool()
        result = json.loads(tool._run(supplier_ids="SUP-001"))
        self.assertIn("impacted_skus", result)
        ok(f"Impact tool: {result['impacted_count']} SKUs affected")

    def test_disruption_tool(self):
        from agents.tools import DisruptionQueryTool
        tool   = DisruptionQueryTool()
        result = json.loads(tool._run(query="port closure electronics"))
        self.assertIn("retrieved_docs", result)
        ok(f"Disruption tool: {result['retrieved_docs']} docs, "
           f"{result['total_active_disruptions']} active events")


# ─── Test: Self-Healing Engine ────────────────────────────────────────────────

class TestSelfHealing(unittest.TestCase):
    """Test autonomous execution engine."""

    def setUp(self):
        from data.generate_data import generate_inventory_data, generate_sales_data
        generate_inventory_data(); generate_sales_data(days=30)

    def test_ingest_inventory_signal(self):
        from agents.self_healing import SelfHealingEngine, ExecutionPolicy
        policy = ExecutionPolicy(auto_execute_enabled=True,
                                  min_confidence=0.50, dry_run=True)
        engine = SelfHealingEngine(policy=policy)
        inv_row  = {"sku":"SKU-ELEC-001","region":"East","current_stock":200,
                    "reorder_point":800,"recommended_qty":2400,"unit_cost":45.0,
                    "lead_time_days":7,"reorder_qty":2400,"reorder_probability":0.96,
                    "status":"critical"}
        sales_row= {"avg_demand":120}
        action = engine.ingest_inventory_signal(inv_row, sales_row)
        self.assertIsNotNone(action)
        self.assertEqual(action.sku, "SKU-ELEC-001")
        self.assertGreater(action.total_value, 0)
        ok(f"Self-healing: queued action ${action.total_value:,.0f}, "
           f"risk={action.risk_tier.value}, confidence={action.confidence:.0%}")

    def test_approve_action(self):
        from agents.self_healing import SelfHealingEngine, ExecutionPolicy
        policy = ExecutionPolicy(min_confidence=0.50, dry_run=True)
        engine = SelfHealingEngine(policy=policy)
        inv_row  = {"sku":"SKU-ELEC-001","region":"East","current_stock":100,
                    "reorder_point":800,"recommended_qty":1000,"unit_cost":10.0,
                    "lead_time_days":7,"reorder_qty":1000,"reorder_probability":0.97,
                    "status":"critical"}
        action = engine.ingest_inventory_signal(inv_row, {"avg_demand":50})
        self.assertIsNotNone(action)
        success = engine.approve(action.action_id, actor="test_human")
        self.assertTrue(success)
        stats = engine.get_stats()
        self.assertEqual(stats["human_executed"], 1)
        ok(f"Approve+execute: success, history={len(engine.history)}")

    def test_reject_action(self):
        from agents.self_healing import SelfHealingEngine, ExecutionPolicy
        policy = ExecutionPolicy(min_confidence=0.50, dry_run=True)
        engine = SelfHealingEngine(policy=policy)
        inv_row = {"sku":"SKU-MECH-001","region":"North","current_stock":50,
                   "reorder_point":400,"recommended_qty":500,"unit_cost":20.0,
                   "lead_time_days":14,"reorder_qty":500,"reorder_probability":0.95,
                   "status":"critical"}
        action = engine.ingest_inventory_signal(inv_row, {"avg_demand":30})
        self.assertIsNotNone(action)
        success = engine.reject(action.action_id, reason="Budget freeze")
        self.assertTrue(success)
        ok("Reject action: success")


# ─── Test: Digital Twin ───────────────────────────────────────────────────────

class TestDigitalTwin(unittest.TestCase):
    """Test Monte Carlo simulation engine."""

    def setUp(self):
        from data.generate_data import generate_sales_data, generate_inventory_data
        self.sales = generate_sales_data(days=60)
        self.inv   = generate_inventory_data()

    def test_run_scenario(self):
        from agents.digital_twin import DigitalTwinEngine, ScenarioParams, ScenarioType
        twin = DigitalTwinEngine()
        twin.load_data(self.sales, self.inv)
        params = ScenarioParams(
            name="Test Demand Spike",
            scenario_type=ScenarioType.DEMAND_SPIKE,
            demand_change_pct=30,
            affected_skus=["SKU-ELEC-001"],
            duration_days=14,
            num_simulations=50,   # small for test speed
        )
        result = twin.run_scenario(params)
        self.assertGreater(result.monte_carlo.get("stockout_probability_pct",0), 0)
        self.assertGreater(result.runtime_ms, 0)
        self.assertIsInstance(result.recommendations, list)
        self.assertGreater(len(result.recommendations), 0)
        ok(f"Digital twin: stockout={result.monte_carlo['stockout_probability_pct']:.1f}%, "
           f"cost impact=${result.delta.get('total_cost_impact_usd',0):,.0f}, "
           f"runtime={result.runtime_ms:.0f}ms")

    def test_preset_scenarios(self):
        from agents.digital_twin import DigitalTwinEngine
        twin = DigitalTwinEngine()
        presets = twin.get_preset_scenarios()
        self.assertGreater(len(presets), 3)
        ok(f"Presets: {[p.name for p in presets]}")


# ─── Test: Negotiation Agent ──────────────────────────────────────────────────

class TestNegotiationAgent(unittest.TestCase):
    """Test RFQ drafting in mock mode."""

    def test_draft_rfq(self):
        from agents.negotiation_agent import NegotiationAgent, RFQContext
        agent = NegotiationAgent()
        ctx   = RFQContext(
            sku="SKU-ELEC-001", sku_description="Electronic control modules",
            quantity_needed=2400, urgency="urgent",
            disruption_reason="Shanghai port closure",
            required_by_date="Within 7 days",
        )
        rfq = agent.draft_rfq("SUP-003", ctx,
                               supplier_override={"name":"FastShip Logistics",
                                                  "email":"ops@fastship.com",
                                                  "contact":"Mike Davis","country":"USA"})
        self.assertIsNotNone(rfq)
        self.assertGreater(len(rfq.subject), 5)
        self.assertGreater(len(rfq.body), 50)
        self.assertEqual(rfq.status, "draft")
        ok(f"RFQ draft: '{rfq.subject[:50]}...' ({len(rfq.body)} chars, {rfq.tokens_used} tokens)")

    def test_batch_draft(self):
        from agents.negotiation_agent import NegotiationAgent, RFQContext
        agent = NegotiationAgent()
        ctx   = RFQContext(sku="SKU-ELEC-001", sku_description="",
                           quantity_needed=1000, urgency="standard")
        rfqs = agent.draft_batch(["SUP-003","SUP-004"], ctx)
        self.assertEqual(len(rfqs), 2)
        ok(f"Batch RFQ: {len(rfqs)} drafts")

    def test_dry_run_send(self):
        from agents.negotiation_agent import NegotiationAgent, RFQContext
        agent = NegotiationAgent()
        ctx   = RFQContext(sku="SKU-CHEM-001", sku_description="",
                           quantity_needed=500, urgency="standard")
        rfq    = agent.draft_rfq("SUP-006", ctx,
                                  supplier_override={"name":"Delta Chemicals",
                                                     "email":"sales@delta.in",
                                                     "contact":"Raj","country":"India"})
        result = agent.send(rfq.rfq_id, dry_run=True)
        self.assertTrue(result.get("success"))
        self.assertEqual(len(agent.history), 1)
        ok(f"Dry-run send: success, history={len(agent.history)}")


# ─── Test: AMD GPU Monitor ───────────────────────────────────────────────────

class TestAMDGPUMonitor(unittest.TestCase):
    """Test GPU monitor (always passes — falls back to mock)."""

    def test_get_stats(self):
        from amd.gpu_monitor import AMDGPUMonitor
        mon   = AMDGPUMonitor()
        stats = mon.get_stats()
        self.assertIsNotNone(stats)
        self.assertIsInstance(stats.gpus, list)
        self.assertGreater(len(stats.gpus), 0)
        g = stats.gpus[0]
        self.assertGreaterEqual(g.utilization_pct, 0)
        self.assertLessEqual(g.utilization_pct, 100)
        ok(f"GPU monitor: {g.name}, util={g.utilization_pct:.0f}%, backend={g.backend}")

    def test_benchmark(self):
        from amd.gpu_monitor import AMDGPUMonitor
        mon   = AMDGPUMonitor()
        bench = mon.get_inference_benchmark()
        self.assertIn("speedup", bench)
        self.assertGreater(bench["speedup"], 1)
        ok(f"Benchmark: {bench['speedup']:.1f}× speedup, GPU={bench['gpu_ms']:.0f}ms")


# ─── Test Runner ──────────────────────────────────────────────────────────────

def run_suite(quick: bool = False) -> bool:
    global QUICK_MODE
    QUICK_MODE = quick

    suites = [
        ("Data Pipeline",      TestDataPipeline),
        ("Inventory Models",   TestInventoryModel),
        ("Graph Model",        TestGraphModel),
        ("LSTM Model",         TestLSTMModel),
        ("Carbon Scorer",      TestCarbonScorer),
        ("RAG Pipeline",       TestRAGPipeline),
        ("LLM Client",         TestLLMClient),
        ("Agent Tools",        TestAgentTools),
        ("Self-Healing",       TestSelfHealing),
        ("Digital Twin",       TestDigitalTwin),
        ("Negotiation Agent",  TestNegotiationAgent),
        ("AMD GPU Monitor",    TestAMDGPUMonitor),
    ]

    total_pass = 0; total_fail = 0; total_skip = 0
    t_start = time.time()

    print(f"\n{'='*60}")
    print(f"  SupplyMind Test Suite {'(QUICK)' if quick else ''}")
    print(f"{'='*60}\n")

    for suite_name, test_class in suites:
        print(f"  📋 {suite_name}")
        loader = unittest.TestLoader()
        suite  = loader.loadTestsFromTestCase(test_class)
        stream = StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=0)
        result = runner.run(suite)

        n_run  = result.testsRun
        n_fail = len(result.failures) + len(result.errors)
        n_skip = len(result.skipped)
        n_pass = n_run - n_fail - n_skip

        total_pass += n_pass; total_fail += n_fail; total_skip += n_skip

        if result.failures or result.errors:
            for test, err in result.failures + result.errors:
                fail(f"{test}: {err.splitlines()[-1]}")
        print()

    elapsed = time.time() - t_start
    total   = total_pass + total_fail + total_skip
    print(f"{'='*60}")
    print(f"  Results: {total_pass}/{total} passed · {total_fail} failed · {total_skip} skipped")
    print(f"  Time: {elapsed:.1f}s")
    print(f"{'='*60}\n")
    return total_fail == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SupplyMind test suite")
    parser.add_argument("--quick", action="store_true",
                        help="Skip slow model training tests")
    args = parser.parse_args()
    success = run_suite(quick=args.quick)
    sys.exit(0 if success else 1)
