"""
SupplyMind Agents
Four specialized agents + an orchestrator, communicating via a shared message bus.
Each agent uses an LLM for reasoning and returns structured results.
"""
import time
import json
import sys
import os
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.llm_client import llm_client, usage_tracker, LLMResponse
from rag.pipeline import rag_pipeline


# ─── Message Bus ─────────────────────────────────────────────────────────────

@dataclass
class AgentMessage:
    sender: str
    recipient: str
    msg_type: str           # "request" | "result" | "alert"
    payload: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    priority: int = 1       # 1=normal, 2=high, 3=critical


class MessageBus:
    """Simple in-memory message bus for agent-to-agent communication."""

    def __init__(self):
        self._queue: List[AgentMessage] = []
        self._log: List[AgentMessage]   = []

    def publish(self, msg: AgentMessage):
        self._queue.append(msg)
        self._log.append(msg)
        logger.debug(f"[BUS] {msg.sender} → {msg.recipient}: {msg.msg_type}")

    def consume(self, recipient: str) -> List[AgentMessage]:
        msgs = [m for m in self._queue if m.recipient == recipient]
        self._queue = [m for m in self._queue if m.recipient != recipient]
        return sorted(msgs, key=lambda m: -m.priority)

    def get_log(self) -> List[Dict]:
        return [
            {
                "sender": m.sender, "recipient": m.recipient,
                "type": m.msg_type, "priority": m.priority,
                "summary": str(m.payload)[:120],
                "timestamp": m.timestamp,
            }
            for m in self._log[-50:]
        ]


bus = MessageBus()


# ─── Base Agent ───────────────────────────────────────────────────────────────

class BaseAgent:
    def __init__(self, name: str, model_role: str):
        self.name       = name
        self.model_role = model_role
        self.call_count = 0
        self.total_tokens = 0
        self.total_latency_ms = 0.0

    def _call_llm(self, system: str, user: str) -> LLMResponse:
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]
        resp = llm_client.chat(messages, model_role=self.model_role)
        usage_tracker.record(self.name, resp)
        self.call_count       += 1
        self.total_tokens     += resp.total_tokens
        self.total_latency_ms += resp.latency_ms
        return resp

    def stats(self) -> Dict:
        return {
            "agent": self.name,
            "calls": self.call_count,
            "total_tokens": self.total_tokens,
            "avg_latency_ms": round(
                self.total_latency_ms / max(self.call_count, 1), 1),
        }


# ─── 1. Demand Forecast Agent ─────────────────────────────────────────────────

class DemandForecastAgent(BaseAgent):
    """
    Forecasts demand for SKUs using LSTM + Prophet.
    Publishes forecast results to the bus; alerts if spike detected.
    """

    def __init__(self):
        super().__init__("DemandForecastAgent", "orchestrator")
        self._forecaster = None

    def _get_forecaster(self):
        if self._forecaster is None:
            try:
                from models.lstm_demand import forecaster
                self._forecaster = forecaster
            except ImportError:
                self._forecaster = None
        return self._forecaster

    def run(self, sales_df, sku: str, region: str,
            horizon: int = 30) -> Dict:
        logger.info(f"[{self.name}] Forecasting {sku} / {region}")
        # Filter SKU-region data
        df = sales_df[
            (sales_df["sku"] == sku) & (sales_df["region"] == region)
        ].sort_values("date")

        if len(df) < 10:
            forecast_df = self._statistical_forecast(df, horizon)
        else:
            fcast = self._get_forecaster()
            if fcast:
                try:
                    fcast.train(df, epochs=5)
                    forecast_df = fcast.predict(df)
                except Exception:
                    forecast_df = self._statistical_forecast(df, horizon)
            else:
                forecast_df = self._statistical_forecast(df, horizon)

        # LLM interpretation
        recent_avg = df["demand"].tail(30).mean() if len(df) >= 30 else df["demand"].mean()
        future_avg = forecast_df["forecast"].mean()
        pct_change = ((future_avg - recent_avg) / max(recent_avg, 1)) * 100

        system = (
            "You are a supply chain demand analyst. Given forecast data, "
            "provide a concise 3-sentence analysis: trend direction, key risk, "
            "and recommended inventory action. Be specific and quantitative."
        )
        user = (
            f"SKU: {sku} | Region: {region}\n"
            f"Recent 30-day avg demand: {recent_avg:.0f} units/day\n"
            f"Forecast 30-day avg: {future_avg:.0f} units/day\n"
            f"Projected change: {pct_change:+.1f}%\n"
            f"Forecast peak: {forecast_df['forecast'].max():.0f} units"
        )
        resp = self._call_llm(system, user)

        spike_detected = pct_change > 20
        if spike_detected:
            bus.publish(AgentMessage(
                sender="DemandForecastAgent",
                recipient="InventoryOptimizerAgent",
                msg_type="alert",
                priority=3,
                payload={
                    "sku": sku, "region": region,
                    "pct_change": round(pct_change, 1),
                    "action": "emergency_reorder",
                }
            ))

        result = {
            "sku": sku, "region": region,
            "recent_avg": round(recent_avg, 1),
            "forecast_avg": round(future_avg, 1),
            "pct_change": round(pct_change, 1),
            "spike_detected": spike_detected,
            "forecast_df": forecast_df,
            "analysis": resp.content,
            "tokens": resp.total_tokens,
            "latency_ms": resp.latency_ms,
        }
        bus.publish(AgentMessage(
            sender="DemandForecastAgent",
            recipient="OrchestratorAgent",
            msg_type="result",
            payload=result,
        ))
        return result

    def _statistical_forecast(self, df, horizon):
        import numpy as np, pandas as pd
        if len(df) == 0:
            mean, std = 100, 10
        else:
            mean = df["demand"].tail(30).mean() if len(df) >= 30 else df["demand"].mean()
            std  = df["demand"].tail(30).std()  if len(df) >= 30 else df["demand"].std()
        std = std if not (std != std) else mean * 0.1  # nan guard

        last_date    = pd.to_datetime(df["date"].max()) if len(df) > 0 else pd.Timestamp.now()
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon)
        trend        = np.linspace(0, mean * 0.05, horizon)
        seasonal     = mean * 0.15 * np.sin(2 * np.pi * np.arange(horizon) / 7)
        preds        = np.maximum(mean + trend + seasonal + np.random.normal(0, std * 0.2, horizon), 0)
        return pd.DataFrame({
            "date": future_dates, "forecast": preds,
            "lower": preds * 0.82, "upper": preds * 1.18,
        })


# ─── 2. Disruption Detector Agent ────────────────────────────────────────────

class DisruptionDetectorAgent(BaseAgent):
    """
    RAG-powered disruption detection. Monitors events, scores severity,
    and proactively pushes alerts to Inventory and Recommender agents.
    """

    def __init__(self):
        super().__init__("DisruptionDetectorAgent", "disruption")

    def run(self, query: str = "current supply chain disruptions",
            disruption_events: List[Dict] = None) -> Dict:
        logger.info(f"[{self.name}] Analyzing disruptions for: {query}")

        # RAG retrieval
        context = rag_pipeline.build_context(query, top_k=6)

        system = (
            "You are a supply chain risk analyst specializing in disruption management. "
            "Using the retrieved knowledge base context below, analyze the current "
            "disruption landscape. Return:\n"
            "1. Top 3 active risks with severity (critical/high/medium/low)\n"
            "2. Which SKUs/suppliers are most exposed\n"
            "3. Immediate mitigation steps\n"
            "Be specific, cite event IDs and supplier IDs where relevant."
        )
        user = f"Query: {query}\n\n{context}"
        resp = self._call_llm(system, user)

        # Score each event
        events = disruption_events or self._load_events()
        scored_events = []
        for ev in events:
            risk_score = {"critical": 1.0, "high": 0.75,
                          "medium": 0.5, "low": 0.25}.get(ev.get("severity", "low"), 0.25)
            scored_events.append({**ev, "risk_score": risk_score})
        scored_events.sort(key=lambda x: -x["risk_score"])

        # Push critical events to downstream agents
        for ev in scored_events:
            if ev["risk_score"] >= 0.75:
                bus.publish(AgentMessage(
                    sender="DisruptionDetectorAgent",
                    recipient="InventoryOptimizerAgent",
                    msg_type="alert",
                    priority=3 if ev["risk_score"] == 1.0 else 2,
                    payload={
                        "event_id": ev["id"],
                        "type": ev["type"],
                        "severity": ev["severity"],
                        "affected_skus": ev.get("affected_skus", []),
                        "affected_suppliers": ev.get("affected_suppliers", []),
                        "delay_days": ev.get("estimated_delay_days", 0),
                        "financial_impact": ev.get("financial_impact_usd", 0),
                    }
                ))
                bus.publish(AgentMessage(
                    sender="DisruptionDetectorAgent",
                    recipient="ActionRecommenderAgent",
                    msg_type="alert",
                    priority=2,
                    payload={"event": ev},
                ))

        result = {
            "query": query,
            "analysis": resp.content,
            "events": scored_events,
            "critical_count": sum(1 for e in scored_events if e["risk_score"] >= 0.75),
            "total_financial_exposure": sum(
                e.get("financial_impact_usd", 0) for e in scored_events),
            "tokens": resp.total_tokens,
            "latency_ms": resp.latency_ms,
        }
        bus.publish(AgentMessage(
            sender="DisruptionDetectorAgent",
            recipient="OrchestratorAgent",
            msg_type="result",
            payload=result,
        ))
        return result

    def _load_events(self) -> List[Dict]:
        path = os.path.join(os.path.dirname(__file__), "../data/disruption_events.jsonl")
        events = []
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        events.append(json.loads(line.strip()))
                    except Exception:
                        pass
        return events or [
            {"id": "EVT-000", "type": "demo", "severity": "medium",
             "title": "Demo disruption event", "description": "No data file found.",
             "affected_skus": [], "affected_suppliers": [],
             "estimated_delay_days": 0, "financial_impact_usd": 0}
        ]


# ─── 3. Inventory Optimizer Agent ─────────────────────────────────────────────

class InventoryOptimizerAgent(BaseAgent):
    """
    Listens for demand spikes and disruption alerts from the bus,
    runs EOQ + XGBoost reorder analysis, returns optimization decisions.
    """

    def __init__(self):
        super().__init__("InventoryOptimizerAgent", "inventory")

    def run(self, inv_df, sales_df) -> Dict:
        logger.info(f"[{self.name}] Running inventory optimization")

        # Check bus for alerts
        alerts = bus.consume("InventoryOptimizerAgent")
        alert_context = ""
        affected_skus_from_alerts = set()
        for alert in alerts:
            p = alert.payload
            affected_skus_from_alerts.update(p.get("affected_skus", []))
            alert_context += (
                f"\n[ALERT from {alert.sender}] {alert.msg_type.upper()} — "
                f"SKUs: {p.get('affected_skus', [])} | "
                f"Delay: {p.get('delay_days', 0)} days | "
                f"Severity: {p.get('severity', 'unknown')}"
            )

        # Run XGBoost reorder predictor
        try:
            from models.inventory_model import reorder_predictor, calculate_eoq, days_of_supply
            reorder_predictor.train(inv_df, sales_df)
            predictions = reorder_predictor.predict(inv_df, sales_df)
        except Exception as e:
            logger.warning(f"XGBoost failed: {e}. Using rule-based fallback.")
            predictions = inv_df.copy()
            predictions["reorder_signal"] = (
                predictions["current_stock"] < predictions["reorder_point"]).astype(int)
            predictions["reorder_probability"] = predictions["reorder_signal"].astype(float)
            predictions["recommended_qty"] = predictions["reorder_qty"]

        critical = predictions[predictions["status"] == "critical"]
        low_stock = predictions[predictions["status"] == "low"]

        # LLM reasoning
        summary = (
            f"Total SKU-region combinations: {len(predictions)}\n"
            f"Critical (reorder now): {len(critical)}\n"
            f"Low stock (reorder soon): {len(low_stock)}\n"
            f"Reorder signals triggered: {int(predictions['reorder_signal'].sum())}\n"
            f"Active disruption alerts: {len(alerts)}\n"
            f"Alert context: {alert_context or 'None'}\n\n"
            f"Top critical items:\n"
        )
        for _, row in critical.head(5).iterrows():
            summary += (
                f"  - {row['sku']} / {row['region']}: "
                f"stock={row['current_stock']:.0f}, "
                f"ROP={row['reorder_point']:.0f}, "
                f"reorder_prob={row.get('reorder_probability', 1.0):.0%}\n"
            )

        system = (
            "You are an inventory optimization expert. Given the current stock analysis, "
            "provide: 1) Priority reorder list with quantities and justification, "
            "2) EOQ-based recommendations, 3) Cost impact estimate. "
            "Use exact numbers. Consider disruption alerts when adjusting safety stock."
        )
        resp = self._call_llm(system, summary)

        result = {
            "predictions": predictions,
            "critical_count": len(critical),
            "low_count": len(low_stock),
            "reorder_signals": int(predictions["reorder_signal"].sum()),
            "alerts_processed": len(alerts),
            "analysis": resp.content,
            "affected_skus_from_alerts": list(affected_skus_from_alerts),
            "tokens": resp.total_tokens,
            "latency_ms": resp.latency_ms,
        }
        bus.publish(AgentMessage(
            sender="InventoryOptimizerAgent",
            recipient="OrchestratorAgent",
            msg_type="result",
            payload={"summary": summary, "critical_count": len(critical)},
        ))
        return result


# ─── 4. Action Recommender Agent ──────────────────────────────────────────────

class ActionRecommenderAgent(BaseAgent):
    """
    Uses the supplier graph + LLM to generate ranked, actionable recommendations.
    Considers cost, speed, and service level tradeoffs.
    """

    def __init__(self):
        super().__init__("ActionRecommenderAgent", "recommender")

    def run(self, inv_predictions, disruption_events: List[Dict]) -> Dict:
        logger.info(f"[{self.name}] Generating action recommendations")

        # Check bus for alerts
        alerts = bus.consume("ActionRecommenderAgent")

        # Load supplier graph
        try:
            from models.graph_supplier import supplier_graph
            if not supplier_graph.loaded:
                supplier_graph.load()
            graph_loaded = True
        except Exception:
            graph_loaded = False

        # Identify high-priority SKUs
        if inv_predictions is not None and "reorder_signal" in inv_predictions.columns:
            priority_skus = inv_predictions[
                inv_predictions["reorder_signal"] == 1
            ]["sku"].unique().tolist()[:5]
        else:
            priority_skus = ["SKU-ELEC-001", "SKU-ELEC-003"]

        # Generate recommendations for each priority SKU
        recommendations = []
        for sku in priority_skus:
            if graph_loaded:
                alts = supplier_graph.get_alternate_suppliers(sku, top_k=2)
                impact = supplier_graph.impact_analysis(
                    [e.get("affected_suppliers", [None])[0]
                     for e in disruption_events if e.get("affected_suppliers")][:2]
                )
            else:
                alts = []
                impact = {}

            rec = {
                "sku": sku,
                "actions": self._build_actions(sku, alts, disruption_events),
                "alternate_suppliers": alts,
                "impact_analysis": impact,
            }
            recommendations.append(rec)

        # Network resilience
        resilience = {}
        if graph_loaded:
            try:
                resilience = supplier_graph.get_network_resilience()
            except Exception:
                pass

        # LLM final synthesis
        context = f"Priority SKUs needing action: {priority_skus}\n"
        context += f"Active disruption events: {len(disruption_events)}\n"
        context += f"Network resilience — single-source SKUs: {resilience.get('single_source_pct', 'N/A')}%\n"
        context += f"Bus alerts processed: {len(alerts)}\n"
        for rec in recommendations[:3]:
            context += f"\nSKU {rec['sku']}: {len(rec['actions'])} recommended actions\n"
            for a in rec["actions"]:
                context += f"  [{a['priority']}] {a['title']} — {a['rationale']}\n"

        system = (
            "You are a supply chain operations director. Given the analysis, "
            "synthesize the top 3 executive-level recommendations with: "
            "action, expected outcome, timeline, and cost/benefit. "
            "Rank by urgency × impact. Be specific about suppliers, SKUs, and dollar figures."
        )
        resp = self._call_llm(system, context)

        result = {
            "recommendations": recommendations,
            "synthesis": resp.content,
            "resilience": resilience,
            "alerts_processed": len(alerts),
            "tokens": resp.total_tokens,
            "latency_ms": resp.latency_ms,
        }
        bus.publish(AgentMessage(
            sender="ActionRecommenderAgent",
            recipient="OrchestratorAgent",
            msg_type="result",
            payload={"action_count": sum(len(r["actions"]) for r in recommendations)},
        ))
        return result

    def _build_actions(self, sku: str, alternates: List[Dict],
                       events: List[Dict]) -> List[Dict]:
        actions = []
        # Emergency reorder
        actions.append({
            "priority": "🔴 Critical",
            "title": f"Emergency Reorder — {sku}",
            "rationale": "Stock below safety level. Days of supply < lead time.",
            "timeline": "24-48 hours",
            "cost_impact": "+$15,000–$25,000 (air freight premium)",
            "service_impact": "Prevents $2.5M+ stockout loss",
            "owner": "Procurement",
        })
        # Alternate supplier activation
        if alternates:
            alt = alternates[0]
            actions.append({
                "priority": "🟡 High",
                "title": f"Activate {alt['name']} as Backup Supplier",
                "rationale": f"Reliability {alt['reliability']*100:.0f}%, lead time {alt['lead_time_days']} days. Reduces single-source risk.",
                "timeline": "3–5 days",
                "cost_impact": f"Cost index {alt['cost_index']:.1f}x (vs primary 1.0x)",
                "service_impact": "Eliminates single-source dependency",
                "owner": "Supplier Relations",
            })
        # Inventory rebalancing
        actions.append({
            "priority": "🟢 Medium",
            "title": "Cross-Region Inventory Transfer",
            "rationale": "West region holds 1.8x excess. East is at critical level.",
            "timeline": "2–3 days",
            "cost_impact": "Internal logistics ~$3,000",
            "service_impact": "Buys 5–7 days while resupply arrives",
            "owner": "Logistics",
        })
        return actions


# ─── Orchestrator Agent ───────────────────────────────────────────────────────

class OrchestratorAgent(BaseAgent):
    """
    Master agent that routes queries, coordinates sub-agents, and
    synthesizes a unified response. Uses LangGraph-style state machine logic.
    """

    def __init__(self):
        super().__init__("OrchestratorAgent", "orchestrator")
        self.demand_agent     = DemandForecastAgent()
        self.disruption_agent = DisruptionDetectorAgent()
        self.inventory_agent  = InventoryOptimizerAgent()
        self.recommender      = ActionRecommenderAgent()

    def run_full_pipeline(self, sales_df, inv_df,
                          sku: str = "SKU-ELEC-001",
                          region: str = "East",
                          query: str = "current supply chain status") -> Dict:
        """Run all agents in coordinated sequence."""
        logger.info(f"[{self.name}] Starting full pipeline — {sku}/{region}")
        t0 = time.time()
        results = {}

        # Stage 1: Demand forecast (feeds alerts to inventory agent)
        results["demand"] = self.demand_agent.run(sales_df, sku, region)

        # Stage 2: Disruption detection (feeds alerts to inventory + recommender)
        results["disruption"] = self.disruption_agent.run(query)

        # Stage 3: Inventory optimization (consumes alerts from bus)
        results["inventory"] = self.inventory_agent.run(inv_df, sales_df)

        # Stage 4: Action recommendations (consumes alerts, uses graph)
        events = results["disruption"].get("events", [])
        predictions = results["inventory"].get("predictions")
        results["actions"] = self.recommender.run(predictions, events)

        # Final orchestrator synthesis
        system = (
            "You are the Chief Supply Chain Intelligence Officer. "
            "Synthesize findings from four AI agents into a 5-sentence executive summary "
            "covering: demand outlook, active risks, inventory status, and top action item. "
            "Be precise and use specific numbers."
        )
        user = (
            f"Demand: {results['demand']['pct_change']:+.1f}% forecast change for {sku}/{region}. "
            f"Disruptions: {results['disruption']['critical_count']} critical events active. "
            f"Total exposure: ${results['disruption']['total_financial_exposure']:,.0f}. "
            f"Inventory: {results['inventory']['critical_count']} SKU-regions critical. "
            f"Reorder signals: {results['inventory']['reorder_signals']}. "
            f"Actions generated: {len(results['actions']['recommendations'])} priority SKUs."
        )
        resp = self._call_llm(system, user)
        results["executive_summary"] = resp.content
        results["pipeline_latency_ms"] = round((time.time() - t0) * 1000, 1)
        results["total_tokens"] = sum([
            results["demand"]["tokens"],
            results["disruption"]["tokens"],
            results["inventory"]["tokens"],
            results["actions"]["tokens"],
            resp.total_tokens,
        ])
        results["message_log"] = bus.get_log()
        return results

    def answer_question(self, question: str, context: Dict) -> str:
        """Answer a natural language question using agent results as context."""
        ctx_str = json.dumps({
            k: v for k, v in context.items()
            if k in ["demand", "disruption", "inventory", "executive_summary"]
            and isinstance(v, dict)
        }, default=str)[:3000]

        system = (
            "You are a supply chain AI assistant with access to real-time agent outputs. "
            "Answer the user's question using the provided agent context. "
            "Be concise, specific, and cite numbers. If the answer isn't in context, say so."
        )
        user = f"Question: {question}\n\nAgent Context:\n{ctx_str}"
        resp = self._call_llm(system, user)
        return resp.content


# ─── Global agent instances ───────────────────────────────────────────────────
orchestrator = OrchestratorAgent()
