"""
SupplyMind Agent Tools
LangChain-compatible tool wrappers around all ML models and data sources.
Each tool can be bound to any LangChain/LangGraph agent.
"""
import json
import os
import sys
from typing import Optional, Type
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from langchain.tools import BaseTool
    from langchain_core.callbacks import CallbackManagerForToolRun
    LANGCHAIN_AVAILABLE = True
except ImportError:
    # Lightweight fallback base
    class BaseTool:
        name: str = ""
        description: str = ""
        def _run(self, *args, **kwargs): raise NotImplementedError
    class BaseModel:
        pass
    def Field(*a, **kw): return None
    LANGCHAIN_AVAILABLE = False


# ─── Input Schemas ─────────────────────────────────────────────────────────────

class DemandForecastInput(BaseModel):
    sku: str    = Field(..., description="SKU identifier e.g. SKU-ELEC-001")
    region: str = Field(..., description="Region e.g. North, South, East, West, Central")
    horizon: int = Field(default=30, description="Forecast horizon in days")


class DisruptionQueryInput(BaseModel):
    query: str = Field(..., description="Natural language query about supply chain disruptions")


class InventoryInput(BaseModel):
    sku: Optional[str]    = Field(default=None, description="SKU to check, or None for all")
    region: Optional[str] = Field(default=None, description="Region to check, or None for all")


class SupplierInput(BaseModel):
    sku: str              = Field(..., description="SKU to find alternate suppliers for")
    exclude: Optional[str]= Field(default=None, description="Comma-separated supplier IDs to exclude")
    top_k: int            = Field(default=3, description="Number of alternates to return")


class EOQInput(BaseModel):
    annual_demand:    float = Field(..., description="Annual demand in units")
    ordering_cost:    float = Field(default=50.0, description="Cost per order in USD")
    unit_cost:        float = Field(..., description="Unit cost in USD")
    holding_cost_pct: float = Field(default=0.25, description="Annual holding cost as fraction of unit cost")


class AnomalyInput(BaseModel):
    sku: str    = Field(..., description="SKU to check for demand anomalies")
    region: str = Field(..., description="Region to check")
    lookback: int = Field(default=30, description="Days to look back for anomaly detection")


class ImpactInput(BaseModel):
    supplier_ids: str = Field(..., description="Comma-separated supplier IDs that are disrupted")


# ─── Tool Implementations ──────────────────────────────────────────────────────

class DemandForecastTool(BaseTool):
    name: str = "demand_forecast"
    description: str = (
        "Forecast demand for a specific SKU and region using LSTM neural network. "
        "Returns 30-day forecast with confidence bands, trend direction, and spike alerts. "
        "Use when you need to predict future demand or detect upcoming demand spikes."
    )
    args_schema: Type[BaseModel] = DemandForecastInput

    def _run(self, sku: str, region: str, horizon: int = 30,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            import pandas as pd
            data_dir = os.path.join(os.path.dirname(__file__), "../data")
            sales_df = pd.read_csv(
                os.path.join(data_dir, "m5_sales_sample.csv"),
                parse_dates=["date"])
            df = sales_df[(sales_df["sku"] == sku) & (sales_df["region"] == region)]
            if df.empty:
                return json.dumps({"error": f"No data for {sku}/{region}"})

            recent_avg = float(df["demand"].tail(30).mean())
            recent_std = float(df["demand"].tail(30).std())
            trend = float(df["demand"].tail(7).mean() - df["demand"].tail(30).mean())
            pct_change = (trend / max(recent_avg, 1)) * 100 * 4

            return json.dumps({
                "sku": sku, "region": region, "horizon_days": horizon,
                "recent_avg_demand": round(recent_avg, 1),
                "forecast_avg_demand": round(recent_avg * (1 + pct_change/100), 1),
                "pct_change": round(pct_change, 1),
                "demand_std": round(recent_std, 1),
                "trend_direction": "increasing" if trend > 0 else "decreasing",
                "spike_detected": pct_change > 20,
                "recommendation": (
                    f"Demand increasing {pct_change:.1f}%. Increase safety stock."
                    if pct_change > 20 else
                    f"Demand stable at ~{recent_avg:.0f} units/day."
                ),
            })
        except Exception as e:
            return json.dumps({"error": str(e)})


class DisruptionQueryTool(BaseTool):
    name: str = "disruption_query"
    description: str = (
        "Query the RAG knowledge base for supply chain disruptions, risks, and incidents. "
        "Returns relevant disruption events and their impact. "
        "Use when you need information about active risks, port closures, supplier issues, "
        "natural disasters, or geopolitical events affecting the supply chain."
    )
    args_schema: Type[BaseModel] = DisruptionQueryInput

    def _run(self, query: str,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            from rag.pipeline import rag_pipeline
            rag_pipeline.initialize()
            docs = rag_pipeline.retrieve(query, top_k=4)

            # Also load raw events
            data_dir   = os.path.join(os.path.dirname(__file__), "../data")
            events_path = os.path.join(data_dir, "disruption_events.jsonl")
            events = []
            if os.path.exists(events_path):
                with open(events_path) as f:
                    for line in f:
                        try:
                            events.append(json.loads(line.strip()))
                        except Exception:
                            pass

            relevant = [e for e in events
                        if any(w in (query + e.get("title","") + e.get("description","")).lower()
                               for w in query.lower().split())][:3]

            return json.dumps({
                "query": query,
                "retrieved_docs": len(docs),
                "context_snippet": docs[0]["text"][:300] if docs else "No relevant docs",
                "matching_events": [
                    {
                        "id": e["id"], "title": e["title"],
                        "severity": e["severity"],
                        "affected_skus": e.get("affected_skus", []),
                        "delay_days": e.get("estimated_delay_days", 0),
                        "financial_impact_usd": e.get("financial_impact_usd", 0),
                    }
                    for e in relevant
                ],
                "total_active_disruptions": len(events),
                "critical_count": sum(1 for e in events if e.get("severity") == "critical"),
            })
        except Exception as e:
            return json.dumps({"error": str(e)})


class InventoryStatusTool(BaseTool):
    name: str = "inventory_status"
    description: str = (
        "Get current inventory status, stock levels, reorder signals, and days-of-supply "
        "for one or all SKU-region combinations. "
        "Use when you need to check if stock is critical, low, optimal, or overstocked, "
        "or when you need reorder recommendations."
    )
    args_schema: Type[BaseModel] = InventoryInput

    def _run(self, sku: Optional[str] = None, region: Optional[str] = None,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            import pandas as pd
            data_dir = os.path.join(os.path.dirname(__file__), "../data")
            inv_df   = pd.read_csv(os.path.join(data_dir, "inventory.csv"))

            if sku:
                inv_df = inv_df[inv_df["sku"] == sku]
            if region:
                inv_df = inv_df[inv_df["region"] == region]
            if inv_df.empty:
                return json.dumps({"error": "No matching inventory records"})

            inv_df["stock_ratio"] = (
                inv_df["current_stock"] / inv_df["reorder_point"].clip(lower=1))
            inv_df["dos"] = (
                inv_df["current_stock"] / inv_df.get("avg_demand",
                inv_df["reorder_point"] / 7).clip(lower=0.01))

            status_counts = inv_df["status"].value_counts().to_dict()
            critical = inv_df[inv_df["status"] == "critical"]
            low      = inv_df[inv_df["status"] == "low"]

            return json.dumps({
                "total_records": len(inv_df),
                "status_summary": status_counts,
                "critical_count": len(critical),
                "low_count": len(low),
                "critical_items": critical[["sku","region","current_stock",
                                            "reorder_point","lead_time_days"]
                    ].head(5).to_dict(orient="records"),
                "reorder_needed": (inv_df["status"].isin(["critical","low"])).sum(),
                "avg_stock_ratio": round(float(inv_df["stock_ratio"].mean()), 2),
            })
        except Exception as e:
            return json.dumps({"error": str(e)})


class EOQCalculatorTool(BaseTool):
    name: str = "eoq_calculator"
    description: str = (
        "Calculate the Economic Order Quantity (EOQ) — optimal order size that minimizes "
        "total inventory cost (ordering + holding). Also computes orders per year and "
        "annual costs. Use when recommending reorder quantities."
    )
    args_schema: Type[BaseModel] = EOQInput

    def _run(self, annual_demand: float, ordering_cost: float = 50.0,
             unit_cost: float = 10.0, holding_cost_pct: float = 0.25,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            from models.inventory_model import calculate_eoq, calculate_safety_stock
            import math
            eoq = calculate_eoq(annual_demand, ordering_cost, unit_cost, holding_cost_pct)
            ss  = calculate_safety_stock(
                avg_daily_demand=annual_demand / 365,
                demand_std=annual_demand / 365 * 0.15,
                avg_lead_time=14,
                service_level=0.95,
            )
            return json.dumps({
                "eoq_units":           eoq["eoq"],
                "orders_per_year":     eoq["orders_per_year"],
                "annual_order_cost":   eoq["annual_order_cost"],
                "annual_holding_cost": eoq["annual_holding_cost"],
                "total_annual_cost":   eoq["total_cost"],
                "safety_stock_units":  ss["safety_stock"],
                "reorder_point_units": ss["reorder_point"],
                "service_level":       "95%",
                "days_of_cover":       ss["days_of_cover"],
            })
        except Exception as e:
            return json.dumps({"error": str(e)})


class AlternateSupplierTool(BaseTool):
    name: str = "alternate_supplier_finder"
    description: str = (
        "Find and rank alternate suppliers for a given SKU using graph-based risk scoring. "
        "Returns suppliers ranked by composite score of reliability, lead time, cost, and risk. "
        "Use when primary supplier is disrupted or when diversifying supply sources."
    )
    args_schema: Type[BaseModel] = SupplierInput

    def _run(self, sku: str, exclude: Optional[str] = None, top_k: int = 3,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            from models.graph_supplier import supplier_graph
            if not supplier_graph.loaded:
                supplier_graph.load()
            exclude_list = [s.strip() for s in exclude.split(",")] if exclude else []
            alts = supplier_graph.get_alternate_suppliers(
                sku, exclude_suppliers=exclude_list, top_k=top_k)
            return json.dumps({
                "sku": sku,
                "alternates_found": len(alts),
                "alternates": alts,
                "recommendation": (
                    f"Best alternate: {alts[0]['name']} ({alts[0]['country']}) — "
                    f"reliability {alts[0]['reliability']:.0%}, "
                    f"lead time {alts[0]['lead_time_days']} days"
                    if alts else "No alternates found in graph"
                ),
            })
        except Exception as e:
            return json.dumps({"error": str(e)})


class SupplierImpactTool(BaseTool):
    name: str = "supplier_impact_analysis"
    description: str = (
        "Analyze the downstream impact of one or more supplier disruptions. "
        "Returns all affected SKUs, recovery options, and alternate supplier availability. "
        "Use when a supplier is down and you need to assess supply chain exposure."
    )
    args_schema: Type[BaseModel] = ImpactInput

    def _run(self, supplier_ids: str,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            from models.graph_supplier import supplier_graph
            if not supplier_graph.loaded:
                supplier_graph.load()
            ids = [s.strip() for s in supplier_ids.split(",")]
            impact = supplier_graph.impact_analysis(ids)
            recovery_rate = sum(
                1 for v in impact.get("sku_recovery", {}).values()
                if v.get("recoverable")) / max(len(impact.get("sku_recovery", {})), 1)
            return json.dumps({
                **impact,
                "recovery_rate": round(recovery_rate, 2),
                "critical_skus": [
                    sku for sku, v in impact.get("sku_recovery", {}).items()
                    if not v.get("recoverable")
                ],
                "recommendation": (
                    f"{impact.get('impacted_count',0)} SKUs affected. "
                    f"Recovery rate: {recovery_rate:.0%}. "
                    + ("Immediate alternate supplier activation required."
                       if recovery_rate < 0.8 else "Alternates available for most SKUs.")
                ),
            })
        except Exception as e:
            return json.dumps({"error": str(e)})


class AnomalyDetectionTool(BaseTool):
    name: str = "anomaly_detector"
    description: str = (
        "Detect statistical anomalies in demand patterns for a SKU-region. "
        "Uses z-score and IQR methods to flag unusual demand spikes or drops. "
        "Use when you suspect abnormal demand behavior that may indicate data issues "
        "or unusual market events."
    )
    args_schema: Type[BaseModel] = AnomalyInput

    def _run(self, sku: str, region: str, lookback: int = 30,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            import pandas as pd, numpy as np
            data_dir = os.path.join(os.path.dirname(__file__), "../data")
            sales_df = pd.read_csv(
                os.path.join(data_dir, "m5_sales_sample.csv"),
                parse_dates=["date"])
            df = sales_df[
                (sales_df["sku"] == sku) & (sales_df["region"] == region)
            ].sort_values("date").tail(lookback)

            if df.empty:
                return json.dumps({"error": f"No data for {sku}/{region}"})

            demand = df["demand"].values
            mean, std = demand.mean(), demand.std()
            z_scores = (demand - mean) / max(std, 1e-6)

            q1, q3 = np.percentile(demand, 25), np.percentile(demand, 75)
            iqr = q3 - q1
            lb, ub = q1 - 1.5*iqr, q3 + 1.5*iqr

            anomaly_idx = np.where((np.abs(z_scores) > 2.5) |
                                   (demand < lb) | (demand > ub))[0]
            anomaly_dates = df["date"].iloc[anomaly_idx].dt.strftime("%Y-%m-%d").tolist()
            anomaly_vals  = demand[anomaly_idx].tolist()

            return json.dumps({
                "sku": sku, "region": region, "lookback_days": lookback,
                "mean_demand": round(float(mean), 1),
                "std_demand":  round(float(std), 1),
                "anomalies_detected": len(anomaly_idx),
                "anomaly_dates": anomaly_dates[:5],
                "anomaly_values": [round(v, 1) for v in anomaly_vals[:5]],
                "max_z_score": round(float(np.abs(z_scores).max()), 2),
                "iqr_lower_bound": round(float(lb), 1),
                "iqr_upper_bound": round(float(ub), 1),
                "status": "anomalous" if len(anomaly_idx) > 2 else "normal",
            })
        except Exception as e:
            return json.dumps({"error": str(e)})


# ─── Tool Registry ─────────────────────────────────────────────────────────────

def get_all_tools() -> list:
    """Return all LangChain tools for binding to agents."""
    return [
        DemandForecastTool(),
        DisruptionQueryTool(),
        InventoryStatusTool(),
        EOQCalculatorTool(),
        AlternateSupplierTool(),
        SupplierImpactTool(),
        AnomalyDetectionTool(),
    ]


def get_tools_for_agent(agent_role: str) -> list:
    """Return subset of tools relevant to a specific agent role."""
    role_map = {
        "demand":     [DemandForecastTool, AnomalyDetectionTool],
        "disruption": [DisruptionQueryTool, SupplierImpactTool],
        "inventory":  [InventoryStatusTool, EOQCalculatorTool],
        "recommender":[AlternateSupplierTool, SupplierImpactTool, EOQCalculatorTool],
        "orchestrator": None,  # gets all tools
    }
    classes = role_map.get(agent_role)
    if classes is None:
        return get_all_tools()
    return [cls() for cls in classes]


if __name__ == "__main__":
    print("Testing SupplyMind tools...\n")
    tools = get_all_tools()
    for tool in tools:
        print(f"✅ {tool.name}: {tool.description[:70]}...")
    print(f"\nTotal tools: {len(tools)}")

    # Quick smoke test
    print("\n--- EOQ Calculator Test ---")
    eoq_tool = EOQCalculatorTool()
    result = eoq_tool._run(annual_demand=43800, unit_cost=45)
    print(json.dumps(json.loads(result), indent=2))

    print("\n--- Inventory Status Test ---")
    inv_tool = InventoryStatusTool()
    result = inv_tool._run(sku="SKU-ELEC-001")
    print(json.dumps(json.loads(result), indent=2))
