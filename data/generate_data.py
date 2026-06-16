"""
Synthetic Supply Chain Data Generator
Generates realistic M5-style demand data, supplier graph, inventory, and disruption events.
Run this once to populate ./data/ before starting the app.
"""
import os
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(__file__), "../data")
os.makedirs(DATA_DIR, exist_ok=True)

# ─── SKUs & Regions ──────────────────────────────────────────────────────────
SKUS = [
    "SKU-ELEC-001", "SKU-ELEC-002", "SKU-ELEC-003",
    "SKU-MECH-001", "SKU-MECH-002",
    "SKU-CHEM-001", "SKU-CHEM-002",
    "SKU-PACK-001", "SKU-PACK-002",
    "SKU-FOOD-001",
]
REGIONS = ["North", "South", "East", "West", "Central"]
CATEGORIES = {
    "SKU-ELEC-001": "Electronics", "SKU-ELEC-002": "Electronics", "SKU-ELEC-003": "Electronics",
    "SKU-MECH-001": "Mechanical",  "SKU-MECH-002": "Mechanical",
    "SKU-CHEM-001": "Chemical",    "SKU-CHEM-002": "Chemical",
    "SKU-PACK-001": "Packaging",   "SKU-PACK-002": "Packaging",
    "SKU-FOOD-001": "Food",
}
BASE_DEMAND = {
    "SKU-ELEC-001": 120, "SKU-ELEC-002": 80,  "SKU-ELEC-003": 200,
    "SKU-MECH-001": 55,  "SKU-MECH-002": 35,
    "SKU-CHEM-001": 300, "SKU-CHEM-002": 150,
    "SKU-PACK-001": 500, "SKU-PACK-002": 400,
    "SKU-FOOD-001": 600,
}


def generate_sales_data(days: int = 365) -> pd.DataFrame:
    """M5-style daily sales with trend, seasonality, promotions, noise."""
    records = []
    start = datetime(2023, 1, 1)
    for sku in SKUS:
        for region in REGIONS:
            base = BASE_DEMAND[sku] * random.uniform(0.6, 1.4)
            trend = random.uniform(-0.01, 0.03)  # slight upward trend mostly
            for d in range(days):
                date = start + timedelta(days=d)
                # Seasonality: weekly + yearly
                weekly = 1 + 0.15 * np.sin(2 * np.pi * d / 7)
                yearly = 1 + 0.25 * np.sin(2 * np.pi * d / 365 - np.pi / 2)
                # Trend
                trend_factor = 1 + trend * d / 365
                # Promotion spike (random 10% of days)
                promo = 1.4 if random.random() < 0.10 else 1.0
                # Disruption dip (random 3% of days)
                disruption = 0.3 if random.random() < 0.03 else 1.0
                # Final demand
                demand = max(0, base * weekly * yearly * trend_factor * promo * disruption)
                demand = int(demand + np.random.normal(0, base * 0.05))
                records.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "sku": sku,
                    "category": CATEGORIES[sku],
                    "region": region,
                    "demand": max(0, demand),
                    "is_promo": promo > 1,
                    "is_disruption": disruption < 1,
                })
    df = pd.DataFrame(records)
    path = os.path.join(DATA_DIR, "m5_sales_sample.csv")
    df.to_csv(path, index=False)
    print(f"✓ Sales data: {len(df):,} rows → {path}")
    return df


def generate_inventory_data() -> pd.DataFrame:
    """Current inventory snapshot with reorder metrics."""
    records = []
    for sku in SKUS:
        for region in REGIONS:
            base = BASE_DEMAND[sku]
            reorder_point    = int(base * 7 * random.uniform(0.8, 1.2))   # 1-week safety
            reorder_qty      = int(base * 14 * random.uniform(0.9, 1.3))  # 2-week EOQ
            current_stock    = int(reorder_point * random.uniform(0.2, 2.5))
            lead_time_days   = random.randint(3, 21)
            unit_cost        = round(random.uniform(5, 500), 2)
            holding_cost_pct = round(random.uniform(0.15, 0.35), 2)
            status = "critical" if current_stock < reorder_point * 0.5 else \
                     "low"      if current_stock < reorder_point else \
                     "optimal"  if current_stock < reorder_point * 1.5 else "overstock"
            records.append({
                "sku": sku, "category": CATEGORIES[sku], "region": region,
                "current_stock": current_stock,
                "reorder_point": reorder_point,
                "reorder_qty": reorder_qty,
                "lead_time_days": lead_time_days,
                "unit_cost": unit_cost,
                "holding_cost_pct": holding_cost_pct,
                "status": status,
            })
    df = pd.DataFrame(records)
    path = os.path.join(DATA_DIR, "inventory.csv")
    df.to_csv(path, index=False)
    print(f"✓ Inventory data: {len(df):,} rows → {path}")
    return df


def generate_supplier_graph() -> dict:
    """Supplier network with nodes (suppliers) and edges (supply relationships)."""
    suppliers = [
        {"id": f"SUP-{i:03d}", "name": n, "country": c, "reliability": r, "capacity": cap,
         "lead_time_days": lt, "cost_index": ci, "risk_score": rs, "tier": t}
        for i, (n, c, r, cap, lt, ci, rs, t) in enumerate([
            ("Acme Electronics",       "China",     0.92, 5000,  14, 1.0, 0.35, 1),
            ("Global Parts Co",        "Taiwan",    0.88, 3000,  21, 1.2, 0.40, 1),
            ("FastShip Logistics",     "USA",       0.95, 8000,   7, 1.8, 0.15, 1),
            ("Euro Components",        "Germany",   0.97, 2000,  18, 2.1, 0.10, 1),
            ("Pacific Mfg",            "Japan",     0.90, 4000,  16, 1.5, 0.25, 1),
            ("Delta Chemicals",        "India",     0.85, 6000,  12, 0.9, 0.45, 2),
            ("Metro Packaging",        "USA",       0.93, 9000,   5, 1.3, 0.20, 2),
            ("Atlas Raw Materials",    "Brazil",    0.78, 7000,  30, 0.7, 0.55, 2),
            ("NorthStar Textiles",     "Vietnam",   0.82, 4500,  25, 0.8, 0.50, 2),
            ("Quality Foods Intl",     "Mexico",    0.89, 3500,   8, 1.1, 0.30, 2),
            ("Omega Semiconductors",   "South Korea",0.96,1500,  20, 2.5, 0.15, 1),
            ("Sunrise Electronics",    "China",     0.80, 6000,  18, 0.95,0.55, 3),
            ("Caribbean Components",   "Colombia",  0.75, 2000,  35, 0.85,0.60, 3),
        ], 1)
    ]

    # Supply edges: which supplier → which SKU
    edges = []
    sku_list = SKUS
    for sku in sku_list:
        cat = CATEGORIES[sku]
        candidate_suppliers = [s for s in suppliers if s["tier"] <= 2]
        primary = random.choice(candidate_suppliers)
        alternates = random.sample([s for s in suppliers if s["id"] != primary["id"]], k=2)
        edges.append({
            "from": primary["id"], "to": sku,
            "type": "primary", "annual_volume": random.randint(5000, 50000),
            "contract_end": "2025-12-31", "active": True
        })
        for alt in alternates:
            edges.append({
                "from": alt["id"], "to": sku,
                "type": "alternate", "annual_volume": random.randint(500, 5000),
                "contract_end": "2025-06-30", "active": False
            })

    data = {"nodes": suppliers, "edges": edges}
    path = os.path.join(DATA_DIR, "supplier_graph.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"✓ Supplier graph: {len(suppliers)} suppliers, {len(edges)} edges → {path}")
    return data


def generate_disruption_events() -> list:
    """Synthetic supply chain disruption event feed (news-style)."""
    events = [
        {
            "id": "EVT-001",
            "timestamp": "2024-12-01T06:00:00Z",
            "type": "port_closure",
            "severity": "high",
            "title": "Shanghai Port Partial Closure — Typhoon Warning",
            "description": "Shanghai Yangshan Port suspending container operations for 48-72 hours due to Typhoon Mingzhu. Estimated 15,000 TEUs delayed. Affects electronics and mechanical components. Alternative routing via Ningbo adds 3-4 days.",
            "affected_suppliers": ["SUP-001", "SUP-002", "SUP-012"],
            "affected_skus": ["SKU-ELEC-001", "SKU-ELEC-002", "SKU-MECH-001"],
            "regions_impacted": ["East", "West"],
            "estimated_delay_days": 5,
            "financial_impact_usd": 2500000,
        },
        {
            "id": "EVT-002",
            "timestamp": "2024-11-20T14:30:00Z",
            "type": "supplier_bankruptcy",
            "severity": "critical",
            "title": "Atlas Raw Materials Files Chapter 11",
            "description": "Atlas Raw Materials (SUP-008) has filed for Chapter 11 bankruptcy protection. All purchase orders on hold. 60-day wind-down period. Immediate sourcing alternative required for affected SKUs.",
            "affected_suppliers": ["SUP-008"],
            "affected_skus": ["SKU-CHEM-001", "SKU-CHEM-002"],
            "regions_impacted": ["North", "South", "Central"],
            "estimated_delay_days": 30,
            "financial_impact_usd": 8000000,
        },
        {
            "id": "EVT-003",
            "timestamp": "2024-11-25T09:15:00Z",
            "type": "tariff_change",
            "severity": "medium",
            "title": "New 25% Tariff on Electronics Imports from Taiwan",
            "description": "US-Taiwan trade negotiations break down. 25% tariff effective January 1. Affects all semiconductor and electronic component imports. Cost increase estimated at $1.2M annually. Consider forward buying before year-end.",
            "affected_suppliers": ["SUP-002", "SUP-011"],
            "affected_skus": ["SKU-ELEC-001", "SKU-ELEC-002", "SKU-ELEC-003"],
            "regions_impacted": ["North", "East", "West"],
            "estimated_delay_days": 0,
            "financial_impact_usd": 1200000,
        },
        {
            "id": "EVT-004",
            "timestamp": "2024-12-03T11:00:00Z",
            "type": "natural_disaster",
            "severity": "high",
            "title": "Flooding in Vietnam — NorthStar Textiles Production Halt",
            "description": "Severe flooding in Ho Chi Minh City manufacturing zone. NorthStar Textiles (SUP-009) factory at 15% capacity. Expected recovery: 3 weeks. Packaging and food supply chain impacted.",
            "affected_suppliers": ["SUP-009"],
            "affected_skus": ["SKU-PACK-001", "SKU-PACK-002", "SKU-FOOD-001"],
            "regions_impacted": ["South", "Central"],
            "estimated_delay_days": 21,
            "financial_impact_usd": 3200000,
        },
        {
            "id": "EVT-005",
            "timestamp": "2024-12-05T07:45:00Z",
            "type": "demand_spike",
            "severity": "medium",
            "title": "Black Friday Demand 40% Above Forecast — Electronics",
            "description": "Post-Black Friday analysis shows electronics demand exceeded all forecasts by 40%. Current safety stock for SKU-ELEC-003 at critical level. Expedited replenishment recommended. Lead time via air freight: 5 days.",
            "affected_suppliers": [],
            "affected_skus": ["SKU-ELEC-003"],
            "regions_impacted": ["North", "South", "East", "West", "Central"],
            "estimated_delay_days": 0,
            "financial_impact_usd": 500000,
        },
        {
            "id": "EVT-006",
            "timestamp": "2024-12-07T16:20:00Z",
            "type": "logistics_disruption",
            "severity": "low",
            "title": "Suez Canal Transit Delays — 4-6 Day Backlog",
            "description": "Increased vessel traffic and security screening causing 4-6 day delays through Suez Canal. Affects all sea freight from Asia and Europe. Carriers advising buffer stock buildup for Q1.",
            "affected_suppliers": ["SUP-001", "SUP-004", "SUP-005"],
            "affected_skus": ["SKU-ELEC-001", "SKU-MECH-002", "SKU-CHEM-001"],
            "regions_impacted": ["East", "West"],
            "estimated_delay_days": 5,
            "financial_impact_usd": 750000,
        },
    ]
    path = os.path.join(DATA_DIR, "disruption_events.jsonl")
    with open(path, "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    print(f"✓ Disruption events: {len(events)} events → {path}")

    # Also write as readable docs for RAG ingestion
    docs_path = os.path.join(DATA_DIR, "supply_chain_knowledge.txt")
    with open(docs_path, "w") as f:
        f.write("SUPPLY CHAIN KNOWLEDGE BASE\n")
        f.write("=" * 60 + "\n\n")
        f.write("DISRUPTION EVENTS LOG\n\n")
        for ev in events:
            f.write(f"Event ID: {ev['id']}\n")
            f.write(f"Date: {ev['timestamp']}\n")
            f.write(f"Type: {ev['type']}\n")
            f.write(f"Severity: {ev['severity']}\n")
            f.write(f"Title: {ev['title']}\n")
            f.write(f"Details: {ev['description']}\n")
            f.write(f"Affected Suppliers: {', '.join(ev['affected_suppliers'])}\n")
            f.write(f"Affected SKUs: {', '.join(ev['affected_skus'])}\n")
            f.write(f"Delay: {ev['estimated_delay_days']} days\n")
            f.write(f"Financial Impact: ${ev['financial_impact_usd']:,}\n\n")
        f.write("\nSUPPLY CHAIN BEST PRACTICES\n\n")
        f.write("""
EOQ (Economic Order Quantity) Model:
EOQ = sqrt(2 * annual_demand * ordering_cost / holding_cost)
Use EOQ to minimize total inventory costs balancing order frequency against holding costs.

Safety Stock Calculation:
Safety Stock = Z * sigma_lead_time * average_demand + Z * sigma_demand * sqrt(lead_time)
Where Z is the service level factor (Z=1.65 for 95% service level).

Reorder Point:
ROP = average_daily_demand * lead_time + safety_stock

Supplier Risk Assessment:
- Single-source risk: always maintain at least 2 qualified suppliers per critical SKU
- Geographic concentration: avoid >40% supply from any single country
- Financial health: monitor supplier financial indicators quarterly
- Lead time variance: track OTIF (On Time In Full) weekly

Demand Forecasting:
- Short-term (1-4 weeks): Moving average, LSTM neural network
- Medium-term (1-3 months): Prophet time series with seasonality
- Long-term (3-12 months): ARIMA + external factor regression

Disruption Response Playbook:
1. Identify affected SKUs and current stock coverage (days of supply)
2. Activate alternate suppliers if stock coverage < 2x lead time
3. Expedite air freight if DOS (days of supply) < lead time
4. Allocate constrained inventory to highest-margin, highest-demand regions first
5. Communicate ETA updates to customers within 24 hours
        """)
    print(f"✓ Knowledge base → {docs_path}")
    return events


if __name__ == "__main__":
    print("Generating SupplyMind synthetic data...\n")
    generate_sales_data(days=365)
    generate_inventory_data()
    generate_supplier_graph()
    generate_disruption_events()
    print("\n✅ All data generated successfully. Run `streamlit run ui/app.py` to start.")
