"""
SupplyMind — Carbon-Aware Scoring Module
==========================================
Adds CO₂ as a third optimization axis alongside cost and speed.
Every recommended action gets a carbon score, making the system ESG-ready.

Carbon factors based on:
  - Freight mode: air >> truck > sea >> rail
  - Supplier geography: distance + country energy mix
  - Inventory holding: warehouse energy per unit-day
  - Production emissions by category

Output: enriched action cards with cost · speed · carbon tradeoff scores.
"""
import os
import sys
import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ─── Emission factors (kg CO₂e per unit shipped per 1000km) ──────────────────
# Source: GLEC Framework v2.0 / EcoTransIT World estimates

FREIGHT_EMISSION_FACTORS = {
    "air":            0.602,   # kg CO₂e / tonne-km  (worst)
    "air_express":    0.850,
    "truck":          0.096,
    "truck_express":  0.140,
    "sea":            0.016,   # kg CO₂e / tonne-km  (best)
    "sea_bulk":       0.008,
    "rail":           0.028,
    "intermodal":     0.045,
}

# Country energy mix carbon intensity (kg CO₂e per kWh)
COUNTRY_GRID_INTENSITY = {
    "China":        0.555,
    "USA":          0.380,
    "Germany":      0.311,
    "Japan":        0.441,
    "India":        0.708,
    "Taiwan":       0.502,
    "Vietnam":      0.490,
    "Brazil":       0.082,   # mostly hydro
    "Mexico":       0.444,
    "South Korea":  0.415,
    "Colombia":     0.156,
    "France":       0.056,   # mostly nuclear
    "UK":           0.193,
}

# Approximate distance from major origin ports to US East/West Coast (km)
ORIGIN_DISTANCES = {
    "China":        14000,
    "Taiwan":       11000,
    "Japan":        10000,
    "South Korea":  10500,
    "Vietnam":      14500,
    "India":        15000,
    "Germany":      7000,
    "USA":          1500,    # domestic
    "Brazil":       9000,
    "Mexico":       2000,
    "Colombia":     4000,
    "France":       6500,
}

# Warehouse holding energy (kg CO₂e per unit per day) — varies by category
HOLDING_EMISSION_FACTORS = {
    "Electronics": 0.008,   # climate-controlled
    "Chemical":    0.015,   # hazmat storage
    "Food":        0.025,   # refrigerated
    "Mechanical":  0.003,
    "Packaging":   0.002,
    "default":     0.005,
}

# Production emissions by category (kg CO₂e per unit manufactured)
PRODUCTION_EMISSIONS = {
    "Electronics": 2.4,
    "Mechanical":  1.8,
    "Chemical":    3.2,
    "Packaging":   0.6,
    "Food":        1.1,
    "default":     1.5,
}

SKU_CATEGORIES = {
    "SKU-ELEC-001": "Electronics", "SKU-ELEC-002": "Electronics", "SKU-ELEC-003": "Electronics",
    "SKU-MECH-001": "Mechanical",  "SKU-MECH-002": "Mechanical",
    "SKU-CHEM-001": "Chemical",    "SKU-CHEM-002": "Chemical",
    "SKU-PACK-001": "Packaging",   "SKU-PACK-002": "Packaging",
    "SKU-FOOD-001": "Food",
}

# Average unit weight by category (kg)
UNIT_WEIGHTS = {
    "Electronics": 0.35,
    "Mechanical":  1.20,
    "Chemical":    0.80,
    "Packaging":   0.25,
    "Food":        0.50,
    "default":     0.50,
}


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class CarbonScore:
    """Carbon footprint breakdown for a single action."""
    action_id:          str
    sku:                str
    supplier_country:   str
    freight_mode:       str
    quantity:           float

    # Computed emissions (kg CO₂e)
    transport_emissions:  float = 0.0
    production_emissions: float = 0.0
    holding_emissions:    float = 0.0
    total_emissions_kg:   float = 0.0

    # Normalised score 0–100 (0=best, 100=worst)
    carbon_score:       float = 0.0
    carbon_label:       str   = "unknown"   # "excellent"|"good"|"fair"|"poor"|"critical"
    carbon_equivalent:  str   = ""          # human-readable equivalent

    # Tradeoff axes
    cost_score:         float = 0.0         # 0–100
    speed_score:        float = 0.0         # 0–100 (higher=faster)
    tradeoff_summary:   str   = ""

    def to_dict(self) -> Dict:
        return {
            "action_id":           self.action_id,
            "sku":                 self.sku,
            "freight_mode":        self.freight_mode,
            "supplier_country":    self.supplier_country,
            "quantity":            self.quantity,
            "transport_kg_co2e":   round(self.transport_emissions, 2),
            "production_kg_co2e":  round(self.production_emissions, 2),
            "holding_kg_co2e":     round(self.holding_emissions, 2),
            "total_kg_co2e":       round(self.total_emissions_kg, 2),
            "carbon_score":        round(self.carbon_score, 1),
            "carbon_label":        self.carbon_label,
            "carbon_equivalent":   self.carbon_equivalent,
            "cost_score":          round(self.cost_score, 1),
            "speed_score":         round(self.speed_score, 1),
            "tradeoff_summary":    self.tradeoff_summary,
        }


@dataclass
class ActionWithCarbon:
    """Enriches an existing action dict with carbon scoring."""
    action:       Dict
    carbon:       CarbonScore
    rank_cost:    int = 0
    rank_speed:   int = 0
    rank_carbon:  int = 0
    rank_overall: int = 0       # weighted composite

    def combined_score(self, cost_w=0.4, speed_w=0.35, carbon_w=0.25) -> float:
        """Weighted composite score (lower=better for cost+carbon, higher=better for speed)."""
        return (cost_w   * self.carbon.cost_score +
                speed_w  * (100 - self.carbon.speed_score) +  # invert: lower=better
                carbon_w * self.carbon.carbon_score)


# ─── Carbon Calculator ────────────────────────────────────────────────────────

class CarbonScorer:
    """
    Calculates and ranks supply chain actions by CO₂ footprint.
    Enriches action recommendations with carbon scores and tradeoff analysis.
    """

    def __init__(self):
        self._baseline_per_unit: Dict[str, float] = {}   # cache

    # ── Core calculation ──────────────────────────────────────────────────────

    def score_action(self, action_id: str, sku: str, supplier_country: str,
                      quantity: float, freight_mode: str = "sea",
                      lead_time_days: int = 14,
                      unit_cost: float = 10.0,
                      holding_days: int = 30) -> CarbonScore:
        """Calculate full carbon footprint for a single procurement action."""
        category   = SKU_CATEGORIES.get(sku, "default")
        unit_wt_kg = UNIT_WEIGHTS.get(category, 0.5)
        distance_km= ORIGIN_DISTANCES.get(supplier_country, 10000)

        # 1. Transport emissions
        ef_transport  = FREIGHT_EMISSION_FACTORS.get(freight_mode, 0.096)
        total_wt_tonnes = (quantity * unit_wt_kg) / 1000
        transport_em  = ef_transport * total_wt_tonnes * (distance_km / 1000)

        # 2. Production emissions (with country grid factor)
        grid_factor  = COUNTRY_GRID_INTENSITY.get(supplier_country, 0.45)
        base_prod_em = PRODUCTION_EMISSIONS.get(category, 1.5)
        prod_em_per_unit = base_prod_em * (1 + (grid_factor - 0.35) * 0.3)
        production_em = prod_em_per_unit * quantity

        # 3. Holding/storage emissions
        hold_ef  = HOLDING_EMISSION_FACTORS.get(category, 0.005)
        holding_em = hold_ef * quantity * holding_days

        total_em = transport_em + production_em + holding_em

        # Normalised carbon score (0–100) — calibrated against typical ranges
        # Baseline: sea freight from China, 1000 units = ~60 kg CO₂e
        baseline = 60.0 * (quantity / 1000)
        carbon_score = min(100, (total_em / max(baseline, 0.001)) * 50)

        # Label
        if carbon_score < 20:    label = "excellent"
        elif carbon_score < 40:  label = "good"
        elif carbon_score < 60:  label = "fair"
        elif carbon_score < 80:  label = "poor"
        else:                    label = "critical"

        # Human-readable equivalent
        equiv = self._carbon_equivalent(total_em)

        # Cost score (0–100, lower=cheaper)
        base_cost   = 10.0
        cost_score  = min(100, (unit_cost / base_cost) * 30 +
                         (FREIGHT_EMISSION_FACTORS.get(freight_mode,0.096) * 500))

        # Speed score (0–100, higher=faster)
        speed_score = max(0, min(100, 100 - lead_time_days * 3))

        # Tradeoff summary
        tradeoff = self._tradeoff_summary(freight_mode, carbon_score,
                                           cost_score, speed_score, supplier_country)

        return CarbonScore(
            action_id          = action_id,
            sku                = sku,
            supplier_country   = supplier_country,
            freight_mode       = freight_mode,
            quantity           = quantity,
            transport_emissions= round(transport_em, 2),
            production_emissions=round(production_em, 2),
            holding_emissions  = round(holding_em, 2),
            total_emissions_kg = round(total_em, 2),
            carbon_score       = round(carbon_score, 1),
            carbon_label       = label,
            carbon_equivalent  = equiv,
            cost_score         = round(cost_score, 1),
            speed_score        = round(speed_score, 1),
            tradeoff_summary   = tradeoff,
        )

    def score_alternatives(self, sku: str, quantity: float,
                            alternatives: List[Dict],
                            cost_weight:   float = 0.40,
                            speed_weight:  float = 0.35,
                            carbon_weight: float = 0.25) -> List[ActionWithCarbon]:
        """
        Score and rank a list of alternate supplier actions across
        cost, speed, and carbon simultaneously.
        """
        enriched = []
        for i, alt in enumerate(alternatives):
            country     = alt.get("country", "USA")
            lead_time   = alt.get("lead_time_days", 14)
            cost_index  = alt.get("cost_index", 1.0)
            freight     = self._infer_freight_mode(country, lead_time)

            cs = self.score_action(
                action_id       = alt.get("supplier_id", f"ALT-{i}"),
                sku             = sku,
                supplier_country= country,
                quantity        = quantity,
                freight_mode    = freight,
                lead_time_days  = lead_time,
                unit_cost       = cost_index * 10.0,
            )
            enriched.append(ActionWithCarbon(action=alt, carbon=cs))

        # Rank on each axis independently
        enriched.sort(key=lambda x: x.carbon.cost_score)
        for i, a in enumerate(enriched): a.rank_cost = i + 1

        enriched.sort(key=lambda x: -x.carbon.speed_score)
        for i, a in enumerate(enriched): a.rank_speed = i + 1

        enriched.sort(key=lambda x: x.carbon.carbon_score)
        for i, a in enumerate(enriched): a.rank_carbon = i + 1

        # Combined weighted rank
        enriched.sort(key=lambda x: x.combined_score(cost_weight, speed_weight, carbon_weight))
        for i, a in enumerate(enriched): a.rank_overall = i + 1

        return enriched

    def enrich_actions(self, recommendations: List[Dict],
                        cost_w: float = 0.40,
                        speed_w: float = 0.35,
                        carbon_w: float = 0.25) -> List[Dict]:
        """
        Takes the orchestrator's recommendation list and injects
        carbon scores into every action. Returns enriched list.
        """
        enriched_recs = []
        for rec in recommendations:
            sku   = rec.get("sku", "SKU-ELEC-001")
            alts  = rec.get("alternate_suppliers", [])
            if not alts:
                enriched_recs.append(rec); continue

            scored_alts = self.score_alternatives(
                sku        = sku,
                quantity   = 1000,   # normalised
                alternatives= alts,
                cost_weight = cost_w,
                speed_weight= speed_w,
                carbon_weight=carbon_w,
            )
            # Inject carbon data back into action dicts
            enriched_actions = []
            for a in scored_alts:
                action_copy = dict(a.action)
                action_copy["carbon"] = a.carbon.to_dict()
                action_copy["rank_overall"] = a.rank_overall
                action_copy["rank_cost"]    = a.rank_cost
                action_copy["rank_speed"]   = a.rank_speed
                action_copy["rank_carbon"]  = a.rank_carbon
                enriched_actions.append(action_copy)

            rec_copy = dict(rec)
            rec_copy["alternate_suppliers"] = enriched_actions
            rec_copy["carbon_weights"] = {
                "cost": cost_w, "speed": speed_w, "carbon": carbon_w}
            enriched_recs.append(rec_copy)
        return enriched_recs

    def freight_comparison(self, sku: str, supplier_country: str,
                            quantity: float) -> List[Dict]:
        """
        Compare all freight modes for the same supplier/SKU.
        Shows cost · speed · carbon tradeoff per mode.
        """
        modes_config = {
            "sea":          {"cost_mult": 1.0, "days": 25},
            "sea_bulk":     {"cost_mult": 0.8, "days": 35},
            "rail":         {"cost_mult": 1.3, "days": 18},
            "intermodal":   {"cost_mult": 1.5, "days": 14},
            "truck":        {"cost_mult": 2.2, "days": 7},
            "truck_express":{"cost_mult": 3.0, "days": 4},
            "air":          {"cost_mult": 6.0, "days": 3},
            "air_express":  {"cost_mult": 9.0, "days": 1},
        }
        results = []
        for mode, cfg in modes_config.items():
            cs = self.score_action(
                action_id       = mode,
                sku             = sku,
                supplier_country= supplier_country,
                quantity        = quantity,
                freight_mode    = mode,
                lead_time_days  = cfg["days"],
                unit_cost       = 10.0 * cfg["cost_mult"],
            )
            results.append({
                "mode":          mode.replace("_"," ").title(),
                "lead_days":     cfg["days"],
                "cost_mult":     cfg["cost_mult"],
                "co2_kg":        cs.total_emissions_kg,
                "carbon_score":  cs.carbon_score,
                "carbon_label":  cs.carbon_label,
                "speed_score":   cs.speed_score,
                "cost_score":    cs.cost_score,
                "equivalent":    cs.carbon_equivalent,
            })
        return sorted(results, key=lambda x: x["co2_kg"])

    def portfolio_emissions(self, inv_df, sales_df) -> Dict:
        """
        Estimate total annual supply chain carbon footprint
        across the entire SKU portfolio.
        """
        if inv_df is None or sales_df is None:
            return {}
        total_transport = 0.0
        total_production= 0.0
        total_holding   = 0.0
        breakdown       = []

        for sku in inv_df["sku"].unique():
            annual_demand = float(
                sales_df[sales_df["sku"]==sku]["demand"].sum()
                if "demand" in sales_df.columns else 10000)
            category = SKU_CATEGORIES.get(sku, "default")
            unit_wt  = UNIT_WEIGHTS.get(category, 0.5)
            prod_em  = PRODUCTION_EMISSIONS.get(category, 1.5) * annual_demand
            trans_em = (FREIGHT_EMISSION_FACTORS["sea"] *
                        (annual_demand * unit_wt / 1000) * 14)  # 14000km avg
            hold_em  = HOLDING_EMISSION_FACTORS.get(category, 0.005) * annual_demand * 30

            total_transport  += trans_em
            total_production += prod_em
            total_holding    += hold_em
            breakdown.append({
                "sku":        sku,
                "category":   category,
                "transport":  round(trans_em,1),
                "production": round(prod_em,1),
                "holding":    round(hold_em,1),
                "total":      round(trans_em+prod_em+hold_em,1),
            })

        total = total_transport + total_production + total_holding
        return {
            "total_tonnes_co2e":      round(total / 1000, 2),
            "transport_tonnes":       round(total_transport / 1000, 2),
            "production_tonnes":      round(total_production / 1000, 2),
            "holding_tonnes":         round(total_holding / 1000, 2),
            "transport_pct":          round(total_transport / max(total,1) * 100, 1),
            "production_pct":         round(total_production / max(total,1) * 100, 1),
            "equivalent_cars_annual": round(total / 4600, 1),
            "sku_breakdown":          sorted(breakdown, key=lambda x: -x["total"]),
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _infer_freight_mode(self, country: str, lead_days: int) -> str:
        """Infer likely freight mode from country + lead time."""
        if lead_days <= 3:    return "air_express"
        if lead_days <= 7:    return "air"
        if lead_days <= 10:   return "truck_express"
        if country == "USA":  return "truck"
        if lead_days <= 18:   return "intermodal"
        return "sea"

    def _carbon_equivalent(self, kg_co2e: float) -> str:
        """Convert kg CO₂e to a human-readable equivalent."""
        if kg_co2e < 1:
            return f"{kg_co2e*1000:.0f}g CO₂e (≈ charging a phone {kg_co2e/0.005:.0f}×)"
        if kg_co2e < 10:
            return f"{kg_co2e:.1f} kg CO₂e (≈ {kg_co2e/2.5:.1f} km car drive)"
        if kg_co2e < 100:
            return f"{kg_co2e:.0f} kg CO₂e (≈ {kg_co2e/0.255:.0f} km flight)"
        if kg_co2e < 1000:
            return f"{kg_co2e:.0f} kg CO₂e (≈ {kg_co2e/4600*12:.1f} months of a car)"
        return f"{kg_co2e/1000:.2f} tonnes CO₂e (≈ {kg_co2e/4600:.2f} cars/year)"

    def _tradeoff_summary(self, freight_mode: str, carbon_score: float,
                           cost_score: float, speed_score: float,
                           country: str) -> str:
        mode_label = freight_mode.replace("_"," ").title()
        if freight_mode in ("air","air_express"):
            return (f"⚡ {mode_label}: fastest option but {carbon_score:.0f}/100 carbon score "
                    f"— {(carbon_score/20):.1f}× higher emissions than sea freight. "
                    f"Only justified for critical stockout risk.")
        if freight_mode in ("sea","sea_bulk"):
            return (f"🌊 {mode_label}: lowest carbon option ({carbon_score:.0f}/100) "
                    f"but slowest. Ideal for planned replenishment, not emergencies.")
        if freight_mode in ("truck","truck_express"):
            return (f"🚛 {mode_label} from {country}: balanced carbon/speed tradeoff "
                    f"({carbon_score:.0f}/100 carbon, {speed_score:.0f}/100 speed).")
        return (f"{mode_label}: carbon={carbon_score:.0f}/100 · "
                f"cost={cost_score:.0f}/100 · speed={speed_score:.0f}/100.")


# ─── Singleton ────────────────────────────────────────────────────────────────
carbon_scorer = CarbonScorer()
