"""
Inventory Optimizer Model
XGBoost reorder-point predictor + EOQ calculator + SHAP explainability.
"""
import os
import numpy as np
import pandas as pd
import json
from typing import Dict, List, Optional
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(MODEL_DIR, exist_ok=True)


# ─── EOQ Calculator ───────────────────────────────────────────────────────────

def calculate_eoq(annual_demand: float, ordering_cost: float = 50.0,
                  unit_cost: float = 10.0, holding_cost_pct: float = 0.25) -> Dict:
    """Economic Order Quantity model."""
    holding_cost = unit_cost * holding_cost_pct
    if holding_cost <= 0 or annual_demand <= 0:
        return {"eoq": 0, "orders_per_year": 0, "total_cost": 0}
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost)
    orders_per_year  = annual_demand / eoq
    annual_order_cost   = orders_per_year * ordering_cost
    annual_holding_cost = (eoq / 2) * holding_cost
    total_cost = annual_order_cost + annual_holding_cost
    return {
        "eoq": round(eoq, 0),
        "orders_per_year": round(orders_per_year, 1),
        "annual_order_cost": round(annual_order_cost, 2),
        "annual_holding_cost": round(annual_holding_cost, 2),
        "total_cost": round(total_cost, 2),
    }


def calculate_safety_stock(avg_daily_demand: float, demand_std: float,
                            avg_lead_time: float, lead_time_std: float = 2.0,
                            service_level: float = 0.95) -> Dict:
    """Safety stock using demand and lead time variability."""
    from scipy import stats
    z = stats.norm.ppf(service_level)
    # Combined variance formula
    safety_stock = z * np.sqrt(
        avg_lead_time * demand_std**2 +
        avg_daily_demand**2 * lead_time_std**2
    )
    reorder_point = avg_daily_demand * avg_lead_time + safety_stock
    return {
        "safety_stock": round(safety_stock, 0),
        "reorder_point": round(reorder_point, 0),
        "z_score": round(z, 3),
        "service_level_pct": round(service_level * 100, 1),
        "days_of_cover": round(safety_stock / max(avg_daily_demand, 0.001), 1),
    }


def days_of_supply(current_stock: float, avg_daily_demand: float) -> float:
    return round(current_stock / max(avg_daily_demand, 0.001), 1)


# ─── XGBoost Reorder Predictor ────────────────────────────────────────────────

class ReorderPredictor:
    """
    Predicts whether a SKU-region combo needs a reorder signal now.
    Features: stock level, lead time, recent demand, demand variance, DOS.
    """

    def __init__(self):
        self.model = xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, use_label_encoder=False,
            eval_metric="logloss", tree_method="hist",
            device="cuda" if self._gpu_available() else "cpu",
        )
        self.le_sku    = LabelEncoder()
        self.le_region = LabelEncoder()
        self.trained   = False
        self.feature_names: List[str] = []

    def _gpu_available(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def _build_features(self, inv_df: pd.DataFrame,
                        sales_df: pd.DataFrame) -> pd.DataFrame:
        """Join inventory + sales stats into feature matrix."""
        stats = (
            sales_df.groupby(["sku", "region"])["demand"]
            .agg(avg_demand="mean", std_demand="std", max_demand="max")
            .reset_index()
        )
        feat = inv_df.merge(stats, on=["sku", "region"], how="left")
        feat["std_demand"]  = feat["std_demand"].fillna(0)
        feat["dos"]         = feat["current_stock"] / feat["avg_demand"].clip(lower=0.001)
        feat["stock_ratio"] = feat["current_stock"] / feat["reorder_point"].clip(lower=1)
        feat["cv_demand"]   = feat["std_demand"] / feat["avg_demand"].clip(lower=0.001)
        feat["sku_enc"]     = self.le_sku.fit_transform(feat["sku"])
        feat["region_enc"]  = self.le_region.fit_transform(feat["region"])
        # Label: reorder needed if stock < reorder_point
        feat["reorder_signal"] = (feat["current_stock"] < feat["reorder_point"]).astype(int)
        return feat

    def train(self, inv_df: pd.DataFrame, sales_df: pd.DataFrame) -> Dict:
        feat = self._build_features(inv_df, sales_df)
        self.feature_names = [
            "current_stock", "reorder_point", "lead_time_days",
            "unit_cost", "holding_cost_pct", "avg_demand", "std_demand",
            "dos", "stock_ratio", "cv_demand", "sku_enc", "region_enc"
        ]
        X = feat[self.feature_names].values
        y = feat["reorder_signal"].values
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42)
        self.model.fit(X_train, y_train,
                       eval_set=[(X_val, y_val)], verbose=False)
        self.trained = True
        preds = self.model.predict(X_val)
        mae   = mean_absolute_error(y_val, preds)
        self.model.save_model(os.path.join(MODEL_DIR, "xgb_reorder.json"))
        return {"mae": round(mae, 4), "n_train": len(X_train), "n_val": len(X_val)}

    def load(self):
        path = os.path.join(MODEL_DIR, "xgb_reorder.json")
        if os.path.exists(path):
            self.model.load_model(path)
            self.trained = True

    def predict(self, inv_df: pd.DataFrame,
                sales_df: pd.DataFrame) -> pd.DataFrame:
        feat = self._build_features(inv_df, sales_df)
        X = feat[self.feature_names].values
        proba = self.model.predict_proba(X)[:, 1] if self.trained \
            else (feat["stock_ratio"] < 1).astype(float).values
        feat["reorder_probability"] = proba
        feat["reorder_signal"]      = (proba > 0.5).astype(int)
        feat["recommended_qty"]     = feat.apply(lambda r: max(
            r["reorder_qty"],
            calculate_eoq(r["avg_demand"] * 365, unit_cost=r["unit_cost"],
                          holding_cost_pct=r["holding_cost_pct"])["eoq"]
        ), axis=1)
        return feat

    def explain(self, inv_df: pd.DataFrame, sales_df: pd.DataFrame,
                sku: str, region: str) -> Optional[Dict]:
        """SHAP explanation for a single SKU-region reorder decision."""
        if not SHAP_AVAILABLE or not self.trained:
            return None
        feat = self._build_features(inv_df, sales_df)
        row  = feat[(feat["sku"] == sku) & (feat["region"] == region)]
        if row.empty:
            return None
        X = row[self.feature_names].values
        explainer   = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X)[0]
        return {
            "features": self.feature_names,
            "shap_values": shap_values.tolist(),
            "base_value": explainer.expected_value,
        }


# Global singleton
reorder_predictor = ReorderPredictor()
