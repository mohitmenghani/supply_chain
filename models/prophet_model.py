"""
Prophet Demand Forecasting Model
Meta's Prophet for medium-term (1–3 month) demand forecasting with
seasonality, holiday effects, and external regressors.
Complements LSTM for ensemble forecasting.
"""
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from loguru import logger

MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(MODEL_DIR, exist_ok=True)

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logger.warning("Prophet not installed. pip install prophet")


# ─── Supply Chain Holidays / Events ──────────────────────────────────────────

def get_supply_chain_events() -> pd.DataFrame:
    """
    Custom events that affect supply chain demand:
    major shopping events, fiscal quarters, industrial shutdowns.
    """
    events = []
    for year in [2023, 2024, 2025]:
        events.extend([
            # Retail demand spikes
            {"holiday": "black_friday",      "ds": f"{year}-11-29", "lower_window": -3, "upper_window": 2},
            {"holiday": "cyber_monday",       "ds": f"{year}-12-02", "lower_window": -1, "upper_window": 1},
            {"holiday": "christmas_rush",     "ds": f"{year}-12-20", "lower_window": -7, "upper_window": 5},
            {"holiday": "new_year",           "ds": f"{year}-01-01", "lower_window": -2, "upper_window": 2},
            # Industrial events
            {"holiday": "chinese_new_year",   "ds": f"{year}-02-10", "lower_window": -5, "upper_window": 10},
            {"holiday": "q1_fiscal_close",    "ds": f"{year}-03-31", "lower_window": -5, "upper_window": 2},
            {"holiday": "q2_fiscal_close",    "ds": f"{year}-06-30", "lower_window": -5, "upper_window": 2},
            {"holiday": "q3_fiscal_close",    "ds": f"{year}-09-30", "lower_window": -5, "upper_window": 2},
            {"holiday": "q4_fiscal_close",    "ds": f"{year}-12-31", "lower_window": -7, "upper_window": 2},
            # Supply disruption patterns
            {"holiday": "typhoon_season_start", "ds": f"{year}-06-01", "lower_window": 0, "upper_window": 30},
            {"holiday": "monsoon_season",       "ds": f"{year}-07-01", "lower_window": 0, "upper_window": 60},
        ])
    df = pd.DataFrame(events)
    df["ds"] = pd.to_datetime(df["ds"])
    return df


class ProphetForecaster:
    """
    Per-SKU Prophet forecaster with supply chain seasonality.
    Supports multiple SKUs with separate trained models.
    """

    def __init__(self, horizon_days: int = 90):
        self.horizon_days  = horizon_days
        self.models: Dict[str, Prophet] = {}
        self.scalers: Dict[str, Dict]   = {}
        self.trained_skus: List[str]    = []

    def _make_prophet_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert sales dataframe to Prophet format (ds, y)."""
        pdf = df.copy()
        pdf["ds"] = pd.to_datetime(pdf["date"])
        pdf["y"]  = pdf["demand"].astype(float)
        return pdf[["ds", "y"]].sort_values("ds").reset_index(drop=True)

    def train_sku(self, df: pd.DataFrame, sku: str,
                  region: str = "all") -> Dict:
        """Train a Prophet model for a single SKU-region combo."""
        if not PROPHET_AVAILABLE:
            logger.warning("Prophet unavailable, skipping training.")
            return {"error": "Prophet not installed"}

        key = f"{sku}_{region}"
        pdf = self._make_prophet_df(df)
        if len(pdf) < 30:
            return {"error": f"Insufficient data: {len(pdf)} rows"}

        # Scale
        y_mean = pdf["y"].mean()
        y_std  = pdf["y"].std() + 1e-6
        pdf["y"] = (pdf["y"] - y_mean) / y_std
        self.scalers[key] = {"mean": y_mean, "std": y_std}

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            holidays=get_supply_chain_events(),
            changepoint_prior_scale=0.15,       # flexibility
            seasonality_prior_scale=10.0,
            holidays_prior_scale=10.0,
            seasonality_mode="multiplicative",   # better for supply chain
            interval_width=0.90,
            mcmc_samples=0,                      # fast MAP estimation
        )
        # Add monthly seasonality
        model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
        # Add quarterly
        model.add_seasonality(name="quarterly", period=91.25, fourier_order=3)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(pdf)

        self.models[key]     = model
        self.trained_skus.append(key)
        logger.info(f"Prophet trained: {key} ({len(pdf)} rows)")
        return {"key": key, "rows": len(pdf), "status": "trained"}

    def train_all(self, sales_df: pd.DataFrame,
                  skus: Optional[List[str]] = None) -> Dict:
        """Train Prophet for all unique SKUs in the dataset."""
        if skus is None:
            skus = sales_df["sku"].unique().tolist()
        results = {}
        for sku in skus:
            sku_df = sales_df[sales_df["sku"] == sku].groupby("date")[
                "demand"].sum().reset_index()
            sku_df.columns = ["date", "demand"]
            r = self.train_sku(sku_df, sku, region="all")
            results[sku] = r
        return results

    def predict(self, sku: str, region: str = "all",
                periods: Optional[int] = None) -> Optional[pd.DataFrame]:
        """Generate forecast for a SKU-region combo."""
        key     = f"{sku}_{region}"
        periods = periods or self.horizon_days

        if key not in self.models:
            # Try aggregated model
            agg_key = f"{sku}_all"
            if agg_key not in self.models:
                return self._statistical_forecast(periods)
            key = agg_key

        model  = self.models[key]
        scaler = self.scalers.get(key, {"mean": 100, "std": 20})

        future = model.make_future_dataframe(periods=periods, freq="D")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = model.predict(future)

        # Inverse scale
        forecast_tail = forecast.tail(periods).copy()
        forecast_tail["yhat"]       = forecast_tail["yhat"]       * scaler["std"] + scaler["mean"]
        forecast_tail["yhat_lower"] = forecast_tail["yhat_lower"] * scaler["std"] + scaler["mean"]
        forecast_tail["yhat_upper"] = forecast_tail["yhat_upper"] * scaler["std"] + scaler["mean"]

        # Clip negatives
        for col in ["yhat", "yhat_lower", "yhat_upper"]:
            forecast_tail[col] = forecast_tail[col].clip(lower=0)

        return forecast_tail[["ds", "yhat", "yhat_lower", "yhat_upper"]].rename(columns={
            "ds": "date", "yhat": "forecast",
            "yhat_lower": "lower", "yhat_upper": "upper",
        })

    def ensemble_predict(self, lstm_forecast: pd.DataFrame,
                         sku: str, region: str = "all",
                         lstm_weight: float = 0.6) -> pd.DataFrame:
        """
        Ensemble LSTM + Prophet forecasts.
        LSTM better for short-term; Prophet better for seasonality.
        """
        prophet_forecast = self.predict(sku, region, periods=len(lstm_forecast))
        if prophet_forecast is None or prophet_forecast.empty:
            return lstm_forecast

        # Align by index
        n = min(len(lstm_forecast), len(prophet_forecast))
        lstm_arr    = lstm_forecast["forecast"].values[:n]
        prophet_arr = prophet_forecast["forecast"].values[:n]

        pw = 1 - lstm_weight
        ensemble    = lstm_weight * lstm_arr + pw * prophet_arr
        lower       = lstm_weight * lstm_forecast["lower"].values[:n]   + pw * prophet_forecast["lower"].values[:n]
        upper       = lstm_weight * lstm_forecast["upper"].values[:n]   + pw * prophet_forecast["upper"].values[:n]

        result = lstm_forecast.head(n).copy()
        result["forecast"]         = ensemble
        result["lower"]            = lower
        result["upper"]            = upper
        result["lstm_component"]   = lstm_arr
        result["prophet_component"]= prophet_arr
        return result

    def get_components(self, sku: str, region: str = "all") -> Optional[Dict]:
        """Return decomposed trend + seasonality components."""
        key = f"{sku}_{region}"
        if key not in self.models:
            return None
        model = self.models[key]
        future = model.make_future_dataframe(periods=30, freq="D")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = model.predict(future)
        return {
            "trend":           forecast["trend"].values.tolist(),
            "weekly":          forecast.get("weekly", pd.Series()).values.tolist(),
            "yearly":          forecast.get("yearly", pd.Series()).values.tolist(),
            "ds":              forecast["ds"].dt.strftime("%Y-%m-%d").tolist(),
        }

    def _statistical_forecast(self, periods: int) -> pd.DataFrame:
        """Fallback: random walk with drift."""
        import pandas as pd
        dates  = pd.date_range(start=pd.Timestamp.now(), periods=periods, freq="D")
        preds  = 100 + np.cumsum(np.random.normal(0, 5, periods))
        preds  = np.maximum(preds, 0)
        return pd.DataFrame({
            "date": dates, "forecast": preds,
            "lower": preds * 0.80, "upper": preds * 1.20,
        })

    def save(self):
        """Persist all trained models."""
        path = os.path.join(MODEL_DIR, "prophet_models.pkl")
        with open(path, "wb") as f:
            pickle.dump({
                "models":  self.models,
                "scalers": self.scalers,
                "trained_skus": self.trained_skus,
            }, f)
        logger.info(f"Prophet models saved → {path}")

    def load(self) -> bool:
        path = os.path.join(MODEL_DIR, "prophet_models.pkl")
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.models       = data["models"]
        self.scalers      = data["scalers"]
        self.trained_skus = data["trained_skus"]
        logger.info(f"Prophet models loaded: {len(self.models)} SKUs")
        return True


# ─── Forecast Accuracy Evaluator ─────────────────────────────────────────────

def evaluate_forecast(actual: pd.Series, predicted: pd.Series) -> Dict:
    """
    Comprehensive forecast accuracy metrics.
    MAE, RMSE, MAPE, SMAPE, bias.
    """
    n = min(len(actual), len(predicted))
    a = actual.values[:n].astype(float)
    p = predicted.values[:n].astype(float)

    mae   = np.mean(np.abs(a - p))
    rmse  = np.sqrt(np.mean((a - p) ** 2))
    # MAPE: avoid division by zero
    mask  = a > 0
    mape  = np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100 if mask.any() else np.nan
    # SMAPE
    denom = (np.abs(a) + np.abs(p)) / 2
    smape = np.mean(np.abs(a - p) / np.where(denom > 0, denom, 1)) * 100
    bias  = np.mean(p - a)  # positive = over-forecast

    return {
        "mae":   round(mae, 2),
        "rmse":  round(rmse, 2),
        "mape":  round(mape, 2) if not np.isnan(mape) else None,
        "smape": round(smape, 2),
        "bias":  round(bias, 2),
        "n":     n,
    }


def backtest_forecast(sales_df: pd.DataFrame, sku: str,
                      region: str, test_days: int = 30) -> Dict:
    """
    Walk-forward backtest: train on history, predict test_days, compare.
    Returns accuracy metrics for LSTM and Prophet.
    """
    df = sales_df[
        (sales_df["sku"] == sku) & (sales_df["region"] == region)
    ].sort_values("date")

    if len(df) < test_days + 60:
        return {"error": "Insufficient data for backtest"}

    train = df.iloc[:-test_days]
    test  = df.iloc[-test_days:]

    results = {}

    # Prophet backtest
    if PROPHET_AVAILABLE:
        try:
            pf = ProphetForecaster(horizon_days=test_days)
            pf.train_sku(train, sku, region)
            pf_pred = pf.predict(sku, region, periods=test_days)
            if pf_pred is not None:
                results["prophet"] = evaluate_forecast(
                    test["demand"].reset_index(drop=True),
                    pf_pred["forecast"].reset_index(drop=True),
                )
        except Exception as e:
            results["prophet"] = {"error": str(e)}

    # LSTM backtest
    try:
        from models.lstm_demand import DemandForecaster
        lf = DemandForecaster(horizon=test_days)
        lf.train(train, epochs=10)
        lstm_pred = lf.predict(train)
        results["lstm"] = evaluate_forecast(
            test["demand"].reset_index(drop=True),
            lstm_pred["forecast"].reset_index(drop=True),
        )
    except Exception as e:
        results["lstm"] = {"error": str(e)}

    # Naive baseline (last value)
    last_val = float(train["demand"].iloc[-1])
    naive    = pd.Series([last_val] * test_days)
    results["naive_baseline"] = evaluate_forecast(
        test["demand"].reset_index(drop=True), naive)

    return {
        "sku": sku, "region": region,
        "test_days": test_days,
        "train_size": len(train),
        "metrics": results,
    }


# Global singleton
prophet_forecaster = ProphetForecaster()
