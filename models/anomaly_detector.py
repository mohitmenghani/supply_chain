"""
Demand Anomaly Detector
Unsupervised anomaly detection for supply chain demand signals.
Methods: Z-score, IQR, Isolation Forest, CUSUM change-point detection.
Runs on AMD GPU via sklearn (CPU) + optional PyTorch-based autoencoder.
"""
import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    TORCH_AVAILABLE = False
    DEVICE = None


@dataclass
class AnomalyResult:
    date: str
    sku: str
    region: str
    actual_demand: float
    expected_demand: float
    z_score: float
    anomaly_type: str       # "spike" | "drop" | "pattern_break"
    severity: str           # "critical" | "high" | "medium" | "low"
    confidence: float       # 0–1
    method: str             # "zscore" | "iqr" | "isolation_forest" | "cusum" | "autoencoder"


@dataclass
class AnomalyReport:
    sku: str
    region: str
    period_days: int
    total_anomalies: int
    anomalies: List[AnomalyResult] = field(default_factory=list)
    summary: Dict = field(default_factory=dict)
    recommendation: str = ""


# ─── Autoencoder for AMD GPU ─────────────────────────────────────────────────

class DemandAutoencoder(nn.Module):
    """
    LSTM Autoencoder for unsupervised anomaly detection.
    Anomaly score = reconstruction error.
    Runs on AMD GPU via ROCm.
    """
    def __init__(self, seq_len: int = 14, hidden: int = 32):
        super().__init__()
        self.seq_len = seq_len
        self.encoder = nn.LSTM(1, hidden, batch_first=True)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.fc_out  = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (batch, seq_len, 1)
        _, (h, c) = self.encoder(x)
        # Repeat hidden state as decoder input
        dec_in = h.permute(1, 0, 2).repeat(1, self.seq_len, 1)
        out, _ = self.decoder(dec_in)
        return self.fc_out(out)  # (batch, seq_len, 1)


# ─── Main Anomaly Detector ───────────────────────────────────────────────────

class DemandAnomalyDetector:
    """
    Multi-method demand anomaly detector.
    Combines statistical, ML (Isolation Forest), and deep learning (Autoencoder).
    """

    def __init__(self, contamination: float = 0.05):
        self.contamination  = contamination
        self.scaler         = StandardScaler() if SKLEARN_AVAILABLE else None
        self.iso_forest     = None
        self.autoencoder    = None
        self._trained       = False

    # ── Feature Engineering ──────────────────────────────────────────────────

    def _build_features(self, series: pd.Series) -> np.ndarray:
        """Build rolling feature matrix for anomaly detection."""
        s = series.values.astype(float)
        n = len(s)
        features = np.column_stack([
            s,
            np.convolve(s, np.ones(7)/7,  mode="same"),   # 7-day MA
            np.convolve(s, np.ones(14)/14, mode="same"),  # 14-day MA
            np.array([s[max(0,i-7):i+1].std() for i in range(n)]),  # rolling std
            np.diff(s, prepend=s[0]),                      # day-over-day change
            np.array([s[i] - s[max(0,i-7)] for i in range(n)]),     # 7-day momentum
        ])
        return features

    # ── Z-Score Detection ─────────────────────────────────────────────────────

    def zscore_anomalies(self, series: pd.Series,
                          threshold: float = 2.5) -> List[Dict]:
        """Flag points where |z-score| > threshold."""
        mean = series.rolling(30, min_periods=7).mean().fillna(series.mean())
        std  = series.rolling(30, min_periods=7).std().fillna(series.std())
        z    = (series - mean) / std.clip(lower=1e-6)
        anomalies = []
        for i, (idx, zval) in enumerate(z.items()):
            if abs(zval) > threshold:
                anomalies.append({
                    "index": i, "date": str(idx)[:10],
                    "value": float(series.iloc[i]),
                    "expected": float(mean.iloc[i]),
                    "z_score": float(zval),
                    "method": "zscore",
                    "type": "spike" if zval > 0 else "drop",
                })
        return anomalies

    # ── IQR Detection ────────────────────────────────────────────────────────

    def iqr_anomalies(self, series: pd.Series,
                       multiplier: float = 1.5) -> List[Dict]:
        """Interquartile range method — robust to outliers."""
        vals = series.values.astype(float)
        q1, q3 = np.percentile(vals, 25), np.percentile(vals, 75)
        iqr  = q3 - q1
        lb, ub = q1 - multiplier * iqr, q3 + multiplier * iqr
        anomalies = []
        for i, (idx, val) in enumerate(series.items()):
            if val < lb or val > ub:
                anomalies.append({
                    "index": i, "date": str(idx)[:10],
                    "value": float(val),
                    "expected": float((q1 + q3) / 2),
                    "z_score": float((val - vals.mean()) / max(vals.std(), 1e-6)),
                    "method": "iqr",
                    "type": "spike" if val > ub else "drop",
                })
        return anomalies

    # ── Isolation Forest ─────────────────────────────────────────────────────

    def train_isolation_forest(self, series: pd.Series):
        if not SKLEARN_AVAILABLE:
            return
        features = self._build_features(series)
        scaled   = self.scaler.fit_transform(features)
        self.iso_forest = IsolationForest(
            n_estimators=100,
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1,
        )
        self.iso_forest.fit(scaled)
        self._trained = True

    def isolation_forest_anomalies(self, series: pd.Series) -> List[Dict]:
        if not SKLEARN_AVAILABLE or self.iso_forest is None:
            return []
        features = self._build_features(series)
        scaled   = self.scaler.transform(features)
        preds    = self.iso_forest.predict(scaled)    # -1 = anomaly
        scores   = self.iso_forest.score_samples(scaled)
        anomalies = []
        mean = float(series.mean())
        std  = float(series.std())
        for i, (idx, val) in enumerate(series.items()):
            if preds[i] == -1:
                zval = (float(val) - mean) / max(std, 1e-6)
                anomalies.append({
                    "index": i, "date": str(idx)[:10],
                    "value": float(val),
                    "expected": mean,
                    "z_score": zval,
                    "anomaly_score": float(scores[i]),
                    "method": "isolation_forest",
                    "type": "spike" if zval > 0 else "drop",
                })
        return anomalies

    # ── CUSUM Change-Point ───────────────────────────────────────────────────

    def cusum_anomalies(self, series: pd.Series,
                         threshold_factor: float = 5.0) -> List[Dict]:
        """CUSUM (Cumulative Sum) for change-point detection."""
        vals = series.values.astype(float)
        mean = vals[:max(7, len(vals)//4)].mean()
        std  = vals[:max(7, len(vals)//4)].std() or 1.0
        threshold = threshold_factor * std

        cusum_pos = np.zeros(len(vals))
        cusum_neg = np.zeros(len(vals))
        anomalies = []

        for i in range(1, len(vals)):
            cusum_pos[i] = max(0, cusum_pos[i-1] + (vals[i] - mean) - 0.5*std)
            cusum_neg[i] = max(0, cusum_neg[i-1] - (vals[i] - mean) - 0.5*std)
            if cusum_pos[i] > threshold or cusum_neg[i] > threshold:
                idx = series.index[i]
                anomalies.append({
                    "index": i, "date": str(idx)[:10],
                    "value": float(vals[i]),
                    "expected": float(mean),
                    "z_score": float((vals[i] - mean) / std),
                    "cusum_pos": float(cusum_pos[i]),
                    "cusum_neg": float(cusum_neg[i]),
                    "method": "cusum",
                    "type": "pattern_break",
                })
                # Reset CUSUM after detection
                cusum_pos[i] = 0
                cusum_neg[i] = 0
        return anomalies

    # ── Autoencoder (AMD GPU) ────────────────────────────────────────────────

    def train_autoencoder(self, series: pd.Series,
                           seq_len: int = 14, epochs: int = 30):
        if not TORCH_AVAILABLE:
            return
        vals   = series.values.astype(np.float32)
        mean_v = vals.mean(); std_v = vals.std() or 1.0
        vals_n = (vals - mean_v) / std_v
        seqs   = []
        for i in range(len(vals_n) - seq_len):
            seqs.append(vals_n[i:i+seq_len])
        if not seqs:
            return
        X = torch.tensor(np.array(seqs), dtype=torch.float32).unsqueeze(-1).to(DEVICE)
        self.autoencoder = DemandAutoencoder(seq_len=seq_len).to(DEVICE)
        optim = torch.optim.Adam(self.autoencoder.parameters(), lr=1e-3)
        self.autoencoder.train()
        for _ in range(epochs):
            optim.zero_grad()
            out  = self.autoencoder(X)
            loss = nn.MSELoss()(out, X)
            loss.backward()
            optim.step()
        self._ae_mean = mean_v
        self._ae_std  = std_v
        self._ae_seq  = seq_len

    def autoencoder_anomalies(self, series: pd.Series,
                               threshold_pct: float = 95.0) -> List[Dict]:
        if not TORCH_AVAILABLE or self.autoencoder is None:
            return []
        vals   = series.values.astype(np.float32)
        vals_n = (vals - self._ae_mean) / self._ae_std
        seq_len = self._ae_seq
        errors  = []
        self.autoencoder.eval()
        with torch.no_grad():
            for i in range(len(vals_n) - seq_len):
                seq = torch.tensor(
                    vals_n[i:i+seq_len], dtype=torch.float32
                ).unsqueeze(0).unsqueeze(-1).to(DEVICE)
                rec = self.autoencoder(seq).squeeze().cpu().numpy()
                err = float(np.mean((vals_n[i:i+seq_len] - rec)**2))
                errors.append(err)

        if not errors:
            return []
        threshold = np.percentile(errors, threshold_pct)
        anomalies = []
        mean = float(series.mean()); std = float(series.std())
        for i, err in enumerate(errors):
            if err > threshold:
                idx = series.index[i + seq_len]
                val = float(series.iloc[i + seq_len])
                anomalies.append({
                    "index": i + seq_len, "date": str(idx)[:10],
                    "value": val,
                    "expected": mean,
                    "z_score": (val - mean) / max(std, 1e-6),
                    "reconstruction_error": round(err, 6),
                    "method": "autoencoder",
                    "type": "pattern_break",
                })
        return anomalies

    # ── Full Anomaly Report ──────────────────────────────────────────────────

    def detect(self, sales_df: pd.DataFrame,
               sku: str, region: str,
               lookback_days: int = 90) -> AnomalyReport:
        """Run all anomaly detection methods and return consolidated report."""
        df = sales_df[
            (sales_df["sku"] == sku) & (sales_df["region"] == region)
        ].sort_values("date").tail(lookback_days)

        if df.empty:
            return AnomalyReport(sku=sku, region=region,
                                  period_days=lookback_days, total_anomalies=0,
                                  recommendation="No data available.")

        series = df.set_index("date")["demand"]
        series.index = pd.to_datetime(series.index)

        # Run all methods
        all_raw = []
        all_raw.extend(self.zscore_anomalies(series))
        all_raw.extend(self.iqr_anomalies(series))
        all_raw.extend(self.cusum_anomalies(series))

        # Isolation Forest (train on this SKU)
        if SKLEARN_AVAILABLE:
            self.train_isolation_forest(series)
            all_raw.extend(self.isolation_forest_anomalies(series))

        # Autoencoder (AMD GPU)
        if TORCH_AVAILABLE and len(series) >= 28:
            self.train_autoencoder(series, epochs=15)
            all_raw.extend(self.autoencoder_anomalies(series))

        # Deduplicate by date — keep highest confidence hit
        by_date: Dict[str, Dict] = {}
        for a in all_raw:
            d = a["date"]
            method_priority = {
                "autoencoder": 5, "isolation_forest": 4,
                "cusum": 3, "zscore": 2, "iqr": 1,
            }
            if d not in by_date or \
               method_priority.get(a["method"],0) > method_priority.get(by_date[d]["method"],0):
                by_date[d] = a

        # Convert to AnomalyResult
        results = []
        for d, a in sorted(by_date.items()):
            z = abs(a.get("z_score", 0))
            severity = (
                "critical" if z > 3.5 else
                "high"     if z > 2.5 else
                "medium"   if z > 1.5 else "low"
            )
            confidence = min(0.95, 0.5 + z * 0.1)
            results.append(AnomalyResult(
                date=d, sku=sku, region=region,
                actual_demand=a["value"],
                expected_demand=a.get("expected", float(series.mean())),
                z_score=a.get("z_score", 0),
                anomaly_type=a.get("type", "unknown"),
                severity=severity,
                confidence=round(confidence, 2),
                method=a["method"],
            ))

        spike_count = sum(1 for r in results if r.anomaly_type == "spike")
        drop_count  = sum(1 for r in results if r.anomaly_type == "drop")
        crit_count  = sum(1 for r in results if r.severity == "critical")

        if crit_count > 0:
            rec = (f"{crit_count} critical anomalies detected for {sku}/{region}. "
                   "Immediate investigation required. Check for data errors, "
                   "promotional events, or supply disruptions.")
        elif spike_count > drop_count:
            rec = (f"Demand spikes detected ({spike_count} events). "
                   "Increase safety stock and review promotional calendar.")
        elif drop_count > spike_count:
            rec = (f"Demand drops detected ({drop_count} events). "
                   "Review for supply shortages or customer churn.")
        else:
            rec = "Demand pattern normal. No significant anomalies."

        return AnomalyReport(
            sku=sku, region=region,
            period_days=lookback_days,
            total_anomalies=len(results),
            anomalies=results,
            summary={
                "spike_count": spike_count,
                "drop_count": drop_count,
                "pattern_break_count": sum(1 for r in results if r.anomaly_type == "pattern_break"),
                "critical_count": crit_count,
                "methods_used": list(set(r.method for r in results)),
                "amd_gpu_used": TORCH_AVAILABLE and torch.cuda.is_available(),
            },
            recommendation=rec,
        )

    def detect_all_skus(self, sales_df: pd.DataFrame,
                          lookback_days: int = 60) -> List[AnomalyReport]:
        """Run anomaly detection across all unique SKU-region combos."""
        combos = sales_df[["sku","region"]].drop_duplicates()
        reports = []
        for _, row in combos.iterrows():
            r = self.detect(sales_df, row["sku"], row["region"], lookback_days)
            reports.append(r)
        return reports


# Global singleton
anomaly_detector = DemandAnomalyDetector()
