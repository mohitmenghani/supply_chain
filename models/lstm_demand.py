"""
LSTM Demand Forecasting Model
PyTorch LSTM for time-series demand prediction — runs on AMD GPU via ROCm.
"""
import os
import numpy as np
import pandas as pd
import pickle
from typing import Tuple, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(MODEL_DIR, exist_ok=True)

# Read tunable hyperparams from settings (patched for MI300X)
try:
    import sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from config.settings import (
        LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS, LSTM_BATCH_SIZE,
        LSTM_EPOCHS, LSTM_LEARNING_RATE, LSTM_SEQ_LEN, LSTM_HORIZON,
    )
except ImportError:
    LSTM_HIDDEN_SIZE   = 256
    LSTM_NUM_LAYERS    = 3
    LSTM_BATCH_SIZE    = 512
    LSTM_EPOCHS        = 50
    LSTM_LEARNING_RATE = 5e-4
    LSTM_SEQ_LEN       = 60
    LSTM_HORIZON       = 30


class DemandDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMDemandModel(nn.Module):
    def __init__(self, input_size=5, hidden_size=LSTM_HIDDEN_SIZE,
                 num_layers=LSTM_NUM_LAYERS,
                 output_size=1, dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_size),
        )

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :]).squeeze(-1)


class DemandForecaster:
    """
    Trains and serves LSTM demand forecasts.
    Supports per-SKU per-region models or a global model.
    Defaults pulled from settings.py — patched for MI300X (seq_len=60, horizon=30).
    """

    def __init__(self, seq_len: int = LSTM_SEQ_LEN, horizon: int = LSTM_HORIZON):
        self.seq_len  = seq_len
        self.horizon  = horizon
        self.model    = LSTMDemandModel().to(DEVICE)
        self.scaler   = MinMaxScaler()
        self.trained  = False

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["date"]      = pd.to_datetime(df["date"])
        df["dayofweek"] = df["date"].dt.dayofweek / 6.0
        df["month"]     = (df["date"].dt.month - 1) / 11.0
        df["dayofyear"] = (df["date"].dt.dayofyear - 1) / 364.0
        df["weekofyear"]= (df["date"].dt.isocalendar().week.astype(float) - 1) / 52.0
        df["demand_norm"] = self.scaler.fit_transform(df[["demand"]])
        return df

    def _make_sequences(self, values: np.ndarray, features: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(len(values) - self.seq_len - self.horizon + 1):
            seq_feat   = features[i: i + self.seq_len]
            seq_demand = values[i: i + self.seq_len].reshape(-1, 1)
            X.append(np.hstack([seq_demand, seq_feat]))
            y.append(values[i + self.seq_len + self.horizon - 1])
        return np.array(X), np.array(y)

    def train(self, df: pd.DataFrame, epochs: int = LSTM_EPOCHS,
              lr: float = LSTM_LEARNING_RATE,
              batch_size: int = LSTM_BATCH_SIZE) -> List[float]:
        df   = self._prepare_features(df)
        feat_cols = ["dayofweek", "month", "dayofyear", "weekofyear"]
        vals = df["demand_norm"].values
        feat = df[feat_cols].values
        X, y = self._make_sequences(vals, feat)
        if len(X) < 10:
            return []
        ds     = DemandDataset(X, y)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        optim  = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        losses = []
        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optim.zero_grad()
                pred = self.model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optim.step()
                epoch_loss += loss.item()
            avg = epoch_loss / len(loader)
            losses.append(avg)
        self.trained = True
        torch.save(self.model.state_dict(),
                   os.path.join(MODEL_DIR, "lstm_demand.pt"))
        with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
            pickle.dump(self.scaler, f)
        return losses

    def load(self):
        pt_path = os.path.join(MODEL_DIR, "lstm_demand.pt")
        sc_path = os.path.join(MODEL_DIR, "scaler.pkl")
        if os.path.exists(pt_path):
            self.model.load_state_dict(
                torch.load(pt_path, map_location=DEVICE))
            self.trained = True
        if os.path.exists(sc_path):
            with open(sc_path, "rb") as f:
                self.scaler = pickle.load(f)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict next `horizon` days of demand."""
        if not self.trained:
            return self._prophet_fallback(df)
        df   = self._prepare_features(df)
        feat_cols = ["dayofweek", "month", "dayofyear", "weekofyear"]
        vals = df["demand_norm"].values[-self.seq_len:]
        feat = df[feat_cols].values[-self.seq_len:]
        seq  = np.hstack([vals.reshape(-1, 1), feat])
        x    = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        self.model.eval()
        preds_norm = []
        with torch.no_grad():
            for _ in range(self.horizon):
                out = self.model(x).item()
                preds_norm.append(out)
                # Roll window
                new_row = np.array([[out, 0.5, 0.5, 0.5, 0.5]])
                x = torch.cat([
                    x[:, 1:, :],
                    torch.tensor(new_row, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                ], dim=1)

        preds = self.scaler.inverse_transform(
            np.array(preds_norm).reshape(-1, 1)
        ).flatten()
        preds = np.maximum(preds, 0)

        last_date = pd.to_datetime(df["date"].max())
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), periods=self.horizon)
        return pd.DataFrame({
            "date": future_dates,
            "forecast": preds,
            "lower": preds * 0.85,
            "upper": preds * 1.15,
        })

    def _prophet_fallback(self, df: pd.DataFrame) -> pd.DataFrame:
        """Simple statistical fallback when LSTM isn't trained yet."""
        recent = df.tail(60)["demand"]
        mean   = recent.mean()
        std    = recent.std()
        last_date = pd.to_datetime(df["date"].max())
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), periods=self.horizon)
        preds = np.maximum(
            np.random.normal(mean, std * 0.3, self.horizon), 0)
        return pd.DataFrame({
            "date": future_dates,
            "forecast": preds,
            "lower": preds * 0.80,
            "upper": preds * 1.20,
        })


# Global singleton
forecaster = DemandForecaster()
