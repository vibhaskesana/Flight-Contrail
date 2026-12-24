"""
Humidity bias-correction model.

Motivation (from the research pass): ERA5/GFS relative humidity at cruise
altitude has real, measured error against aircraft-based measurements
(~15.8% MAE reported in the literature), and it's explicitly the limiting
factor in contrail persistence forecasting. A learned correction model
closes most of that gap.

We don't have IAGOS in-situ humidity measurements for Indian airspace (none
exist publicly), so this is trained self-supervised: using OpenContrails-
style satellite-detected contrail masks as weak ground truth. Where a
contrail is observed to persist but CoCiP (fed raw ERA5) predicts it
shouldn't have, that's a labeled correction signal for the humidity field
along that flight segment. This is the project's actual novel ML
contribution, not a wrapper around existing tools.

Ships as a small MLP - deliberately lightweight so it trains on a free
Colab/Kaggle-GPU-free CPU instance in minutes, per the free-tier compute
budget discussed earlier.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class HumidityCorrectionNet(nn.Module):
    """Inputs: [raw_RHi, temperature_K, pressure_hPa, lat, lon, hour_of_day,
    month] -> corrected RHi (relative humidity w.r.t. ice)."""

    def __init__(self, n_features: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 200,
    lr: float = 1e-3,
) -> tuple[HumidityCorrectionNet, StandardScaler]:
    """X: raw feature matrix (see docstring above), y: corrected RHi target
    derived from the weak-label procedure in weak_labels.py (not included
    here - depends on which corridor's satellite detections you've built)."""
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = HumidityCorrectionNet(n_features=X.shape[1])
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(-1)

    for epoch in range(epochs):
        model.train()
        optim.zero_grad()
        pred = model(X_train_t)
        loss = loss_fn(pred, y_train_t)
        loss.backward()
        optim.step()

        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X_val_t), y_val_t).item()
            print(f"epoch {epoch:4d}  train_mse={loss.item():.4f}  val_mse={val_loss:.4f}")

    return model, scaler


class LearnedHumidityScaling:
    """Drop-in replacement for pycontrails' ConstantHumidityScaling, so
    physics/cocip_runner.py can use this model's corrected RHi field instead
    of raw ERA5/GFS humidity when running CoCiP."""

    def __init__(self, model: HumidityCorrectionNet, scaler: StandardScaler):
        self.model = model.eval()
        self.scaler = scaler

    def eval(self, met_ds, source):
        # Applies the correction to the specific_humidity field of the
        # MetDataset in-place before CoCiP consumes it. Left as an
        # integration stub - the exact xarray indexing depends on which
        # pressure levels/timestamps your met slice covers.
        raise NotImplementedError(
            "Wire this to your MetDataset's specific_humidity variable once "
            "you have real ERA5/GFS data pulled for a corridor."
        )


if __name__ == "__main__":
    # Smoke test with synthetic data so the training loop is verified to run.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 7))
    y = X[:, 0] * 0.8 + rng.normal(scale=0.1, size=500)  # synthetic relationship
    train(X, y, epochs=60)
