"""
Training loop.

A clean version of the standard PyTorch pattern: build a DataLoader, define loss
and optimiser, then iterate forward -> loss -> backward -> step. Validation loss is
tracked every epoch so the loss curve is honest about generalisation.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .model import PricingNet


def _loader(X, y, batch_size, shuffle):
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train(
    train_data,
    val_data,
    hidden: int = 128,
    depth: int = 4,
    epochs: int = 60,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 0,
    verbose: bool = True,
):
    """Train a PricingNet. Returns (model, history) where history has train/val MSE."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr, y_tr = train_data
    X_va, y_va = val_data

    model = PricingNet(in_features=X_tr.shape[1], hidden=hidden, depth=depth)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    criterion = nn.MSELoss()

    train_loader = _loader(X_tr, y_tr, batch_size, shuffle=True)
    Xva_t = torch.tensor(X_va, dtype=torch.float32)
    yva_t = torch.tensor(y_va, dtype=torch.float32)

    history = {"train_mse": [], "val_mse": []}

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()
            running += loss.item() * xb.shape[0]
        train_mse = running / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_mse = criterion(model(Xva_t), yva_t).item()

        scheduler.step()

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)

        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
            print(
                f"epoch {epoch + 1:3d}/{epochs} | "
                f"train MSE {train_mse:.3e} | val MSE {val_mse:.3e}"
            )

    return model, history
