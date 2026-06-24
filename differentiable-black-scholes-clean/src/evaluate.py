"""
Evaluation: pricing accuracy, Greeks accuracy, and figures.

Produces three figures and a metrics summary:
  - training_loss.png   train vs validation MSE over epochs
  - price_accuracy.png  fitted price across a moneyness slice + error distribution
  - greeks.png          autograd Delta / Gamma / Vega vs analytical Greeks

All comparisons use the dimensionless convention K = 1, S = m, so the analytical
Greeks are evaluated at (S = m, K = 1, T, r, sigma).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt
import numpy as np

from . import black_scholes as bs
from .greeks import price_and_greeks
from .model import PricingNet

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 11,
    }
)

_BLUE = "#1f4e79"
_ORANGE = "#c55a11"


def pricing_metrics(model: PricingNet, X_test, y_test) -> dict:
    """RMSE, MAE, max error and R^2 of the fitted scaled price on a test set."""
    out = price_and_greeks(model, X_test)
    pred = out["price"]
    true = y_test.squeeze(-1)
    err = pred - true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "max_abs_err": float(np.max(np.abs(err))),
        "r2": 1.0 - ss_res / ss_tot,
        "n_test": int(true.shape[0]),
    }


def _moneyness_slice(T=0.5, r=0.03, sigma=0.20, n=200):
    m = np.linspace(0.70, 1.30, n).astype(np.float32)
    X = np.stack(
        [m, np.full_like(m, T), np.full_like(m, r), np.full_like(m, sigma)], axis=1
    )
    return m, X, dict(T=T, r=r, sigma=sigma)


def greeks_metrics(model: PricingNet) -> dict:
    """Mean absolute error of each autograd Greek against the analytical Greek."""
    m, X, p = _moneyness_slice()
    nn_out = price_and_greeks(model, X)
    ana = {
        "delta": bs.delta(m, 1.0, p["T"], p["r"], p["sigma"]),
        "gamma": bs.gamma(m, 1.0, p["T"], p["r"], p["sigma"]),
        "vega": bs.vega(m, 1.0, p["T"], p["r"], p["sigma"]),
    }
    return {g: float(np.mean(np.abs(nn_out[g] - ana[g]))) for g in ana}


def plot_training(history: dict, outdir: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    epochs = np.arange(1, len(history["train_mse"]) + 1)
    ax.plot(epochs, history["train_mse"], color=_BLUE, label="train")
    ax.plot(epochs, history["val_mse"], color=_ORANGE, label="validation")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE on scaled price  (log scale)")
    ax.set_title("Training and validation loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "training_loss.png")
    plt.close(fig)


def plot_price_accuracy(model: PricingNet, X_test, y_test, outdir: Path):
    m, X, p = _moneyness_slice()
    nn_price = price_and_greeks(model, X)["price"]
    ana_price = bs.call_price(m, 1.0, p["T"], p["r"], p["sigma"])

    out = price_and_greeks(model, X_test)
    err = out["price"] - y_test.squeeze(-1)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))

    a1.plot(m, ana_price, color=_BLUE, lw=2, label="Black-Scholes")
    a1.plot(m, nn_price, color=_ORANGE, ls="--", lw=2, label="neural network")
    a1.set_xlabel("moneyness  S/K")
    a1.set_ylabel("scaled call price  C/K")
    a1.set_title(f"Fitted price  (T={p['T']}, σ={p['sigma']}, r={p['r']})")
    a1.legend()

    a2.hist(err, bins=60, color=_BLUE, alpha=0.8)
    a2.set_xlabel("pricing error  (network − Black-Scholes)")
    a2.set_ylabel("count")
    a2.set_title(f"Out-of-sample error  (n={err.shape[0]:,})")

    fig.tight_layout()
    fig.savefig(outdir / "price_accuracy.png")
    plt.close(fig)


def plot_greeks(model: PricingNet, outdir: Path):
    m, X, p = _moneyness_slice()
    nn_out = price_and_greeks(model, X)
    ana = {
        "Delta": bs.delta(m, 1.0, p["T"], p["r"], p["sigma"]),
        "Gamma": bs.gamma(m, 1.0, p["T"], p["r"], p["sigma"]),
        "Vega": bs.vega(m, 1.0, p["T"], p["r"], p["sigma"]),
    }
    nn = {"Delta": nn_out["delta"], "Gamma": nn_out["gamma"], "Vega": nn_out["vega"]}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, name in zip(axes, ["Delta", "Gamma", "Vega"]):
        ax.plot(m, ana[name], color=_BLUE, lw=2, label="analytical")
        ax.plot(m, nn[name], color=_ORANGE, ls="--", lw=2, label="autograd")
        ax.set_xlabel("moneyness  S/K")
        ax.set_title(name)
        ax.legend()
    fig.suptitle("Greeks: closed form vs PyTorch autograd", y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / "greeks.png")
    plt.close(fig)


def run_full_evaluation(model, history, X_test, y_test, outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "pricing": pricing_metrics(model, X_test, y_test),
        "greeks_mae": greeks_metrics(model),
        "final_val_mse": history["val_mse"][-1],
    }
    plot_training(history, outdir)
    plot_price_accuracy(model, X_test, y_test, outdir)
    plot_greeks(model, outdir)
    with open(outdir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics
