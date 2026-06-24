"""
Synthetic data generation.

We work in a dimensionless parameterisation. Setting K = 1 without loss of
generality, the inputs are

    x = [ m, T, r, sigma ]      where m = S / K  (moneyness)

and the target is the scaled call price c = C / K. This reduces the input
dimension from five to four and makes the learned surface scale-free, which is
standard practice in learning-network option pricing.

Crucially, there is no external CSV or local file path here: the dataset is
generated from the closed-form pricer, so the project is fully reproducible on
any machine.
"""

from __future__ import annotations

import numpy as np

from .black_scholes import call_price

# Sampling ranges. Wide enough to cover deep OTM/ITM, short- and long-dated
# options, and low- to high-vol regimes.
RANGES = {
    "m": (0.60, 1.40),       # moneyness  S/K
    "T": (0.05, 2.00),       # years to expiry
    "r": (0.00, 0.08),       # risk-free rate
    "sigma": (0.05, 0.60),   # volatility
}

FEATURE_NAMES = ["m", "T", "r", "sigma"]


def sample_parameters(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n parameter sets uniformly from RANGES. Returns array (n, 4)."""
    cols = []
    for name in FEATURE_NAMES:
        lo, hi = RANGES[name]
        cols.append(rng.uniform(lo, hi, size=n))
    return np.stack(cols, axis=1).astype(np.float32)


def make_dataset(n: int, seed: int = 0):
    """
    Build a (features, target) dataset.

    features : (n, 4) array of [m, T, r, sigma]
    target   : (n, 1) array of scaled call prices C/K  (with K = 1)
    """
    rng = np.random.default_rng(seed)
    X = sample_parameters(n, rng)
    m, T, r, sigma = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    c = call_price(S=m, K=1.0, T=T, r=r, sigma=sigma).astype(np.float32)
    y = c.reshape(-1, 1)
    return X, y


def train_val_split(X, y, val_fraction: float = 0.15, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_val = int(n * val_fraction)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx])
