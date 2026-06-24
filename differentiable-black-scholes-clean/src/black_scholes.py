"""
Closed-form Black-Scholes pricing and Greeks.

This module is the ground truth. The neural network in `model.py` is trained to
reproduce `call_price` below, and the autograd Greeks in `greeks.py` are checked
against the analytical Greeks defined here.

Conventions
-----------
All quantities are for a European call on a non-dividend-paying asset.
Vega and Theta are reported per unit of their argument (i.e. per 1.00 of vol and
per 1.00 year), not per 1% / per calendar day, so that they line up directly with
the partial derivatives the network produces.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma):
    S, K, T, r, sigma = map(np.asarray, (S, K, T, r, sigma))
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    return d1, d2


def call_price(S, K, T, r, sigma):
    """European call price under Black-Scholes."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def delta(S, K, T, r, sigma):
    """dC/dS."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1)


def gamma(S, K, T, r, sigma):
    """d2C/dS2."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma):
    """dC/dsigma (per unit of volatility)."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T)


def theta(S, K, T, r, sigma):
    """dC/dT-style time decay (per unit year, sign as -dC/d(time-to-expiry))."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    term1 = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    term2 = -r * K * np.exp(-r * T) * norm.cdf(d2)
    return term1 + term2


def rho(S, K, T, r, sigma):
    """dC/dr (per unit rate)."""
    _, d2 = _d1_d2(S, K, T, r, sigma)
    return K * T * np.exp(-r * T) * norm.cdf(d2)
