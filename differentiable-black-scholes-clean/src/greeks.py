"""
Greeks by automatic differentiation.

Once the network has learned the scaled price c(m, T, r, sigma) = C/K, the Greeks
are simply partial derivatives of that learned function. PyTorch gives them to us
directly via autograd, the same mechanism that produces parameter gradients during
training.

In the dimensionless setting (K = 1, so S = m and C = c):

    Delta = dC/dS      = dc/dm            (first-order, w.r.t. moneyness)
    Vega  = dC/dsigma  = dc/dsigma        (first-order, w.r.t. vol)
    Gamma = d2C/dS2    = d2c/dm2          (second-order, w.r.t. moneyness)

Gamma requires differentiating through a derivative, so the first backward pass is
built with create_graph=True. This only works because the network uses a smooth
activation (see model.py).
"""

from __future__ import annotations

import numpy as np
import torch

from .model import PricingNet

# Column order matches data.FEATURE_NAMES = [m, T, r, sigma]
_M, _SIGMA = 0, 3


@torch.enable_grad()
def price_and_greeks(model: PricingNet, X: np.ndarray) -> dict[str, np.ndarray]:
    """
    Return the network price and its autograd Greeks for inputs X (shape (n, 4)).

    Output dict keys: 'price', 'delta', 'gamma', 'vega' (each shape (n,)).
    """
    model.eval()
    x = torch.tensor(X, dtype=torch.float32, requires_grad=True)

    price = model(x)                                  # (n, 1)

    # First-order partials of the summed output. Because each output row depends
    # only on its own input row, the gradient of the sum recovers per-sample
    # partials in one pass.
    grad1 = torch.autograd.grad(
        price.sum(), x, create_graph=True, retain_graph=True
    )[0]                                              # (n, 4)

    delta = grad1[:, _M]
    vega = grad1[:, _SIGMA]

    # Second-order partial w.r.t. moneyness -> Gamma.
    grad2 = torch.autograd.grad(grad1[:, _M].sum(), x, retain_graph=False)[0]
    gamma = grad2[:, _M]

    return {
        "price": price.detach().squeeze(-1).numpy(),
        "delta": delta.detach().numpy(),
        "gamma": gamma.detach().numpy(),
        "vega": vega.detach().numpy(),
    }
