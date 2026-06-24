"""
The pricing network.

A small multilayer perceptron mapping [m, T, r, sigma] -> scaled price C/K.

Design note on the activation function
--------------------------------------
We use Softplus rather than ReLU. This is deliberate and matters for the Greeks.
Gamma is a *second* derivative of price with respect to spot. ReLU is piecewise
linear, so its second derivative is zero almost everywhere and its autograd Gamma
would collapse to ~0. Softplus is smooth and infinitely differentiable, so the
network produces a clean, continuous Gamma surface that can be compared to the
analytical one. This is the single most important architectural choice in the
project.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PricingNet(nn.Module):
    def __init__(self, in_features: int = 4, hidden: int = 128, depth: int = 4):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for _ in range(depth):
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.Softplus(beta=1.0))
            prev = hidden
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
