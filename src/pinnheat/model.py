"""Parametric physics-informed neural network T(x, y; xc, yc, P).

Two ways to enforce the boundary condition are supported, so their effect can
be measured:

* soft  - the network output is T directly; T = 0 on the edges is only
          encouraged by an extra boundary term in the loss.
* hard  - T = x(1-x)y(1-y) * N(x, y, xc, yc, P), so T is exactly 0 on every
          edge by construction and the loss only has to fit the PDE.
"""

from __future__ import annotations

import torch
from torch import nn

from .problem import P_RANGE, XC_RANGE, YC_RANGE


def _normalise(v: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return 2.0 * (v - lo) / (hi - lo) - 1.0


class HeatPINN(nn.Module):
    def __init__(self, width: int = 64, depth: int = 4, hard_bc: bool = True):
        super().__init__()
        self.hard_bc = hard_bc
        layers: list[nn.Module] = [nn.Linear(5, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, y, xc, yc, p):
        """All inputs are column tensors of shape (N, 1). Returns T of shape (N, 1)."""
        features = torch.cat(
            [
                2.0 * x - 1.0,
                2.0 * y - 1.0,
                _normalise(xc, *XC_RANGE),
                _normalise(yc, *YC_RANGE),
                _normalise(p, *P_RANGE),
            ],
            dim=1,
        )
        out = self.net(features)
        if self.hard_bc:
            # Distance-like factor is zero on all four edges.
            out = x * (1.0 - x) * y * (1.0 - y) * out
        # T scales linearly with P for this linear PDE, so multiply it in.
        return p * out
