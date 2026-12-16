"""Problem definition: steady-state heat conduction in a square heat-spreader plate.

We model a thin plate (unit square, x, y in [0, 1]) with a chip sitting on it.
The chip is a Gaussian heat source centred at (xc, yc) with power P.
All four edges are held at ambient temperature (T = 0, i.e. temperature rise).

    -laplacian(T) = q(x, y)          inside the plate
                T = 0                on the boundary

    q(x, y) = P * exp(-((x - xc)^2 + (y - yc)^2) / (2 * SIGMA^2)) * SOURCE_SCALE

Everything is non-dimensional. The design parameters a thermal engineer would
sweep are (xc, yc, P): where the chip sits and how much power it draws.
"""

from __future__ import annotations

import numpy as np

SIGMA = 0.06
SOURCE_SCALE = 50.0

# Design space the surrogate is trained on.
XC_RANGE = (0.3, 0.7)
YC_RANGE = (0.3, 0.7)
P_RANGE = (0.5, 1.5)


def heat_source(x, y, xc, yc, p, lib=np):
    """Volumetric heat source q(x, y). Works with NumPy arrays or torch tensors."""
    r2 = (x - xc) ** 2 + (y - yc) ** 2
    return p * SOURCE_SCALE * lib.exp(-r2 / (2 * SIGMA**2))


def sample_params(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n design points (xc, yc, P) uniformly from the design space."""
    return np.column_stack(
        [
            rng.uniform(*XC_RANGE, n),
            rng.uniform(*YC_RANGE, n),
            rng.uniform(*P_RANGE, n),
        ]
    )
