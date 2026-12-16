"""Reference solver: second-order finite differences on a uniform grid.

This is the "traditional" numerical method the PINN is compared against.
It is accurate but has to solve a fresh sparse linear system for every design.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .problem import heat_source

_LAPLACIAN_CACHE: dict[int, sp.csc_matrix] = {}


def _laplacian(n: int) -> sp.csc_matrix:
    """Negative 2D Laplacian on the (n-2)^2 interior nodes of an n x n grid."""
    if n not in _LAPLACIAN_CACHE:
        m = n - 2
        h = 1.0 / (n - 1)
        main = 2.0 * np.ones(m)
        off = -1.0 * np.ones(m - 1)
        t = sp.diags([off, main, off], [-1, 0, 1], format="csc")
        eye = sp.identity(m, format="csc")
        _LAPLACIAN_CACHE[n] = ((sp.kron(eye, t) + sp.kron(t, eye)) / h**2).tocsc()
    return _LAPLACIAN_CACHE[n]


def grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return meshgrid arrays X, Y of shape (n, n) covering the unit square."""
    xs = np.linspace(0.0, 1.0, n)
    return np.meshgrid(xs, xs, indexing="xy")


def solve(xc: float, yc: float, p: float, n: int = 101, source=None) -> np.ndarray:
    """Solve -laplacian(T) = q with T = 0 on the boundary.

    Returns the temperature field on the full n x n grid (boundary included).
    `source` lets tests pass a custom q(X, Y) with a known analytic answer.
    """
    X, Y = grid(n)
    q = source(X, Y) if source is not None else heat_source(X, Y, xc, yc, p)
    a = _laplacian(n)
    rhs = q[1:-1, 1:-1].ravel()
    interior = spla.spsolve(a, rhs).reshape(n - 2, n - 2)
    T = np.zeros((n, n))
    T[1:-1, 1:-1] = interior
    return T
