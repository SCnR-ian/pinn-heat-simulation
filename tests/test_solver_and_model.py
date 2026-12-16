import numpy as np
import torch

from pinnheat import fd_solver
from pinnheat.model import HeatPINN
from pinnheat.train import TrainConfig, train


def test_fd_solver_matches_analytic_solution():
    # -lap(T) = 2 pi^2 sin(pi x) sin(pi y)  has  T = sin(pi x) sin(pi y)
    n = 101
    X, Y = fd_solver.grid(n)
    exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
    T = fd_solver.solve(0.5, 0.5, 1.0, n=n, source=lambda x, y: 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y))
    assert np.abs(T - exact).max() < 1e-3


def test_fd_solution_is_linear_in_power():
    a = fd_solver.solve(0.4, 0.6, 0.5, n=51)
    b = fd_solver.solve(0.4, 0.6, 1.0, n=51)
    assert np.allclose(2 * a, b)


def test_hard_bc_model_is_zero_on_boundary():
    m = HeatPINN(hard_bc=True)
    t = torch.linspace(0, 1, 11)
    z, o = torch.zeros_like(t), torch.ones_like(t)
    xc, yc, p = torch.full_like(t, 0.5), torch.full_like(t, 0.5), torch.ones_like(t)
    for x, y in [(z, t), (o, t), (t, z), (t, o)]:
        out = m(x[:, None], y[:, None], xc[:, None], yc[:, None], p[:, None])
        assert out.abs().max().item() < 1e-6


def test_short_training_reduces_loss():
    _, info = train(TrainConfig(name="hard_focused", steps=60, batch=256, seed=0), log_every=30)
    hist = info["history"]
    assert hist[-1]["loss"] < hist[0]["loss"]
