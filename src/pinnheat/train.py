"""Train the parametric PINN.

Three configurations are compared in the README:

    soft_uniform   soft boundary loss, collocation points sampled uniformly
    hard_uniform   hard boundary constraint, uniform sampling
    hard_focused   hard boundary constraint, half of the points sampled
                   around the chip (where the temperature curves most sharply)

Usage:
    python -m pinnheat.train --config hard_focused --steps 4000 --out results/
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .model import HeatPINN
from .problem import P_RANGE, SIGMA, XC_RANGE, YC_RANGE, heat_source

CONFIGS = {
    "soft_uniform": {"hard_bc": False, "focused": False},
    "hard_uniform": {"hard_bc": True, "focused": False},
    "hard_focused": {"hard_bc": True, "focused": True},
}


@dataclass
class TrainConfig:
    name: str = "hard_focused"
    steps: int = 4000
    batch: int = 2048
    lr: float = 2e-3
    width: int = 64
    depth: int = 4
    seed: int = 0


def _uniform(n, lo, hi, gen):
    return lo + (hi - lo) * torch.rand(n, 1, generator=gen)


def sample_batch(n: int, focused: bool, gen: torch.Generator):
    """Collocation points (x, y) plus a random design (xc, yc, P) for each point."""
    xc = _uniform(n, *XC_RANGE, gen)
    yc = _uniform(n, *YC_RANGE, gen)
    p = _uniform(n, *P_RANGE, gen)
    x = torch.rand(n, 1, generator=gen)
    y = torch.rand(n, 1, generator=gen)
    if focused:
        # Put half of the points within a few SIGMA of that point's chip.
        k = n // 2
        x[:k] = (xc[:k] + 2.5 * SIGMA * torch.randn(k, 1, generator=gen)).clamp(0.0, 1.0)
        y[:k] = (yc[:k] + 2.5 * SIGMA * torch.randn(k, 1, generator=gen)).clamp(0.0, 1.0)
    return x, y, xc, yc, p


def pde_residual(model: HeatPINN, x, y, xc, yc, p):
    """Residual of -laplacian(T) - q, scaled so its typical size is O(1)."""
    x = x.requires_grad_(True)
    y = y.requires_grad_(True)
    t = model(x, y, xc, yc, p)
    ones = torch.ones_like(t)
    tx, ty = torch.autograd.grad(t, (x, y), ones, create_graph=True)
    txx = torch.autograd.grad(tx, x, torch.ones_like(tx), create_graph=True)[0]
    tyy = torch.autograd.grad(ty, y, torch.ones_like(ty), create_graph=True)[0]
    q = heat_source(x, y, xc, yc, p, lib=torch)
    scale = p * 50.0  # SOURCE_SCALE, keeps the loss O(1) across powers
    return (-(txx + tyy) - q) / scale


def boundary_points(n: int, gen: torch.Generator):
    s = torch.rand(n, 1, generator=gen)
    side = torch.randint(0, 4, (n, 1), generator=gen)
    x = torch.where(side == 0, torch.zeros_like(s), torch.where(side == 1, torch.ones_like(s), s))
    y = torch.where(side == 2, torch.zeros_like(s), torch.where(side == 3, torch.ones_like(s), s))
    xc = _uniform(n, *XC_RANGE, gen)
    yc = _uniform(n, *YC_RANGE, gen)
    p = _uniform(n, *P_RANGE, gen)
    return x, y, xc, yc, p


def train(cfg: TrainConfig, log_every: int = 500) -> tuple[HeatPINN, dict]:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    opts = CONFIGS[cfg.name]
    model = HeatPINN(cfg.width, cfg.depth, hard_bc=opts["hard_bc"])
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg.steps)
    history = []
    start = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        x, y, xc, yc, p = sample_batch(cfg.batch, opts["focused"], gen)
        loss = pde_residual(model, x, y, xc, yc, p).pow(2).mean()
        if not opts["hard_bc"]:
            bx, by, bxc, byc, bp = boundary_points(cfg.batch // 4, gen)
            # Boundary term, scaled by a typical temperature rise so it is comparable.
            loss = loss + 100.0 * model(bx, by, bxc, byc, bp).pow(2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        sched.step()
        if step % log_every == 0 or step == cfg.steps:
            history.append({"step": step, "loss": float(loss)})
            print(f"[{cfg.name}] step {step:5d}  loss {float(loss):.5f}", flush=True)
    info = {"config": asdict(cfg), "train_seconds": time.perf_counter() - start, "history": history}
    return model, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), default="hard_focused")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    cfg = TrainConfig(name=args.config, steps=args.steps, batch=args.batch, seed=args.seed)
    model, info = train(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg)}, args.out / f"{cfg.name}.pt")
    (args.out / f"{cfg.name}_train.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
