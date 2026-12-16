"""Compare trained PINNs against the finite-difference reference.

For a fixed set of held-out chip designs (never seen as a batch during training),
we report:

* relative L2 error of the whole temperature field
* error in the peak temperature rise (what a thermal engineer checks first)
* distance between predicted and reference hotspot locations
* time to evaluate many designs: FD solve vs one PINN forward pass

Usage:
    python -m pinnheat.evaluate --results results/ --designs 50
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import fd_solver
from .model import HeatPINN
from .problem import sample_params


def load_model(path: Path) -> HeatPINN:
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt["config"]
    from .train import CONFIGS

    model = HeatPINN(cfg["width"], cfg["depth"], hard_bc=CONFIGS[cfg["name"]]["hard_bc"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_grid(model: HeatPINN, xc: float, yc: float, p: float, n: int = 101) -> np.ndarray:
    X, Y = fd_solver.grid(n)
    pts = n * n
    col = lambda v: torch.full((pts, 1), float(v))  # noqa: E731
    x = torch.tensor(X.ravel(), dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(Y.ravel(), dtype=torch.float32).unsqueeze(1)
    t = model(x, y, col(xc), col(yc), col(p))
    return t.numpy().reshape(n, n)


def field_metrics(pred: np.ndarray, ref: np.ndarray, n: int) -> dict:
    rel_l2 = float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))
    peak_err = float(abs(pred.max() - ref.max()) / ref.max())
    h = 1.0 / (n - 1)
    ip = np.array(np.unravel_index(pred.argmax(), pred.shape)) * h
    ir = np.array(np.unravel_index(ref.argmax(), ref.shape)) * h
    return {"rel_l2": rel_l2, "peak_rel_err": peak_err, "hotspot_dist": float(np.linalg.norm(ip - ir))}


def evaluate(results: Path, designs: int, n: int = 101, seed: int = 123) -> dict:
    params = sample_params(designs, np.random.default_rng(seed))

    t0 = time.perf_counter()
    refs = [fd_solver.solve(*row, n=n) for row in params]
    fd_seconds = time.perf_counter() - t0

    report = {"designs": designs, "grid": n, "fd_seconds_total": fd_seconds, "models": {}}
    for ckpt in sorted(results.glob("*.pt")):
        model = load_model(ckpt)
        t0 = time.perf_counter()
        preds = [predict_grid(model, *row, n=n) for row in params]
        pinn_seconds = time.perf_counter() - t0
        rows = [field_metrics(pr, rf, n) for pr, rf in zip(preds, refs)]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg["peak_rel_err_max"] = float(np.max([r["peak_rel_err"] for r in rows]))
        agg["pinn_seconds_total"] = pinn_seconds
        agg["speedup_vs_fd"] = fd_seconds / pinn_seconds
        report["models"][ckpt.stem] = agg
        print(f"{ckpt.stem:14s} relL2 {agg['rel_l2']:.4f}  peak err {agg['peak_rel_err']:.4f}  "
              f"hotspot {agg['hotspot_dist']:.4f}  speedup x{agg['speedup_vs_fd']:.1f}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--designs", type=int, default=50)
    args = ap.parse_args()
    report = evaluate(args.results, args.designs)
    (args.results / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
