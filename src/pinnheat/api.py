"""REST API that wraps the trained PINN surrogate.

    uvicorn pinnheat.api:app --port 8000

POST /predict  {"xc": 0.5, "yc": 0.45, "power": 1.2}
  -> peak temperature rise, hotspot location and inference time.
POST /compare  same body, also runs the finite-difference solver for a check.
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import fd_solver
from .evaluate import field_metrics, load_model, predict_grid
from .problem import P_RANGE, XC_RANGE, YC_RANGE

MODEL_PATH = Path(os.environ.get("PINN_MODEL", "results/hard_focused.pt"))
GRID = 101

app = FastAPI(title="PINN heat-spreader surrogate", version="1.0")


class Design(BaseModel):
    xc: float = Field(..., ge=XC_RANGE[0], le=XC_RANGE[1], description="chip centre x")
    yc: float = Field(..., ge=YC_RANGE[0], le=YC_RANGE[1], description="chip centre y")
    power: float = Field(..., ge=P_RANGE[0], le=P_RANGE[1], description="chip power")


@lru_cache(maxsize=1)
def _model():
    if not MODEL_PATH.exists():
        raise HTTPException(503, f"model file not found: {MODEL_PATH}")
    return load_model(MODEL_PATH)


def _summary(field: np.ndarray) -> dict:
    i, j = np.unravel_index(field.argmax(), field.shape)
    h = 1.0 / (GRID - 1)
    return {"peak_temperature_rise": float(field.max()), "hotspot": {"x": j * h, "y": i * h}}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": str(MODEL_PATH), "model_loaded": MODEL_PATH.exists()}


@app.post("/predict")
def predict(d: Design) -> dict:
    t0 = time.perf_counter()
    field = predict_grid(_model(), d.xc, d.yc, d.power, n=GRID)
    return {**_summary(field), "inference_ms": 1000 * (time.perf_counter() - t0)}


@app.post("/compare")
def compare(d: Design) -> dict:
    t0 = time.perf_counter()
    pred = predict_grid(_model(), d.xc, d.yc, d.power, n=GRID)
    t1 = time.perf_counter()
    ref = fd_solver.solve(d.xc, d.yc, d.power, n=GRID)
    t2 = time.perf_counter()
    return {
        "pinn": {**_summary(pred), "ms": 1000 * (t1 - t0)},
        "finite_difference": {**_summary(ref), "ms": 1000 * (t2 - t1)},
        "errors": field_metrics(pred, ref, GRID),
    }
