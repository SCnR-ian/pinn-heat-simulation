"""API checks with a tiny freshly trained model (no stored weights needed)."""

import importlib

import torch
from fastapi.testclient import TestClient

from pinnheat.train import TrainConfig, train


def _client(tmp_path, monkeypatch):
    model, _ = train(TrainConfig(name="hard_focused", steps=20, batch=128, seed=0), log_every=10)
    path = tmp_path / "tiny.pt"
    torch.save({"state_dict": model.state_dict(), "config": {"name": "hard_focused", "width": 64, "depth": 4}}, path)
    monkeypatch.setenv("PINN_MODEL", str(path))
    import pinnheat.api as api
    importlib.reload(api)
    return TestClient(api.app)


def test_predict_and_compare(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    assert c.get("/health").json()["model_loaded"]
    r = c.post("/predict", json={"xc": 0.5, "yc": 0.5, "power": 1.0})
    assert r.status_code == 200 and "peak_temperature_rise" in r.json()
    r = c.post("/compare", json={"xc": 0.4, "yc": 0.6, "power": 1.2})
    body = r.json()
    assert r.status_code == 200 and {"pinn", "finite_difference", "errors"} <= body.keys()


def test_rejects_out_of_range_design(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    assert c.post("/predict", json={"xc": 0.95, "yc": 0.5, "power": 1.0}).status_code == 422
