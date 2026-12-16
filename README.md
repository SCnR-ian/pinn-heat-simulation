# PINN heat-spreader surrogate

A physics-informed neural network (PINN) that predicts the steady temperature field of a heat spreader for **any chip position and power in one forward pass**, checked against a finite-difference solver on 50 unseen designs.

![PINN vs finite difference](docs/comparison.png)

## Why I built this

Thermal layout for servers and electronics is an iterate-and-simulate loop: move the chip, change its power, re-run the solver, look at the hotspot. Each solve is cheap on its own, but a design sweep or an optimiser calls it thousands of times. A PINN learns the physics (the heat equation) directly, without needing a dataset of simulations, and one trained network then answers every design in the range.

I wanted to find out, with real numbers:

1. How accurate a PINN can be against a trusted numerical solver.
2. Which training choices actually matter.
3. Whether it is faster than the solver.

## The problem

Steady heat conduction on a unit square plate with its edges held at ambient temperature:

```
-∇²T(x, y) = q(x, y; xc, yc, P)        T = 0 on the edges
q = 50 · P · exp(-((x-xc)² + (y-yc)²) / (2 · 0.06²))      (a chip as a Gaussian heat source)
```

**Design inputs:** chip centre `xc, yc ∈ [0.3, 0.7]` and power `P ∈ [0.5, 1.5]`.

**Network inputs:** the network takes `(x, y, xc, yc, P)` and outputs `T`. It is trained only on the PDE residual, so no simulation data is used.

**Reference:** a 2nd-order finite-difference solver on a 101×101 grid with a sparse direct solve (`fd_solver.py`). It is unit-tested against an analytic solution, with maximum error below 1e-3 (the test's tolerance).

## What I used

- PyTorch (autograd for the Laplacian), NumPy and SciPy (sparse solver).
- FastAPI service.
- Docker and GitHub Actions CI.

## What improved: three training setups, same network and budget

All three use a 4×64 Tanh MLP, 6,000 Adam steps, a cosine learning rate and batches of 2,048 collocation points, on CPU. Each was evaluated on the same 50 random unseen designs.

| Setup | Mean relative L2 error | Mean peak-temperature error | Worst peak error (50 designs) | Hotspot location error |
|---|---|---|---|---|
| Soft boundary (penalty loss) | 98.5% | 99.1% | 99.8% | 0.134 |
| Hard boundary (`x(1-x)y(1-y)` factor) | **0.40%** | 0.21% | 0.73% | 0.0004 |
| Hard boundary + focused sampling near the chip | 0.45% | **0.16%** | **0.67%** | 0.0004 |

What the numbers show:

- **The boundary treatment decides everything.** With a penalty loss for the boundary, the network collapsed to the trivial solution T ≈ 0. That satisfies the heavily weighted boundary term, and the training loss still looked small (0.011). Building the boundary condition into the network's output removes that failure: the error drops from 98.5% to 0.4%.
  - Lesson: a low PINN loss is not evidence of a correct answer. Always check against a reference solver.
- **Focused sampling** puts half the training points within 2.5σ of the chip. It cut the mean peak-temperature error from 0.21% to 0.16%, and the worst case from 0.73% to 0.67%. Peak temperature is the number a thermal engineer acts on.
  - The trade-off is a slightly higher whole-field error (0.40% to 0.45%), because fewer points cover the far field.
  - The API uses this model.
- **Linearity is built in:** the output is multiplied by `P`, because the equation is linear in the source.

**Speed (2-core CPU, no GPU, 101×101 grid):**
- The PINN evaluates a full temperature field in about 3.6 ms, against about 25 ms for the sparse solver. That is **about 7× faster per design**; the measured speedup was 6.8–7.9× across runs.
- The bigger practical gain is that one trained model covers the whole design range with no re-meshing or re-solving.

All numbers come from `results/metrics.json`, written by `python -m pinnheat.evaluate`.

## Run it

```bash
pip install -r requirements.txt
export PYTHONPATH=src

python -m pinnheat.train --config hard_focused --steps 6000 --out results   # a few minutes on CPU
python -m pinnheat.evaluate --results results --designs 50                  # writes results/metrics.json
uvicorn pinnheat.api:app --port 8000
```

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"xc":0.6,"yc":0.4,"power":1.2}'
# -> peak temperature rise, hotspot (x, y), inference time

curl -X POST localhost:8000/compare -H 'Content-Type: application/json' -d '{"xc":0.6,"yc":0.4,"power":1.2}'
# -> PINN and finite-difference answers side by side, with error metrics
```

Out-of-range designs are rejected with HTTP 422. The model was not trained there, so it should not guess.

Docker:

```bash
docker build -t pinn-heat . && docker run -p 8000:8000 pinn-heat
```

## Tests and CI

- `pytest` covers four things:
  - The finite-difference solver against an analytic solution, and its linearity in power.
  - That the hard-boundary network is exactly zero on the edges.
  - That a short training run lowers the loss.
  - The API, including rejection of invalid input.
- GitHub Actions runs the tests and checks that the committed model still matches the solver (relative L2 below 2% on 10 designs). It then builds the Docker image and queries the running container.

## Limitations and next steps

- This is a 2-D, single-material, steady-state problem with a Gaussian chip, chosen so the reference solver is exact enough to trust. Real heat spreaders need 3-D geometry, convection boundary conditions and several heat sources.
- The parameter range is fixed at training time. Designs outside it need retraining or a wider range.
- Next steps:
  - Neumann/Robin (convective) boundaries.
  - Multiple chips.
  - A coarse-grid solver as a cheaper reference.
  - Using the surrogate inside an optimiser that places the chip to minimise peak temperature.

## Layout

```
src/pinnheat/problem.py     PDE, heat source, design ranges
src/pinnheat/fd_solver.py   finite-difference reference solver
src/pinnheat/model.py       PINN (hard or soft boundary)
src/pinnheat/train.py       three training setups
src/pinnheat/evaluate.py    PINN vs solver on unseen designs
src/pinnheat/api.py         FastAPI service
results/                    trained weights and metrics
```
