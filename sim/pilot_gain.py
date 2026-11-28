"""Gain sweep before phase 2: choose the gain k (at the fixed horizon T = 40).

Baseline and offset laws, k in K_GRID, from |00> and from Phi- (xbar').
N = 200 per run, T = 40, dt = 1e-3, perfect observer. Prints P(F > 0.99),
mean F, and P(F < 0.01) at t = 5, 10, 20, 30, 40, and saves the time
series to <out>/pilot_gain.npz.

Run:
    python -m sim.pilot_gain --out results
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .closed_loop import simulate
from .coords import PHI_MINUS
from .laws import Baseline, Offset
from .params import Plant

K_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
LAWS = {"baseline": Baseline, "offset": Offset}
STARTS = {"00": np.array([1, 0, 0, 0], dtype=complex), "phi_minus": PHI_MINUS}
N, T, DT, REC = 200, 40.0, 1e-3, 100
SEED = 3001


def pure(psi, n):
    return np.repeat(np.outer(psi, psi.conj())[None], n, axis=0)


def one(job):
    law, k, start, seed = job
    res = simulate(pure(STARTS[start], N), LAWS[law](k), Plant(), T=T, dt=DT,
                   seed=seed, record_every=REC)
    return job, res.t, (res.F > 0.99).mean(1), res.F.mean(1), (res.F < 0.01).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    args = ap.parse_args()
    jobs = [(law, k, s, SEED + i) for i, (law, k, s) in enumerate(
        (law, k, s) for law in LAWS for k in K_GRID for s in STARTS)]
    with ProcessPoolExecutor(args.workers) as ex:
        out = list(ex.map(one, jobs))
    t = out[0][1]
    marks = [int(round(x / (DT * REC))) for x in (5, 10, 20, 30, 40)]
    print(f"N = {N}, dt = {DT}, M = 1, omega = 0.3, eta = 0.3, perfect observer")
    print(f"{'law':9s} {'k':>5s} {'start':10s} | P(F>0.99) at t=5,10,20,30,40 | mean F at t=40 | P(F<0.01) at t=40")
    for (law, k, s, _), _, p99, mF, p01 in out:
        print(f"{law:9s} {k:5.2f} {s:10s} | " + " ".join(f"{p99[m]:.3f}" for m in marks)
              + f" | {mF[-1]:.4f} | {p01[-1]:.3f}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(args.out) / "pilot_gain.npz", t=t,
             jobs=np.array([f"{a}|{b}|{c}|{d}" for a, b, c, d in (o[0] for o in out)]),
             p99=np.stack([o[2] for o in out]), meanF=np.stack([o[3] for o in out]),
             p01=np.stack([o[4] for o in out]))


if __name__ == "__main__":
    main()
