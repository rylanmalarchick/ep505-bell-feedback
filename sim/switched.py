"""Switched law of the C2 proof against the offset law and the earlier switch.

Laws (perfect observer, Phase 2 plant, dt = 1e-3):
  offset     sim.laws.Offset(k)
  hyst_old   sim.laws.Hysteresis(k, u_c = (1, 1, 1, 0), 0.05, 0.10)  (Phase 6H)
  hyst_newuc sim.laws.Hysteresis(k, u_c = (1, 0, 0, 2), 0.05, 0.10)  (new u_c, full feedback)
  switched   sim.laws.Switched(k, gamma = 0.10)  (the proof law: feedback on e only)

Starts:
  phi_minus  Phi- exactly (F = 0, on the invariant face)
  psi_plus   Psi+ exactly (F = 0, closed-loop equilibrium of the offset law)
  eps1e-4    (1 - eps) Phi- + eps I / 4, eps = 1e-4 (start of Table XIV)
  ket00      |00> (F = 1/2)
  trapB      (1 - delta) Phi+ + delta Psi+, delta = 0.1 (in the invariant set B, F = 0.9)

For each (law, start, k): P(F > 0.99) at T with a 95% Wilson interval,
P(F < 0.01) at T, median first record time with F > 0.99 (inf if never),
and for the switched law the mean and max switch count.
Writes <out>/<name>.npz (default name: switched).

    python -m sim.switched --out results

Tail run (only the switched law, longer T):
    python -m sim.switched --laws switched --T 400 --name switched_tail --out results
"""
import argparse
import itertools
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .closed_loop import simulate
from .coords import I4, PHI_MINUS, PHI_PLUS, PSI_PLUS
from .laws import Hysteresis, Offset, Switched
from .params import Plant
from .phase2 import wilson

DT, REC = 1e-3, 50
GAMMA = 0.10
LAWS = ("offset", "hyst_old", "hyst_newuc", "switched")
STARTS = ("phi_minus", "psi_plus", "eps1e-4", "ket00", "trapB")
K_GRID = (0.25, 2.0)
SEED = 23001


def make_law(name, k):
    if name == "offset":
        return Offset(k)
    if name == "hyst_old":
        return Hysteresis(k, (1.0, 1.0, 1.0, 0.0), GAMMA / 2, GAMMA)
    if name == "hyst_newuc":
        return Hysteresis(k, (1.0, 0.0, 0.0, 2.0), GAMMA / 2, GAMMA)
    if name == "switched":
        return Switched(k, GAMMA)
    raise ValueError(name)


def make_rho0(name):
    proj = lambda v: np.outer(v, v.conj())
    if name == "phi_minus":
        return proj(PHI_MINUS)
    if name == "psi_plus":
        return proj(PSI_PLUS)
    if name == "eps1e-4":
        return (1 - 1e-4) * proj(PHI_MINUS) + 1e-4 * I4 / 4
    if name == "ket00":
        return proj(np.array([1, 0, 0, 0], dtype=complex))
    if name == "trapB":
        return 0.9 * proj(PHI_PLUS) + 0.1 * proj(PSI_PLUS)
    raise ValueError(name)


def job(args):
    law_name, start, k, seed, T, N = args
    law = make_law(law_name, k)
    res = simulate(np.repeat(make_rho0(start)[None], N, axis=0), law, Plant(), T=T, dt=DT,
                   seed=seed, record_every=REC)
    hit = res.F > 0.99
    t99 = np.where(hit.any(axis=0), res.t[hit.argmax(axis=0)], np.inf)
    n_sw = law.n_switch.copy() if isinstance(law, Switched) else np.full(N, -1)
    return res.F[-1], t99, n_sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--T", type=float, default=80.0)
    ap.add_argument("--N", type=int, default=500)
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    ap.add_argument("--laws", nargs="+", default=list(LAWS), choices=LAWS)
    ap.add_argument("--name", default="switched", help="output file stem")
    args = ap.parse_args()
    laws = tuple(args.laws)
    grid = list(itertools.product(laws, STARTS, K_GRID))
    jobs = [(law, st, k, SEED + i, args.T, args.N) for i, (law, st, k) in enumerate(grid)]
    with ProcessPoolExecutor(args.workers) as ex:
        outs = list(ex.map(job, jobs))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    N = args.N
    print(f"commit {sha}  switched-law study, T = {args.T}, N = {N}, dt = {DT}, gamma = {GAMMA}")
    print(" law        | start     |  k   | P(F>0.99) at T [95% CI] | P(F<0.01) | median t99 | switches mean/max")
    for (law, st, k, _, _, _), (F_final, t99, n_sw) in zip(jobs, outs):
        k99 = int((F_final > 0.99).sum())
        lo, hi = wilson(k99, N)
        sw = f"{n_sw.mean():.2f}/{n_sw.max()}" if n_sw[0] >= 0 else "n/a"
        print(f" {law:10s} | {st:9s} | {k:4.2f} | {k99 / N:.3f} [{lo:.3f}, {hi:.3f}]   | "
              f"{np.mean(F_final < 0.01):.3f}     | {np.median(t99):10.2f} | {sw}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shape = (len(laws), len(STARTS), len(K_GRID), N)
    np.savez(out / f"{args.name}.npz", laws=np.array(laws), starts=np.array(STARTS),
             k=np.array(K_GRID), gamma=GAMMA,
             F_final=np.stack([o[0] for o in outs]).reshape(shape),
             t99=np.stack([o[1] for o in outs]).reshape(shape),
             n_switch=np.stack([o[2] for o in outs]).reshape(shape),
             T=args.T, N=N, DT=DT, SEED=SEED, commit=sha)
    print(f"wrote {out / (args.name + '.npz')}")


if __name__ == "__main__":
    main()
