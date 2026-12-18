"""Vega sweeps V1 to V6: denser grids and larger N for the simulated claims.

A sweep is a list of cells. A cell is split into chunks of at most CHUNK
runs, and one chunk is one work item: one call of closed_loop.simulate.
Chunk j of cell i uses the seed BASE[sweep] + 1000 i + j, so a rerun gives
the same numbers. Each item writes <out>/items/<sweep>/<i>_<j>.npz when it
ends, and a restart skips the items already written, so a walltime kill
loses only the items in flight. --merge collects the items into
<out>/<sweep>.npz.

V1  hold limit vs gain. Offset law, perfect observer, command held over Ts,
    from |00>, T = 40. 12 gains k (0.25 to 8, log spaced). Ts on 30 points
    from 0.5 to 2 times Ts* = 1/(8k), rounded to whole steps dt, plus the
    reference Ts = dt. N = 1000.
V2  delay limit vs gain. Same gains, Ts = dt, delay tau on 30 points from
    0.25 to 2.5 times 0.1/k (rounded to dt), two loops: "perfect" (the law
    sees the delayed plant) and "filter" (the filter gets the undelayed
    command). N = 1000.
V3  margin grid. Offset law, k = 2, filter from the exact start, from |00>,
    T = 40, quantizer full scale 4. Ts 16 x tau 16 x w 8. N = 1000.
V4  escape next to {F = 0}. Offset law, perfect observer, T = 200, k on 16
    points from 0.15 to 0.30, three starts: Phi-, (1 - eps) Phi- + eps I/4
    with eps = 1e-4, and sqrt(1 - d) Phi- + sqrt(d) Phi+ with d = 1e-6.
    N = 2000. Records the first time with F > 0.5.
V5  robustness, T = 80, k = 2, filter from the exact start, Ts = dt, the
    21 Phase 2 starts other than Phi-, offset law and two-channel law.
    Axes, one at a time from the defaults (M = 1, omega = 0.3, eta = 0.3):
    eta in plant and filter; unmeasured dephasing in the plant only; wrong
    M in the filter; wrong omega in the filter. N = 500.
V6  two-channel law statistics. gamma = 0.1, k in (0.25, 2), perfect
    observer, T = 160, 100 Haar-random pure starts plus six fixed starts.
    N = 5000. Records the first time with F > 0.99 and the mode changes.

    python -m sim.vega_sweeps --sweep v1 --out results/vega --workers 190
    python -m sim.vega_sweeps --sweep v1 --out results/vega --pilot
    python -m sim.vega_sweeps --sweep v1 --out results/vega --merge
"""
import argparse
import itertools
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .closed_loop import Hooks, simulate
from .coords import I4, PHI_MINUS, PHI_PLUS, PSI_MINUS, PSI_PLUS
from .laws import Offset, Switched
from .params import Plant
from .phase2 import initial_states, wilson

DT = 1e-3
CHUNK = 250
BASE = {"v1": 10**8, "v2": 2 * 10**8, "v3": 3 * 10**8, "v4": 4 * 10**8,
        "v5": 5 * 10**8, "v6": 6 * 10**8}

K12 = tuple(float(k) for k in np.geomspace(0.25, 8.0, 12))
V3_TS = (0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.055, 0.06, 0.062, 0.063, 0.065,
         0.07, 0.08, 0.09, 0.1)
V3_TAU = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
V3_W = (3, 4, 5, 6, 8, 10, 12, 16)
V4_K = tuple(float(k) for k in np.linspace(0.15, 0.30, 16))
V4_STARTS = ("phi_minus", "eps1e-4", "coh1e-6")
V5_AXES = (("eta", (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)),
           ("deph", (0.0, 0.01, 0.02, 0.05, 0.1)),
           ("M_obs", (0.5, 0.75, 0.9, 1.1, 1.25, 1.5)),
           ("omega_obs", (0.0, 0.15, 0.25, 0.35, 0.45, 0.6)))
V5_LAWS = ("offset", "switched")
V6_FIXED = ("phi_minus", "psi_minus", "psi_plus", "eps1e-4", "ket00", "trapB")
V6_HAAR, V6_SEED_STATES = 100, 61001
V6_K = (0.25, 2.0)
GAMMA = 0.1


def steps(x):
    return round(x / DT) * DT


def grid_points(lo, hi, n, scale):
    """n points from lo * scale to hi * scale, rounded to whole steps, unique, > 0."""
    pts = sorted({steps(v) for v in np.linspace(lo, hi, n) * scale})
    return tuple(p for p in pts if p >= DT)


def proj(v):
    return np.outer(v, v.conj())


def named_start(name):
    if name == "phi_minus":
        return proj(PHI_MINUS)
    if name == "psi_minus":
        return proj(PSI_MINUS)
    if name == "psi_plus":
        return proj(PSI_PLUS)
    if name == "eps1e-4":
        return (1 - 1e-4) * proj(PHI_MINUS) + 1e-4 * I4 / 4
    if name == "coh1e-6":
        return proj(np.sqrt(1 - 1e-6) * PHI_MINUS + np.sqrt(1e-6) * PHI_PLUS)
    if name == "ket00":
        return proj(np.array([1, 0, 0, 0], dtype=complex))
    if name == "trapB":
        return 0.9 * proj(PHI_PLUS) + 0.1 * proj(PSI_PLUS)
    raise ValueError(name)


def v5_starts():
    return [(n, r) for n, r in initial_states().items() if n != "phi_minus"]


def v6_starts():
    out = [(n, named_start(n)) for n in V6_FIXED]
    rng = np.random.default_rng(V6_SEED_STATES)
    for i in range(V6_HAAR):
        psi = rng.normal(size=4) + 1j * rng.normal(size=4)
        out.append((f"haar_{i}", proj(psi / np.linalg.norm(psi))))
    return out


def cells(sweep):
    """List of (cell parameters dict, N). The list order fixes the cell index."""
    out = []
    if sweep == "v1":
        for k in K12:
            for Ts in (DT,) + grid_points(0.5, 2.0, 30, 1 / (8 * k)):
                out.append((dict(k=k, Ts=Ts), 1000))
    elif sweep == "v2":
        for k in K12:
            for loop in ("perfect", "filter"):
                for tau in grid_points(0.25, 2.5, 30, 0.1 / k):
                    out.append((dict(k=k, loop=loop, tau=tau), 1000))
    elif sweep == "v3":
        for Ts, tau, w in itertools.product(V3_TS, V3_TAU, V3_W):
            out.append((dict(Ts=Ts, tau=tau, w=w), 1000))
    elif sweep == "v4":
        for k, st in itertools.product(V4_K, V4_STARTS):
            out.append((dict(k=k, start=st), 2000))
    elif sweep == "v5":
        names = [n for n, _ in v5_starts()]
        for law in V5_LAWS:
            for axis, vals in V5_AXES:
                for val in vals:
                    for st in names:
                        out.append((dict(law=law, axis=axis, val=val, start=st), 500))
    elif sweep == "v6":
        names = [n for n, _ in v6_starts()]
        for k, st in itertools.product(V6_K, names):
            out.append((dict(k=k, start=st), 5000))
    else:
        raise ValueError(sweep)
    return out


def items(sweep, pilot=False):
    """Work items (sweep, cell index, chunk index, params, n, seed).

    pilot: only the first and the last cell, N = 50.
    """
    cs = cells(sweep)
    idx = (0, len(cs) - 1) if pilot else range(len(cs))
    out = []
    for i in idx:
        p, N = cs[i]
        N = 50 if pilot else N
        for j in range(-(-N // CHUNK)):
            out.append((sweep, i, j, p, min(CHUNK, N - j * CHUNK), BASE[sweep] + 1000 * i + j))
    return out


def batch(rho, n):
    return np.repeat(rho[None], n, axis=0)


def first_time(F, t, level):
    hit = F > level
    return np.where(hit.any(axis=0), t[hit.argmax(axis=0)], np.inf)


def run_item(item):
    """One chunk. Returns a dict of arrays, all with leading length n."""
    sweep, _, _, p, n, seed = item
    rho00 = batch(named_start("ket00"), n)
    if sweep == "v1":
        res = simulate(rho00, Offset(p["k"]), Plant(), T=40.0, dt=DT, seed=seed,
                       hooks=Hooks(Ts=p["Ts"]), record_every=40000)
        return dict(F=res.F[-1])
    if sweep == "v2":
        res = simulate(rho00, Offset(p["k"]), Plant(), T=40.0, dt=DT, seed=seed,
                       rho_hat0=None if p["loop"] == "perfect" else rho00.copy(),
                       hooks=Hooks(tau=p["tau"]), record_every=40000)
        return dict(F=res.F[-1])
    if sweep == "v3":
        res = simulate(rho00, Offset(2.0), Plant(), T=40.0, dt=DT, seed=seed, rho_hat0=rho00.copy(),
                       hooks=Hooks(Ts=p["Ts"], tau=p["tau"], w=p["w"], umax=4.0),
                       record_every=40000)
        return dict(F=res.F[-1])
    if sweep == "v4":
        res = simulate(batch(named_start(p["start"]), n), Offset(p["k"]), Plant(), T=200.0, dt=DT,
                       seed=seed, record_every=100)
        return dict(F=res.F[-1], t50=first_time(res.F, res.t, 0.5))
    if sweep == "v5":
        rho = batch(dict(v5_starts())[p["start"]], n)
        axis, val = p["axis"], p["val"]
        prm = Plant(eta=val) if axis == "eta" else Plant(gamma_deph=val) if axis == "deph" else Plant()
        prm_obs = (Plant(eta=val) if axis == "eta" else Plant(M=val) if axis == "M_obs"
                   else Plant(omega=val) if axis == "omega_obs" else Plant())
        law = Offset(2.0) if p["law"] == "offset" else Switched(2.0, GAMMA)
        res = simulate(rho, law, prm, T=80.0, dt=DT, seed=seed, rho_hat0=rho.copy(), prm_obs=prm_obs,
                       record_every=40000)
        return dict(F40=res.F[1], F=res.F[-1])
    if sweep == "v6":
        law = Switched(p["k"], GAMMA)
        res = simulate(batch(dict(v6_starts())[p["start"]], n), law, Plant(), T=160.0, dt=DT,
                       seed=seed, record_every=100)
        return dict(F=res.F[-1], F80=res.F[800], t99=first_time(res.F, res.t, 0.99),
                    n_switch=law.n_switch.copy())
    raise ValueError(sweep)


def commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def item_path(out, it):
    return out / "items" / it[0] / f"{it[1]}_{it[2]}.npz"


def run(sweep, out, workers, pilot):
    todo = [it for it in items(sweep, pilot) if not item_path(out, it).exists()]
    (out / "items" / sweep).mkdir(parents=True, exist_ok=True)
    sha = commit()
    print(f"commit {sha}  {sweep}: {len(todo)} items to run, {workers} workers", flush=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(run_item, it): it for it in todo}
        for f in as_completed(futs):
            it = futs[f]
            r = f.result()
            path = item_path(out, it)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, seed=it[5], n=it[4], commit=sha, **r)
            tmp.rename(path)
            done += 1
            if done % 100 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} items, {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0
    runs = sum(it[4] for it in todo)
    print(f"{sweep}: {runs} runs in {wall:.0f} s on {workers} workers, "
          f"{wall * workers / max(runs, 1):.3f} core-s per run (upper bound)", flush=True)


def merge(sweep, out, pilot=False):
    cs = cells(sweep)
    per_cell = {}
    for it in items(sweep, pilot):
        path = item_path(out, it)
        if not path.exists():
            raise SystemExit(f"missing item {path}")
        per_cell.setdefault(it[1], []).append(np.load(path))
    idx = sorted(per_cell)
    keys = [k for k in per_cell[idx[0]][0].files if k not in ("seed", "n", "commit")]
    shas = sorted({str(d["commit"]) for ds in per_cell.values() for d in ds})
    data = {k: [np.concatenate([d[k] for d in per_cell[i]]) for i in idx] for k in keys}
    k99 = np.array([int((f > 0.99).sum()) for f in data["F"]])
    N = np.array([len(f) for f in data["F"]])
    ci = np.array([wilson(int(a), int(b)) for a, b in zip(k99, N)])
    params = {name: np.array([cs[i][0][name] for i in idx]) for name in cs[0][0]}
    arrays = {f"data_{k}": np.stack(v) for k, v in data.items()}
    np.savez(out / f"{sweep}.npz", cell=np.array(idx), N=N, k99=k99, p99=k99 / N, ci=ci,
             commit=np.array(shas), **{f"cell_{k}": v for k, v in params.items()}, **arrays)
    print(f"wrote {out / (sweep + '.npz')}: {len(idx)} cells, {N.sum()} runs, commits {shas}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", nargs="+", required=True, choices=sorted(BASE))
    ap.add_argument("--out", default="results/vega")
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    ap.add_argument("--pilot", action="store_true",
                    help="N = 50, first and last cell only, written under <out>/pilot")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--count", action="store_true", help="print cells, items, runs; run nothing")
    args = ap.parse_args()
    out = Path(args.out) / "pilot" if args.pilot else Path(args.out)
    for sw in args.sweep:
        if args.count:
            its = items(sw, args.pilot)
            print(f"{sw}: {len(cells(sw))} cells, {len(its)} items, {sum(i[4] for i in its)} runs")
        elif args.merge:
            merge(sw, out, args.pilot)
        else:
            run(sw, out, args.workers, args.pilot)


if __name__ == "__main__":
    main()
