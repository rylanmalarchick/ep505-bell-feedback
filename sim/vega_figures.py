"""Figures and table numbers from the Vega sweeps (sim.vega_sweeps).

    python -m sim.vega_figures --data <dir with v1.npz ... v6.npz> --out figs

Figure 4 (fig4_sweep): V3, P(F > 0.99) at T = 40 over the Ts x tau grid,
    filter from the exact start, four word lengths.
Figure 7 (fig7_limits): (a) V1, P(F > 0.99) against Ts / Ts*, Ts* = 1/(8k),
    12 gains. (b) V2, P(F > 0.99) against k tau, 12 gains, exact observer
    and filter fed the undelayed command.
--numbers prints the values that the text and the tables quote (V1, V2,
    V4, V5, V6).
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .make_figures import BLUE_SEQ, COLOR, GRID, INK, MUTED, plt, save


def load(data, name):
    return np.load(Path(data) / f"{name}.npz")


def fig4_sweep(d, out, W=(6, 8, 10, 12)):
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_SEQ)
    TS, TAU = np.unique(d["cell_Ts"]), np.unique(d["cell_tau"])
    fig, axes = plt.subplots(1, len(W), figsize=(7.0, 2.6), sharey=True, layout="constrained")
    for ax, w in zip(axes, W):
        P = np.full((len(TS), len(TAU)), np.nan)
        m = d["cell_w"] == w
        for ts, tau, p in zip(d["cell_Ts"][m], d["cell_tau"][m], d["p99"][m]):
            P[np.searchsorted(TS, ts), np.searchsorted(TAU, tau)] = p
        im = ax.imshow(P, cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto")
        xt = [j for j, t in enumerate(TAU) if t in (0.0, 0.2, 0.5, 1.0, 1.5, 2.5)]
        ax.set_xticks(xt, [f"{TAU[j]:g}" for j in xt])
        yt = [i for i, t in enumerate(TS) if t in (0.001, 0.01, 0.03, 0.05, 0.06, 0.063, 0.07, 0.1)]
        ax.set_yticks(yt, [f"{TS[i]:g}" for i in yt])
        ax.set_xlabel(r"delay $\tau$")
        ax.set_title(f"w = {w} bits", fontsize=8, color=INK, loc="left")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel(r"sample period $T_s$")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("P(F > 0.99) at T = 40")
    cb.outline.set_visible(False)
    save(fig, out, "fig4_sweep")


def _ramp(n):
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_SEQ[1:])
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def fig7_limits(v1, v2, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    K = np.unique(v1["cell_k"])
    cols = _ramp(len(K))
    for k, c in zip(K, cols):
        m = (v1["cell_k"] == k) & (v1["cell_Ts"] > 1.5e-3)
        o = np.argsort(v1["cell_Ts"][m])
        a1.plot(v1["cell_Ts"][m][o] * 8 * k, v1["p99"][m][o], color=c, lw=1.0)
    a1.axvline(1.0, color=MUTED, lw=0.8, ls="--")
    a1.set_xlabel(r"$T_s \,/\, T_s^\ast$,  $T_s^\ast = 1/(8k)$")
    a1.set_ylabel("P(F > 0.99) at T = 40")
    a1.set_title("(a) hold, exact observer, 12 gains", fontsize=8, color=INK, loc="left")
    sm = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("b", BLUE_SEQ[1:]),
                               norm=plt.matplotlib.colors.LogNorm(K.min(), K.max()))
    cb = fig.colorbar(sm, ax=a1, pad=0.02, fraction=0.05)
    cb.set_ticks([0.25, 0.5, 1, 2, 4, 8], labels=["0.25", "0.5", "1", "2", "4", "8"])
    cb.minorticks_off()
    cb.set_label("gain k")
    cb.outline.set_visible(False)
    for loop, col in (("perfect", COLOR["baseline"]), ("filter", COLOR["offset"])):
        for i, k in enumerate(np.unique(v2["cell_k"])):
            m = (v2["cell_k"] == k) & (v2["cell_loop"] == loop)
            o = np.argsort(v2["cell_tau"][m])
            a2.plot(v2["cell_tau"][m][o] * k, v2["p99"][m][o], color=col, lw=0.9, alpha=0.75,
                    label=("exact observer" if loop == "perfect" else "filter, undelayed command")
                    if i == 0 else None)
    a2.set_xlabel(r"$k\,\tau$  ($T_s$ = dt)")
    a2.legend(loc="lower left", frameon=False)
    a2.set_title("(b) delay, 12 gains", fontsize=8, color=INK, loc="left")
    for ax in (a1, a2):
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.5)
    fig.tight_layout()
    save(fig, out, "fig7_limits")


def edges(x, p, ref):
    """Largest x with p >= 0.9 ref and smallest x with p < 0.5 ref (x sorted)."""
    o = np.argsort(x)
    x, p = x[o], p[o]
    ok, bad = x[p >= 0.9 * ref], x[p < 0.5 * ref]
    return (ok.max() if ok.size else np.nan), (bad.min() if bad.size else np.nan)


def numbers(data):
    v1 = load(data, "v1")
    print("V1 hold limit (exact observer, T = 40, N = 1000): hold = last Ts with P >= 0.9 P(dt),"
          " fail = first Ts with P < 0.5 P(dt)")
    r_hold, r_fail = [], []
    for k in np.unique(v1["cell_k"]):
        m = v1["cell_k"] == k
        base = v1["p99"][m & (v1["cell_Ts"] < 1.5e-3)][0]
        mm = m & (v1["cell_Ts"] > 1.5e-3)
        lo, hi = edges(v1["cell_Ts"][mm], v1["p99"][mm], base)
        ts = 1 / (8 * k)
        r_hold.append(lo / ts)
        r_fail.append(hi / ts)
        print(f"  k = {k:6.3f}  P(dt) = {base:.3f}  hold {lo / ts:.3f} Ts*  fail {hi / ts:.3f} Ts*")
    print(f"  k >= 0.34: hold {min(r_hold[1:]):.3f} to {max(r_hold[1:]):.3f} Ts*,"
          f" fail {min(r_fail[1:]):.3f} to {max(r_fail[1:]):.3f} Ts*")

    v2 = load(data, "v2")
    print("V2 delay (Ts = dt, N = 1000): k tau at the last P >= 0.9 and the first P < 0.5")
    for k in np.unique(v2["cell_k"]):
        row = []
        for loop in ("perfect", "filter"):
            m = (v2["cell_k"] == k) & (v2["cell_loop"] == loop)
            lo, hi = edges(v2["cell_tau"][m], v2["p99"][m], 1.0)
            pmax = v2["p99"][m][np.argmax(v2["cell_tau"][m])]
            row.append(f"{loop}: {k * lo:.3f} / {k * hi:.3f}, P at k tau = 0.25: {pmax:.3f}")
        print(f"  k = {k:6.3f}  " + " | ".join(row))

    v4 = load(data, "v4")
    print("V4 escape (offset law, T = 200, N = 2000): P(F > 0.99) at T")
    for k in np.unique(v4["cell_k"]):
        vals = [v4["p99"][(v4["cell_k"] == k) & (v4["cell_start"] == s)][0]
                for s in ("phi_minus", "eps1e-4", "coh1e-6")]
        print(f"  k = {k:.3f}  Phi- {vals[0]:.4f}  eps {vals[1]:.4f}  coherent {vals[2]:.4f}")

    v5 = load(data, "v5")
    print("V5 robustness (T = 80, filter, 21 starts x 500): P(F > 0.99) min / mean over starts, mean F")
    for law in ("offset", "switched"):
        for axis in ("eta", "deph", "M_obs", "omega_obs"):
            for val in np.unique(v5["cell_val"][v5["cell_axis"] == axis]):
                m = (v5["cell_law"] == law) & (v5["cell_axis"] == axis) & (v5["cell_val"] == val)
                print(f"  {law:8s} {axis:9s} {val:5.2f}  {v5['p99'][m].min():.3f} / {v5['p99'][m].mean():.3f}"
                      f"  mean F {v5['data_F'][m].mean():.4f}")

    v6 = load(data, "v6")
    print("V6 two-channel law (perfect observer, T = 160, N = 5000 per start)")
    st = v6["cell_start"].astype(str)
    for k in np.unique(v6["cell_k"]):
        m = v6["cell_k"] == k
        haar = m & np.char.startswith(st, "haar")
        F, F80, t99, ns = v6["data_F"], v6["data_F80"], v6["data_t99"], v6["data_n_switch"]
        print(f"  k = {k}: runs {F[m].size}, never F > 0.99 by 160: {int(np.sum(~np.isfinite(t99[m])))},"
              f" F <= 0.99 at 160: {int(np.sum(F[m] <= 0.99))}, F < 0.01 at 160: {int(np.sum(F[m] < 0.01))},"
              f" F > 0.99 at 80 (min over starts): {(F80[m] > 0.99).mean(1).min():.4f}")
        print(f"     100 Haar starts: P(F > 0.99) at 160 min {v6['p99'][haar].min():.4f},"
              f" at 80 min {(F80[haar] > 0.99).mean(1).min():.4f}")
        for s in ("phi_minus", "psi_minus", "psi_plus", "eps1e-4", "ket00", "trapB"):
            i = np.where(m & (st == s))[0][0]
            fin = np.isfinite(t99[i])
            print(f"     {s:9s} at 80 {(F80[i] > 0.99).mean():.4f}  at 160 {v6['p99'][i]:.4f}"
                  f"  t99 99% {np.quantile(t99[i][fin], 0.99):6.1f}  changes mean {ns[i].mean():5.1f}"
                  f" max {ns[i].max()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="figs")
    ap.add_argument("--numbers", action="store_true")
    args = ap.parse_args()
    if args.numbers:
        numbers(args.data)
        return
    out = Path(args.out)
    fig4_sweep(load(args.data, "v3"), out)
    fig7_limits(load(args.data, "v1"), load(args.data, "v2"), out)


if __name__ == "__main__":
    main()
