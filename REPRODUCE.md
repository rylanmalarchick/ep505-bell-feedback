# Reproducing the figures and tables

Python 3.12 with `requirements.txt`. All runs use fixed seeds.

## One command for the simulation data and the figures

```
python -m sim.make_figures --run --workers 10 --data results --out figs
python tools/report_numbers.py --data results
```

The first command regenerates every `.npz` in `results/` (about 2 to 3 h on
12 cores) and writes the figures to `figs/`. The second prints the numbers
that the text and the tables quote. Without `--run`, `make_figures` only
redraws the figures from `results/`.

## Map

| Paper item | Data file(s) in `results/` | `report_numbers.py` section |
|------------|----------------------------|-----------------------------|
| Fig. sample paths (`fig1_paths`), Table Phase 2 starts | `phase2.npz` | Phase 2 |
| Fig. wrong initial estimate (`fig3_observer`) | `phase3_observer.npz` | Phase 3 observer |
| Fig. Ts x tau x w sweep (`fig4_sweep`) | `phase3_sweep.npz` | Phase 3 sweep |
| Fig. word length line (`fig5_wline`) | `phase3_wline.npz` | Phase 3 w line |
| Fig. fixed-point filter (`fig6_fixed`) | `phase6a.npz` | 6A fixed-point filter |
| Table rounding noise | `phase6a_noise.npz` | 6A.5 rounding noise |
| Table reduced filters | `phase6b.npz` | 6B reduced filters |
| Fig. hold and delay limits (`fig7_limits`) | `phase6c_ts.npz`, `phase6c_flip.npz`, `phase6c_delay.npz` | 6C limits |
| Table half parity | `phase6e_main.npz` (`phase6e_pilot.npz`) | 6E half parity |
| Table escape | `escape.npz` | Escape |
| Fig. transverse exponent (`fig8_exponent`), Table switching law | `phase6h_*.npz` | 6H zero set |
| Table gain sweep, plant sweep, delay ablation | `phase7r_ksweep.npz`, `phase7r_params.npz`, `phase7r_delay2.npz` | 7R k sweep, plant sweep, delay ablation |
| Table two-channel law | `switched.npz` (T = 80), `switched_tail.npz` (T = 400) | Two-channel law |

## Runs outside the one command

| Paper item | Command | Needs |
|------------|---------|-------|
| GPU check of the gain sweep | `python -m sim.gpu_ksweep` | CUDA GPU (torch) |
| Fig. and Table reinforcement learning (`fig10_rl`) | `python -m sim.phase6d ...`, then `python -m sim.make_figures --rl <dir>` | GPU, about 1.5 h per training run |
| Table FPGA resources | `python -m fpga.build --w <w> --Ts <Ts>` | yosys, nextpnr-himbaechel, gowin_pack |
| Table board runs | `python -m fpga.hil ...` | a Tang Nano 20K on USB |

Pass their output files to `report_numbers.py` with `--gpu`, `--ppo`, and
`--hil`.

## Items without simulation data

The loop diagram, the coordinate tables, the proof chain of Proposition 1,
and the claims table come from the analysis. The checks behind the [S] and
[L] tags are in `verification/` (see `verification/README.txt`).

## Vega sweeps (V1 to V6)

The figures `fig4_sweep` and `fig7_limits` of the arXiv paper and the
robustness and two-channel tables come from `sim.vega_sweeps`. One sweep:

```
python -m sim.vega_sweeps --sweep v3 --out results/vega --workers 192
python -m sim.vega_sweeps --sweep v3 --out results/vega --merge
```

Sizes (cells, runs): V1 366, 366,000; V2 718, 718,000; V3 2048, 2,048,000;
V4 48, 96,000; V5 1050, 525,000; V6 212, 1,060,000. On one 192-core Vega node
(AMD EPYC 9654) the sweeps took 108 s, 384 s, 681 s, 193 s, 751 s, and
1794 s. `--pilot` runs the first and last cell of a sweep with N = 50 in
about a minute on a laptop. `tools/vega.sh` submits a sweep as one PBS job
pinned to a commit.

Figures and quoted numbers from the merged files:

```
python -m sim.vega_figures --data results/vega --out figs
python -m sim.vega_figures --data results/vega --numbers
```
