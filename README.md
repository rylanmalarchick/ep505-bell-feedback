# ep505-bell-feedback

Code for the paper "Output-Feedback Stabilization of a Bell State Under
Continuous Parity Measurement With Local Drives" (R. Malarchick, 2026). The
plant is two always-coupled qubits under a continuous Z⊗Z parity
measurement, with four local drives, and the target is |Φ+⟩.

## Layout

| Path | Contents |
|------|----------|
| `sim/` | Stochastic master equation simulator (Rouchon-Ralph step), feedback laws (baseline, offset, switching, two-channel), filter, hardware hooks (quantizer, hold, delay), fixed-point filter, experiment and figure scripts |
| `verification/` | sympy checks of the model and the derivations, Lean 4 proofs of the Lie algebra dimensions (see `verification/README.txt`) |
| `fpga/` | Microcode compiler, Verilog core for the Tang Nano 20K, testbenches, host and hardware-in-the-loop scripts |
| `tests/` | pytest suite (fast tests by default, `-m slow` for the statistical ones) |
| `tools/` | Short runs, a script that prints the numbers the paper quotes, the Vega job script, and an `.npz` comparison |

## Setup and tests

Python 3.12 with the packages in `requirements.txt`. All runs use fixed seeds.

```
pip install -r requirements.txt
python -m pytest -q -m "not slow"          # fast tests (seconds)
python -m pytest -q -m slow                # statistical tests (minutes)
python verification/check_control_model.py # sympy model check
python verification/check_c2_switch.py     # sympy identities of the two-channel law
```

Lean proofs (core Lean 4 v4.30.0, no mathlib):

```
cd verification && lean EP505Brackets.lean && lean EP505Su4.lean
```

## Reproduce the paper

Simulation data and figures in one command (about 2 to 3 h on 12 cores), then
the numbers that the text and the tables quote:

```
python -m sim.make_figures --run --workers 10 --data results --out figs
python tools/report_numbers.py --data results
```

Without `--run`, `make_figures` redraws the figures from `results/`.

The denser sweeps V1 to V6 ran on one 192-core node of the ERAU Vega
cluster. One sweep, then the figures and numbers from the merged files:

```
python -m sim.vega_sweeps --sweep v3 --out results/vega --workers 192
python -m sim.vega_sweeps --sweep v3 --out results/vega --merge
python -m sim.vega_figures --data results/vega --out figs
python -m sim.vega_figures --data results/vega --numbers
```

`--pilot` runs the first and last cell of a sweep with N = 50 in about a
minute on a laptop. Sweep sizes (cells, runs) are V1 366, 366,000; V2 718,
718,000; V3 2048, 2,048,000; V4 48, 96,000; V5 1050, 525,000; V6 212,
1,060,000.

| Paper item | Source |
|------------|--------|
| Fig. 2 (`fig1_paths`), Table IV | `phase2.npz` |
| Table V, plant sweep of Sec. VI-C | `phase7r_ksweep.npz`, `phase7r_params.npz` |
| Table VI (two-channel law) | Vega V6 |
| Fig. 3 (`fig3_observer`) | `phase3_observer.npz` |
| Fig. 4 (`fig4_sweep`) | Vega V3 |
| Fig. 5 (`fig7_limits`) | Vega V1 (hold), V2 (delay) |
| Fig. 6 (`fig5_wline`) | `phase3_wline.npz` |
| Table VII (limits) | the data of Figs. 4 to 6 |
| Table VIII (robustness) | Vega V5 |
| Fig. 7 (`fig6_fixed`), Table IX | `phase6a.npz`, `phase6a_noise.npz` |
| Table XIII (simulator checks) | `tests/test_loop.py`, `tests/test_validation.py` (`-m slow`), except the Euler-Maruyama comparison |
| Table XIV, Table XV, Fig. 8 (`fig8_exponent`) | `escape.npz`, `phase6h_*.npz`; direct test of the sign change in Vega V4 |
| Tables I to III, Proposition 1 | `verification/` |

Runs outside the one command:

| Paper item | Command | Needs |
|------------|---------|-------|
| Learned policies (Sec. VI-H) | `python -m sim.phase6d ...` | CUDA GPU, about 1.5 h per training run |
| Table X (FPGA resources) | `python -m fpga.build --w <w> --Ts <Ts>` | yosys, nextpnr-himbaechel, gowin_pack |
| Table XI (board runs) | `python -m fpga.hil ...` | a Tang Nano 20K on USB |

Table XII follows from the step times of Table X. Pass the output files of
these runs to `report_numbers.py` with `--ppo` and `--hil`.

The one command also writes data from earlier versions of the study that
the paper does not quote. Among them are reduced filters (`phase6b.npz`),
half parity (`phase6e_*.npz`), a delay ablation at k = 1 and 4
(`phase7r_delay2.npz`), and the two-channel runs at T = 80 and 400
(`switched*.npz`). `make_figures` draws its own versions of Figs. 4 and 5
from `phase3_sweep.npz` and `phase6c_*.npz`. The paper uses the Vega
versions. `sim.gpu_ksweep` repeats the gain sweep on a GPU.

## FPGA

Needs yosys, nextpnr-himbaechel, gowin_pack, and iverilog.

```
python -m fpga.run_tb --w 16 --Ts 0.01 --steps 2000   # RTL against the interpreter
python -m fpga.build --w 16 --Ts 0.01                 # bitstream
```

## License

MIT. See LICENSE.
