"""Planted-error (mutation) check of the test suite.

Each mutant is one source edit that plants a known bug. The script copies
the repo to a temporary directory, applies the edit, and runs the one test
that must catch it. A mutant is KILLED if that test fails with an assertion
(pytest exit 1). Any other result (pass, collection error) is a defect of
the test or of the mutant, and the script exits 1.

Run from the repo top level (slow, minutes):
    python tools/mutants.py
The 6A mutants use fast tests and run in seconds:
    python tools/mutants.py 6A
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (id, file, old, new, test that must fail)
MUTANTS = [
    ("1.6a output has no signal term", "sim/plant.py",
     "dy = prm.c * p1(rho) * dt + dW", "dy = dW",
     "tests/test_validation.py::test_1_6a_qnd_collapse_statistics"),
    ("1.6b drift Hamiltonian ZI instead of ZZ", "sim/plant.py",
     "return prm.omega * ZZ +",
     "return prm.omega * np.kron(np.diag([1.0, -1.0]), np.eye(2)) +",
     "tests/test_loop.py::test_1_6b_baseline_holds_bad_equilibrium"),
    ("1.6c no trace normalization", "sim/plant.py",
     "return out / np.einsum(\"nii->n\", out).real[:, None, None]", "return out",
     "tests/test_loop.py::test_1_6c_trace_and_positivity"),
    ("1.6c linearized (Euler) map instead of K rho K^dag", "sim/plant.py",
     "out = K @ rho @ K.conj().transpose(0, 2, 1) +",
     "out = K @ rho + rho @ K.conj().transpose(0, 2, 1) - rho +",
     "tests/test_loop.py::test_1_6c_trace_and_positivity"),
    ("1.6d hard-coded step in the drift term", "sim/plant.py",
     "K = (I4 + (-1j * H - 0.5 * L2) * dt", "K = (I4 + (-1j * H - 0.5 * L2) * 1e-3",
     "tests/test_validation.py::test_1_6d_dt_halving"),
    ("1.6e sign of the measurement back-action", "sim/plant.py",
     "+ np.sqrt(eta) * L * dyc", "- np.sqrt(eta) * L * dyc",
     "tests/test_validation.py::test_1_6e_liang_amini_mason_reproduction"),
    ("6A sign of the back-action in the fixed-point step", "sim/fixed.py",
     "beta = rnd(self.C_b * dy_w, F)", "beta = -rnd(self.C_b * dy_w, F)",
     "tests/test_fixed.py::test_one_step_matches_float"),
    ("6A second-order term delta rho delta^dag dropped", "sim/fixed.py",
     "s_r = a_r + a_r.transpose(0, 2, 1) + b_r + g_r", "s_r = a_r + a_r.transpose(0, 2, 1) + g_r",
     "tests/test_fixed.py::test_one_step_matches_float"),
    ("6A no normalization in the fixed-point step", "sim/fixed.py",
     "R2, I2 = rnd(R1 * r[:, None, None], F), rnd(I1 * r[:, None, None], F)", "R2, I2 = R1, I1",
     "tests/test_fixed.py::test_one_step_matches_float"),
    ("6A saturation wraps", "sim/fixed.py",
     "return np.clip(x, -lim, lim - 1)", "return (x + lim) % (2 * lim) - lim",
     "tests/test_fixed.py::test_saturation_clamps"),
    ("6A rounding truncates", "sim/fixed.py",
     "return q + (rem > half) + ((rem == half) & (q & 1))", "return q",
     "tests/test_fixed.py::test_rnd_rounds_ties_to_even"),
    ("6A law gain halved", "sim/fixed.py",
     "+ self.C_k * h  #", "+ (self.C_k // 2) * h  #",
     "tests/test_fixed.py::test_law_codes_match_float_law"),
    ("6A filter drops the drive (Ts u_j = 0)", "sim/fixed.py",
     "ud = rnd(n * self.C_u, GUARD)", "ud = 0 * rnd(n * self.C_u, GUARD)",
     "tests/test_fixed.py::test_state_stays_physical_and_tracks_float"),
    ("6E half-parity L is ZZ", "sim/plant.py",
     "L = np.sqrt(prm.M) * HALF\n", "L = np.sqrt(prm.M) * ZZ\n",
     "tests/test_half_parity.py::test_mean_follows_lindblad"),
    ("6E half-parity output uses rho_00 + rho_33", "sim/plant.py",
     "(d[:, 0] - d[:, 3])", "(d[:, 0] + d[:, 3])",
     "tests/test_half_parity.py::test_output_mean"),
    ("6E half-parity L^2 taken as M I", "sim/plant.py",
     "L2 = prm.M * (HALF @ HALF)", "L2 = prm.M * I4",
     "tests/test_half_parity.py::test_mean_follows_lindblad"),
    ("6E offset sign X1 + X2 breaks the zero set", "tests/test_half_parity.py",
     "U0_X = np.array([1.0, 0.0, -1.0, 0.0])", "U0_X = np.array([1.0, 0.0, 1.0, 0.0])",
     "tests/test_half_parity.py::test_zero_fidelity_set_is_invariant_one_step"),
    ("6E law ignores the target (uses Phi+ rows)", "sim/laws.py",
     "    return H_ROWS if xbar is X_BAR else h_rows(np.asarray(xbar, dtype=float))",
     "    return H_ROWS",
     "tests/test_half_parity.py::test_target_is_a_fixed_point"),
    ("6B reduced gain drops the S term", "sim/reduced.py",
     "gain = c * (self.e1r + y @ self.Sr.T - p1[:, None] * y)", "gain = c * (self.e1r - p1[:, None] * y)",
     "tests/test_reduced.py::test_full_reduced_filter_is_the_euler_observer"),
    # Dropping the S map from the closure is an equivalent mutant: S maps each of
    # the three subspaces into itself, so the dimensions do not change.
    ("6B closure skips the drift matrices", "sim/reduced.py",
     "            add(A.T @ v)\n", "            pass\n",
     "tests/test_reduced.py::test_subspace_dimensions_match_exact_closure"),
    ("6H switch never enters constant mode", "sim/laws.py",
     "self.constant_mode = np.where(self.constant_mode, F < self.f_high, F < self.f_low)",
     "self.constant_mode = np.zeros_like(self.constant_mode)",
     "tests/test_hooks_laws.py::test_switching_law_leaves_the_zero_fidelity_set"),
    ("6F host: recovery re-sends STEP (steps a context twice)", "fpga/host.py",
     "                out[i:i + len(part)] = self.codes(part)",
     "                out[i:i + len(part)] = self.step(part, dy_words[i:i + STEP_CHUNK])",
     "tests/test_host_recovery.py::test_step_recovers_without_stepping_twice"),
    ("6F microcode: sign of the a_r d_i term in B", "fpga/isa.py",
     'ti.append(("mac", a_r[i][k], d_i[j][k], -1))', 'ti.append(("mac", a_r[i][k], d_i[j][k], 1))',
     "tests/test_isa.py::test_one_step_and_law_equal_fixed_filter"),
    ("6F microcode: A rounded by FD instead of F", "fpga/isa.py",
     "            a_r[i][j] = b.store_sum(tr, F, SAT_NONE)", "            a_r[i][j] = b.store_sum(tr, FD, SAT_NONE)",
     "tests/test_isa.py::test_one_step_and_law_equal_fixed_filter"),
    ("6F microcode: DIV without the floor at 2^(F-2)", "fpga/isa.py",
     "t = max(regs[y], 1 << (p.F - 2))", "t = regs[y]",
     "tests/test_isa.py::test_small_trace_uses_the_divider_floor"),
    ("6F schedule: gap of 2 instead of 3", "fpga/isa.py",
     "PIPE_GAP = 3", "PIPE_GAP = 2",
     "tests/test_fpga_rtl.py::test_rtl_matches_microcode"),
    ("6F RTL: round half up instead of ties to even", "fpga/rtl/core.v",
     "wire up = (n != 0) && ((rem > half) || ((rem == half) && q[0]));",
     "wire up = (n != 0) && (rem >= half);",
     "tests/test_fpga_rtl.py::test_rtl_matches_microcode"),
    ("6F RTL: parser reads the FIFO one clock early (the bug of 2026-11-10)", "fpga/rtl/top.v",
     "                if (rd_stage == 2'd1) rd_stage <= 2'd2;\n                else if (byte_pend) begin\n                    rd_stage <= 2'd0;\n                    args[got]",
     "                if (rd_stage == 2'd1) begin rd_stage <= 2'd0; args[got] <= rf_q; got <= got + 1'b1; if (got + 1'b1 == nargs) st <= S_EXEC; end\n                else if (byte_pend) begin\n                    rd_stage <= 2'd0;\n                    args[got]",
     "tests/test_fpga_rtl.py::test_uart_top_matches_microcode"),
    # Removing the read hold during the divider stall is an equivalent mutant for
    # the current program: the two instructions after DIV (CLR and a spacing NOP)
    # read no register. The hold stays for programs where that is not true.
]


def run_mutant(file, old, new, test):
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "repo"
        shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "runs", "__pycache__"))
        path = dst / file
        src = path.read_text()
        if src.count(old) != 1:
            return f"BAD MUTANT: pattern found {src.count(old)} times"
        path.write_text(src.replace(old, new))
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                               "-m", "slow or not slow", *test.split()],
                              cwd=dst, capture_output=True, text=True, timeout=3600)
        last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        if proc.returncode == 1:
            return f"KILLED ({last})"
        return f"SURVIVED exit={proc.returncode} ({last})"


def main():
    # Optional argument: run only the mutants whose id starts with it (e.g. "6A").
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    chosen = [m for m in MUTANTS if m[0].startswith(prefix)]
    bad = 0
    for mid, file, old, new, test in chosen:
        verdict = run_mutant(file, old, new, test)
        bad += not verdict.startswith("KILLED")
        print(f"{mid:55s} {verdict}", flush=True)
    print(f"\n{len(chosen) - bad} of {len(chosen)} mutants killed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
