"""Compare the numeric arrays of two sets of result files.

    python tools/compare_npz.py <dir_a> <dir_b> [file.npz ...]

For each file, prints the max absolute difference of every float array
that both files hold. Arrays named "commit" and "wall_s" are skipped.
Exits 1 if any difference is nonzero or an array is missing.
"""
import sys
from pathlib import Path

import numpy as np

SKIP = {"commit", "wall_s"}
FILES = ("phase2.npz", "phase3_observer.npz", "phase3_sweep.npz", "phase3_wline.npz")


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    files = sys.argv[3:] or FILES
    bad = 0
    for name in files:
        da, db = np.load(a / name), np.load(b / name)
        for key in sorted(set(da.files) - SKIP):
            if key not in db.files:
                print(f"{name}:{key} missing in {b}")
                bad += 1
                continue
            xa, xb = da[key], db[key]
            if xa.dtype.kind in "fc":
                if xa.shape != xb.shape:
                    print(f"{name}:{key:10s} shape {xa.shape} vs {xb.shape}")
                    bad += 1
                    continue
                # Entries that are equal (this covers inf = inf) count as diff 0.
                # A nan in either array is a difference.
                same = xa == xb
                d = np.abs(np.where(same, 0, xa - xb))
                diff = float(np.max(np.where(np.isnan(d), np.inf, d))) if xa.size else 0.0
                bad += diff != 0.0
                print(f"{name}:{key:10s} max |diff| = {diff:.3e}")
            else:
                same = np.array_equal(xa, xb)
                bad += not same
                print(f"{name}:{key:10s} {'equal' if same else 'DIFFERENT'}")
    print("IDENTICAL" if bad == 0 else f"{bad} arrays differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
