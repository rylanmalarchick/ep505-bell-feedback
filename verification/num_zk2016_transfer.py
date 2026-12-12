"""Check whether the conditions of Zhou and Kuang (IET CTA 2016,
doi:10.1049/iet-cta.2015.0248) hold on this plant.
Their Step 1 needs: every state that commutes with A = ZZ and with the
constant Hamiltonian Hc = H01 + H2 has fidelity 1/4 with the target.
Sufficient: the commutant of {ZZ, Hc} is the scalars (then rho = I/4).
Their Step 3 needs: Phi+ is the only equilibrium of H01 in the even sector
(num_sun2017_transfer.py checks it for H01 = omega ZZ + X1 - X2).
The first form of the Step 1 test is sufficient only; num_c2_switch_scan.py
and check_c2_switch.py use the invariant-subspace form."""
import itertools
import numpy as np
I = np.eye(2); X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1]).astype(complex)
k = np.kron
A = k(Z, Z)
drives = [k(X, I), k(Y, I), k(I, X), k(I, Y)]
phi = np.array([1, 0, 0, 1]) / np.sqrt(2); rd = np.outer(phi, phi.conj())

def commutant_dim(mats):
    rows = [np.kron(m, np.eye(4)) - np.kron(np.eye(4), m.T) for m in mats]
    s = np.linalg.svd(np.vstack(rows), compute_uv=False)
    return int(np.sum(s < 1e-9))

def stationary_fidelities(mats):
    # basis of the commutant, then fidelities of its Hermitian unit-trace members
    rows = np.vstack([np.kron(m, np.eye(4)) - np.kron(np.eye(4), m.T) for m in mats])
    _, s, vh = np.linalg.svd(rows)
    null = vh[np.sum(s > 1e-9):].conj()
    return null.shape[0]

for w in [0.0, 1.0]:
    H01 = w * A + drives[0] - drives[2]          # omega ZZ + offset u0 = (1,0,-1,0)
    print(f"omega = {w}")
    for c in [(0, 1, 0, 0), (0, 0, 0, 1), (0, 1, 0, 1), (0, 1, 0, -1), (1, 0, 1, 0), (1, 1, 1, 0), (0, 1, 1, 0)]:
        H2 = sum(ci * D for ci, D in zip(c, drives))
        d = commutant_dim([A, H01 + H2])
        print(f"  H2 coeffs {c}: commutant dim of {{ZZ, Hc}} = {d}  ({'scalars only -> F = 1/4' if d == 1 else 'NOT trivial'})")

print("\nExact Step-1 condition: Tr(C rd) = Tr(C)/4 for every C in the commutant")
def step1_holds(mats, target):
    rows = np.vstack([np.kron(m, np.eye(4)) - np.kron(np.eye(4), m.T) for m in mats])
    _, s, vh = np.linalg.svd(rows)
    null = vh[np.sum(s > 1e-9):].conj()
    viol = max(abs(np.trace(C.reshape(4, 4) @ target) - np.trace(C.reshape(4, 4)) / 4) for C in null)
    return viol
# sanity: their own plant, target Phi-, Hc = X1 + X2 + Z1
phim = np.array([1, 0, 0, -1]) / np.sqrt(2); rdm = np.outer(phim, phim)
print(f"  Zhou-Kuang own plant: violation = {step1_holds([A, drives[0] + drives[2] + k(Z, I)], rdm):.2e}")
for w in [0.0, 1.0]:
    H01 = w * A + drives[0] - drives[2]
    best = []
    for c in itertools.product([-1, 0, 1, 2], repeat=4):
        if not any(c):
            continue
        H2 = sum(ci * D for ci, D in zip(c, drives))
        v = step1_holds([A, H01 + H2], rd)
        if v < 1e-9:
            best.append(c)
    print(f"  omega = {w}: H2 choices (coeffs in -1..2) that pass: {len(best)}; first few {best[:6]}")
