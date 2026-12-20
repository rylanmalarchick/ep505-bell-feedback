"""Check: does Sun-Kuang-Dong (IEEE SMC 2017) meet condition C.2 of
Vu-Ge-Lee (IEEE CDC 2015) Theorem 1 on this plant?  C.2 needs L V1 <= -W(x) with W
positive definite on Phi1 = {F >= gamma}.  Test on the invariant set
B = {rho : rho Phi+ = F Phi+}."""
import numpy as np
rng = np.random.default_rng(0)
I = np.eye(2); X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1]).astype(complex)
k = np.kron
w, M, eta = 1.0, 1.0, 0.8
A = k(Z, Z)                                   # measurement (rate absorbed in M)
H01 = w * k(Z, Z) + k(X, I) - k(I, X)         # constant channel: drift + our offset u0
H2 = k(X, I) + 2 * k(I, Y)                    # switching channel (local)
phi = np.array([1, 0, 0, 1]) / np.sqrt(2); rd = np.outer(phi, phi.conj())

def drift(rho, u2):
    D = A @ rho @ A - rho                      # D[A]rho with A^2 = I
    return -1j * (H01 @ rho - rho @ H01) - 1j * u2 * (H2 @ rho - rho @ H2) + M * D

def u2_phi1(rho):                              # Sun eq (10)
    return -np.trace(1j * rd @ (H2 @ rho - rho @ H2)).real

def LV1(rho):                                  # V1 = 1 - Tr(rho rd) is linear: L V1 = -Tr(rd drift)
    return -np.trace(rd @ drift(rho, u2_phi1(rho))).real

def rand_B(F):
    # rho = F |phi><phi| + (1-F) sigma, sigma a random state on phi-perp
    P = np.eye(4) - rd
    G = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    s = P @ G @ G.conj().T @ P; s /= np.trace(s).real
    return F * rd + (1 - F) * s

worst_B = 0.0
for F in np.linspace(0.3, 0.99, 50):
    for _ in range(20):
        r = rand_B(F)
        assert abs(np.trace(r @ rd).real - F) < 1e-12
        worst_B = max(worst_B, abs(LV1(r)), abs(u2_phi1(r)))
print(f"max |LV1|, |u2| over 1000 states in B with F in [0.3,0.99]: {worst_B:.2e}")

# off B: L V1 = -u2^2 exactly (the identity Sun derive)
err = 0.0
for _ in range(1000):
    G = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    r = G @ G.conj().T; r /= np.trace(r).real
    err = max(err, abs(LV1(r) + u2_phi1(r) ** 2))
print(f"max |LV1 + u2^2| over 1000 random states: {err:.2e}")
