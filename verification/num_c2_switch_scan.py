"""Numerical scan: patched Step-1 condition of Zhou and Kuang (IET CTA 2016)
on this plant.
V = largest subspace of ker(ad_A) invariant under ad_Hc (A = ZZ,
Hc = omega ZZ + u0 + H2). Condition: Tr(C rho_d) = Tr(C)/4 for all C in V."""
import itertools
import numpy as np
I = np.eye(2); X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1]).astype(complex)
k = np.kron
A = k(Z, Z); D = [k(X, I), k(Y, I), k(I, X), k(I, Y)]
phi = np.array([1, 0, 0, 1]) / np.sqrt(2); rd = np.outer(phi, phi)
ad = lambda H: np.kron(H, np.eye(4)) - np.kron(np.eye(4), H.T)
def null(M, tol=1e-9):
    _, s, vh = np.linalg.svd(M); return vh[np.sum(s > tol):].conj().T
def inv_subspace(Hc):
    V = null(ad(A))
    for _ in range(16):
        # V_new = {v in V : ad_Hc v in V}
        P = np.eye(16) - V @ np.linalg.pinv(V)
        coeff = null(P @ ad(Hc) @ V)
        Vn = V @ coeff
        if Vn.shape[1] == V.shape[1]:
            return V
        V = Vn
    return V
def viol(V):
    return max([abs(np.trace(V[:, j].reshape(4, 4) @ rd) - np.trace(V[:, j].reshape(4, 4)) / 4) for j in range(V.shape[1])], default=0)
for w in [0.0, 0.3, 1.0]:
    passing = []
    for c in itertools.product([-1, 0, 1, 2], repeat=4):
        if not any(c): continue
        Hc = w * A + D[0] - D[2] + sum(ci * Di for ci, Di in zip(c, D))
        V = inv_subspace(Hc)
        if viol(V) < 1e-9: passing.append((c, V.shape[1]))
    print(f"omega={w}: {len(passing)} pass; {passing[:8]}")
