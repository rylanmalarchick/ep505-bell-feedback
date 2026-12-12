"""Exact (sympy) checks for the C2 switched law on our plant, following the
proof of Zhou & Kuang, IET CTA 2016 (doi:10.1049/iet-cta.2015.0248).
Plant: A = ZZ, constant channel H01 = w ZZ + X1 - X2 (offset u0 = (1,0,-1,0)),
switching channel H2 = X2 + 2 Y2 (so the constant input is u_c = (1,0,0,2)).
Each assert is one identity, (i) to (vii), behind the convergence proof of the
two-channel law. Exact arithmetic, w symbolic. L5 also runs a negative control: the
earlier constant input u_c = (1,1,1,0), i.e. H2 = Y1 + 2 X2, must FAIL L5.

    python check_c2_switch.py
"""
import sympy as sp

w = sp.symbols('omega', real=True)
I2 = sp.eye(2); X = sp.Matrix([[0, 1], [1, 0]]); Y = sp.Matrix([[0, -sp.I], [sp.I, 0]])
Z = sp.diag(1, -1)
from sympy.physics.quantum import TensorProduct as k
A = k(Z, Z)
H01 = w * A + k(X, I2) - k(I2, X)
H2 = k(I2, X) + 2 * k(I2, Y)
Hc = H01 + H2
phi = sp.Matrix([1, 0, 0, 1]) / sp.sqrt(2); rd = phi * phi.H
comm = lambda a, b: a * b - b * a
# general Hermitian rho (16 real parameters, trace not fixed: identities are linear)
a = sp.symbols('a0:16', real=True)
rho = sp.Matrix(4, 4, lambda i, j: 0)
idx = 0
for i in range(4):
    rho[i, i] = a[idx]; idx += 1
for i in range(4):
    for j in range(i + 1, 4):
        rho[i, j] = a[idx] + sp.I * a[idx + 1]; rho[j, i] = a[idx] - sp.I * a[idx + 1]; idx += 2

# L1: rho_d is invariant under the constant channel: [H01, rho_d] = 0
assert sp.simplify(comm(H01, rd)) == sp.zeros(4, 4)
# L2: the measurement does not move F: Tr(rho_d D[A] rho) = 0 for all rho
DA = A * rho * A - rho
assert sp.simplify((rd * DA).trace()) == 0
# L3: generator of V1 = 1 - F under the damping law u = -Tr(i[H2,rho] rho_d):
#     L V1 = -Tr(rho_d * drift) = -u^2 (drift = -i[H01 + u H2, rho] + M D[A]rho)
M, u = sp.symbols('M u', real=True)
u_damp = sp.expand(-(sp.I * comm(H2, rho) * rd).trace())
assert sp.simplify(sp.im(u_damp)) == 0
drift = -sp.I * comm(H01 + u_damp * H2, rho) + M * DA
LV1 = sp.expand(-(rd * drift).trace())
assert sp.simplify(LV1 + u_damp**2) == 0
# L4: Step 3 invariant set. A path in the even sector with u = 0 stays there
#     only if P_odd H01 P_even rho = 0; on even-sector rho the kernel is span{rho_d}.
Pe = sp.diag(1, 0, 0, 1); Po = sp.diag(0, 1, 1, 0)
b = sp.symbols('b0:4', real=True)
rho_e = sp.Matrix([[b[0], 0, 0, b[2] + sp.I * b[3]], [0, 0, 0, 0], [0, 0, 0, 0],
                   [b[2] - sp.I * b[3], 0, 0, b[1]]])
sol = sp.solve(list(Po * H01 * Pe * rho_e), b, dict=True)
assert len(sol) == 1
r = rho_e.subs(sol[0])
# solution is proportional to rho_d: b0 = b1 = b2, b3 = 0
assert sp.simplify(r - r[0, 0] * 2 * rd) == sp.zeros(4, 4)
# L5: patched Step 1. V = largest ad_Hc-invariant subspace of ker ad_A.
#     Every C in V satisfies Tr(C rho_d) = Tr(C)/4.
def vec(m): return sp.Matrix(list(m.T))           # column-stacking
def unvec(v): return sp.Matrix(4, 4, lambda i, j: v[j * 4 + i])
def ad(H): return sp.kronecker_product(sp.eye(4), H) - sp.kronecker_product(H.T, sp.eye(4))
def l5_holds(Hc):
    V = sp.Matrix.hstack(*ad(A).nullspace())
    for _ in range(16):
        # solutions (c1, c2) of V c1 = ad_Hc V c2: V c2 maps into span V
        Q = sp.Matrix.hstack(V, -ad(Hc) * V)
        ns = Q.nullspace()
        Cs = sp.Matrix.hstack(*[n[V.shape[1]:, :] for n in ns]) if ns else sp.zeros(V.shape[1], 0)
        Vn = V * Cs
        Vn = sp.Matrix.hstack(*Vn.columnspace()) if Vn.shape[1] else Vn
        if Vn.shape[1] == V.shape[1]:
            break
        V = Vn
    ok = all(sp.simplify((unvec(V[:, j]) * rd).trace() - unvec(V[:, j]).trace() / 4) == 0
             for j in range(V.shape[1]))
    return ok, V.shape[1]


ok, dimV = l5_holds(Hc)
print("L5: dim V =", dimV)
assert ok
ok_old, dim_old = l5_holds(H01 + k(Y, I2) + 2 * k(I2, X))
print("L5 negative control (u_c = (1,1,1,0)): dim V =", dim_old, "holds =", ok_old)
assert not ok_old
# L6: noise gain of F. With H[A]rho = A rho + rho A - 2 Tr(A rho) rho,
#     Tr(rho_d H[A]rho) = 2 (1 - Tr(A rho)) F, F = Tr(rho_d rho).
HA = A * rho + rho * A - 2 * (A * rho).trace() * rho
F = (rd * rho).trace()
assert sp.simplify(sp.expand((rd * HA).trace() - 2 * (1 - (A * rho).trace()) * F)) == 0
# L7: Tr(A rho) = Tr(rho) holds only on the even sector: Tr(rho) - Tr(A rho) = 2 (rho_11 + rho_22)
assert sp.simplify(rho.trace() - (A * rho).trace() - 2 * (rho[1, 1] + rho[2, 2])) == 0
print("L1-L7 pass (omega symbolic)")
