"""Floating-point check of the conditions of Sun, Kuang, and Dong (IEEE SMC
2017, doi:10.1109/SMC.2017.8122621) on this plant, target Phi+.
  a. -i[X, H2] = I - 4 rho_d is solvable for the local H2 = X1 + 2 Y2, and
     not for X1, X1 + X2, X1 + Y1, or the input (1, 1, 1, 0).
  b. H0 + H1 = omega ZZ + X1 - X2 (the offset u0 = (1, 0, -1, 0)) has Phi+
     as its only equilibrium in the even sector.

    python num_sun2017_transfer.py
"""
import numpy as np, itertools
I=np.eye(2);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1.,-1]).astype(complex)
k=np.kron
phi=np.array([1,0,0,1])/np.sqrt(2)   # Phi+ (our target)
rd=np.outer(phi,phi.conj())
def adsolve(H):
    # solve -i[Xm,H] = I-4rd for Hermitian Xm, least squares on vec
    n=4; A=-1j*(np.kron(np.eye(n),H.T)-np.kron(H,np.eye(n)))  # vec(XH - HX) row-major: vec(X H)=kron(I,H^T)vec X
    b=(np.eye(n)-4*rd).reshape(-1)
    x,res,rk,_=np.linalg.lstsq(A,b,rcond=None)
    return np.linalg.norm(A@x-b)
drives={'X1':k(X,I),'Y1':k(Y,I),'X2':k(I,X),'Y2':k(I,Y)}
print("residual of -i[X,H2]=I-4rd (0 = solvable):")
for c in [(1,0,0,0),(1,0,1,0),(1,0,0,2),(1,2,0,0),(1,0,2,0),(1,1,1,0),(0.3,0.7,1.1,1.9)]:
    H=sum(ci*D for ci,D in zip(c,drives.values()))
    print(c, round(adsolve(H),6))
w=1.0
for c in [(1,0,0,2),(0.3,0.7,1.1,1.9)]:
    H=w*k(Z,Z)+sum(ci*D for ci,D in zip(c,drives.values()))
    print("with omega ZZ",c, round(adsolve(H),6))
# Sun conditions: does H0+H1 = wZZ + offset u0=(1,0,-1,0) have Phi+ as unique equilibrium in the even sector?
H1=w*k(Z,Z)+k(X,I)-k(I,X)
print("H1 Phi+ =", np.round(H1@phi,6))
# commutant check in even sector S=span{00,11}: rho in S with [H1,rho]=0
P=np.zeros((4,2),complex);P[0,0]=1;P[3,1]=1
basis=[]
for M in [np.array([[1,0],[0,0]]),np.array([[0,0],[0,1]]),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]])]:
    basis.append(P@M@P.T)
A=np.array([(H1@B-B@H1).reshape(-1) for B in basis]).T
s=np.linalg.svd(A,compute_uv=False); print("sing vals (null dim = # zeros):",np.round(s,6))
