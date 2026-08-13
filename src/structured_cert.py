"""Closed-form, physics-structured Lyapunov certificate that isolates the lossy
skew coupling. This is the rigorous backbone that upgrades c2's indicative
skew-gain result (C2b) to a proof, with no SDP solver, only an eigenvalue check.

For an active subsystem with state x = [phi, omega], the linearized closed loop is
A = [[0, Omega I], [-M^{-1} L, -M^{-1} D]], L = L_sym + L_skew the linearized
angle stiffness. Take the physics-structured metric

    P = [[ L_sym / Omega ,  eps M ],
         [ eps M         ,  M     ]]

kinetic energy in the inertia M, potential energy in the SYMMETRIC stiffness
L_sym, plus an inertia-weighted cross term eps M that injects the missing
angle-damping. Then, with W = A^T P + P A,

    W = [[ -2 eps L_sym ,  L_skew - eps D ],
         [ -L_skew - eps D ,  2(eps Omega M - D) ]].

The entire symmetric coupling L_sym has moved into the negative-definite (1,1)
block; the only off-diagonal coupling left in W is L_skew, the lossy residual.
The certificate is valid (V decreasing) exactly when P > 0 and W < 0, both plain
symmetric-eigenvalue checks:

    P > 0  <=  L_sym > 0  and  eps^2 < lambda_min(L_sym/Omega)/lambda_max(M)
    W < 0  needs eps < min_i d_i/(Omega M_i)  and the L_skew coupling small enough,
           which is why it holds far past where full-coupling small-gain dies.

This is rigorous (a genuine quadratic Lyapunov function for the linearization) and
decentralization-friendly: P is block structured with a diagonal inertia metric, a
symmetric-stiffness potential, and a diagonal cross term.
"""
import numpy as np


def subset_linearization(s, active):
    """Return idx, k, M_a, D_a, L, L_sym, L_skew, A for the active subsystem."""
    M = s["M"]; d = s["d"]; B = s["B"]; Om = s["omega_scale"]
    a = B.sum(axis=1)
    idx = sorted(active); k = len(idx)
    Ma = np.diag(M[idx]); Da = np.diag(d[idx])
    L = np.zeros((k, k))
    for p, i in enumerate(idx):
        L[p, p] = a[i]
        for q, j in enumerate(idx):
            if j != i:
                L[p, q] = -B[i, j]
    Ls = 0.5 * (L + L.T); Lk = 0.5 * (L - L.T)
    A = np.zeros((2 * k, 2 * k))
    A[:k, k:] = Om * np.eye(k)
    A[k:, :k] = -np.linalg.solve(Ma, L)
    A[k:, k:] = -np.linalg.solve(Ma, Da)
    return dict(idx=idx, k=k, Ma=Ma, Da=Da, L=L, Ls=Ls, Lk=Lk, A=A)


def structured_certificate(s, active, n_eps=80):
    """Search eps for a valid P>0, W<0; return the certificate with best W margin."""
    lin = subset_linearization(s, active)
    k = lin["k"]; Ma = lin["Ma"]; Da = lin["Da"]; Ls = lin["Ls"]; A = lin["A"]
    Om = s["omega_scale"]
    ls_min = float(np.linalg.eigvalsh(Ls)[0])
    d_idx = np.diag(Da); M_idx = np.diag(Ma)
    eps_cap = float(np.min(d_idx / (Om * M_idx)))
    best = None
    for eps in np.linspace(1e-4, 0.99 * eps_cap, n_eps):
        P = np.block([[Ls / Om, eps * Ma], [eps * Ma, Ma]])
        p_min = float(np.linalg.eigvalsh(P)[0])
        if p_min <= 0:
            continue
        W = A.T @ P + P @ A
        w_max = float(np.linalg.eigvalsh(0.5 * (W + W.T))[-1])
        if w_max < 0 and (best is None or w_max < best["W_max_eig"]):
            best = dict(eps=round(eps, 5), P=P, P_min_eig=round(p_min, 6),
                        W_max_eig=round(w_max, 6), Ls_min_eig=round(ls_min, 6),
                        eps_cap=round(eps_cap, 5))
    return dict(active=[int(i) for i in lin["idx"]], slice_dim=2 * k,
                Ls_pd=bool(ls_min > 0), certified=best is not None,
                cert=best, lin=lin)


if __name__ == "__main__":
    from system_bridge import load_bridge
    s = load_bridge()
    r = structured_certificate(s, [0, 3, 4, 6, 8])
    print("10-D structured energy certificate:")
    print("  L_sym PD:", r["Ls_pd"], " certified:", r["certified"])
    if r["certified"]:
        c = r["cert"]
        print(f"  eps={c['eps']} (cap {c['eps_cap']})  P_min_eig={c['P_min_eig']}"
              f"  W_max_eig={c['W_max_eig']}  (both signs correct = rigorous proof)")
