"""Compositional certificate for the lossy swing model.

The idea, and why it scales where the monolithic slice climb does not.

The monolithic certificate (cnl-work) proves one Lyapunov function V(x) over a
2N-dimensional box by branch-and-bound. Covering that box costs (cells)^(2N):
exponential, which is the wall the dimensional climb hits.

Here we never form the 2N-D object. We split the grid into N per-generator
subsystems, each with 2-D deviation state y_i = (phi_i, omega_i):

    phi_dot_i   = Omega * omega_i
    M_i omega_dot_i = -d_i omega_i - a_i phi_i + sum_{j!=i} B_ij phi_j
                    = A_i y_i  (local)      + coupling input w_i

with a_i = sum_{j!=i} B_ij the self-stiffness, A_i the local 2x2 system matrix,
and w_i = (1/M_i) sum_j B_ij phi_j the disturbance the neighbours inject.

Each subsystem gets a LOCAL quadratic ISS-Lyapunov V_i = y_i^T P_i y_i, P_i from
the 2x2 Lyapunov equation A_i^T P_i + P_i A_i = -I. With r_i = sqrt(V_i) the ISS
decrease condition composes into a linear comparison system r_dot <= S r, S
Metzler:

    S_ii = -1 / (2 lambda_max(P_i))
    S_ij = ( |P_i e2| / (M_i sqrt(lambda_min(P_i))) ) * |B_ij| / sqrt(lambda_min(P_j))

The interconnection is certified globally (exponentially) stable over the active
set A when S restricted to A is Hurwitz, i.e. max Re eig(S_A) < 0, equivalently
-S_A is a nonsingular M-matrix (Siljak connective stability / vector Lyapunov).

Cost: N local 2x2 solves + one |A|x|A| eigenvalue test. Polynomial in N. The
per-subsystem certificate is a fixed 2-D object whose verification cost does NOT
grow with N. That is the whole point: we trade one exponential proof for N cheap
local proofs plus one linear-algebra coupling test.

This module is the linear/quadratic rung: it is exact for the linearization at
the operating point and certifies a neighbourhood of it. The neural ISS-Lyapunov
rung (larger local decay, tighter gains, CROWN-verified nonlinear region) is the
follow-on in iss_train.py; it plugs into the SAME comparison test.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, eigvals


def local_models(s):
    """Build per-generator local 2x2 system matrices A_i from the linearization."""
    n = s["n"]; M = s["M"]; d = s["d"]; B = s["B"]; Om = s["omega_scale"]
    a = B.sum(axis=1)                       # self-stiffness a_i = sum_j B_ij
    A = np.zeros((n, 2, 2))
    for i in range(n):
        A[i] = np.array([[0.0, Om],
                         [-a[i] / M[i], -d[i] / M[i]]])
    return A, a


def local_certificates(s):
    """Solve the local quadratic ISS-Lyapunov for every generator.

    Returns per-generator P_i, lambda_min/max(P_i), the ISS input-gain factor
    g_i = |P_i e2| / (M_i sqrt(lambda_min P_i)), and local decay 1/(2 lambda_max).
    Raises if any local subsystem is not Hurwitz (should not happen at a stable eq).
    """
    n = s["n"]
    A, a = local_models(s)
    e2 = np.array([0.0, 1.0])
    P = np.zeros((n, 2, 2)); lmin = np.zeros(n); lmax = np.zeros(n); g = np.zeros(n)
    decay = np.zeros(n)
    for i in range(n):
        # A_i must be Hurwitz for P_i > 0 to exist
        ev = eigvals(A[i])
        if np.max(ev.real) >= 0:
            raise ValueError(f"local subsystem {i} not Hurwitz: eig={ev}")
        # A^T P + P A = -Q, Q = I  ->  solve_continuous_lyapunov(A^T, -Q)
        Pi = solve_continuous_lyapunov(A[i].T, -np.eye(2))
        Pi = 0.5 * (Pi + Pi.T)
        w = np.linalg.eigvalsh(Pi)
        P[i] = Pi; lmin[i] = w[0]; lmax[i] = w[-1]
        g[i] = np.linalg.norm(Pi @ e2) / (s["M"][i] * np.sqrt(w[0]))
        decay[i] = 1.0 / (2.0 * w[-1])
    return dict(A=A, a=a, P=P, lmin=lmin, lmax=lmax, g=g, decay=decay)


def comparison_matrix(s, cert=None):
    """Assemble the Metzler comparison matrix S (full n x n)."""
    if cert is None:
        cert = local_certificates(s)
    n = s["n"]; B = s["B"]; g = cert["g"]; lmin = cert["lmin"]; decay = cert["decay"]
    S = np.zeros((n, n))
    for i in range(n):
        S[i, i] = -decay[i]
        for j in range(n):
            if j == i:
                continue
            S[i, j] = g[i] * abs(B[i, j]) / np.sqrt(lmin[j])
    return S, cert


def certify_subset(S, active):
    """Compositional certificate for an active-generator subset.

    active: list of 0-indexed generators that vary; the rest are pinned at
    equilibrium and inject no disturbance, so we test the S submatrix on `active`.
    Returns verdict dict: certified iff spectral abscissa (max Re eig) < 0.
    """
    idx = np.array(sorted(active))
    Sa = S[np.ix_(idx, idx)]
    ev = eigvals(Sa)
    abscissa = float(np.max(ev.real))
    # binding subsystem: the one whose row is closest to violating (max row-sum
    # of off-diagonal gain minus its own decay -> Gershhorin proxy for the tight one)
    row_slack = -np.diag(Sa) - (Sa.sum(axis=1) - np.diag(Sa))   # decay - incoming gain
    binding = int(idx[int(np.argmin(row_slack))])
    return dict(
        active=[int(i) for i in idx],
        slice_dim=2 * len(idx),
        certified=bool(abscissa < 0),
        spectral_abscissa=round(abscissa, 6),
        margin=round(-abscissa, 6),
        min_row_slack=round(float(row_slack.min()), 6),
        binding_generator=binding,
    )


# --- honest cost accounting: compositional vs monolithic --------------------
def cost_estimate(slice_dim, n_active, cells_per_dim=8):
    """Order-of-magnitude proof cost.

    Monolithic input-space BaB must resolve a `slice_dim`-D box; to a fixed
    fineness that is cells_per_dim ** slice_dim leaf boxes, each needing a CROWN
    bound. Compositional does n_active local 2-D certificates (each a fixed
    cells_per_dim**2 leaves, independent of n_active) plus one n_active**3
    eigenvalue solve.
    """
    monolithic_leaves = float(cells_per_dim) ** slice_dim
    compositional_leaves = float(n_active) * (float(cells_per_dim) ** 2)
    compose_flops = float(n_active) ** 3
    return dict(
        monolithic_bab_leaves=monolithic_leaves,
        compositional_local_leaves=compositional_leaves,
        compositional_compose_flops=compose_flops,
        speedup_leaves=monolithic_leaves / (compositional_leaves + compose_flops),
    )


if __name__ == "__main__":
    from system_bridge import load_bridge
    s = load_bridge()
    S, cert = comparison_matrix(s)
    n = s["n"]
    print("local decay 1/(2 lambda_max P_i):", np.round(cert["decay"], 4))
    print("local ISS gain g_i:", np.round(cert["g"], 4))
    full = certify_subset(S, list(range(n)))
    print("\nFULL 20-D (all 10 generators active):")
    for k, v in full.items():
        print(f"  {k}: {v}")
