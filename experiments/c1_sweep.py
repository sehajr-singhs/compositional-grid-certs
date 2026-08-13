"""c1: the dimensional climb, compositional certificate vs the monolithic wall.

For active sets of growing size (the same slice idea as cnl-work, but certified
compositionally), we report at each dimension:
  - certified?  (comparison matrix S_A Hurwitz)
  - spectral abscissa (the margin; < 0 = certified)
  - the binding generator
  - proof cost: compositional local leaves + compose flops vs monolithic BaB leaves

We also run two honesty guards:
  1. full-linearization Hurwitz check: the true 20-D linear system IS stable, so
     any compositional NON-certification is conservatism of worst-case
     decentralized composition, not a real instability. We print both so the two
     are never blurred.
  2. naive vs optimized local certificate: optimizing each 2-D local Lyapunov's
     weighting (condition number) is the first honest lever; we report how much
     abscissa it buys, and how far short it still falls. That gap is the exact
     motivation for the dissipativity rung (see RESEARCH.md).

Nothing here is trained or sampled; it is deterministic linear algebra on the
real NE39 lossy constants. It runs in well under a second.
"""
import os, sys, json
import numpy as np
from scipy.linalg import eigvals, solve_continuous_lyapunov

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from system_bridge import load_bridge
from compositional import (local_models, local_certificates, comparison_matrix,
                           certify_subset, cost_estimate)


def full_linearization_hurwitz(s):
    """Assemble the true 2n x 2n linearized closed loop and check stability.

    x = [phi(n), omega(n)];  phi_dot = Omega omega;
    M omega_dot = -D omega - L phi, with L the linearized angle Laplacian
    L_ii = a_i = sum_j B_ij, L_ij = -B_ij.  This is the ground truth the
    compositional certificate is trying to prove without forming it.
    """
    n = s["n"]; M = s["M"]; d = s["d"]; B = s["B"]; Om = s["omega_scale"]
    a = B.sum(axis=1)
    L = -B.copy(); np.fill_diagonal(L, a)
    A = np.zeros((2 * n, 2 * n))
    A[:n, n:] = Om * np.eye(n)
    A[n:, :n] = -(L / M[:, None])
    A[n:, n:] = -np.diag(d / M)
    ev = eigvals(A)
    return float(np.max(ev.real)), A


def pinned_subsystem_abscissa(s, active):
    """Ground-truth stability of the active subsystem with the rest pinned at
    equilibrium: build the true 2|A| x 2|A| linear dynamics (pinned generators
    contribute zero coupling) and return its spectral abscissa. This is the
    target the compositional certificate is allowed to reach: if this is < 0 the
    slice IS certifiable in principle, so any positive compositional abscissa is
    pure conservatism, and this number is how much a better composition must close.
    """
    M = s["M"]; d = s["d"]; B = s["B"]; Om = s["omega_scale"]
    a = B.sum(axis=1)
    idx = sorted(active); k = len(idx)
    A = np.zeros((2 * k, 2 * k))
    for p, i in enumerate(idx):
        A[p, k + p] = Om                                  # phi_dot = Omega omega
        A[k + p, k + p] = -d[i] / M[i]                    # -d omega
        A[k + p, p] = -a[i] / M[i]                        # -a phi_i (self stiffness)
        for qq, j in enumerate(idx):
            if j == i:
                continue
            A[k + p, qq] += B[i, j] / M[i]                # +B_ij phi_j (in-set coupling)
    ev = eigvals(A)
    return float(np.max(ev.real))


def optimized_local_certificates(s, q_grid=None):
    """Per-subsystem: scan Q_i = diag(q, 1) to maximize the local ratio that
    controls composition, decay_i * sqrt(lambda_min(P_i)) (large decay AND a
    well-conditioned P_i lower the subsystem's row in S and its exported gain).
    Returns the same cert dict shape as local_certificates."""
    if q_grid is None:
        q_grid = np.geomspace(0.05, 20.0, 40)
    n = s["n"]
    A, a = local_models(s)
    e2 = np.array([0.0, 1.0])
    P = np.zeros((n, 2, 2)); lmin = np.zeros(n); lmax = np.zeros(n)
    g = np.zeros(n); decay = np.zeros(n)
    for i in range(n):
        best = None
        for q in q_grid:
            Q = np.diag([q, 1.0])
            Pi = solve_continuous_lyapunov(A[i].T, -Q)
            Pi = 0.5 * (Pi + Pi.T)
            w = np.linalg.eigvalsh(Pi)
            if w[0] <= 0:
                continue
            dec = float(np.linalg.eigvalsh(Q)[0]) / (2.0 * w[-1])
            score = dec * np.sqrt(w[0])           # want both large
            if best is None or score > best[0]:
                best = (score, Pi, w[0], w[-1], dec)
        _, Pi, l0, l1, dec = best
        P[i] = Pi; lmin[i] = l0; lmax[i] = l1
        g[i] = np.linalg.norm(Pi @ e2) / (s["M"][i] * np.sqrt(l0))
        decay[i] = dec
    return dict(A=A, a=a, P=P, lmin=lmin, lmax=lmax, g=g, decay=decay)


def run():
    s = load_bridge()
    n = s["n"]

    abscissa_full, _ = full_linearization_hurwitz(s)

    S_naive, cert_naive = comparison_matrix(s)
    cert_opt = optimized_local_certificates(s)
    S_opt, _ = comparison_matrix(s, cert_opt)

    # rung order mirrors SCALING.md: grow the active set toward the full grid
    rungs = [
        [4],                          # 2-D
        [4, 8],                       # 4-D
        [0, 4, 8],                    # 6-D
        [0, 4, 6, 8],                 # 8-D
        [0, 3, 4, 6, 8],              # 10-D
        [0, 3, 4, 5, 6, 8],           # 12-D
        [0, 1, 3, 4, 5, 6, 8],        # 14-D
        [0, 1, 2, 3, 4, 5, 6, 8],     # 16-D
        [0, 1, 2, 3, 4, 5, 6, 7, 8],  # 18-D
        list(range(n)),               # 20-D full
    ]

    results = []
    for active in rungs:
        naive = certify_subset(S_naive, active)
        opt = certify_subset(S_opt, active)
        target = pinned_subsystem_abscissa(s, active)
        cost = cost_estimate(naive["slice_dim"], len(active))
        results.append(dict(
            slice_dim=naive["slice_dim"], n_active=len(active), active=active,
            target_abscissa=round(target, 6),        # true subsystem, <0 = stable
            target_stable=bool(target < 1e-6),
            naive_certified=naive["certified"],
            naive_abscissa=naive["spectral_abscissa"],
            opt_certified=opt["certified"],
            opt_abscissa=opt["spectral_abscissa"],
            conservatism_gap=round(opt["spectral_abscissa"] - target, 6),
            binding_generator=opt["binding_generator"],
            monolithic_bab_leaves=cost["monolithic_bab_leaves"],
            compositional_leaves=cost["compositional_local_leaves"] + cost["compositional_compose_flops"],
            speedup=cost["speedup_leaves"],
        ))

    out = dict(
        system="NE39 Kron-reduced lossy (10 gen), physics from cnl-work",
        coupling_density=1.0,
        full_linearization_spectral_abscissa=round(abscissa_full, 6),
        full_linearization_hurwitz=bool(abscissa_full < 0),
        note=("full linearization is the GROUND TRUTH: it is stable. Any "
              "compositional non-certification below is worst-case decentralized "
              "conservatism, not instability."),
        rungs=results,
    )
    outpath = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "c1_sweep.json"))
    with open(outpath, "w") as f:
        json.dump(out, f, indent=2)

    # console report
    print(f"full 20-D linearization: spectral abscissa {abscissa_full:.4f}  "
          f"Hurwitz={abscissa_full < 0}  (ground truth: the grid IS stable)\n")
    print(f"{'dim':>4} {'nact':>4} {'target':>8} {'opt_absc':>9} {'gap':>8} "
          f"{'cert?':>6} {'bind':>5} {'mono_leaves':>13} {'speedup':>11}")
    for r in results:
        print(f"{r['slice_dim']:>4} {r['n_active']:>4} {r['target_abscissa']:>8.3f} "
              f"{r['opt_abscissa']:>9.3f} {r['conservatism_gap']:>8.3f} "
              f"{str(r['opt_certified']):>6} {r['binding_generator']:>5} "
              f"{r['monolithic_bab_leaves']:>13.3e} {r['speedup']:>11.3e}")
    print(f"\nwrote {outpath}")


if __name__ == "__main__":
    run()
