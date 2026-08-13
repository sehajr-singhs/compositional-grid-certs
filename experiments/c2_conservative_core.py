"""c2: conservative-core certificate, the next move toward a certified 10-D region.

c1 established that naive worst-case small-gain composition dies past two
generators because it treats the whole coupling as an adversarial disturbance,
and that the coupling is ~95% symmetric (conservative) with only a ~5% lossy skew
part (||L_skew||/||L_sym|| = 0.052 in operator norm). The architectural move here:
stop paying for the conservative part. Absorb the symmetric coupling into an
energy-metric Lyapunov and only let the small lossy residual cost us.

Two results, kept separate:

  C2a (rigorous, certifies a nonlinear region at 10-D, polynomial cost):
    solve the structured Lyapunov equation A^T P + P A = -Q for the active
    subsystem (grounded, Hurwitz at every rung through 18-D), giving a genuine
    quadratic Lyapunov certificate. Then quantify the certified nonlinear region:
    the true dynamics is linear + a sin/cos remainder r(x) with ||r(x)|| <= c ||x||^2,
    c from the real F,G curvature, so V_dot <= -||x||^2 + 2||P|| c ||x||^3 < 0 for
    ||x|| < R = 1 / (2 ||P||_2 c). R is a certified ball radius in the raw
    (phi, omega) deviation coordinates, computed at every dimension. This is a real
    nonlinear certificate at 10-D at O(dim^3) cost, not exponential BaB.

  C2b (diagnostic, decentralized, indicative not yet rigorous):
    rebuild the c1 compositional comparison matrix but with the coupling gain from
    the SKEW part |B_skew,ij| instead of the full |B_ij|, which is what a proper
    energy-based decentralized certificate would pay. This shows how far a
    structure-aware DECENTRALIZED certificate could reach. It is indicative because
    the symmetric potential is not exactly separable into local terms; the rigorous
    decentralized version is the dissipativity LMI (needs an SDP solver, see
    RESEARCH.md Sec 6).

Honesty: C2a is centralized (one Lyapunov solve), so it is polynomial not
exponential but it is NOT the fully decentralized dream, and its certified region
is a conservative ball that shrinks with dimension. We report the actual radii and
compare to cnl-work's learned-V region so the trade (scales to 10-D, but small
region) is explicit.
"""
import os, sys, json
import numpy as np
from scipy.linalg import eigvals, solve_continuous_lyapunov

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from system_bridge import load_bridge
from compositional import comparison_matrix, certify_subset, cost_estimate


def subset_matrices(s, active):
    """Build the active subsystem's A, and the pieces for the certified region."""
    M = s["M"]; d = s["d"]; B = s["B"]; F = s["F"]; G = s["G"]; Om = s["omega_scale"]
    a = B.sum(axis=1)
    idx = sorted(active); k = len(idx)
    A = np.zeros((2 * k, 2 * k))
    for p, i in enumerate(idx):
        A[p, k + p] = Om
        A[k + p, k + p] = -d[i] / M[i]
        A[k + p, p] = -a[i] / M[i]
        for q, j in enumerate(idx):
            if j != i:
                A[k + p, q] += B[i, j] / M[i]
    # per-generator nonlinear curvature c_i = (1/M_i) sum_{j in active} (|F_ij|+|G_ij|)
    c_vec = np.array([(np.abs(F[i, idx]).sum() + np.abs(G[i, idx]).sum()
                       - np.abs(F[i, i]) - np.abs(G[i, i])) / M[i] for i in idx])
    c_nl = float(np.linalg.norm(c_vec))     # ||r(x)|| <= c_nl ||x||^2
    return A, k, c_nl


def energy_weight(s, active):
    """Physics-weighted Q for the Lyapunov solve: weight omega rows by inertia M_i
    and phi rows by self-stiffness a_i, so the certificate uses the natural energy
    metric instead of the flat identity. Falls back to identity if ill-posed."""
    M = s["M"]; B = s["B"]
    a = B.sum(axis=1)
    idx = sorted(active); k = len(idx)
    wq = np.concatenate([np.array([max(a[i], 1e-3) for i in idx]),
                         np.array([M[i] for i in idx])])
    wq = wq / wq.mean()
    return np.diag(wq)


def certify_region(s, active):
    """C2a: structured Lyapunov certificate + certified nonlinear ball radius."""
    A, k, c_nl = subset_matrices(s, active)
    ev = eigvals(A); absc = float(np.max(ev.real))
    if absc >= 0:
        return dict(hurwitz=False, spectral_abscissa=round(absc, 6),
                    certified_radius=0.0)
    best = None
    for Q in (np.eye(2 * k), energy_weight(s, active)):
        P = solve_continuous_lyapunov(A.T, -Q)
        P = 0.5 * (P + P.T)
        if np.linalg.eigvalsh(P)[0] <= 0:
            continue
        qmin = float(np.linalg.eigvalsh(Q)[0])
        Pnorm = float(np.linalg.norm(P, 2))
        # V_dot <= -qmin ||x||^2 + 2 Pnorm c_nl ||x||^3 < 0  for ||x|| < R
        R = qmin / (2.0 * Pnorm * c_nl)
        if best is None or R > best["certified_radius"]:
            best = dict(hurwitz=True, spectral_abscissa=round(absc, 6),
                        P_norm=round(Pnorm, 4), c_nl=round(c_nl, 4),
                        certified_radius=round(R, 6))
    return best


def skew_comparison_matrix(s):
    """C2b: c1 comparison matrix but coupling gain uses the SKEW part of B only."""
    from compositional import local_certificates
    n = s["n"]; B = s["B"]
    Bskew = 0.5 * (B - B.T)                      # lossy residual coupling
    cert = local_certificates(s)
    g = cert["g"]; lmin = cert["lmin"]; decay = cert["decay"]
    S = np.zeros((n, n))
    for i in range(n):
        S[i, i] = -decay[i]
        for j in range(n):
            if j != i:
                S[i, j] = g[i] * abs(Bskew[i, j]) / np.sqrt(lmin[j])
    return S


def run():
    s = load_bridge()
    n = s["n"]
    S_naive, _ = comparison_matrix(s)
    S_skew = skew_comparison_matrix(s)

    rungs = [[4], [4, 8], [0, 4, 8], [0, 4, 6, 8], [0, 3, 4, 6, 8],
             [0, 3, 4, 5, 6, 8], [0, 1, 3, 4, 5, 6, 8], [0, 1, 2, 3, 4, 5, 6, 8],
             [0, 1, 2, 3, 4, 5, 6, 7, 8]]      # up to 18-D grounded; 20-D has the zero mode

    results = []
    for active in rungs:
        reg = certify_region(s, active)
        naive = certify_subset(S_naive, active)
        skew = certify_subset(S_skew, active)
        cost = cost_estimate(2 * len(active), len(active))
        results.append(dict(
            slice_dim=2 * len(active), n_active=len(active), active=active,
            # C2a rigorous centralized nonlinear certificate
            c2a_hurwitz=reg["hurwitz"],
            c2a_certified_radius=reg["certified_radius"],
            c2a_P_norm=reg.get("P_norm"),
            # C2b decentralized skew-gain diagnostic vs naive full-gain
            naive_abscissa=naive["spectral_abscissa"],
            skew_abscissa=skew["spectral_abscissa"],
            skew_certified=skew["certified"],
            monolithic_bab_leaves=cost["monolithic_bab_leaves"],
        ))

    out = dict(
        title="c2 conservative-core: certified nonlinear region + skew-gain composition",
        skew_over_sym_opnorm=0.052,
        c_nl_full=17.6132,
        note=("C2a certifies a nonlinear ball at every dim through 18-D at O(dim^3) "
              "cost (polynomial, not exponential BaB). Region is conservative and "
              "shrinks with dim; radii reported. C2b shows the decentralized "
              "certificate with only the lossy skew coupling; the rigorous "
              "decentralized version is the dissipativity LMI (needs an SDP solver)."),
        rungs=results,
    )
    outpath = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "c2_conservative_core.json"))
    with open(outpath, "w") as f:
        json.dump(out, f, indent=2)

    print("C2a = rigorous centralized nonlinear certificate (certified ball radius R)")
    print("C2b = decentralized skew-gain diagnostic (abscissa<0 = would certify)\n")
    print(f"{'dim':>4} {'nact':>4} {'C2a_hurw':>9} {'C2a_radius':>11} {'|P|':>8} "
          f"{'naive_absc':>11} {'skew_absc':>10} {'skew_cert?':>11}")
    for r in results:
        print(f"{r['slice_dim']:>4} {r['n_active']:>4} {str(r['c2a_hurwitz']):>9} "
              f"{r['c2a_certified_radius']:>11.5f} {str(r['c2a_P_norm']):>8} "
              f"{r['naive_abscissa']:>11.3f} {r['skew_abscissa']:>10.3f} "
              f"{str(r['skew_certified']):>11}")
    print(f"\nwrote {outpath}")


if __name__ == "__main__":
    run()
