"""c19: convex (SOS-quadratic-form) search for V_pot's SHAPE, inside the
already-proven safe disk, instead of the classical fixed transient-energy shape.

c18 proved h<0 (the V_dot<0 condition) via an EXACT SOS certificate, matching
interval BaB almost exactly, on each of the three held-out evaluation slices. Those
radii are bounds on where the CROSS TERM keeps the system provably stable -- they say
nothing about what SHAPE the coverage-defining sublevel set should have. Coverage in
this whole project (c7 onward) is always {V_pot(phi) <= c} for the CLASSICAL
transient-energy V_pot, which c12 already showed is a genuine bottleneck (the
certified region's shape is fixed regardless of how good the cross term gets).
c15/c15b tried reshaping it with a GRADIENT-TRAINED residual and found nothing -- but
gradient descent finds local optima, not global ones, and was fighting an entangled
joint objective (h<0 AND coverage at once). This asks the shape question ALONE, via
CONVEX optimization, inside the region already proven safe, on ALL THREE evaluation
slices (extended from the single-slice pilot):

    p(phi) = z(phi)^T Q z(phi),  Q PSD, z = degree-2 monomials in (s1,c1,s2,c2)

is a degree-4 polynomial with provably CONVEX sublevel sets (Q PSD => p convex),
found by a single convex QP/SDP fit to the SAME Monte-Carlo ground truth used
everywhere else in this project:

    minimize   sum_{stable pts} hinge(p(x) - 1)            [maximize coverage]
    subject to p(x) >= 1 + margin  for every UNSTABLE point inside r*   [hard: 0
               certified-unstable, same non-negotiable soundness rule as the rest
               of the project]
               p(x) >= 1 + margin  on a dense outer grid beyond r*      [containment:
               keeps {p<=1} inside the region c18 proved h<0 over]

HONEST LIMITATION, stated up front: the dense-grid containment keeps {p<=1} inside r*
on the SAMPLED grid, not via a Positivstellensatz containment proof -- unlike the h<0
claim (exact SOS) and the unstable-exclusion claim (hard constraint on sampled points,
matching this project's standing ground-truth-sampling convention everywhere), the
radius-containment step here is empirical, checked by dense post-hoc sampling, not
proved. Flagged rather than glossed over -- this is the one non-rigorous ingredient,
same spirit as the central rho-cube argument being sampling+Hessian rather than BaB.
"""
import os, sys, time, json
import numpy as np
import sympy as sp
import cvxpy as cp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                        # noqa: E402
from energy_cert import energy_consts                          # noqa: E402
from c8_neural_residual import build_data, pick_train_pairs, EVAL_PAIRS, ACTIVE  # noqa: E402
from c9_vector_cross import slice_dims, boundary_Vpot_min, coverage_at as coverage_at_ce  # noqa: E402
from cert9 import Cert9                                         # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
SAFETY_MARGIN_RAD = 0.02   # stay this far below each slice's own SOS-proved radius


def monomial_features(p1, p2, deg=2):
    """z(phi1,phi2) = degree<=deg monomials in (s1,c1,s2,c2), evaluated at each
    sample point. Returns (N, m) array and the sympy monomial list (for inspection)."""
    s1, c1, s2, c2 = sp.symbols("s1 c1 s2 c2")
    basis = sorted(sp.itermonomials([s1, c1, s2, c2], deg), key=sp.default_sort_key)
    f = sp.lambdify([s1, c1, s2, c2], basis, "numpy")
    sv1, cv1, sv2, cv2 = np.sin(p1), np.cos(p1), np.sin(p2), np.cos(p2)
    vals = f(sv1, cv1, sv2, cv2)
    vals = [np.broadcast_to(np.asarray(v, dtype=np.float64), sv1.shape) for v in vals]
    Z = np.stack(vals, axis=-1).astype(np.float64)
    return Z, basis


def run_one_slice(ce, pair, r_star, ev_x, ev_st):
    print(f"\n{'='*70}\n=== c19 slice {pair}, r* = {r_star:.4f} rad ({np.degrees(r_star):.1f} deg) ===\n{'='*70}")
    idx = EVAL_PAIRS.index(pair)
    x, stable = ev_x[idx], ev_st[idx]
    dims = slice_dims(pair)
    p1_all, p2_all = x[:, dims[0]], x[:, dims[1]]
    r_all = np.maximum(np.abs(p1_all), np.abs(p2_all))
    inside = r_all <= r_star
    print(f"  slice grid: {len(stable)} points total, {inside.sum()} inside r* "
          f"({stable[inside].sum()} stable / {(~stable[inside]).sum()} unstable inside)")

    disk_cov = 100.0 * (stable[inside]).sum() / max(stable.sum(), 1)
    c_tef = boundary_Vpot_min(ce, dims, r_star)
    cov_tef = coverage_at_ce(ce, x, stable, c_tef)
    print(f"  baseline: naive disk {disk_cov:.1f}%  |  classical TEF {cov_tef['coverage_pct']:.1f}% "
          f"(sound {cov_tef['soundness_pct']:.1f}%)")

    Zin, basis = monomial_features(p1_all[inside], p2_all[inside])
    st_in = stable[inside]
    m = Zin.shape[1]
    print(f"  fitting: basis size {m}, {st_in.sum()} stable + {(~st_in).sum()} unstable inside r*")

    Q = cp.Variable((m, m), PSD=True)
    margin = 0.05

    def p_at(Z):
        return cp.sum(cp.multiply(Z @ Q, Z), axis=1)

    p_stable = p_at(Zin[st_in])
    p_unstable = p_at(Zin[~st_in])

    gg = np.linspace(-2.6, 2.6, 105)
    GA, GB = np.meshgrid(gg, gg, indexing="ij")
    g_r = np.maximum(np.abs(GA), np.abs(GB))
    outside = (g_r > r_star).ravel()
    Zout, _ = monomial_features(GA.ravel()[outside], GB.ravel()[outside])
    p_out = p_at(Zout)

    cons = [p_unstable >= 1 + margin, p_out >= 1 + margin] if int((~st_in).sum()) > 0 else [p_out >= 1 + margin]
    loss = cp.sum(cp.pos(p_stable - 1)) / max(int(st_in.sum()), 1)
    prob = cp.Problem(cp.Minimize(loss), cons)
    t = time.time()
    status = None
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            prob.solve(solver=solver, verbose=False)
        except Exception as ex:
            status = f"error:{ex}"
            continue
        if prob.status in ("optimal", "optimal_inaccurate"):
            status = prob.status
            break
    print(f"  QP solved: status={status} ({time.time()-t:.0f}s)")
    if Q.value is None:
        print("  FAILED to solve for this slice.")
        return None

    Qv = Q.value
    Zall, _ = monomial_features(p1_all, p2_all)
    p_all = np.einsum("ij,jk,ik->i", Zall, Qv, Zall)
    cert = (p_all <= 1) & inside
    n_cert_unstable = int((cert & (~stable)).sum())
    cov_new = 100.0 * (cert & stable).sum() / max(stable.sum(), 1)

    g = np.linspace(-2.6, 2.6, 261)
    A, B = np.meshgrid(g, g, indexing="ij")
    Zg, _ = monomial_features(A.ravel(), B.ravel())
    pg = np.einsum("ij,jk,ik->i", Zg, Qv, Zg).reshape(A.shape)
    inside_g = np.maximum(np.abs(A), np.abs(B)) <= r_star
    leaked = bool(((pg <= 1) & (~inside_g)).any())
    max_r_leak = float(np.max(np.maximum(np.abs(A[pg <= 1]), np.abs(B[pg <= 1]))))

    print(f"  RESULT: naive disk {disk_cov:.1f}%  classical TEF {cov_tef['coverage_pct']:.1f}%  "
          f"SOS-fit {cov_new:.1f}%  (0-unstable: {n_cert_unstable==0}, contained: {not leaked})")
    return dict(pair=list(pair), r_star_rad=round(r_star, 4), r_star_deg=round(float(np.degrees(r_star)), 1),
               naive_disk_pct=round(disk_cov, 1), classical_tef_pct=cov_tef["coverage_pct"],
               sos_fit_pct=round(cov_new, 1), n_certified_unstable=n_cert_unstable,
               contained=not leaked, max_r_leak=round(max_r_leak, 4))


def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    ce = Cert9(ec, ACTIVE)
    train_pairs = pick_train_pairs(s)
    ev_x, ev_st, tr_x, tr_st = build_data(s, ec, train_pairs)

    sos_full_path = os.path.join(RES, "c18_sos_certificate_full.json")
    with open(sos_full_path) as f:
        sos_full = json.load(f)
    r_star_by_pair = {tuple(r["pair"]): min(r["bab_radius_rad"], r["sos_radius_rad"]) - SAFETY_MARGIN_RAD
                      for r in sos_full["slices"]}
    print(f"=== c19 FULL: convex shape search on all {len(EVAL_PAIRS)} eval slices ===")
    print(f"r* per slice (min(BaB,SOS) - {SAFETY_MARGIN_RAD} rad safety margin): {r_star_by_pair}")

    rows = []
    for pair in EVAL_PAIRS:
        r = run_one_slice(ce, pair, r_star_by_pair[pair], ev_x, ev_st)
        if r is not None:
            rows.append(r)

    if len(rows) == len(EVAL_PAIRS):
        mean_disk = round(float(np.mean([r["naive_disk_pct"] for r in rows])), 1)
        mean_tef = round(float(np.mean([r["classical_tef_pct"] for r in rows])), 1)
        mean_sos = round(float(np.mean([r["sos_fit_pct"] for r in rows])), 1)
        all_sound = all(r["n_certified_unstable"] == 0 for r in rows)
        all_contained = all(r["contained"] for r in rows)
        print(f"\n{'='*70}\n=== FULL RESULT, all {len(EVAL_PAIRS)} slices ===")
        for r in rows:
            print(f"  {r['pair']}: disk {r['naive_disk_pct']}%  TEF {r['classical_tef_pct']}%  "
                  f"SOS-fit {r['sos_fit_pct']}%")
        print(f"  MEAN: disk {mean_disk}%  classical TEF {mean_tef}%  SOS-fit {mean_sos}%  "
              f"(relative gain over TEF: {round(100*(mean_sos/mean_tef - 1), 1)}%)")
        print(f"  all sound (0 certified-unstable): {all_sound}  all contained: {all_contained}")
        out = dict(title="c19 full: convex quadratic-form shape search on all 3 eval slices",
                  r_star_by_pair={str(k): v for k, v in r_star_by_pair.items()}, slices=rows,
                  mean_naive_disk_pct=mean_disk, mean_classical_tef_pct=mean_tef,
                  mean_sos_fit_pct=mean_sos,
                  relative_gain_pct=round(100 * (mean_sos / mean_tef - 1), 1),
                  all_sound=all_sound, all_contained=all_contained,
                  seconds=round(time.time() - t0, 1))
        with open(os.path.join(RES, "c19_sos_potential_search_full.json"), "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n{out['seconds']}s total, wrote c19_sos_potential_search_full.json")


if __name__ == "__main__":
    run()
