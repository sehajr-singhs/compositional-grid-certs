"""c18: a genuinely different verification method -- SOS / Positivstellensatz
certification instead of interval branch-and-bound, on the SAME physics.

Six independent architecture changes (c14-c17) inside the Lyapunov-BaB paradigm all
converged on ~15-25% coverage, including dropping the quadratic-in-omega restriction
entirely. This does not change the certificate SHAPE or the network; it changes the
PROOF TECHNIQUE. Interval BaB is a conservative, box-splitting relaxation of a
polynomial inequality -- it always pays SOME over-approximation penalty per box (c12
measured this directly: a "perfect" zero-relaxation verifier still only bought 0.5
points over what BaB already proves). A sum-of-squares (Positivstellensatz)
certificate is EXACT once found: if the SDP is feasible at a given degree, h < 0 is
PROVEN over the entire region with no box-splitting and no interval slack at all.

SCOPE, stated up front. This restricts to a single 2-D angle slice (matching exactly
what bab_certify_slice already proves over -- the rest of the 9-D state pinned at
equilibrium), because a full 9-D SOS/moment program is its own dimensionality wall
(matrix sizes grow as C(n+d,d) in the polynomial degree d and dimension n) and is not
attempted here. This tests whether SOS beats interval BaB on the IDENTICAL claim BaB
already makes, which is the fair, apples-to-apples question.

PHYSICS-TO-POLYNOMIAL LIFT. With only 2 angles varying (dims = the slice pair) and
the other 7 active generators pinned at equilibrium, every trig quantity in
Cert9.h(delta) becomes an exact polynomial in (s1,c1,s2,c2) = (sin phi1, cos phi1,
sin phi2, cos phi2), via product-to-sum identities (cos(a-b)=cos a cos b+sin a sin b,
etc.), constrained to the unit circle s_i^2+c_i^2=1. ONE established piece does NOT
fit this lift: the physics cross term Psi_i = eps*Delta_i uses the RAW angle
deviation, which has no polynomial relationship to (sin, cos) of itself. Replaced
here with Psi_i = eps*sin(phi_i) -- bounded, physically reasonable (sin(phi)~=phi for
small phi, same local damping role), and a genuine degree-1 polynomial in s_i. This
is a different baseline object than eps*Delta, so it is verified BOTH ways: by SOS
AND by the project's own interval BaB (`src/exact_field.SinCrossField`), on the exact
same polynomial, for a clean method-vs-method comparison.

With this Psi, Q = -diag(coff) + Omega*sym(M*dPsi/dphi) is DIAGONAL (Psi_i depends
only on its own phi_i), so h = c0 + (1/4) sum_i b_i^2/q_i has no matrix inversion --
just two phi-dependent scalars q_i = coff_i - Omega*eps*M_i*cos(phi_i) for the two
slice generators (all others constant). Multiplying through by 4*q_1*q_2 (both
provably positive) turns h<0 into an equivalent POLYNOMIAL inequality, avoiding
rational functions in the SOS program.
"""
import os, sys, time, itertools, json
import numpy as np
import sympy as sp
import cvxpy as cp
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                        # noqa: E402
from energy_cert import energy_consts                          # noqa: E402
from structured_cert import structured_certificate              # noqa: E402
from cert9 import Cert9, largest_proved_radius_slice             # noqa: E402
from exact_field import SinCrossField                            # noqa: E402
from c8_neural_residual import ACTIVE, REF, EVAL_PAIRS            # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
s1, c1, s2, c2 = sp.symbols("s1 c1 s2 c2")
VARS = [s1, c1, s2, c2]


# ============================================================ symbolic derivation
def build_symbolic_h(ec, active, dims, eps):
    """h(phi1,phi2) restricted to the slice, as an exact sympy polynomial in
    (s1,c1,s2,c2), using Psi_i = eps*sin(phi_i). Returns (H_poly, q1_poly, q2_poly)
    where H = 4*q1*q2*h is the denominator-cleared polynomial and q1,q2 are the two
    phi-dependent diagonal entries of -Q (both linear in c1, c2 respectively)."""
    n = ec["n"]; F = ec["F"]; G = ec["G"]; dstar = ec["dstar"]
    Om = ec["Om"]; coff = ec["coff"]; Pm = ec["Pm"]; M = ec["M"]
    i1, i2 = dims  # active-generator indices (0..n-1) of the two slice generators

    # cos(delta_m), sin(delta_m) for every generator m, as sympy expressions:
    # fixed generators get numeric constants; the two slice generators get the
    # angle-addition lift cos(dstar+phi)=cos(dstar)c - sin(dstar)s (exact identity).
    cosd = {}
    sind = {}
    for m in range(n):
        if m == i1:
            cosd[m] = np.cos(dstar[m]) * c1 - np.sin(dstar[m]) * s1
            sind[m] = np.sin(dstar[m]) * c1 + np.cos(dstar[m]) * s1
        elif m == i2:
            cosd[m] = np.cos(dstar[m]) * c2 - np.sin(dstar[m]) * s2
            sind[m] = np.sin(dstar[m]) * c2 + np.cos(dstar[m]) * s2
        else:
            cosd[m] = float(np.cos(dstar[m]))
            sind[m] = float(np.sin(dstar[m]))

    def cos_diff(i, m):
        return sp.expand(cosd[i] * cosd[m] + sind[i] * sind[m])

    def sin_diff(i, m):
        return sp.expand(sind[i] * cosd[m] - cosd[i] * sind[m])

    cosDstar = np.cos(dstar[:, None] - dstar[None, :])

    L = {}; P = {}
    for i in active:
        Li = 0
        Fsin_i = 0
        Gcos_i = 0
        for m in range(n):
            Li += G[i, m] * (cos_diff(i, m) - float(cosDstar[i, m]))
            Fsin_i += F[i, m] * sin_diff(i, m)
            Gcos_i += G[i, m] * cos_diff(i, m)
        Gcos_i -= float(G[i, i])
        L[i] = sp.expand(Li)
        P[i] = sp.expand(float(Pm[i]) - Fsin_i - Gcos_i)

    Psi = {i1: eps * s1, i2: eps * s2}
    b = {}
    for i in active:
        psi_i = Psi.get(i, 0)
        b[i] = sp.expand(-L[i] - float(coff[i]) * psi_i)
    c0 = sp.expand(sum(Psi.get(i, 0) * P[i] for i in active))

    q1 = float(coff[i1]) - Om * eps * float(M[i1]) * c1
    q2 = float(coff[i2]) - Om * eps * float(M[i2]) * c2

    # H = 4*q1*q2*h = 4*q1*q2*c0 + q2*b_{i1}^2 + q1*b_{i2}^2
    #                + q1*q2*sum_{other i} b_i^2/q_i_other
    # q_i_other = coff_i - Omega*eps*M_i, NOT plain coff_i: Psi_i=eps*sin(x_i) has
    # VALUE 0 at the pinned x_i=0 but its DERIVATIVE eps*cos(0)=eps is NOT zero, so
    # every active generator's diagonal Q entry is shifted by Omega*eps*M_i, not
    # just the two slice ones. Missing this was a real bug (caught by the sanity
    # check against Cert9.h, which applies SinCrossField's full Jacobian).
    H = 4 * q1 * q2 * c0 + q2 * b[i1] ** 2 + q1 * b[i2] ** 2
    for i in active:
        if i not in (i1, i2):
            q_other = float(coff[i]) - Om * eps * float(M[i])
            H += q1 * q2 * b[i] ** 2 / q_other
    H = sp.expand(H)
    # clear the circle constraint (s_i^2 = 1 - c_i^2) is NOT applied here -- kept as
    # a free polynomial in 4 vars, reduced modulo s1^2+c1^2=1, s2^2+c2^2=1 by the SOS
    # program itself (that is exactly what the lambda*h_i terms are for).
    return H, q1, q2


def numeric_sanity_check(s, ec, ACTIVE, dims, eps, H, n_pts=40, seed=0):
    """Evaluate H symbolically at random (phi1,phi2) and compare against 4*q1*q2*h
    computed by the EXISTING, already-validated Cert9.h with a SinCrossField Psi.
    This is the c9c-style discipline: verify a new derivation against the trusted
    one before using it for anything."""
    ce = Cert9(ec, ACTIVE)
    psi = SinCrossField(eps, len(ACTIVE))
    rng = np.random.default_rng(seed)
    p1 = rng.uniform(-1.2, 1.2, n_pts)
    p2 = rng.uniform(-1.2, 1.2, n_pts)
    d0, d1 = ACTIVE.index(dims[0]), ACTIVE.index(dims[1])
    worst = 0.0
    Hf = sp.lambdify(VARS, H, "numpy")
    for a in range(n_pts):
        x = torch.zeros(1, len(ACTIVE), dtype=torch.float64)
        x[0, d0] = p1[a]; x[0, d1] = p2[a]
        with torch.no_grad():
            h_ref = float(ce.h(x, psi)[0])
        q1v = float(ec["coff"][dims[0]]) - ec["Om"] * eps * float(ec["M"][dims[0]]) * np.cos(p1[a])
        q2v = float(ec["coff"][dims[1]]) - ec["Om"] * eps * float(ec["M"][dims[1]]) * np.cos(p2[a])
        H_ref = 4 * q1v * q2v * h_ref
        H_sym = float(Hf(np.sin(p1[a]), np.cos(p1[a]), np.sin(p2[a]), np.cos(p2[a])))
        worst = max(worst, abs(H_sym - H_ref) / max(1.0, abs(H_ref)))
    return worst


# =================================================================== SOS machinery
def poly_dict(expr, vars=VARS):
    """sympy expr -> {exponent_tuple: float coeff}, expanded and collected."""
    p = sp.Poly(sp.expand(expr), *vars)
    return {m: float(c) for m, c in zip(p.monoms(), p.coeffs())}


def monomial_basis(vars, deg):
    return sorted(sp.itermonomials(vars, deg), key=sp.default_sort_key)


def gram_coeffs(Qvar, basis, vars):
    """PSD variable Qvar over `basis` -> {exponent_tuple: cvxpy affine expr} for
    sigma = z^T Q z."""
    expos = [sp.Poly(m, *vars).monoms()[0] for m in basis]
    out = {}
    m = len(basis)
    for i in range(m):
        for j in range(m):
            e = tuple(a + b for a, b in zip(expos[i], expos[j]))
            out[e] = out.get(e, 0) + Qvar[i, j]
    return out


def free_poly_coeffs(Lvar, basis, vars):
    expos = [sp.Poly(m, *vars).monoms()[0] for m in basis]
    return {e: Lvar[k] for k, e in enumerate(expos)}


def mul_by_known(var_dict, known_dict):
    out = {}
    for e1, c_v in var_dict.items():
        for e2, c_k in known_dict.items():
            e = tuple(a + b for a, b in zip(e1, e2))
            out[e] = out.get(e, 0) + c_v * c_k
    return out


def add_dicts(*dicts):
    out = {}
    for d in dicts:
        for e, v in d.items():
            out[e] = out.get(e, 0) + v
    return out


def sos_certify_region(H, ineqs, eqs, deg_sigma0=6, solvers=(cp.CLARABEL, cp.SCS)):
    """Putinar-style certificate (first-order: sigma0 + sum sigma_k*g_k + sum lam_k*h_k,
    no cross-products between the g_k -- a valid subset of the full Positivstellensatz,
    sound at any degree, just possibly needing higher degree than the full form to find
    a certificate) that -H - gamma is nonnegative on {g_k >= 0 for all k} intersected
    with {h_k = 0 for all k}, MAXIMIZING the margin gamma. `ineqs`, `eqs`: lists of
    sympy expressions. Returns (feasible, status_or_reason, gamma_value_or_None)."""
    d0 = deg_sigma0
    basis0 = monomial_basis(VARS, d0 // 2)
    Q0 = cp.Variable((len(basis0), len(basis0)), PSD=True)
    gamma = cp.Variable()
    lhs = gram_coeffs(Q0, basis0, VARS)

    for g in ineqs:
        gd = poly_dict(g)
        gdeg = sp.Poly(g, *VARS).total_degree()
        bdeg = max(0, (d0 - gdeg) // 2)
        basis = monomial_basis(VARS, bdeg)
        Qk = cp.Variable((len(basis), len(basis)), PSD=True)
        lhs = add_dicts(lhs, mul_by_known(gram_coeffs(Qk, basis, VARS), gd))
    for h in eqs:
        hd = poly_dict(h)
        hdeg = sp.Poly(h, *VARS).total_degree()
        bdeg = max(0, d0 - hdeg)
        basis = monomial_basis(VARS, bdeg)
        Lk = cp.Variable(len(basis))
        lhs = add_dicts(lhs, mul_by_known(free_poly_coeffs(Lk, basis, VARS), hd))

    target = poly_dict(sp.expand(-H))
    zero_expo = tuple(0 for _ in VARS)
    target[zero_expo] = target.get(zero_expo, 0.0) - gamma   # -H - gamma, gamma a variable

    keys = set(lhs) | set(target)
    cons = []
    for e in keys:
        l = lhs.get(e, 0)
        t = target.get(e, 0.0)
        # both sides plain numbers (no SOS/multiplier term, and not the gamma slot)
        # -> check directly in Python instead of building a bare bool (the earlier
        # bug: `l == t` on two plain numbers is a Python bool, not a cvxpy
        # Constraint, and silently corrupted cp.Problem).
        if isinstance(l, (int, float)) and isinstance(t, (int, float)):
            if abs(float(l) - float(t)) > 1e-8:
                return False, f"infeasible_constant_mismatch@{e}: {l} != {t}", None
            continue
        cons.append(l == t)
    prob = cp.Problem(cp.Maximize(gamma), cons)
    last_err = None
    for solver in solvers:
        try:
            prob.solve(solver=solver, verbose=False)
        except Exception as ex:
            last_err = ex
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and gamma.value is not None:
            return float(gamma.value) > 0, prob.status, float(gamma.value)
    return False, f"all_solvers_failed:{last_err}", None


def sos_certify(H, r, rho=0.05, deg_sigma0=6, solvers=(cp.CLARABEL, cp.SCS)):
    """Certify H<0 over the SAME region interval BaB proves: the box |phi_i|<=r WITH
    the central square |phi_1|<=rho AND |phi_2|<=rho excluded (the near-equilibrium
    neighbourhood where h -> 0 exactly, covered everywhere else in this project by a
    separate local-Hessian argument, not by BaB or SOS -- no method can prove a
    strict margin including the equilibrium itself). The excluded square's complement
    is a UNION, {|phi1|>=rho} u {|phi2|>=rho}, covered by two separate SOS regions
    (each excludes the centre along one axis, free on the other) whose union is the
    full annulus; both must succeed at a given r for the annulus claim to hold."""
    h1 = s1 ** 2 + c1 ** 2 - 1
    h2 = s2 ** 2 + c2 ** 2 - 1
    inA = [c1 - np.cos(r), np.cos(rho) - c1, c2 - np.cos(r)]
    inB = [c2 - np.cos(r), np.cos(rho) - c2, c1 - np.cos(r)]
    okA, stA, gA = sos_certify_region(H, inA, [h1, h2], deg_sigma0, solvers)
    if not okA:
        return False, f"regionA:{stA}", gA
    okB, stB, gB = sos_certify_region(H, inB, [h1, h2], deg_sigma0, solvers)
    if not okB:
        return False, f"regionB:{stB}", gB
    return True, "optimal(A&B)", min(gA, gB)


def largest_sos_radius(H, r_lo=0.1, r_hi=2.2, iters=8, deg_sigma0=6):
    ok0, status0, g0 = sos_certify(H, r_lo, deg_sigma0=deg_sigma0)
    print(f"    [SOS] r_lo={r_lo:.3f} rad: ok={ok0} status={status0} gamma={g0}")
    if not ok0:
        return 0.0
    lo, hi = r_lo, r_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok, status, g = sos_certify(H, mid, deg_sigma0=deg_sigma0)
        print(f"    [SOS] r={mid:.3f} rad: ok={ok} status={status} gamma={g}")
        if ok:
            lo = mid
        else:
            hi = mid
    return lo


# --------------------------------------------------------------------------- run
def run_one_slice(s, ec, eps, pair, ev_x, ev_st):
    from cert9 import Cert9
    from c9_vector_cross import boundary_Vpot_min, coverage_at

    print(f"\n{'='*70}\n=== c18 slice {pair} ===\n{'='*70}")
    ce = Cert9(ec, ACTIVE)

    print("stage 1: symbolic derivation + numeric sanity check against Cert9.h ...")
    H, q1e, q2e = build_symbolic_h(ec, ACTIVE, pair, eps)
    deg = sp.Poly(H, *VARS).total_degree()
    print(f"  H = 4*q1*q2*h has total degree {deg} in (s1,c1,s2,c2)")
    err = numeric_sanity_check(s, ec, ACTIVE, pair, eps, H)
    print(f"  max relative error vs Cert9.h (SinCrossField), 40 random points: {err:.2e}")
    if err > 1e-6:
        print("  SANITY CHECK FAILED -- STOPPING, not trusting the SOS result for this slice.")
        return None

    print("stage 2: interval-BaB radius for the SAME SinCrossField object ...")
    psi = SinCrossField(eps, len(ACTIVE))
    dims = (ACTIVE.index(pair[0]), ACTIVE.index(pair[1]))
    t = time.time()
    r_bab, stt = largest_proved_radius_slice(ce, psi, dims, rho=0.05, r_lo=0.1, r_hi=2.2, iters=8)
    print(f"  interval BaB proved radius: {r_bab:.4f} rad ({np.degrees(r_bab):.1f} deg) "
          f"({time.time()-t:.0f}s)")

    print("stage 3: SOS certificate, same polynomial, bisecting radius ...")
    deg_sigma0 = max(6, deg if deg % 2 == 0 else deg + 1)
    t = time.time()
    r_sos = largest_sos_radius(H, r_lo=0.05, r_hi=2.2, iters=8, deg_sigma0=deg_sigma0)
    print(f"  SOS proved radius: {r_sos:.4f} rad ({np.degrees(r_sos):.1f} deg) "
          f"(degree {deg_sigma0} multipliers, {time.time()-t:.0f}s)")

    idx = EVAL_PAIRS.index(pair)
    x, st = ev_x[idx], ev_st[idx]
    c_bab = boundary_Vpot_min(ce, dims, r_bab) if r_bab > 0 else 0.0
    cov_bab = coverage_at(ce, x, st, c_bab)
    c_sos = boundary_Vpot_min(ce, dims, r_sos) if r_sos > 0 else 0.0
    cov_sos = coverage_at(ce, x, st, c_sos)

    winner = "SOS" if r_sos > r_bab * 1.05 else ("BaB" if r_bab > r_sos * 1.05 else "TIE")
    print(f"  coverage: BaB {cov_bab['coverage_pct']}%  SOS {cov_sos['coverage_pct']}%  winner={winner}")
    return dict(pair=list(pair), degree=deg,
               bab_radius_rad=round(r_bab, 4), bab_radius_deg=round(float(np.degrees(r_bab)), 1),
               bab_coverage_pct=cov_bab["coverage_pct"],
               sos_radius_rad=round(r_sos, 4), sos_radius_deg=round(float(np.degrees(r_sos)), 1),
               sos_coverage_pct=cov_sos["coverage_pct"], winner=winner)


def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    from c8_neural_residual import build_data, pick_train_pairs
    train_pairs = pick_train_pairs(s)
    ev_x, ev_st, tr_x, tr_st = build_data(s, ec, train_pairs)

    print(f"=== c18 FULL: SOS/Positivstellensatz vs interval BaB, ALL {len(EVAL_PAIRS)} eval slices ===")
    print(f"eps*={eps:.4f}, Psi_i = eps*sin(phi_i) (SOS-compatible baseline, "
          f"NOT the same object as eps*Delta -- verified both ways for fairness)")

    rows = []
    for pair in EVAL_PAIRS:
        r = run_one_slice(s, ec, eps, pair, ev_x, ev_st)
        if r is not None:
            rows.append(r)

    if len(rows) == len(EVAL_PAIRS):
        mean_bab = round(float(np.mean([r["bab_coverage_pct"] for r in rows])), 1)
        mean_sos = round(float(np.mean([r["sos_coverage_pct"] for r in rows])), 1)
        print(f"\n{'='*70}\n=== FULL RESULT, all {len(EVAL_PAIRS)} slices ===")
        for r in rows:
            print(f"  {r['pair']}: BaB {r['bab_radius_deg']}deg/{r['bab_coverage_pct']}%  "
                  f"SOS {r['sos_radius_deg']}deg/{r['sos_coverage_pct']}%  ({r['winner']})")
        print(f"  MEAN COVERAGE: BaB {mean_bab}%  SOS {mean_sos}%")
        out = dict(title="c18 full: SOS vs interval BaB on all 3 eval slices",
                  eps=round(eps, 5), slices=rows,
                  mean_bab_coverage_pct=mean_bab, mean_sos_coverage_pct=mean_sos,
                  seconds=round(time.time() - t0, 1))
        with open(os.path.join(RES, "c18_sos_certificate_full.json"), "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n{out['seconds']}s total, wrote c18_sos_certificate_full.json")


if __name__ == "__main__":
    run()
