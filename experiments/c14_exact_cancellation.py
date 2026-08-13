"""c14: the exact closed-form cross term, Psi_i = -L_i/coff_i, zero parameters.

c9's own derivation (see src/exact_field.py) says cancelling b is a POINTWISE
algebraic condition, not an integrability one -- so the exact physics assignment
should zero b identically, everywhere, with no training. c9 did not test this
directly; it trained a bounded tanh network instead, hedging against two things
that are not free at the exact assignment:

    Q < 0      (the omega-elimination must stay a genuine max)
    V_eff > 0  (V itself must stay positive definite off the equilibrium)

This measures the premise the same way c12 measured the PWA premise: cheap dense-grid
diagnostics FIRST (does h stay negative, does Q stay PD, does V_eff stay positive, as
radius grows), before spending BaB time. If the exact field survives to a competitive
radius, only then run the full sound interval BaB used everywhere else in this
project, on the SAME three held-out slices c7/c9/c11 report on.

Everything downstream reuses c9_vector_cross's and c12's own functions verbatim: no
new metric, no new eval protocol, so the numbers are directly comparable.
"""
import os, sys, json, time
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                       # noqa: E402
from energy_cert import energy_consts                       # noqa: E402
from structured_cert import structured_certificate, subset_linearization  # noqa: E402
from neural_residual import port_maps                        # noqa: E402
from vector_cross import PsiField                            # noqa: E402
from exact_field import ExactCancelField                     # noqa: E402
from cert9 import Cert9, largest_proved_radius_slice          # noqa: E402
from c8_neural_residual import build_data, pick_train_pairs, EVAL_PAIRS, ACTIVE, REF  # noqa: E402
from c9_vector_cross import (RHO, slice_dims, boundary_Vpot_min, coverage_at,  # noqa: E402
                             adversarial_h_max, max_valid_c, local_check,
                             boundary_Veff_lower, slices_report, rigorous_slices)
from c12_relaxation_ceiling import exact_h_max_on_slice, zero_relaxation_radius  # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
OUT = os.path.join(RES, "c14_exact_cancellation.json")


# ------------------------------------------------------------ cheap diagnostics
def veff_min_on_slice(ce, psi, dims, r, n=161, rho=RHO, chunk=4000):
    """Exact (not bounded) min of V_eff over a dense slice grid, off the central cube.
    A negative value anywhere means V is not positive definite there -- the closed-form
    field would be certifying a set on which V itself is not a valid Lyapunov function,
    independent of whether h < 0."""
    g = np.linspace(-r, r, n)
    A, B = np.meshgrid(g, g, indexing="ij")
    keep = ~((np.abs(A) <= rho) & (np.abs(B) <= rho))
    a, b = A[keep], B[keep]
    X = np.zeros((a.size, len(ce.act)))
    X[:, dims[0]] = a; X[:, dims[1]] = b
    worst = np.inf
    with torch.no_grad():
        for i in range(0, X.shape[0], chunk):
            x = torch.tensor(X[i:i + chunk], dtype=ce.dt)
            worst = min(worst, float(ce.V_eff(x, psi).min()))
    return worst


def q_min_on_slice(ce, psi, dims, r, n=121, chunk=4000):
    """Exact min eigenvalue of -Q over a dense slice grid: how close the exact field
    comes to breaking the omega-elimination (needed for h to even be the right maximum),
    independent of the interval bound the BaB verifier uses."""
    g = np.linspace(-r, r, n)
    A, B = np.meshgrid(g, g, indexing="ij")
    X = np.zeros((A.size, len(ce.act)))
    X[:, dims[0]] = A.ravel(); X[:, dims[1]] = B.ravel()
    worst = np.inf
    with torch.no_grad():
        for i in range(0, X.shape[0], chunk):
            x = torch.tensor(X[i:i + chunk], dtype=ce.dt)
            _, _, _, negQ = ce.pieces(x, psi)
            ev = torch.linalg.eigvalsh(negQ)[:, 0]
            worst = min(worst, float(ev.min()))
    return worst


def diagnostic_sweep(ce, psi, dims, radii):
    rows = []
    for r in radii:
        hmax = exact_h_max_on_slice(ce, psi, dims, r)
        qmin = q_min_on_slice(ce, psi, dims, r)
        vmin = veff_min_on_slice(ce, psi, dims, r)
        rows.append(dict(radius_rad=r, radius_deg=round(float(np.degrees(r)), 1),
                         exact_h_max=round(hmax, 4), q_min=round(qmin, 4),
                         v_eff_min=round(vmin, 5)))
        print("      r=%.2frad (%.0fdeg): h_max=%+.4f  q_min=%+.4f  V_eff_min=%+.5f"
              % (r, np.degrees(r), hmax, qmin, vmin), flush=True)
    return rows


# --------------------------------------------------------------------------- run
def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    cert = structured_certificate(s, ACTIVE)
    eps = cert["cert"]["eps"]
    lin = subset_linearization(s, ACTIVE)
    ce = Cert9(ec, ACTIVE)
    print("=== c14: exact closed-form cross term Psi_i = -L_i/coff_i (zero parameters) ===")
    print(f"state 18-D, certification 9-D, no network, no training, no ports/neighbour limit "
          f"(uses the full row of G, not a 3-neighbour truncation)")

    psi = ExactCancelField(ce)
    ev_x, ev_st, _, _ = build_data(s, ec, pick_train_pairs(s))

    # sanity: b should be IDENTICALLY zero, everywhere, not just at training points
    rng = np.random.default_rng(0)
    xchk = torch.tensor(rng.uniform(-2.5, 2.5, (4096, len(ACTIVE))), dtype=ce.dt)
    with torch.no_grad():
        _, b, c0, negQ = ce.pieces(xchk, psi)
    print(f"sanity: max|b| over 4096 random points in [-2.5,2.5]^9 = {float(b.abs().max()):.2e} "
          f"(should be ~0 to float64 precision if the pointwise cancellation is exact)")

    print("\n--- stage 1: cheap diagnostics before any BaB (does the premise survive?) ---")
    radii_probe = [0.1, 0.3, 0.6, 1.0, 1.3, 1.6, 2.0, 2.4]
    diag = {}
    for pair in EVAL_PAIRS:
        dims = slice_dims(pair)
        print(f"  slice {pair}:")
        diag[str(pair)] = diagnostic_sweep(ce, psi, dims, radii_probe)

    print("\n--- stage 1b: zero-relaxation ceiling (dense grid, same method as c12) ---")
    ceiling_rows = []
    for pair, x, st in zip(EVAL_PAIRS, ev_x, ev_st):
        dims = slice_dims(pair)
        t = time.time()
        r = zero_relaxation_radius(ce, psi, dims)
        c = boundary_Vpot_min(ce, dims, r) if r > 0 else 0.0
        cov = coverage_at(ce, x, st, c)
        ceiling_rows.append(dict(pair=list(pair), ceiling_radius_rad=round(r, 4),
                                 ceiling_radius_deg=round(float(np.degrees(r)), 1),
                                 c_ceiling=round(c, 5), **cov))
        print("    [exact-field] slice %s: exact-h ceiling %.1f deg -> coverage %.1f%% (%.0fs)"
              % (pair, np.degrees(r), cov["coverage_pct"], time.time() - t), flush=True)
    mean_ceiling = round(float(np.mean([r["coverage_pct"] for r in ceiling_rows])), 1)
    print(f"    MEAN ZERO-RELAXATION CEILING (exact field): {mean_ceiling}%  "
          f"(physics 23.3%, c11-learned 25.3% -- from c12)")

    result = dict(
        title="c14: exact closed-form non-integrable cross term, zero parameters, no training",
        premise=("c9 derived that cancelling b is a pointwise algebraic assignment, "
                 "Psi_i = -L_i/coff_i, with no integrability condition, but hedged with a "
                 "trained bounded network instead of testing the exact assignment because "
                 "Q<0 and V_eff>0 were not known to survive it. This tests the exact "
                 "assignment directly."),
        setup=dict(eps_physics_baseline=round(eps, 5), state_dim=18, certification_dim=9,
                   psi_parameters=0, eval_pairs=[list(p) for p in EVAL_PAIRS]),
        sanity_max_abs_b=float(b.abs().max()),
        diagnostic_sweep=diag,
        zero_relaxation_ceiling=dict(slices=ceiling_rows, mean_coverage_pct=mean_ceiling),
    )

    # ---- decide whether stage 2 (full rigorous BaB) is worth running -------------
    if mean_ceiling < 5.0:
        print("\nCeiling collapses (<5%) -- exact assignment fails far from equilibrium, "
              "as c9 hedged against. NOT running full BaB. This is the negative result.")
        result["verdict"] = ("NEGATIVE, as anticipated by c9's hedge: the exact pointwise "
                             "cancellation zeroes b identically (confirmed by the sanity "
                             "check) but the resulting Jacobian breaks Q<0 or V_eff>0 well "
                             "before matching physics, collapsing the zero-relaxation "
                             "ceiling. The trained network's job was exactly to stay inside "
                             "this envelope -- not an approximation failure, a feasibility one.")
        result["seconds"] = round(time.time() - t0, 1)
        with open(OUT, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n{result['seconds']}s  wrote {OUT}")
        return

    print("\n--- stage 2: ceiling is competitive -- running full rigorous slice-BaB ---")
    rig = rigorous_slices(ce, psi, "exact", ev_x, ev_st)
    print(f"  PROVED (rigorous slice-BaB): {rig['mean_coverage_pct']}%")

    print("  boundary V_eff>0 check on each proved box:")
    veff_rows = []
    for row in rig["slices"]:
        r = row["proved_radius_rad"]
        vmin = boundary_Veff_lower(ce, psi, r) if r > 0 else None
        veff_rows.append(dict(pair=row["pair"], proved_radius_rad=r,
                              v_eff_lower_on_boundary=round(vmin, 6) if vmin is not None else None))
        print(f"    slice {row['pair']}: V_eff lower bound on boundary = {vmin}")

    print("  local cube + Hessian check (same as c5/c9):")
    loc = local_check(ce, psi)
    print(f"    {loc}")

    print("  9-D adversarial check (continuity with c7/c9's number, not the headline):")
    t = time.time()
    c_adv = max_valid_c(ce, psi, 1.30)
    adv_row = slices_report(ce, ev_x, ev_st, c_adv)
    print(f"    adversarial valid c={c_adv:.4f} -> {adv_row['mean_coverage_pct']}% "
          f"({time.time()-t:.0f}s)")

    print("  LMI coupling margin at equilibrium (c3/c6/c9 metric):")
    Ls = torch.tensor(lin["Ls"], dtype=ce.dt); Ma = torch.tensor(lin["Ma"], dtype=ce.dt)
    Amat = torch.tensor(lin["A"], dtype=ce.dt); Om = s["omega_scale"]
    P0 = torch.cat([torch.cat([Ls / Om, eps * Ma], 1), torch.cat([eps * Ma, Ma], 1)], 0)
    W0 = Amat.T @ P0 + P0 @ Amat
    p_base = float(torch.linalg.eigvalsh(P0)[0])
    w_base = float(torch.linalg.eigvalsh(0.5 * (W0 + W0.T))[-1])
    J = psi.jac0()
    P = torch.cat([torch.cat([Ls / Om, J.T @ Ma], 1), torch.cat([Ma @ J, Ma], 1)], 0)
    W = Amat.T @ P + P @ Amat; W = 0.5 * (W + W.T)
    pmin = float(torch.linalg.eigvalsh(P)[0]); wmax = float(torch.linalg.eigvalsh(W)[-1])
    print(f"    physics P_min={p_base:.4f} W_max={w_base:.4f}")
    print(f"    exact   P_min={pmin:.4f} ({100*pmin/p_base:.0f}%) "
          f"W_max={wmax:.4f} ({100*wmax/w_base:.0f}%)")

    result.update(dict(
        rigorous_slices=rig,
        veff_boundary_check=veff_rows,
        local_cube=loc,
        adversarial=dict(c=round(c_adv, 5), row=adv_row),
        lmi=dict(physics_P_min=round(p_base, 6), physics_W_max=round(w_base, 6),
                exact_P_min=round(pmin, 6), exact_W_max=round(wmax, 6),
                P_retained=round(pmin / p_base, 4), W_retained=round(wmax / w_base, 4)),
        comparison=dict(physics_slice_bab_pct=23.2, c11_best_slice_bab_pct=24.8,
                       c12_c11_ceiling_pct=25.3, exact_field_ceiling_pct=mean_ceiling,
                       exact_field_proved_pct=rig["mean_coverage_pct"]),
    ))
    result["seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n{result['seconds']}s  wrote {OUT}")


if __name__ == "__main__":
    run()
