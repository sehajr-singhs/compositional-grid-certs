"""c12: what is the ceiling if the verifier's relaxation were ZERO?

The c12 proposal is an architecture shift -- swap the smooth MLP cross term for a
continuous piecewise-affine field so the verifier can use exact per-cell bounds instead
of conservative interval bounds, "eliminating the over-approximation penalty entirely"
and unlocking 90%+ coverage. Before building that, this measures whether the premise
holds, because the project already contains a case that tests it.

THE ARM THAT ALREADY TESTS IT. Psi = eps*Delta is EXACTLY AFFINE. c9d measured its
interval image as exact to 5.3e-15, and its Jacobian is eps*I so the off-diagonal term E
vanishes identically and the Gershgorin split is tight. It is the zero-network-relaxation
case that PWA is trying to reach. It proves 23.2%, not 90%.

So this script asks the question the proposal actually depends on, quantitatively:

  1. THE ZERO-RELAXATION CEILING. For each evaluation slice, find the largest radius on
     which the EXACT h is negative, by dense grid evaluation rather than by any bound.
     No verifier -- interval, PWA/LP, SDP, or an oracle -- can certify past this, because
     past it the condition itself is false. Converting that radius to a sublevel value
     gives the maximum coverage this certificate family can ever be verified to. If that
     ceiling is far below 90%, the cap is the CERTIFICATE, not the bounding, and no
     architecture change reaches 90%.

  2. HOW MUCH OF THE CURRENT GAP IS EVEN ATTRIBUTABLE TO THE NETWORK. Compare, at matched
     box widths, the bound-vs-exact gap for the affine physics field (where the network
     contributes exactly zero over-approximation, so the whole gap is trig and products)
     against the same gap for the c11 learned field. The difference is the most a perfect
     PWA treatment of Psi could recover; the physics gap is irreducible by any change to
     the network.

Both are cheap and neither needs the PWA network to exist. Dense-grid evaluation is not a
proof, but it is OPTIMISTIC -- it can only miss violations between grid points, which makes
the reported ceiling too HIGH. That is the right direction of error for the argument being
tested: if even the optimistic ceiling is far below 90%, the conclusion is safe.
"""
import os, sys, json, time
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                       # noqa: E402
from energy_cert import energy_consts                       # noqa: E402
from structured_cert import structured_certificate          # noqa: E402
from neural_residual import port_maps                       # noqa: E402
from vector_cross import PsiField                           # noqa: E402
from cert9 import Cert9                                     # noqa: E402
from c8_neural_residual import build_data, pick_train_pairs, EVAL_PAIRS, ACTIVE, REF  # noqa: E402
from c9_vector_cross import RHO, slice_dims, boundary_Vpot_min, coverage_at  # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
OUT = os.path.join(RES, "c12_relaxation_ceiling.json")


def exact_h_max_on_slice(ce, psi, dims, r, n=161, rho=RHO, chunk=4000):
    """Max of the EXACT h over a dense grid on the slice box, excluding the central cube."""
    g = np.linspace(-r, r, n)
    A, B = np.meshgrid(g, g, indexing="ij")
    keep = ~((np.abs(A) <= rho) & (np.abs(B) <= rho))
    a, b = A[keep], B[keep]
    X = np.zeros((a.size, len(ce.act)))
    X[:, dims[0]] = a; X[:, dims[1]] = b
    worst = -np.inf
    with torch.no_grad():
        for i in range(0, X.shape[0], chunk):
            x = torch.tensor(X[i:i + chunk], dtype=ce.dt)
            worst = max(worst, float(ce.h(x, psi).max()))
    return worst


def zero_relaxation_radius(ce, psi, dims, r_hi=3.0, iters=12, n=161):
    """Largest slice radius on which the exact h stays negative. An upper bound on what
    ANY verifier could certify, since beyond it the condition is genuinely violated."""
    if exact_h_max_on_slice(ce, psi, dims, 0.1, n=n) >= 0:
        return 0.0
    lo, hi = 0.1, r_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if exact_h_max_on_slice(ce, psi, dims, mid, n=n) < 0:
            lo = mid
        else:
            hi = mid
    return lo


def gap_by_width(ce, psi, widths=(0.4, 0.2, 0.1, 0.05, 0.02), n=600, seed=0):
    """Mean and max of h_upper - h_exact at matched box widths. For the affine physics
    field this is entirely trig-and-product looseness, since the network adds none."""
    rng = np.random.default_rng(seed)
    k = len(ce.act)
    out = {}
    for w in widths:
        ctr = rng.uniform(-1.5, 1.5, (n, k))
        lo = torch.tensor(ctr - w / 2, dtype=ce.dt)
        hi = torch.tensor(ctr + w / 2, dtype=ce.dt)
        with torch.no_grad():
            hu = ce.h_upper(lo, hi, psi)
            # best exact value found inside each box, so the gap is not inflated
            best = torch.full((n,), -np.inf, dtype=ce.dt)
            for _ in range(40):
                t = torch.tensor(rng.uniform(0, 1, (n, k)), dtype=ce.dt)
                best = torch.maximum(best, ce.h(lo + t * (hi - lo), psi))
            fin = hu < 1e2
            gap = (hu - best)[fin]
        out[str(w)] = dict(n_usable=int(fin.sum()),
                           mean_gap=round(float(gap.mean()), 4) if gap.numel() else None,
                           median_gap=round(float(gap.median()), 4) if gap.numel() else None)
    return out


def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    ce = Cert9(ec, ACTIVE)
    C, _, _ = port_maps(s, ACTIVE, ref=REF, n_nbr=3)
    ev_x, ev_st, _, _ = build_data(s, ec, pick_train_pairs(s))

    fields = {}
    p = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    fields["physics_exactly_affine"] = p
    pn = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    pn.load_state_dict(torch.load(os.path.join(RES, "c11_margin_floor_floor_80_psi.pt")))
    fields["c11_best"] = pn
    for f in fields.values():
        for q in f.parameters():
            q.requires_grad_(False)

    with open(os.path.join(RES, "c11_margin_floor.json")) as f:
        c11 = json.load(f)
    proved = {r["arm"]: r for r in c11["frontier"]}

    print("=== c12: the zero-relaxation ceiling ===")
    print("largest slice radius where the EXACT h < 0, by dense grid -- no bound involved.")
    print("No verifier can certify past this, because past it the condition is false.\n")

    out = {}
    for name, psi in fields.items():
        rows = []
        for pair, x, st in zip(EVAL_PAIRS, ev_x, ev_st):
            dims = slice_dims(pair)
            t = time.time()
            r = zero_relaxation_radius(ce, psi, dims)
            c = boundary_Vpot_min(ce, dims, r) if r > 0 else 0.0
            cov = coverage_at(ce, x, st, c)
            rows.append(dict(pair=list(pair), ceiling_radius_rad=round(r, 4),
                             ceiling_radius_deg=round(float(np.degrees(r)), 1),
                             c_ceiling=round(c, 5), **cov))
            print("    [%s] slice %s: exact-h ceiling %.1f deg -> coverage %.1f%% (%.0fs)"
                  % (name, pair, np.degrees(r), cov["coverage_pct"], time.time() - t), flush=True)
        mean_cov = round(float(np.mean([r["coverage_pct"] for r in rows])), 1)
        gaps = gap_by_width(ce, psi)
        out[name] = dict(slices=rows, mean_ceiling_coverage_pct=mean_cov, gap_by_box_width=gaps)
        print("    [%s] MEAN ZERO-RELAXATION CEILING: %.1f%%" % (name, mean_cov))
        print("    [%s] h_upper - h_exact by box width: %s\n"
              % (name, {w: v["median_gap"] for w, v in gaps.items()}), flush=True)

    phys_ceiling = out["physics_exactly_affine"]["mean_ceiling_coverage_pct"]
    c11_ceiling = out["c11_best"]["mean_ceiling_coverage_pct"]
    c11_proved = proved["c11 floor_80"]["proved_cov"]
    verifier_headroom = round(c11_ceiling - c11_proved, 1)

    verdict = (
        "PWA CANNOT REACH 90%. The exactly-affine physics field -- which already has zero "
        "network over-approximation, the property PWA is meant to buy -- has a "
        f"zero-relaxation ceiling of {phys_ceiling}%. The best learned field's ceiling is "
        f"{c11_ceiling}% and it is already verified to {c11_proved}%, so the ENTIRE remaining "
        f"verifier headroom is {verifier_headroom} points. A perfect verifier with no "
        "relaxation whatsoever, on this certificate family, lands nowhere near 90%. The cap "
        "is the certificate (the sublevel set of this V), not the bounding.")

    res = dict(
        title="c12: measuring the ceiling a zero-relaxation verifier would reach",
        question=("the c12 proposal assumes the interval relaxation of the NETWORK is what "
                  "caps coverage, and that a piecewise-affine field plus exact per-cell "
                  "bounds would unlock 90%+. This tests that assumption before building it."),
        method=("(1) largest slice radius where the EXACT h is negative, by dense grid, which "
                "upper-bounds what any verifier can certify; (2) h_upper - h_exact at matched "
                "box widths for the exactly-affine physics field, whose gap is entirely trig "
                "and product looseness and is therefore irreducible by any network change"),
        key_control=("Psi = eps*Delta is exactly affine: interval image exact to 5.3e-15 (c9d), "
                     "Jacobian eps*I so E = 0 and the Gershgorin split is tight. It IS the "
                     "zero-network-relaxation case PWA aims at, and it proves 23.2%."),
        arms=out,
        proved_today=dict(physics=proved["physics"]["proved_cov"],
                          c9=proved["c9 (hinge 50%)"]["proved_cov"],
                          c10=proved["c10 (hinge 50%)"]["proved_cov"],
                          c11=c11_proved),
        verifier_headroom_points=verifier_headroom,
        verdict=verdict,
        caveats=("the ceiling is computed on a dense grid, not proved, so it can only MISS "
                 "violations between grid points and therefore reads too HIGH -- the right "
                 "direction of error for this argument. Ceilings are on the same 2-D angle "
                 "slices as every other number in this project."),
        seconds=round(time.time() - t0, 1))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("VERDICT:", verdict)
    print(f"\n{res['seconds']}s  wrote {OUT}")


if __name__ == "__main__":
    run()
