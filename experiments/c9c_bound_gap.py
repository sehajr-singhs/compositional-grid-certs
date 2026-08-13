"""c9c: is the neural arm's BaB failure the FIELD or the BOUND?

c9's neural arm raised the adversarially validated threshold (0.7846 -> 0.8709) and then
failed interval BaB on the evaluation slices, where the physics arm proved 75-102 deg.
Two very different explanations, and the difference decides what c9 actually showed:

  (A) THE FIELD. The trained Psi genuinely makes h positive somewhere in the box, and the
      adversarial search simply did not find it -- i.e. c8's false-certificate failure mode
      happening again, one rung up. If so, the vector-cross idea is refuted on its own terms.

  (B) THE BOUND. h stays negative but cert9's relaxation cannot see it. That relaxation
      splits -Q = D - E and uses -Q >= D - ||E||_2 I. For the physics field dPsi/dx = eps*I
      exactly, so E = 0 and the bound is EXACT. Any learned field creates off-diagonal
      Jacobian entries, and they enter multiplied by Omega (~377 here), so ||E|| can swamp
      the damping D even where the true -Q is comfortably positive definite. If so, the
      field is fine and the VERIFIER is what has to improve.

The decisive measurement is at DEGENERATE boxes (xlo = xhi). There the interval arithmetic
is exact, so every remaining gap is relaxation gap, not box-width gap. We compare, at the
same points:

    h_exact   = 1/4 b^T (-Q)^-1 b + c0          (eigen-solve, the true value)
    h_upper   = 1/4 sum b_i^2/(D_ii - ||E||) + c0
    lam_min(-Q)   vs   min_i (D_ii - ||E||_2)

If lam_min(-Q) > 0 while D - ||E|| <= 0, that is explanation (B) in one line: the true
matrix is positive definite and the bound has thrown that away.
"""
import os, sys, json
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
from c8_neural_residual import EVAL_PAIRS, ACTIVE, REF      # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
OUT = os.path.join(RES, "c9c_bound_gap.json")


def diag_terms(ce, psi, x):
    """D_ii and ||E||_2 (and the Frobenius surrogate the bounder actually uses) at POINTS,
    where interval arithmetic is exact, plus lam_min of the true -Q."""
    _, b, c0, negQ = ce.pieces(x, psi)
    k = len(ce.act)
    di = torch.arange(k)
    D = negQ[:, di, di]
    E = -negQ.clone()                       # -Q = D - E  =>  E = D_diag_embed - (-Q)
    E[:, di, di] = 0.0
    lam_true = torch.linalg.eigvalsh(negQ)[:, 0]
    e2 = torch.linalg.matrix_norm(E, ord=2)
    ef = torch.sqrt((E ** 2).sum(dim=(1, 2)))
    return D, lam_true, e2, ef, b, c0, negQ


def run():
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    ce = Cert9(ec, ACTIVE)
    C, _, _ = port_maps(s, ACTIVE, ref=REF, n_nbr=3)

    arms = {}
    p = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    arms["physics"] = p
    pn = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    pn.load_state_dict(torch.load(os.path.join(RES, "c9_vector_cross_psi.pt")))
    arms["neural"] = pn
    for f in arms.values():
        for q in f.parameters():
            q.requires_grad_(False)

    dims = (ACTIVE.index(EVAL_PAIRS[0][0]), ACTIVE.index(EVAL_PAIRS[0][1]))
    k = len(ce.act)
    # points on the slice the neural arm failed to prove, out to the physics proved radius
    g = np.linspace(-1.78, 1.78, 61)
    A, B = np.meshgrid(g, g)
    X = np.zeros((A.size, k))
    X[:, dims[0]] = A.ravel(); X[:, dims[1]] = B.ravel()
    x = torch.tensor(X, dtype=ce.dt)

    print("=== c9c: field or bound? (degenerate boxes -> pure relaxation gap) ===")
    print(f"slice {EVAL_PAIRS[0]}, {A.size} points out to the physics proved radius 1.78 rad\n")
    out = {}
    for name, psi in arms.items():
        with torch.no_grad():
            D, lam_true, e2, ef, b, c0, negQ = diag_terms(ce, psi, x)
            h_exact = ce.h(x, psi)
            hu = ce.h_upper(x, x, psi)          # degenerate box: intervals are exact
            q_bound = D - ef[:, None]           # what cert9 actually uses
            qmin = q_bound.min(dim=1).values
        killed = int((qmin <= 1e-9).sum())
        true_pd = int((lam_true > 1e-9).sum())
        both = int(((lam_true > 1e-9) & (qmin <= 1e-9)).sum())
        fin = torch.isfinite(hu) & (hu < 1e2)
        rec = dict(
            n_points=int(x.shape[0]),
            true_negQ_PD_points=true_pd,
            bound_q_nonpositive_points=killed,
            true_PD_but_bound_kills_it=both,
            lam_min_negQ_median=round(float(lam_true.median()), 4),
            D_min_median=round(float(D.min(dim=1).values.median()), 4),
            E_spectral_norm_median=round(float(e2.median()), 4),
            E_frobenius_used_by_bound_median=round(float(ef.median()), 4),
            h_exact_max=round(float(h_exact.max()), 4),
            h_exact_max_excluding_sentinel=round(
                float(h_exact[h_exact < 1e2].max()) if bool((h_exact < 1e2).any()) else float("nan"), 4),
            h_upper_max_finite=round(float(hu[fin].max()) if bool(fin.any()) else float("nan"), 4),
            frac_points_bound_is_useless=round(float((~fin).double().mean()), 4),
        )
        out[name] = rec
        print(f"[{name}]")
        print(f"    true -Q positive definite at {true_pd}/{x.shape[0]} points; "
              f"lam_min median {rec['lam_min_negQ_median']}")
        print(f"    D_ii min median {rec['D_min_median']}, ||E||_2 median "
              f"{rec['E_spectral_norm_median']}, ||E||_F (used) {rec['E_frobenius_used_by_bound_median']}")
        print(f"    bound's q = D - ||E||_F nonpositive at {killed}/{x.shape[0]} points, "
              f"of which TRUE -Q was still PD at {both}")
        print(f"    h_exact max {rec['h_exact_max_excluding_sentinel']}, "
              f"h_upper max (finite) {rec['h_upper_max_finite']}\n")

    verdict = ("BOUND: the trained field keeps -Q positive definite where the relaxation "
               "D - ||E|| declares it indefinite, so the BaB failure is relaxation gap"
               if out["neural"]["true_PD_but_bound_kills_it"] >
                  0.2 * out["neural"]["n_points"] else
               "FIELD: the relaxation is not the binding issue; h itself is positive")
    print("VERDICT:", verdict)

    with open(OUT, "w") as f:
        json.dump(dict(
            title="c9c: diagnosing the neural arm's BaB failure -- field or bound?",
            method=("degenerate boxes (xlo = xhi), where interval arithmetic is exact, so any "
                    "gap between h_exact and h_upper is pure relaxation gap from the "
                    "-Q >= D - ||E||_2 I split rather than box width"),
            note=("cert9 upper-bounds ||E||_2 by the Frobenius norm of the entrywise interval "
                  "magnitudes; both are reported so the cost of that extra step is visible"),
            arms=out, verdict=verdict), f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    run()
