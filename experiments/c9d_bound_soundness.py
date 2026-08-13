"""c9d: soundness regression for the tightened h_upper bound.

Tightening a verifier is exactly where a silent unsoundness gets introduced, and c8's
whole lesson was that an over-optimistic threshold looks like progress until something
adversarial checks it. So before any c9 number computed with the Gershgorin row-sum
bound is reported, three things get checked:

  1. SOUNDNESS. On many random boxes, h_upper(box) must be >= h_exact at points sampled
     inside that box. Any violation is a bug, and the run should be treated as void.
  2. PHYSICS REGRESSION. For Psi = eps*Delta the Jacobian is eps*I, E = 0, and the bound
     must still be EXACT (h_upper == h_exact on degenerate boxes). This is what keeps the
     cached physics arm valid, so it is checked rather than assumed.
  3. TIGHTENING. On the neural field the new bound must actually be smaller than the old
     Frobenius one, otherwise the change bought nothing.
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
from c8_neural_residual import ACTIVE, REF                  # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
OUT = os.path.join(RES, "c9d_bound_soundness.json")


def old_frobenius_q(ce, psi, xlo, xhi):
    """The superseded bound, recomputed here so the tightening is measured, not claimed."""
    _, _, jac_lo, jac_hi = psi.bounds(xlo, xhi)
    di = torch.arange(len(ce.act))
    MJ_lo = ce.Ma[None, :, None] * torch.where(ce.Ma[None, :, None] > 0, jac_lo, jac_hi)
    MJ_hi = ce.Ma[None, :, None] * torch.where(ce.Ma[None, :, None] > 0, jac_hi, jac_lo)
    S_lo = 0.5 * (MJ_lo + MJ_lo.transpose(1, 2))
    S_hi = 0.5 * (MJ_hi + MJ_hi.transpose(1, 2))
    D_lo = ce.coffa - ce.Om * S_hi[:, di, di]
    Emag = torch.maximum(S_lo.abs(), S_hi.abs()).clone()
    Emag[:, di, di] = 0.0
    return D_lo - ce.Om * torch.sqrt((Emag ** 2).sum(dim=(1, 2)))[:, None]


def new_q(ce, psi, xlo, xhi):
    _, _, jac_lo, jac_hi = psi.bounds(xlo, xhi)
    di = torch.arange(len(ce.act))
    MJ_lo = ce.Ma[None, :, None] * torch.where(ce.Ma[None, :, None] > 0, jac_lo, jac_hi)
    MJ_hi = ce.Ma[None, :, None] * torch.where(ce.Ma[None, :, None] > 0, jac_hi, jac_lo)
    S_lo = 0.5 * (MJ_lo + MJ_lo.transpose(1, 2))
    S_hi = 0.5 * (MJ_hi + MJ_hi.transpose(1, 2))
    D_lo = ce.coffa - ce.Om * S_hi[:, di, di]
    Emag = torch.maximum(S_lo.abs(), S_hi.abs()).clone()
    Emag[:, di, di] = 0.0
    return D_lo - ce.Om * Emag.sum(dim=2)


def run():
    torch.manual_seed(0)
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    ce = Cert9(ec, ACTIVE)
    C, _, _ = port_maps(s, ACTIVE, ref=REF, n_nbr=3)
    k = len(ce.act)

    arms = {}
    p = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    arms["physics"] = p
    pn = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    pn.load_state_dict(torch.load(os.path.join(RES, "c9_vector_cross_psi.pt")))
    arms["neural"] = pn
    for f in arms.values():
        for q in f.parameters():
            q.requires_grad_(False)

    rng = np.random.default_rng(0)
    out = {}
    print("=== c9d: soundness + regression for the tightened h_upper ===\n")
    for name, psi in arms.items():
        # ---- 1. soundness on random boxes of varied width
        worst_gap = np.inf; n_viol = 0; n_box = 0
        for width in (0.6, 0.25, 0.1, 0.03, 0.01):
            ctr = rng.uniform(-1.6, 1.6, (400, k))
            lo = torch.tensor(ctr - width / 2, dtype=ce.dt)
            hi = torch.tensor(ctr + width / 2, dtype=ce.dt)
            with torch.no_grad():
                hu = ce.h_upper(lo, hi, psi)
                for _ in range(24):     # sample points inside each box
                    t = torch.tensor(rng.uniform(0, 1, (400, k)), dtype=ce.dt)
                    xin = lo + t * (hi - lo)
                    he = ce.h(xin, psi)
                    ok = hu >= he - 1e-9
                    n_viol += int((~ok).sum()); n_box += ok.numel()
                    gap = float((hu - he)[hu < 1e2].min()) if bool((hu < 1e2).any()) else np.inf
                    worst_gap = min(worst_gap, gap)
        # ---- 2. exactness on degenerate boxes
        xd = torch.tensor(rng.uniform(-1.6, 1.6, (2000, k)), dtype=ce.dt)
        with torch.no_grad():
            hu_d = ce.h_upper(xd, xd, psi)
            he_d = ce.h(xd, psi)
            fin = hu_d < 1e2
            exact_err = float((hu_d[fin] - he_d[fin]).abs().max()) if bool(fin.any()) else np.nan
            qn = new_q(ce, psi, xd, xd); qo = old_frobenius_q(ce, psi, xd, xd)
            tighter = float((qn - qo).min())
            new_pos = int((qn.min(dim=1).values > 0).sum())
            old_pos = int((qo.min(dim=1).values > 0).sum())
        rec = dict(
            soundness_checks=n_box, soundness_violations=n_viol,
            min_slack_h_upper_minus_h_exact=round(float(worst_gap), 9),
            degenerate_box_max_abs_error=round(float(exact_err), 12),
            bound_is_exact=bool(exact_err < 1e-9),
            new_q_minus_old_q_min=round(tighter, 6),
            points_with_usable_q_new=new_pos, points_with_usable_q_old=old_pos,
            n_points=int(xd.shape[0]))
        out[name] = rec
        print(f"[{name}]")
        print(f"    soundness: {n_viol} violations in {n_box} checks "
              f"(min slack {rec['min_slack_h_upper_minus_h_exact']:+.2e})")
        print(f"    degenerate-box |h_upper - h_exact| max = {exact_err:.3e} "
              f"-> {'EXACT' if rec['bound_is_exact'] else 'bounded, not exact'}")
        print(f"    usable q (all components > 0): new {new_pos}/{xd.shape[0]}, "
              f"old {old_pos}/{xd.shape[0]}; new - old >= {tighter:+.4f}\n")

    ok = all(r["soundness_violations"] == 0 for r in out.values())
    phys_exact = out["physics"]["bound_is_exact"]
    print("SOUNDNESS:", "PASS" if ok else "FAIL -- do not report these numbers")
    print("PHYSICS EXACTNESS (cached arm still valid):", "PASS" if phys_exact else "FAIL")
    with open(OUT, "w") as f:
        json.dump(dict(
            title="c9d: soundness and regression checks for the Gershgorin row-sum h_upper",
            checks=dict(
                soundness="h_upper(box) >= h(x) for x sampled inside the box, many widths",
                physics_regression="E = 0 for Psi = eps*Delta, so the bound must stay EXACT",
                tightening="new q must dominate the old Frobenius q componentwise"),
            arms=out, soundness_pass=ok, physics_exactness_pass=phys_exact), f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    run()
