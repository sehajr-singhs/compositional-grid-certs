"""c9b: the missing half of the c9 proof -- positive definiteness of V.

c9 proves h < 0 by interval BaB, which is the V_dot condition. But a Lyapunov
certificate needs BOTH V_dot < 0 and V > 0, and with a LEARNED cross term the second
one stops being free. For the physics field Psi = eps*Delta the eps was chosen (c3/c5)
precisely so that P = [[Hess U/Om, eps M],[eps M, M]] stays positive definite; a trained
Psi has no such guarantee, and if V loses positive definiteness the sublevel set is not
a bounded invariant region and the whole certificate is void regardless of h.

After the omega minimisation the condition is the Schur complement

    V_eff(delta) = V_pot(delta) - 1/2 Psi(delta)^T M Psi(delta) > 0   (off equilibrium)

`Cert9.V_eff_lower` already provides a sound interval lower bound on this; c9 defined
`boundary_Veff_lower` but never called it, so this ran unverified in BOTH arms. This
script closes it with the same branch-and-bound treatment h got: prove V_eff > 0 over
each arm's PROVED slice box, minus the central cube (where V_eff -> 0 at the equilibrium
and no box can show strict positivity -- covered by the Hessian argument, as with h).

Both arms go through identical machinery, so the comparison stays like-for-like.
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
from c8_neural_residual import EVAL_PAIRS, ACTIVE, REF      # noqa: E402

RHO = 0.05
RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
OUT = os.path.join(RES, "c9b_veff_soundness.json")


def bab_veff_slice(ce, psi, dims, radius, rho, min_width=2e-4, max_boxes=2_000_000,
                   chunk=20_000):
    """Sound BaB proving V_eff > 0 over the 2-D slice box, minus the central cube.
    Mirrors cert9.bab_certify_slice with the inequality flipped: a box is discharged
    when its sound LOWER bound on V_eff is strictly positive."""
    k = len(ce.act)
    lo = torch.zeros(1, k, dtype=ce.dt)
    hi = torch.zeros(1, k, dtype=ce.dt)
    for d in dims:
        lo[0, d] = -radius; hi[0, d] = radius
    dsel = torch.tensor(list(dims), dtype=torch.long)
    touched, it = 0, 0
    while lo.shape[0] > 0:
        it += 1
        vls = []
        for a in range(0, lo.shape[0], chunk):
            vls.append(ce.V_eff_lower(lo[a:a + chunk], hi[a:a + chunk], psi))
        vl = torch.cat(vls)
        inside = ((lo[:, dsel] >= -rho) & (hi[:, dsel] <= rho)).all(dim=1)
        keep = (vl <= 0) & (~inside)
        lo, hi = lo[keep], hi[keep]
        if lo.shape[0] == 0:
            return True, dict(certified=True, iterations=it, boxes_touched=touched)
        touched += lo.shape[0]
        w = (hi - lo)[:, dsel]
        if float(w.max(dim=1).values.min()) < min_width:
            return False, dict(certified=False, reason="min_width",
                               worst_V_eff_lower=float(vl.min()), boxes_touched=touched)
        if lo.shape[0] * 2 > max_boxes:
            return False, dict(certified=False, reason="max_boxes",
                               worst_V_eff_lower=float(vl.min()), boxes_touched=touched)
        local = w.argmax(dim=1)
        dim = dsel[local]
        rows = torch.arange(lo.shape[0])
        mid = 0.5 * (lo[rows, dim] + hi[rows, dim])
        lo1, hi1 = lo.clone(), hi.clone(); hi1[rows, dim] = mid
        lo2, hi2 = lo.clone(), hi.clone(); lo2[rows, dim] = mid
        lo = torch.cat([lo1, lo2]); hi = torch.cat([hi1, hi2])
    return True, dict(certified=True, iterations=it, boxes_touched=touched)


def veff_local_cube(ce, psi, rho=RHO, n=200000, seed=5):
    """The central cube, same treatment h gets in c9: dense sampling for strict
    positivity off the equilibrium, plus the exact Hessian of V_eff at the equilibrium
    being positive definite (which is the P > 0 LMI, in Schur-complement form)."""
    rng = np.random.default_rng(seed)
    k = len(ce.act)
    x = torch.tensor(rng.uniform(-rho, rho, (n, k)), dtype=ce.dt)
    x = x[x.abs().max(dim=1).values > 0.05 * rho]
    with torch.no_grad():
        worst = float(ce.V_eff(x, psi).min())
    x0 = torch.zeros(k, dtype=ce.dt)
    H = torch.autograd.functional.hessian(
        lambda z: ce.V_eff(z.reshape(1, k), psi).squeeze(), x0)
    ev = float(torch.linalg.eigvalsh(0.5 * (H + H.T))[0])
    return dict(worst_V_eff_in_cube=round(worst, 9), hessian_min_eig=round(ev, 6),
                ok=bool(worst > 0 and ev > 0))


def slice_dims(pair):
    return (ACTIVE.index(pair[0]), ACTIVE.index(pair[1]))


def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    ce = Cert9(ec, ACTIVE)
    C, idx, _ = port_maps(s, ACTIVE, ref=REF, n_nbr=3)

    with open(os.path.join(RES, "c9_vector_cross.json")) as f:
        c9 = json.load(f)

    fields = {}
    p = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    for q in p.parameters():
        q.requires_grad_(False)
    fields["physics"] = p
    pn = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    pn.load_state_dict(torch.load(os.path.join(RES, "c9_vector_cross_psi.pt")))
    for q in pn.parameters():
        q.requires_grad_(False)
    fields["neural"] = pn

    print("=== c9b: V > 0 (Schur complement V_eff > 0) by interval BaB ===")
    print("proving positive definiteness over each arm's own PROVED slice box\n")

    out = {}
    for arm, psi in fields.items():
        rows = []
        for row in c9["arms"][arm]["rigorous_slices"]["slices"]:
            pair = tuple(row["pair"]); r = row["proved_radius_rad"]
            t = time.time()
            ok, st = bab_veff_slice(ce, psi, slice_dims(pair), r, RHO)
            rows.append(dict(pair=list(pair), proved_radius_rad=r,
                             V_eff_positive_proved=bool(ok), bab=st))
            print("    [%s] slice %s over the proved %.1f deg box: V_eff > 0 %s  (%.0fs)"
                  % (arm, pair, np.degrees(r), "PROVED" if ok else "NOT proved",
                     time.time() - t), flush=True)
        loc = veff_local_cube(ce, psi)
        print("    [%s] central cube: worst V_eff %+.3e, Hessian min eig %+.4f -> %s\n"
              % (arm, loc["worst_V_eff_in_cube"], loc["hessian_min_eig"],
                 "ok" if loc["ok"] else "FAILS"), flush=True)
        out[arm] = dict(slices=rows, local_cube=loc,
                        all_slices_proved=bool(all(r["V_eff_positive_proved"] for r in rows)))

    res = dict(
        title="c9b: interval-BaB proof of V > 0 for the c9 vector-cross certificate",
        why=("c9 proved the V_dot condition (h < 0) but not the V > 0 condition. With a "
             "fixed Psi = eps*Delta the latter is inherited from the c3/c5 choice of eps; "
             "with a learned Psi it is a real condition, since V_eff = V_pot - 1/2 Psi^T M "
             "Psi can go negative if the field grows. Unverified in both arms until now."),
        condition="V_eff(delta) = V_pot - 1/2 Psi^T M Psi > 0 off the equilibrium",
        rho_central_cube=RHO,
        arms=out,
        caveats=("central cube handled by dense sampling + exact Hessian, as h is in c9. "
                 "Positive definiteness is proved over the SLICE box, matching the scope of "
                 "c9's slice-BaB h result: both are statements about states whose angles lie "
                 "on that slice, not about the full 9-D sublevel set."),
        seconds=round(time.time() - t0, 1))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    run()
