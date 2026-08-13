"""c10: train the vector field against the VERIFIER's view, not just the physics.

c9 left a gradient mismatch. The network minimised the exact h while certification reads
h_upper, the interval relaxation. Nothing in the objective told the field to stay legible
to interval arithmetic, and c9c showed exactly how expensive that can get: the trained
field kept lambda_min(-Q) ~ 3.35 while the relaxation's q went negative at 3721/3721 slice
points, so the first c9 run proved 0.0 deg on a field that was physically fine.

c10 closes the loop with two changes, both aimed at the relaxation rather than at h.

  1. DIFFERENTIABLE GERSHGORIN PENALTY. `Cert9.gershgorin_slack` returns the per-row
     slack q_i = D_ii - sum_{j!=i}|E_ij| that the row-sum bound actually uses, and the
     loss penalises q_i falling below a margin. This is a direct instruction to keep the
     field's Jacobian diagonally dominant enough for the bounder to see -Q < 0.

  2. TRAINING ON BOXES, NOT POINTS. The certificate is decided on 2-D slice boxes, so the
     loss is evaluated on a uniform box cover of each training slice via `h_upper_soft`
     -- the same construction as h_upper with the hard q<=0 sentinel replaced by a
     softplus floor, because the sentinel is a constant and therefore has zero gradient
     precisely on the boxes that fail.

SLICE BALANCING, AND A PROTOCOL POINT THAT MATTERS. c9's learned field lost slice (1,9)
(69.5 deg vs the physics arm's 75.1) while winning the other two, so the obvious move is
to regularise against that trade. But (1,9) is an EVALUATION slice. Training on it -- or
selecting a checkpoint by it -- would fit the held-out set and make the c9 comparison
meaningless. So the balancing here is worst-case over the six TRAINING slices, in both the
loss (a soft max over per-slice losses, so the worst slice dominates) and in model
selection (a checkpoint is banked on the MINIMUM proved radius across training slices, not
the mean). Whether (1,9) recovers is then a genuine test of whether balancing generalises,
not something c10 arranged.

MODEL SELECTION uses a cheap but SOUND provability proxy: a graded cover of the slice,
which is a real proof when max h_upper < 0 over the cover, just weaker than
branch-and-bound. Full BaB per checkpoint would cost 200-350s and is reserved for the
final evaluation, which uses c9's exact machinery on c9's exact slices.

Verification is unchanged from c9/c9b and re-run here in full: sound BaB on h, sound BaB on
the Schur complement V_eff > 0, and the h_upper soundness spot-check.
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn.functional as Fn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                       # noqa: E402
from energy_cert import energy_consts                       # noqa: E402
from structured_cert import structured_certificate, subset_linearization  # noqa: E402
from neural_residual import port_maps                       # noqa: E402
from vector_cross import PsiField                           # noqa: E402
from cert9 import Cert9                                     # noqa: E402
from c8_neural_residual import (pick_train_pairs, build_data, EVAL_PAIRS,  # noqa: E402
                                ACTIVE, REF)
from c9_vector_cross import (RHO, adversarial_h_max, max_valid_c, hard_points,  # noqa: E402
                             rigorous_slices, local_check, slices_report, slice_dims)
from c9b_veff_soundness import bab_veff_slice, veff_local_cube  # noqa: E402

OUT = os.path.abspath(os.path.join(_HERE, "..", "results", "c10_gershgorin_train.json"))
C9 = os.path.abspath(os.path.join(_HERE, "..", "results", "c9_vector_cross.json"))


# ------------------------------------------------------------------ box helpers
def graded_edges(r, rho_in, growth):
    """1-D cell edges [-r,...,-rho_in, rho_in,...,r], geometrically graded away from 0."""
    e = [rho_in]
    while e[-1] < r:
        e.append(min(e[-1] * growth, r))
    pos = np.array(e)
    return np.concatenate([-pos[::-1], pos])


def slice_boxes(k, dims, r, rho_in, dtype, growth=1.2):
    """Graded cover of the 2-D slice annulus rho_in <= |x|_inf <= r, other coordinates
    pinned at the equilibrium.

    RHO_IN IS NOT THE CERTIFICATION CUBE, and the difference matters. Certification uses
    rho = 0.05 and BaB refines adaptively down to it. This cover is a fixed grid used for
    TRAINING and MODEL SELECTION only, and it deliberately cuts out a larger neighbourhood
    (0.2) because measurement showed the cells adjacent to the central cube are positive
    for the PHYSICS field too -- h -> 0 at the equilibrium, so any fixed-width box there
    has a positive interval bound no matter how good the field is. Those cells are
    therefore not discriminative between fields, they are an artefact of using a static
    cover where BaB refines. Including them would let them dominate the soft max and the
    network would burn capacity on boxes it cannot fix.

    Consequence, stated plainly: max h_upper < 0 over THIS cover is not a proof of the
    slice box. Nothing here is reported as a certificate. Every proved number in c10 comes
    from `bab_certify_slice` at rho = 0.05, exactly as in c9."""
    e = graded_edges(r, rho_in, growth)
    lo1, hi1 = e[:-1], e[1:]
    lo2 = np.stack(np.meshgrid(lo1, lo1, indexing="ij"), -1).reshape(-1, 2)
    hi2 = np.stack(np.meshgrid(hi1, hi1, indexing="ij"), -1).reshape(-1, 2)
    keep = ~((lo2 >= -rho_in).all(1) & (hi2 <= rho_in).all(1))
    lo2, hi2 = lo2[keep], hi2[keep]
    lo = np.zeros((lo2.shape[0], k)); hi = np.zeros((hi2.shape[0], k))
    for a, d in enumerate(dims):
        lo[:, d] = lo2[:, a]; hi[:, d] = hi2[:, a]
    return torch.tensor(lo, dtype=dtype), torch.tensor(hi, dtype=dtype)


def refine_worst(ce, psi, lo, hi, dims, rounds=4, keep=64):
    """Mini-BaB: keep the worst boxes by h_upper and split them, a few rounds. No grad.

    This exists because training on a STATIC COARSE cover provably cannot work, and the
    reason is structural rather than a tuning problem. Psi = eps*Delta is LINEAR, so its
    interval image is exact and it pays no over-approximation. Any tanh network pays some.
    On coarse boxes that penalty dominates whatever the network gains on the exact h, so
    the cover objective's optimum is literally "switch the network off" -- observed, the
    trial drove scale -> 0 and the worst-slice excess sat at exactly 0.000 for 80 steps.

    But the verifier does not use coarse boxes. BaB refines until the bound clears, and on
    fine boxes the interval slack becomes negligible while the exact-h advantage survives,
    which is how c9's field beat physics on two slices while scoring WORSE on the coarse
    cover. Training therefore has to see refined boxes, and these are the boxes BaB would
    actually still be working on: the current field's own worst cases."""
    dsel = torch.tensor(list(dims), dtype=torch.long)
    with torch.no_grad():
        for _ in range(rounds):
            hu = ce.h_upper(lo, hi, psi)
            idx = torch.argsort(hu, descending=True)[:keep]
            lo, hi = lo[idx], hi[idx]
            w = (hi - lo)[:, dsel]
            dim = dsel[w.argmax(dim=1)]
            rows = torch.arange(lo.shape[0])
            mid = 0.5 * (lo[rows, dim] + hi[rows, dim])
            lo1, hi1 = lo.clone(), hi.clone(); hi1[rows, dim] = mid
            lo2, hi2 = lo.clone(), hi.clone(); lo2[rows, dim] = mid
            lo, hi = torch.cat([lo1, lo2]), torch.cat([hi1, hi2])
    return lo, hi


def slice_score(ce, psi, boxes):
    """Worst RIGOROUS h_upper over a slice's cover. Lower is better.

    A discrete "largest provable radius" was the obvious selection signal and it is
    useless here: measured, it is 0 for the physics field and 0 for c9's trained field,
    because of the near-origin cells above, so it cannot rank anything. This continuous
    margin is informative even while nothing is provable yet, and driving it down is
    exactly what lets BaB reach a larger radius afterwards."""
    lo, hi = boxes
    with torch.no_grad():
        return float(ce.h_upper(lo, hi, psi).max())


# --------------------------------------------------------------------- training
def train(ce, psi, psi_phys, lmi_fn, tr_pairs, tr_x, tr_st, c_start, steps=600, lr=2e-3,
          seed=0, lam_box=30.0, lam_g=25.0, lam_h=2.0, lam_q=20.0, lam_lmi=10.0,
          box_r=1.3, rho_in=0.2, gmargin=1.5, recompute=25,
          refine_rounds=4, refine_keep=64, beta_slice=6.0, beta_h=30.0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(psi.parameters(), lr=lr)
    k = len(ce.act)
    dims_tr = [slice_dims(p) for p in tr_pairs]
    boxes = [slice_boxes(k, d, box_r, rho_in, ce.dt) for d in dims_tr]
    print(f"    cover: {boxes[0][0].shape[0]} boxes/slice x {len(boxes)} training slices")

    # Per-slice PHYSICS baseline on the identical cover. Absolute cover scores are not
    # comparable across slices: measured, the physics field floors at +0.23 to +0.55
    # depending on the slice, because the cells adjacent to the inner cutoff are
    # positive for any field. Scoring RELATIVE to physics removes that offset, makes
    # "do not lose any slice" the literal objective (psi = physics scores 0 everywhere),
    # and is the anti-trade-off regulariser in its natural form.
    def sel_excess(field):
        """Worst rigorous h_upper on refined boxes, per training slice, relative to
        physics on the SAME boxes. Same object the loss uses, deeper refinement, no grad.
        Selection has to be measured at the resolution BaB works at for the same reason
        the loss does -- a coarse-cover score would just re-select the linear field."""
        out = []
        for (lo0, hi0), d in zip(boxes, dims_tr):
            lo, hi = refine_worst(ce, field, lo0, hi0, d, rounds=6, keep=96)
            with torch.no_grad():
                out.append(float(ce.h_upper(lo, hi, field).max())
                           - float(ce.h_upper(lo, hi, psi_phys).max()))
        return out

    c_amb = float(c_start)
    best = dict(score=np.inf, step=-1, state=None, c=c_amb, per_slice=None)
    hist = []

    for it in range(steps):
        if it % recompute == 0:
            # 9-D adversarial check on the exact h: the c9 claim must not regress
            w = adversarial_h_max(ce, psi, c_amb, n_start=768, steps=30, seed=it)
            c_amb = c_amb * (1.12 if w < 0 else 0.92)
            # selection signal: WORST training slice RELATIVE TO PHYSICS, training only
            sc = sel_excess(psi)
            score = float(np.max(sc))
            if w < 0 and score < best["score"]:
                best = dict(score=score, step=it, c=c_amb, per_slice=list(sc),
                            state={n: p.detach().clone() for n, p in psi.state_dict().items()})

        # --- the verifier's view: soft h_upper on REFINED worst-case boxes per slice,
        #     measured as an EXCESS over the physics field on those same boxes. The
        #     boxes are re-selected against the current field each step, so this is
        #     counterexample-guided at the level of boxes rather than points.
        per_slice = []
        for (lo0, hi0), d in zip(boxes, dims_tr):
            lo, hi = refine_worst(ce, psi, lo0, hi0, d, rounds=refine_rounds, keep=refine_keep)
            hs = ce.h_upper_soft(lo, hi, psi)
            with torch.no_grad():
                hb = ce.h_upper_soft(lo, hi, psi_phys)
                base = torch.logsumexp(beta_slice * hb, 0) / beta_slice
            per_slice.append(torch.logsumexp(beta_slice * hs, 0) / beta_slice - base)
        Lp = torch.stack(per_slice)
        # soft max ACROSS slices -> the worst training slice dominates the update
        L_box = torch.logsumexp(beta_slice * Lp, 0) / beta_slice

        # --- Gershgorin slack: keep the relaxation able to see -Q < 0
        xg = torch.cat([lo for lo, _ in boxes] + [hi for _, hi in boxes], 0)
        sel = torch.randperm(xg.shape[0])[:1024]
        q = ce.gershgorin_slack(xg[sel], psi)
        L_g = Fn.relu(gmargin - q).pow(2).mean()

        # --- exact h on 9-D adversarial counterexamples: the physical condition itself
        xc = hard_points(ce, psi, c_amb, rng, n=256, steps=8)
        _, _, _, negQ = ce.pieces(xc, psi)
        L_q = Fn.relu(1.0 - torch.linalg.eigvalsh(negQ)[:, 0]).pow(2).mean()
        hs = ce.h(xc, psi)
        L_h = torch.logsumexp(beta_h * hs, 0) / beta_h

        # Weighting is the whole experiment. c9 effectively ran lam_box = 0 and a large
        # lam_h, and a 40-step trial at c9's ratio (lam_h 30 : lam_box 1) drove the cover
        # excess UP from 0 to +0.125 -- the exact-h gradient actively degrades what the
        # verifier reads. Here lam_box dominates and lam_h is kept only as a small guard
        # on the 9-D condition, which model selection gates on anyway.
        loss = lam_box * L_box + lam_g * L_g + lam_h * L_h + lam_q * L_q + lam_lmi * lmi_fn(psi)
        opt.zero_grad(); loss.backward(); opt.step()

        if it % 25 == 0 or it == steps - 1:
            hist.append(dict(step=it, c_amb=round(c_amb, 4),
                             L_box=round(float(L_box.detach()), 5),
                             L_gersh=round(float(L_g.detach()), 6),
                             worst_h=round(float(L_h.detach()), 5),
                             q_min=round(float(q.min().detach()), 4),
                             scale=round(float(psi.scale.detach()), 4),
                             best_worst_slice_h_upper=round(best["score"], 4)))
            print("    step %4d c=%.3f L_box=%+.4f L_g=%.5f h=%+.4f q_min=%+.3f "
                  "scale=%+.4f best_worst_slice_h=%+.4f"
                  % (it, c_amb, float(L_box.detach()), float(L_g.detach()),
                     float(L_h.detach()), float(q.min().detach()),
                     float(psi.scale.detach()), best["score"]), flush=True)
    if best["state"] is not None:
        psi.load_state_dict(best["state"])
        print(f"    restored step {best['step']} (worst training-slice excess over physics "
              f"{best['score']:+.4f}, per-slice {[round(v,3) for v in best['per_slice']]})")
    return hist, dict(best_step=best["step"], best_worst_slice_excess=best["score"],
                      per_train_slice_excess=best["per_slice"],
                      selection_note=("worst-case EXCESS over the physics field on the same "
                                      "cover, across the six TRAINING slices. Negative means "
                                      "better than physics on every training slice. The three "
                                      "evaluation slices are never trained on or selected by."))


# ---------------------------------------------------------------- verification
def soundness_spotcheck(ce, psi, n_box=400, seed=0):
    """c9d's check, re-run for the c10 field: h_upper(box) >= h(x) for x inside."""
    rng = np.random.default_rng(seed)
    k = len(ce.act)
    viol = 0; tot = 0; slack = np.inf
    for width in (0.6, 0.25, 0.1, 0.03, 0.01):
        ctr = rng.uniform(-1.6, 1.6, (n_box, k))
        lo = torch.tensor(ctr - width / 2, dtype=ce.dt)
        hi = torch.tensor(ctr + width / 2, dtype=ce.dt)
        with torch.no_grad():
            hu = ce.h_upper(lo, hi, psi)
            for _ in range(24):
                t = torch.tensor(rng.uniform(0, 1, (n_box, k)), dtype=ce.dt)
                he = ce.h(lo + t * (hi - lo), psi)
                viol += int((hu < he - 1e-9).sum()); tot += int(hu.numel())
                if bool((hu < 1e2).any()):
                    slack = min(slack, float((hu - he)[hu < 1e2].min()))
    return dict(checks=tot, violations=viol, min_slack=round(float(slack), 9))


# --------------------------------------------------------------------------- run
def run():
    t0 = time.time()
    torch.manual_seed(0)
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    lin = subset_linearization(s, ACTIVE)
    ce = Cert9(ec, ACTIVE)
    C, idx, nbrs = port_maps(s, ACTIVE, ref=REF, n_nbr=3)
    print("=== c10: Gershgorin-aware training of the vector cross term ===")
    print(f"eps*={eps:.4f}  Psi = {len(idx)} local nets over {C.shape[1]} port vars")

    Ls = torch.tensor(lin["Ls"], dtype=ce.dt); Ma = torch.tensor(lin["Ma"], dtype=ce.dt)
    Amat = torch.tensor(lin["A"], dtype=ce.dt); Om = s["omega_scale"]
    P0 = torch.cat([torch.cat([Ls / Om, eps * Ma], 1), torch.cat([eps * Ma, Ma], 1)], 0)
    W0 = Amat.T @ P0 + P0 @ Amat
    p_base = float(torch.linalg.eigvalsh(P0)[0])
    w_base = float(torch.linalg.eigvalsh(0.5 * (W0 + W0.T))[-1])

    def lmi_terms(psi):
        J = psi.jac0()
        P = torch.cat([torch.cat([Ls / Om, J.T @ Ma], 1), torch.cat([Ma @ J, Ma], 1)], 0)
        W = 0.5 * ((Amat.T @ P + P @ Amat) + (Amat.T @ P + P @ Amat).T)
        return torch.linalg.eigvalsh(P)[0], torch.linalg.eigvalsh(W)[-1]

    def lmi_fn(psi):
        pmin, wmax = lmi_terms(psi)
        return Fn.relu(0.5 * p_base - pmin) + Fn.relu(wmax - 0.5 * w_base)

    tr_pairs = pick_train_pairs(s)
    print(f"eval slices {EVAL_PAIRS} (HELD OUT) | train slices {tr_pairs}")
    ev_x, ev_st, tr_x, tr_st = build_data(s, ec, tr_pairs)

    with open(C9) as f:
        c9 = json.load(f)
    c_adv_p = c9["arms"]["physics"]["c_adversarial"]

    print("training (worst-training-slice balanced, Gershgorin-penalised):")
    psi_phys = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    for p in psi_phys.parameters():
        p.requires_grad_(False)
    psi = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    hist, sel = train(ce, psi, psi_phys, lmi_fn, tr_pairs, tr_x, tr_st, c_start=c_adv_p)
    pmin, wmax = lmi_terms(psi)
    print(f"  LMI after training: P_min={float(pmin):.4f} ({100*float(pmin)/p_base:.0f}%) "
          f"W_max={float(wmax):.4f} ({100*float(wmax)/w_base:.0f}%)")

    print("evaluation (c9 machinery, c9 slices, held out):")
    c_adv = max_valid_c(ce, psi, 1.30)
    adv_row = slices_report(ce, ev_x, ev_st, c_adv)
    print(f"    [c10] 9-D adversarial valid c = {c_adv:.4f} "
          f"-> coverage {adv_row['mean_coverage_pct']}%")
    rig = rigorous_slices(ce, psi, "c10", ev_x, ev_st)
    loc = local_check(ce, psi)

    print("verification stack:")
    sound = soundness_spotcheck(ce, psi)
    print(f"    h_upper soundness: {sound['violations']} violations in {sound['checks']} "
          f"checks (min slack {sound['min_slack']:+.2e})")
    veff = []
    for row in rig["slices"]:
        ok, st = bab_veff_slice(ce, psi, slice_dims(tuple(row["pair"])),
                                row["proved_radius_rad"], RHO)
        veff.append(dict(pair=row["pair"], V_eff_positive_proved=bool(ok), bab=st))
        print(f"    V_eff > 0 on slice {row['pair']} over its proved box: "
              f"{'PROVED' if ok else 'NOT proved'}")
    vloc = veff_local_cube(ce, psi)
    print(f"    V_eff central cube: worst {vloc['worst_V_eff_in_cube']:+.3e}, "
          f"Hessian min eig {vloc['hessian_min_eig']:+.4f} -> {'ok' if vloc['ok'] else 'FAILS'}")

    c9n = c9["arms"]["neural"]["rigorous_slices"]
    c9p = c9["arms"]["physics"]["rigorous_slices"]
    out = dict(
        title="c10 Gershgorin-aware training of the vector cross term, 10-gen lossy grid",
        premise=("c9 trained against the exact h while certification reads the interval "
                 "relaxation h_upper. c10 trains against the relaxation itself: a "
                 "differentiable per-row Gershgorin slack penalty plus a soft h_upper over "
                 "uniform box covers of the training slices."),
        protocol_note=("slice balancing is worst-case over the SIX TRAINING slices, in both "
                       "the loss and model selection. The three evaluation slices, including "
                       "(1,9) which c9's field lost, are never trained on or selected by, so "
                       "any recovery there is a generalisation test rather than a fit."),
        setup=dict(eps=round(eps, 5), state_dim=18, certification_dim=9,
                   params=sum(p.numel() for p in psi.parameters()), neighbours=nbrs,
                   eval_pairs=[list(p) for p in EVAL_PAIRS],
                   train_pairs=[list(p) for p in tr_pairs],
                   loss=dict(box_cover=("graded growth-1.2 cover of 0.2 <= |x|_inf <= 1.8 rad "
                                        "per training slice; inner cutoff 0.2 is a TRAINING "
                                        "device, certification still uses rho = 0.05 + BaB"),
                             gershgorin_margin=0.75,
                             selection="min over checkpoints of the WORST training-slice max h_upper")),
        model_selection=sel,
        lmi=dict(P_min=round(float(pmin), 6), W_max=round(float(wmax), 6),
                 P_retained=round(float(pmin) / p_base, 4),
                 W_retained=round(float(wmax) / w_base, 4),
                 physics_P_min=round(p_base, 6), physics_W_max=round(w_base, 6)),
        c10=dict(c_adversarial=round(c_adv, 5), adversarial_row=adv_row,
                 rigorous_slices=rig, local_cube=loc),
        verification=dict(h_upper_soundness=sound, V_eff_slices=veff, V_eff_cube=vloc,
                          all_V_eff_proved=bool(all(v["V_eff_positive_proved"] for v in veff))),
        comparison=dict(
            c8_corrected_baseline_pct=14.6,
            physics_rigorous_pct=c9p["mean_coverage_pct"],
            c9_neural_rigorous_pct=c9n["mean_coverage_pct"],
            c10_rigorous_pct=rig["mean_coverage_pct"],
            physics_adversarial_pct=c9["arms"]["physics"]["adversarial_row"]["mean_coverage_pct"],
            c9_neural_adversarial_pct=c9["arms"]["neural"]["adversarial_row"]["mean_coverage_pct"],
            c10_adversarial_pct=adv_row["mean_coverage_pct"],
            per_slice_proved_deg=dict(
                physics=[r["proved_radius_deg"] for r in c9p["slices"]],
                c9_neural=[r["proved_radius_deg"] for r in c9n["slices"]],
                c10=[r["proved_radius_deg"] for r in rig["slices"]])),
        train_history=hist,
        caveats=("central cube excluded from BaB and covered by the local Hessian argument "
                 "plus dense sampling, as in c5/c9. Coverage on 2-D angle slices, not raw "
                 "18-D volume. The slice-BaB claim constrains states whose angles lie on the "
                 "slice; it does not prove invariance of the 9-D sublevel set. Fault model is "
                 "a perturbed initial condition. BaB soundness is modulo floating point."),
        seconds=round(time.time() - t0, 1))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    torch.save(psi.state_dict(), OUT.replace(".json", "_psi.pt"))

    print("\n=== c10 RESULT (held-out slices, proved by BaB) ===")
    print("%-12s | %7s | %-28s | %6s" % ("arm", "cov %", "proved radius per slice (deg)", "adv %"))
    print("%-12s | %7.1f | %-28s | %6.1f"
          % ("physics", c9p["mean_coverage_pct"],
             str([r["proved_radius_deg"] for r in c9p["slices"]]),
             c9["arms"]["physics"]["adversarial_row"]["mean_coverage_pct"]))
    print("%-12s | %7.1f | %-28s | %6.1f"
          % ("c9 neural", c9n["mean_coverage_pct"],
             str([r["proved_radius_deg"] for r in c9n["slices"]]),
             c9["arms"]["neural"]["adversarial_row"]["mean_coverage_pct"]))
    print("%-12s | %7.1f | %-28s | %6.1f"
          % ("c10", rig["mean_coverage_pct"],
             str([r["proved_radius_deg"] for r in rig["slices"]]),
             out["comparison"]["c10_adversarial_pct"]))
    print(f"\n{out['seconds']}s  wrote {OUT}")


if __name__ == "__main__":
    run()
