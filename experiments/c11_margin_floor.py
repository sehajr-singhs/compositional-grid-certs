"""c11: stop the LMI margins decaying, and measure what that costs.

Across c9 -> c10 the learned field bought proved coverage by spending structural margin:

    arm      P_min (% of physics)   W_max (%)   proved coverage
    physics        100                 100          23.2%
    c9              78                  66          24.0%
    c10             62                  55          24.3%

The existing constraint is a hinge at 50%, so W at 55% is nearly binding. Worth being
precise about what that does and does not threaten: the certificate rests on h < 0 and
V_eff > 0, both PROVED by BaB for c10, not on the LMI. P_min and W_max are the c3/c6
equilibrium-level conditions. But the chain is real -- P_min -> 0 means V loses positive
definiteness at the equilibrium, V_eff > 0 fails, and the certificate voids -- and the
V_eff cube Hessian is decaying in step (+0.184 physics, +0.174 c9, +0.146 c10). So this is
a genuine failure mode being approached, not an imminent collapse.

c11 replaces the 50% hinge with a LOG BARRIER at a hard floor:

    s_P = (P_min - f*P_base) / ((1-f)*P_base)          penalty -mu*log(s_P)
    s_W = (f*W_base - W_max) / ((1-f)*|W_base|)        penalty -mu*log(s_W)

Both slacks equal 1 at the physics field, so the barrier is 0 at initialisation and
diverges at the floor; below it a linear continuation keeps the gradient finite instead of
NaN. The barrier is a soft guide. The HARD guarantee is in model selection, which banks a
checkpoint only if it actually satisfies the floor, so the reported field meets it whatever
the barrier weighting does.

Everything else is c10 unchanged -- same seed, same graded cover, same mini-BaB refinement,
same weights, same step count -- so the only moving part is the margin constraint and any
coverage change is attributable to it.

Two floors are run, 80% (the target) and 90%, because the interesting question is not
whether the floor can be met but what it COSTS. c10 supplies the third point at the old 50%
hinge, giving a three-point margin-vs-coverage frontier on identical machinery.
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
from c10_gershgorin_train import slice_boxes, refine_worst, soundness_spotcheck  # noqa: E402

OUT = os.path.abspath(os.path.join(_HERE, "..", "results", "c11_margin_floor.json"))
C9 = os.path.abspath(os.path.join(_HERE, "..", "results", "c9_vector_cross.json"))
C10 = os.path.abspath(os.path.join(_HERE, "..", "results", "c10_gershgorin_train.json"))


def log_barrier(slack_frac, mu, eps0=1e-3):
    """A FLOOR, not a margin-maximiser: -mu*log(s) on (eps0, 1), zero once s >= 1, and a
    linear continuation below eps0 so an infeasible step gives a large finite gradient
    instead of NaN.

    The clamp at s = 1 matters. An unclamped log barrier keeps rewarding slack forever, and
    a 60-step trial confirmed it: margins ran to P = 106.8% and W = 103.3%, well past the
    80% floor. That is a margin-maximising term wearing a barrier's clothes, and it would
    make every floor setting converge to the same over-constrained field, collapsing the
    frontier this experiment exists to measure. Clamped, the barrier is silent while the
    floor is met, so the coverage objective spends all remaining freedom and each floor
    settles near its own value."""
    s = slack_frac
    inside = -mu * torch.log(torch.clamp(torch.clamp(s, max=1.0), min=eps0))
    outside = mu * (-np.log(eps0) + (eps0 - s) / eps0)
    return torch.where(s > eps0, inside, outside)


def train(ce, psi, psi_phys, lmi_terms, p_base, w_base, floor, tr_pairs, c_start,
          steps=600, lr=2e-3, seed=0, lam_box=30.0, lam_g=25.0, lam_h=2.0, lam_q=20.0,
          mu=1.0, box_r=1.3, rho_in=0.2, gmargin=1.5, recompute=25,
          refine_rounds=4, refine_keep=64, beta_slice=6.0, beta_h=30.0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(psi.parameters(), lr=lr)
    k = len(ce.act)
    dims_tr = [slice_dims(p) for p in tr_pairs]
    boxes = [slice_boxes(k, d, box_r, rho_in, ce.dt) for d in dims_tr]
    p_floor = floor * p_base
    w_floor = floor * w_base                    # both negative; W_max must stay BELOW this
    p_ref = (1.0 - floor) * p_base
    w_ref = (1.0 - floor) * abs(w_base)
    print(f"    floor {floor:.2f}: P_min >= {p_floor:.4f}, W_max <= {w_floor:.4f}")

    def margins(field):
        pmin, wmax = lmi_terms(field)
        return pmin, wmax, (pmin - p_floor) / p_ref, (w_floor - wmax) / w_ref

    def sel_excess(field):
        out = []
        for (lo0, hi0), d in zip(boxes, dims_tr):
            lo, hi = refine_worst(ce, field, lo0, hi0, d, rounds=6, keep=96)
            with torch.no_grad():
                out.append(float(ce.h_upper(lo, hi, field).max())
                           - float(ce.h_upper(lo, hi, psi_phys).max()))
        return out

    c_amb = float(c_start)
    best = dict(score=np.inf, step=-1, state=None, per_slice=None, P=None, W=None)
    hist = []
    for it in range(steps):
        if it % recompute == 0:
            w_adv = adversarial_h_max(ce, psi, c_amb, n_start=768, steps=30, seed=it)
            c_amb = c_amb * (1.12 if w_adv < 0 else 0.92)
            with torch.no_grad():
                pmin, wmax, sp, sw = margins(psi)
            # HARD GATE: a checkpoint is only eligible if it meets the floor. This, not
            # the barrier, is what makes the reported margin guaranteed.
            feasible = bool(float(sp) > 0 and float(sw) > 0)
            sc = sel_excess(psi)
            score = float(np.max(sc))
            if w_adv < 0 and feasible and score < best["score"]:
                best = dict(score=score, step=it, per_slice=list(sc),
                            P=float(pmin), W=float(wmax),
                            state={n: p.detach().clone() for n, p in psi.state_dict().items()})

        per_slice = []
        for (lo0, hi0), d in zip(boxes, dims_tr):
            lo, hi = refine_worst(ce, psi, lo0, hi0, d, rounds=refine_rounds, keep=refine_keep)
            hs = ce.h_upper_soft(lo, hi, psi)
            with torch.no_grad():
                base = torch.logsumexp(beta_slice * ce.h_upper_soft(lo, hi, psi_phys), 0) / beta_slice
            per_slice.append(torch.logsumexp(beta_slice * hs, 0) / beta_slice - base)
        L_box = torch.logsumexp(beta_slice * torch.stack(per_slice), 0) / beta_slice

        xg = torch.cat([lo for lo, _ in boxes] + [hi for _, hi in boxes], 0)
        q = ce.gershgorin_slack(xg[torch.randperm(xg.shape[0])[:1024]], psi)
        L_g = Fn.relu(gmargin - q).pow(2).mean()

        xc = hard_points(ce, psi, c_amb, rng, n=256, steps=8)
        _, _, _, negQ = ce.pieces(xc, psi)
        L_q = Fn.relu(1.0 - torch.linalg.eigvalsh(negQ)[:, 0]).pow(2).mean()
        L_h = torch.logsumexp(beta_h * ce.h(xc, psi), 0) / beta_h

        pmin_t, wmax_t, sp_t, sw_t = margins(psi)
        L_bar = log_barrier(sp_t, mu) + log_barrier(sw_t, mu)

        loss = lam_box * L_box + lam_g * L_g + lam_h * L_h + lam_q * L_q + L_bar
        opt.zero_grad(); loss.backward(); opt.step()

        if it % 25 == 0 or it == steps - 1:
            hist.append(dict(step=it, L_box=round(float(L_box.detach()), 5),
                             L_barrier=round(float(L_bar.detach()), 4),
                             P_pct=round(100 * float(pmin_t.detach()) / p_base, 1),
                             W_pct=round(100 * float(wmax_t.detach()) / w_base, 1),
                             scale=round(float(psi.scale.detach()), 4),
                             best_excess=round(best["score"], 4)))
            print("    step %4d L_box=%+.4f bar=%.3f P=%5.1f%% W=%5.1f%% scale=%+.4f best=%+.4f"
                  % (it, float(L_box.detach()), float(L_bar.detach()),
                     100 * float(pmin_t.detach()) / p_base, 100 * float(wmax_t.detach()) / w_base,
                     float(psi.scale.detach()), best["score"]), flush=True)
    if best["state"] is not None:
        psi.load_state_dict(best["state"])
        print(f"    restored step {best['step']} (excess {best['score']:+.4f}, "
              f"P={100*best['P']/p_base:.1f}% W={100*best['W']/w_base:.1f}%)")
    else:
        print("    NO feasible checkpoint met the floor -- reporting physics field")
    return hist, dict(best_step=best["step"], best_worst_slice_excess=best["score"],
                      per_train_slice_excess=best["per_slice"],
                      feasible_checkpoint_found=best["state"] is not None)


def run():
    t0 = time.time()
    torch.manual_seed(0)
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    lin = subset_linearization(s, ACTIVE)
    ce = Cert9(ec, ACTIVE)
    C, idx, nbrs = port_maps(s, ACTIVE, ref=REF, n_nbr=3)

    Ls = torch.tensor(lin["Ls"], dtype=ce.dt); Ma = torch.tensor(lin["Ma"], dtype=ce.dt)
    Amat = torch.tensor(lin["A"], dtype=ce.dt); Om = s["omega_scale"]
    P0 = torch.cat([torch.cat([Ls / Om, eps * Ma], 1), torch.cat([eps * Ma, Ma], 1)], 0)
    W0 = Amat.T @ P0 + P0 @ Amat
    p_base = float(torch.linalg.eigvalsh(P0)[0])
    w_base = float(torch.linalg.eigvalsh(0.5 * (W0 + W0.T))[-1])

    def lmi_terms(psi):
        J = psi.jac0()
        P = torch.cat([torch.cat([Ls / Om, J.T @ Ma], 1), torch.cat([Ma @ J, Ma], 1)], 0)
        Wm = Amat.T @ P + P @ Amat
        Wm = 0.5 * (Wm + Wm.T)
        return torch.linalg.eigvalsh(P)[0], torch.linalg.eigvalsh(Wm)[-1]

    tr_pairs = pick_train_pairs(s)
    ev_x, ev_st, tr_x, tr_st = build_data(s, ec, tr_pairs)
    with open(C9) as f:
        c9 = json.load(f)
    with open(C10) as f:
        c10 = json.load(f)
    c_start = c9["arms"]["physics"]["c_adversarial"]

    print("=== c11: log-barrier structural margin floor ===")
    print(f"physics LMI baseline P_min={p_base:.4f} W_max={w_base:.4f}")
    print(f"c10 landed at P {c10['lmi']['P_retained']*100:.0f}% W "
          f"{c10['lmi']['W_retained']*100:.0f}% with {c10['c10']['rigorous_slices']['mean_coverage_pct']}% proved\n")

    psi_phys = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    for p in psi_phys.parameters():
        p.requires_grad_(False)

    arms = {}
    for floor in (0.80, 0.90):
        tag = f"floor_{int(floor*100)}"
        print(f"--- {tag} ---")
        psi = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
        hist, sel = train(ce, psi, psi_phys, lmi_terms, p_base, w_base, floor,
                          tr_pairs, c_start)
        pmin, wmax = lmi_terms(psi)
        pr, wr = float(pmin) / p_base, float(wmax) / w_base
        print(f"  final LMI: P_min={float(pmin):.4f} ({100*pr:.1f}%) "
              f"W_max={float(wmax):.4f} ({100*wr:.1f}%)")
        c_adv = max_valid_c(ce, psi, 1.30)
        adv_row = slices_report(ce, ev_x, ev_st, c_adv)
        print(f"  9-D adversarial c={c_adv:.4f} -> {adv_row['mean_coverage_pct']}%")
        rig = rigorous_slices(ce, psi, tag, ev_x, ev_st)
        sound = soundness_spotcheck(ce, psi)
        print(f"  h_upper soundness: {sound['violations']} violations in {sound['checks']} checks")
        veff = []
        for row in rig["slices"]:
            ok, st = bab_veff_slice(ce, psi, slice_dims(tuple(row["pair"])),
                                    row["proved_radius_rad"], RHO)
            veff.append(dict(pair=row["pair"], V_eff_positive_proved=bool(ok), bab=st))
            print(f"  V_eff > 0 on slice {row['pair']}: {'PROVED' if ok else 'NOT proved'}")
        vloc = veff_local_cube(ce, psi)
        print(f"  V_eff cube: worst {vloc['worst_V_eff_in_cube']:+.3e}, "
              f"Hessian min eig {vloc['hessian_min_eig']:+.4f}\n")
        arms[tag] = dict(
            floor=floor, model_selection=sel,
            lmi=dict(P_min=round(float(pmin), 6), W_max=round(float(wmax), 6),
                     P_retained=round(pr, 4), W_retained=round(wr, 4),
                     floor_met=bool(pr >= floor - 1e-9 and wr >= floor - 1e-9)),
            c_adversarial=round(c_adv, 5), adversarial_row=adv_row,
            rigorous_slices=rig, local_cube=local_check(ce, psi),
            verification=dict(h_upper_soundness=sound, V_eff_slices=veff, V_eff_cube=vloc,
                              all_V_eff_proved=bool(all(v["V_eff_positive_proved"] for v in veff))),
            train_history=hist)
        torch.save(psi.state_dict(), OUT.replace(".json", f"_{tag}_psi.pt"))
        with open(OUT, "w") as f:
            json.dump(dict(title="c11 structural margin floor via log barrier", arms=arms,
                           partial=True), f, indent=2)

    frontier = [dict(arm="physics", P_pct=100.0, W_pct=100.0,
                     proved_cov=c9["arms"]["physics"]["rigorous_slices"]["mean_coverage_pct"],
                     per_slice_deg=[r["proved_radius_deg"]
                                    for r in c9["arms"]["physics"]["rigorous_slices"]["slices"]]),
                dict(arm="c9 (hinge 50%)", P_pct=round(100 * c9["arms"]["neural"]["lmi"]["P_retained"], 1),
                     W_pct=round(100 * c9["arms"]["neural"]["lmi"]["W_retained"], 1),
                     proved_cov=c9["arms"]["neural"]["rigorous_slices"]["mean_coverage_pct"],
                     per_slice_deg=[r["proved_radius_deg"]
                                    for r in c9["arms"]["neural"]["rigorous_slices"]["slices"]]),
                dict(arm="c10 (hinge 50%)", P_pct=round(100 * c10["lmi"]["P_retained"], 1),
                     W_pct=round(100 * c10["lmi"]["W_retained"], 1),
                     proved_cov=c10["c10"]["rigorous_slices"]["mean_coverage_pct"],
                     per_slice_deg=[r["proved_radius_deg"]
                                    for r in c10["c10"]["rigorous_slices"]["slices"]])]
    for tag, a in arms.items():
        frontier.append(dict(arm=f"c11 {tag}", P_pct=round(100 * a["lmi"]["P_retained"], 1),
                             W_pct=round(100 * a["lmi"]["W_retained"], 1),
                             proved_cov=a["rigorous_slices"]["mean_coverage_pct"],
                             per_slice_deg=[r["proved_radius_deg"]
                                            for r in a["rigorous_slices"]["slices"]]))

    out = dict(
        title="c11 structural margin floor: log barrier on the c3/c6 LMI eigenvalues",
        premise=("c9 -> c10 bought proved coverage by spending LMI margin (P 78 -> 62%, "
                 "W 66 -> 55%) against a hinge at 50%. c11 replaces the hinge with a log "
                 "barrier at a hard floor and measures what the floor costs."),
        scope_note=("the certificate rests on h < 0 and V_eff > 0, both BaB-proved, not on "
                    "the LMI. P_min/W_max are the c3/c6 equilibrium-level conditions. The "
                    "failure chain is real but indirect: P_min -> 0 costs positive "
                    "definiteness of V at the equilibrium, which fails V_eff > 0."),
        barrier=("s_P = (P_min - f*P_base)/((1-f)*P_base), s_W = (f*W_base - W_max)/((1-f)*|W_base|), "
                 "penalty -mu*log(s) each, mu = 1.0, linear continuation below s = 1e-3. Both "
                 "slacks are 1 at the physics field. The HARD guarantee is the model-selection "
                 "gate, which banks only checkpoints that actually satisfy the floor."),
        physics_lmi=dict(P_min=round(p_base, 6), W_max=round(w_base, 6)),
        arms=arms, frontier=frontier,
        caveats=("identical to c10: central cube excluded from BaB, slice-BaB does not prove "
                 "invariance of the 9-D sublevel set, coverage on 2-D angle slices, "
                 "perturbed-initial-condition fault model, BaB sound modulo floating point. "
                 "The LMI is an equilibrium condition; the floor constrains the Jacobian at "
                 "the origin, not the field's behaviour far out."),
        seconds=round(time.time() - t0, 1))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)

    print("=== c11 MARGIN vs COVERAGE FRONTIER (held-out slices, BaB-proved) ===")
    print("%-18s %7s %7s %10s  %s" % ("arm", "P %", "W %", "proved %", "per-slice deg"))
    for r in frontier:
        print("%-18s %7.1f %7.1f %10.1f  %s"
              % (r["arm"], r["P_pct"], r["W_pct"], r["proved_cov"], r["per_slice_deg"]))
    print(f"\n{out['seconds']}s  wrote {OUT}")


if __name__ == "__main__":
    run()
