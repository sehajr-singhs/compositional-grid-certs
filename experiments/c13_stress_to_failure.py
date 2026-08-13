"""c13: stress the non-integrable vector field to its failure points.

Three probes, each aimed at a specific limit rather than at a headline number.

PART 1 -- SLICE (1,9), UNSHARED CAPACITY. (1,9) has trailed physics through the whole arc
(69.5 -> 71.8 -> 72.9 against 75.1). Two explanations: the field is spending capacity on the
other five training slices, or the geometry of (1,9) is structurally hostile to this cross
term. This trains on (1,9) ALONE, with more capacity, to find out.

    PROTOCOL WARNING, and it governs how the result may be used: (1,9) is an EVALUATION
    slice. Training on it deliberately contaminates the held-out protocol. The ONLY valid
    reading of this arm is "what can the architecture do at best on this geometry" -- an
    upper bound on capacity. It is not a coverage result and is never folded into the
    headline. c11's honest held-out number stays 24.8%.

    c12 already supplies a strong prior: the ZERO-RELAXATION ceiling on (1,9) is 75.7 deg for
    the affine physics field but only 75.0 deg for c11's learned field. That gap is not a
    verifier artefact and not a capacity artefact -- it says the learned field's exact h goes
    positive EARLIER than physics' does on this slice. If unshared capacity cannot beat 75.7,
    the mismatch is structural.

PART 2 -- FORCE THE LMI BARRIER TO BIND. c11 found full margins were "free", but only because
the barrier's normalisation pinned it near 100% and it never approached the floor. Here the
floor is pushed ABOVE physics -- 100, 110, 120, 130% -- which makes it infeasible at
initialisation and forces a genuine conflict between structural margin and coverage. The
normalisation is changed accordingly (a fixed 10%-of-physics slack scale) so floors above 1.0
are even expressible, which they were not in c11's formulation.

PART 3 -- 9-D BaB DEPTH PROBE. c9 recorded the 9-D wall at a coarse level. This separates the
two possible causes: a LOCAL floor (the bound refuses to converge on the hard boxes) or a
GLOBAL count explosion (it converges fine, there are just too many boxes). c12 measured
h_upper - h_exact shrinking roughly linearly in box width, which predicts the local answer is
convergence and the wall is combinatorial. That prediction is tested directly by refining the
worst boundary boxes to depth 12+ and, separately, by running true 9-D BaB at increasing radii
and recording the box-count growth.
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
from cert9 import Cert9, bab_certify                        # noqa: E402
from c8_neural_residual import (pick_train_pairs, build_data, EVAL_PAIRS,  # noqa: E402
                                ACTIVE, REF)
from c9_vector_cross import (RHO, adversarial_h_max, max_valid_c, hard_points,  # noqa: E402
                             rigorous_slices, slices_report, slice_dims,
                             boundary_Vpot_min, coverage_at)
from cert9 import largest_proved_radius_slice                # noqa: E402
from c9b_veff_soundness import bab_veff_slice, veff_local_cube  # noqa: E402
from c10_gershgorin_train import slice_boxes, refine_worst, soundness_spotcheck  # noqa: E402
from c12_relaxation_ceiling import zero_relaxation_radius    # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
OUT = os.path.join(RES, "c13_stress_to_failure.json")


def safe_ceiling(ce, psi, dims):
    """Ceiling computation. Run with OMP_NUM_THREADS=1 / MKL_NUM_THREADS=1 (this build
    needs KMP_DUPLICATE_LIB_OK to import torch, and that workaround is crash-prone).

    Note on a wrong turn, kept because it cost three runs: the repeated segfaults here were
    blamed on threading and then on changing thread counts mid-process. Both were wrong.
    Isolated reproduction of this exact call on this exact field passes every time. The
    crash is downstream, in the branch-and-bound, which by default is allowed 2e6 boxes and
    clones four tensors of that size before concatenating -- several GB, and the process is
    killed. The lesson is the ordinary one: the failing statement was not the last one
    printed, because the print came after the BaB."""
    return zero_relaxation_radius(ce, psi, dims)


BAB_MAX_BOXES = 400_000     # memory-safe budget; the default 2e6 OOMs this machine


def ceiling_coverage(ce, psi, ev_x, ev_st):
    """Coverage at the ZERO-RELAXATION ceiling on each evaluation slice.

    Used as the coverage metric for the margin sweep because it is ~30s instead of the
    ~15 min a full BaB bisection costs per arm, and c12 established it is a tight proxy:
    proved coverage came in 0.1 points below ceiling for the affine field and 0.5 points
    below for the learned one. It is also the more fundamental quantity, since it is the
    structural limit rather than what one verifier managed to reach."""
    rows = []
    for pair, x, st in zip(EVAL_PAIRS, ev_x, ev_st):
        dims = slice_dims(pair)
        r = safe_ceiling(ce, psi, dims)
        c = boundary_Vpot_min(ce, dims, r) if r > 0 else 0.0
        cov = coverage_at(ce, x, st, c)
        rows.append(dict(pair=list(pair), ceiling_deg=round(float(np.degrees(r)), 1),
                         c_ceiling=round(c, 5), **cov))
    return dict(slices=rows,
                mean_ceiling_coverage_pct=round(float(np.mean([r["coverage_pct"] for r in rows])), 1))


def barrier(slack, mu=1.0, eps0=1e-3):
    inside = -mu * torch.log(torch.clamp(torch.clamp(slack, max=1.0), min=eps0))
    outside = mu * (-np.log(eps0) + (eps0 - slack) / eps0)
    return torch.where(slack > eps0, inside, outside)


def train_generic(ce, psi, psi_phys, lmi_terms, p_base, w_base, floor, pairs, c_start,
                  steps=600, lr=2e-3, seed=0, lam_box=30.0, lam_h=2.0, lam_q=20.0,
                  mu=1.0, box_r=1.3, rho_in=0.2, recompute=25, refine_rounds=4,
                  refine_keep=64, beta_slice=6.0, beta_h=30.0, tag=""):
    """c11's loop, generalised so the slice set and the margin floor are both parameters.
    Slack uses a FIXED 10%-of-physics scale, not c11's (1-f) scale, so that floors at or
    above 100% are expressible at all (c11's formula divides by zero at f = 1)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(psi.parameters(), lr=lr)
    k = len(ce.act)
    dims = [slice_dims(p) for p in pairs]
    boxes = [slice_boxes(k, d, box_r, rho_in, ce.dt) for d in dims]
    p_floor, w_floor = floor * p_base, floor * w_base
    p_ref, w_ref = 0.1 * p_base, 0.1 * abs(w_base)

    def slacks(field):
        pmin, wmax = lmi_terms(field)
        return pmin, wmax, (pmin - p_floor) / p_ref, (w_floor - wmax) / w_ref

    def excess(field):
        out = []
        for (lo0, hi0), d in zip(boxes, dims):
            lo, hi = refine_worst(ce, field, lo0, hi0, d, rounds=6, keep=96)
            with torch.no_grad():
                out.append(float(ce.h_upper(lo, hi, field).max())
                           - float(ce.h_upper(lo, hi, psi_phys).max()))
        return out

    c_amb = float(c_start)
    best = dict(score=np.inf, step=-1, state=None, P=None, W=None)
    ever_feasible = False
    hist = []
    for it in range(steps):
        if it % recompute == 0:
            w_adv = adversarial_h_max(ce, psi, c_amb, n_start=768, steps=30, seed=it)
            c_amb = c_amb * (1.12 if w_adv < 0 else 0.92)
            with torch.no_grad():
                pmin, wmax, sp, sw = slacks(psi)
            feas = bool(float(sp) > 0 and float(sw) > 0)
            ever_feasible = ever_feasible or feas
            sc = excess(psi)
            score = float(np.max(sc))
            if w_adv < 0 and feas and score < best["score"]:
                best = dict(score=score, step=it, P=float(pmin), W=float(wmax),
                            state={n: p.detach().clone() for n, p in psi.state_dict().items()})
        per = []
        for (lo0, hi0), d in zip(boxes, dims):
            lo, hi = refine_worst(ce, psi, lo0, hi0, d, rounds=refine_rounds, keep=refine_keep)
            hs = ce.h_upper_soft(lo, hi, psi)
            with torch.no_grad():
                base = torch.logsumexp(beta_slice * ce.h_upper_soft(lo, hi, psi_phys), 0) / beta_slice
            per.append(torch.logsumexp(beta_slice * hs, 0) / beta_slice - base)
        L_box = torch.logsumexp(beta_slice * torch.stack(per), 0) / beta_slice
        xc = hard_points(ce, psi, c_amb, rng, n=256, steps=8)
        _, _, _, negQ = ce.pieces(xc, psi)
        L_q = Fn.relu(1.0 - torch.linalg.eigvalsh(negQ)[:, 0]).pow(2).mean()
        L_h = torch.logsumexp(beta_h * ce.h(xc, psi), 0) / beta_h
        pmin_t, wmax_t, sp_t, sw_t = slacks(psi)
        L_bar = barrier(sp_t, mu) + barrier(sw_t, mu)
        loss = lam_box * L_box + lam_h * L_h + lam_q * L_q + L_bar
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 50 == 0 or it == steps - 1:
            hist.append(dict(step=it, L_box=round(float(L_box.detach()), 5),
                             bar=round(float(L_bar.detach()), 4),
                             P_pct=round(100 * float(pmin_t.detach()) / p_base, 1),
                             W_pct=round(100 * float(wmax_t.detach()) / w_base, 1),
                             best=round(best["score"], 4)))
            print("      %s step %4d L_box=%+.4f bar=%7.3f P=%6.1f%% W=%6.1f%% best=%+.4f"
                  % (tag, it, float(L_box.detach()), float(L_bar.detach()),
                     100 * float(pmin_t.detach()) / p_base,
                     100 * float(wmax_t.detach()) / w_base, best["score"]), flush=True)
    if best["state"] is not None:
        psi.load_state_dict(best["state"])
    return hist, dict(best_step=best["step"], best_excess=best["score"],
                      feasible_checkpoint=best["state"] is not None,
                      ever_feasible_during_training=ever_feasible)


def run():
    t0 = time.time()
    torch.manual_seed(0)
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    lin = subset_linearization(s, ACTIVE)
    ce = Cert9(ec, ACTIVE)
    C, _, _ = port_maps(s, ACTIVE, ref=REF, n_nbr=3)
    k = len(ce.act)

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
        return torch.linalg.eigvalsh(P)[0], torch.linalg.eigvalsh(0.5 * (Wm + Wm.T))[-1]

    tr_pairs = pick_train_pairs(s)
    ev_x, ev_st, _, _ = build_data(s, ec, tr_pairs)
    with open(os.path.join(RES, "c11_margin_floor.json")) as f:
        c11 = json.load(f)
    c_start = 0.78457
    psi_phys = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    for p in psi_phys.parameters():
        p.requires_grad_(False)
    out = {}

    # ------------------------------------------------------------------ PART 1
    print("=== PART 1: slice (1,9) with unshared capacity (CONTAMINATED, capacity probe) ===")
    tgt = (1, 9)
    d19 = slice_dims(tgt)
    res1 = {}
    for hid in (24, 64):
        psi = PsiField(C, eps, hidden=hid, scale0=0.0, seed=0)
        ck = os.path.join(RES, f"c13_only19_h{hid}.pt")
        if os.path.exists(ck):
            blob = torch.load(ck)
            psi.load_state_dict(blob["state"]); hist, sel = blob["hist"], blob["sel"]
            print(f"    (resumed hidden={hid} from checkpoint)")
        else:
            # cover must reach PAST the physics ceiling on this slice (1.32 rad = 75.7 deg),
            # otherwise the loss cannot see the region the field has to beat
            hist, sel = train_generic(ce, psi, psi_phys, lmi_terms, p_base, w_base, 1.0,
                                      [tgt], c_start, steps=700, box_r=1.6, tag=f"h{hid}")
            torch.save(dict(state=psi.state_dict(), hist=hist, sel=sel), ck)
        print("      computing exact-h ceiling...", flush=True)
        ceil_r = safe_ceiling(ce, psi, d19)
        print("      ceiling %.1f deg; running BaB on (1,9)..."
              % np.degrees(ceil_r), flush=True)
        # BaB on (1,9) ONLY -- the other two slices are reported by their (cheap) ceilings
        # as a damage report, since this arm is a capacity probe, not a coverage claim
        pr, _st = largest_proved_radius_slice(ce, psi, d19, RHO, r_lo=0.1, r_hi=2.6, iters=7,
                                              max_boxes=BAB_MAX_BOXES)
        print("      BaB done: %.1f deg; damage report..." % np.degrees(pr), flush=True)
        c19 = boundary_Vpot_min(ce, d19, pr) if pr > 0 else 0.0
        x19, st19 = [(x, st) for p, x, st in zip(EVAL_PAIRS, ev_x, ev_st) if p == tgt][0]
        cov19 = coverage_at(ce, x19, st19, c19)
        damage = ceiling_coverage(ce, psi, ev_x, ev_st)
        pmin, wmax = lmi_terms(psi)
        res1[f"hidden_{hid}"] = dict(
            hidden=hid, model_selection=sel, train_history=hist,
            exact_h_ceiling_deg=round(float(np.degrees(ceil_r)), 1),
            proved_deg_on_1_9=round(float(np.degrees(pr)), 1),
            coverage_pct_on_1_9=cov19["coverage_pct"],
            soundness_pct_on_1_9=cov19["soundness_pct"],
            damage_report_all_slice_ceilings=damage,
            lmi=dict(P_retained=round(float(pmin) / p_base, 4),
                     W_retained=round(float(wmax) / w_base, 4)))
        print("    hidden=%d: (1,9) exact-h ceiling %.1f deg, PROVED %.1f deg, cov %.1f%%"
              % (hid, np.degrees(ceil_r), np.degrees(pr), cov19["coverage_pct"]))
        print("      (physics on (1,9): ceiling 75.7 deg, proved 75.1 deg)")
        print("      damage to other slices (ceilings): %s\n"
              % [(r["pair"], r["ceiling_deg"]) for r in damage["slices"]], flush=True)
        with open(OUT, "w") as f:
            json.dump(dict(part1_slice_1_9_capacity=res1, partial=True), f, indent=2)
    out["part1_slice_1_9_capacity"] = res1

    # ------------------------------------------------------------------ PART 2
    print("=== PART 2: force the LMI barrier to bind (floors above physics) ===")
    res2 = {}
    for floor in (1.0, 1.1, 1.2, 1.3):
        tag = f"floor_{int(floor*100)}"
        psi = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
        ck = os.path.join(RES, f"c13_{tag}.pt")
        if os.path.exists(ck):
            blob = torch.load(ck)
            psi.load_state_dict(blob["state"]); hist, sel = blob["hist"], blob["sel"]
            print(f"    (resumed {tag} from checkpoint)")
        else:
            hist, sel = train_generic(ce, psi, psi_phys, lmi_terms, p_base, w_base, floor,
                                      tr_pairs, c_start, steps=400, tag=tag)
            torch.save(dict(state=psi.state_dict(), hist=hist, sel=sel), ck)
        pmin, wmax = lmi_terms(psi)
        pr, wr = float(pmin) / p_base, float(wmax) / w_base
        met = bool(pr >= floor - 1e-6 and wr >= floor - 1e-6)
        row = dict(floor=floor, feasible_checkpoint=sel["feasible_checkpoint"],
                   ever_feasible_during_training=sel["ever_feasible_during_training"],
                   P_retained=round(pr, 4), W_retained=round(wr, 4), floor_met=met,
                   model_selection=sel, train_history=hist)
        if sel["feasible_checkpoint"]:
            ceil = ceiling_coverage(ce, psi, ev_x, ev_st)
            row.update(ceiling_coverage=ceil,
                       ceiling_coverage_pct=ceil["mean_ceiling_coverage_pct"])
            print("    %s: P=%.1f%% W=%.1f%% floor_met=%s -> ceiling coverage %.1f%% %s"
                  % (tag, 100 * pr, 100 * wr, met, ceil["mean_ceiling_coverage_pct"],
                     [r["ceiling_deg"] for r in ceil["slices"]]), flush=True)
        else:
            row.update(ceiling_coverage_pct=None,
                       note="no checkpoint ever satisfied the floor -- constraint infeasible")
            print("    %s: P=%.1f%% W=%.1f%% -> INFEASIBLE, no checkpoint met the floor"
                  % (tag, 100 * pr, 100 * wr), flush=True)
        res2[tag] = row
        with open(OUT, "w") as f:
            json.dump(dict(part1_slice_1_9_capacity=res1, part2_lmi_binding=res2,
                           partial=True), f, indent=2)
    out["part2_lmi_binding"] = res2

    # ------------------------------------------------------------------ PART 3
    print("=== PART 3: 9-D BaB depth probe (local convergence vs global count) ===")
    psi_best = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    psi_best.load_state_dict(torch.load(os.path.join(RES, "c11_margin_floor_floor_80_psi.pt")))
    for p in psi_best.parameters():
        p.requires_grad_(False)

    # 3a: LOCAL -- take the hardest boundary points of the 9-D sublevel set and refine deeply
    c_adv = c11["arms"]["floor_80"]["c_adversarial"]
    rng = np.random.default_rng(0)
    xb = hard_points(ce, psi_best, c_adv, rng, n=64, steps=40)
    local = []
    for w0 in (0.20, 0.10, 0.05):
        lo = xb - w0 / 2
        hi = xb + w0 / 2
        row = dict(start_width=w0, depth=[])
        for depth in range(0, 13):
            with torch.no_grad():
                hu = ce.h_upper(lo, hi, psi_best)
                he = ce.h(0.5 * (lo + hi), psi_best)
            row["depth"].append(dict(round=depth, n_boxes=int(lo.shape[0]),
                                     worst_h_upper=round(float(hu.max()), 5),
                                     worst_h_exact_at_centres=round(float(he.max()), 5),
                                     gap=round(float((hu - he).max()), 5)))
            if depth == 12:
                break
            keep = torch.argsort(hu, descending=True)[:64]
            lo, hi = lo[keep], hi[keep]
            wdt = hi - lo
            dim = wdt.argmax(dim=1)
            rows = torch.arange(lo.shape[0])
            mid = 0.5 * (lo[rows, dim] + hi[rows, dim])
            lo1, hi1 = lo.clone(), hi.clone(); hi1[rows, dim] = mid
            lo2, hi2 = lo.clone(), hi.clone(); lo2[rows, dim] = mid
            lo, hi = torch.cat([lo1, lo2]), torch.cat([hi1, hi2])
        local.append(row)
        print("    local: start width %.2f -> depth 12 worst h_upper %+.5f (exact %+.5f)"
              % (w0, row["depth"][-1]["worst_h_upper"],
                 row["depth"][-1]["worst_h_exact_at_centres"]), flush=True)

    # 3b: GLOBAL -- true 9-D BaB at increasing radii, recording the count explosion
    glob = []
    for r in (0.05, 0.10, 0.15, 0.20):
        t = time.time()
        ok, st = bab_certify(ce, psi_best, r, RHO, min_width=1e-3, max_boxes=BAB_MAX_BOXES)
        glob.append(dict(radius_rad=r, radius_deg=round(float(np.degrees(r)), 1),
                         proved=bool(ok), seconds=round(time.time() - t, 1),
                         **{kk: vv for kk, vv in st.items() if kk != "certified"}))
        print("    global 9-D: r=%.2f rad proved=%s boxes=%s worst_h_upper=%s (%.0fs)"
              % (r, ok, st.get("boxes_touched"), st.get("worst_h_upper"),
                 time.time() - t), flush=True)
    out["part3_bab_depth"] = dict(local_boundary_refinement=local, global_9d_bab=glob)

    out["title"] = "c13: stressing the vector-cross certificate to its failure points"
    out["protocol_warning"] = (
        "PART 1 TRAINS ON EVALUATION SLICE (1,9). It is a deliberately contaminated CAPACITY "
        "PROBE and an upper bound on what the architecture can do on that geometry. It is not "
        "a coverage result and must never be quoted as one. The honest held-out number remains "
        "c11's 24.8%.")
    out["reference_points"] = dict(
        physics_1_9_proved_deg=75.1, physics_1_9_exact_ceiling_deg=75.7,
        c11_1_9_proved_deg=72.9, c11_1_9_exact_ceiling_deg=75.0,
        c11_held_out_proved_pct=24.8, c11_P_retained=1.0, c11_W_retained=1.002)
    out["seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n{out['seconds']}s  wrote {OUT}")


if __name__ == "__main__":
    run()
