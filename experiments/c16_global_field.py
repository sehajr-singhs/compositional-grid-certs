"""c16: remove the locality restriction. Every node's network sees the FULL state.

Every experiment so far (c8 through c15b) restricted each node i's network to its
own angle plus its 3 STRONGEST electrical neighbours (`port_maps(..., n_nbr=3)`).
That restriction was motivated by this project's original goal -- decentralized,
compositional certificates that scale to grids of any size without a global
feature vector (c6's whole point). It was never re-examined once the standing
question became "maximum coverage on this ONE fixed 10-generator grid," where
decentralization buys nothing and may be the actual bottleneck: four independent
training attempts (c9, c10, c11's own frontier search, c15, c15b) all converged on
the same ~24.8% ceiling despite different objectives, and all four were staring at
the same restricted 4-of-9 feature window per node.

The fix is a ONE-LINE change to an existing, already-validated function:
`port_maps(s, ACTIVE, ref=REF, n_nbr=9)` gives every node all 9 other generators as
"neighbours" (there are only 9 to have), so the port map C becomes a full-state
linear embedding instead of a local truncation. PsiField, its Jacobian, its interval
bounds, and every downstream function in cert9.py and c9_vector_cross.py are
completely agnostic to what C contains -- none of them assume locality anywhere in
their derivation. So this reuses 100% of the EXISTING sound interval-BaB machinery
verbatim: zero new bound-propagation code, zero new degenerate-box risk. The only
things that change are C's shape and (to give the wider input room to matter) the
hidden width.

Same eval protocol as every other entry in this project (c7's 3 held-out slices),
same training protocol as c9/c11 (counterexample-guided, LMI-constrained, physics
initialization so training can only bank improvements), same rigorous BaB verifier.
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn.functional as Fn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                        # noqa: E402
from energy_cert import energy_consts                          # noqa: E402
from structured_cert import structured_certificate, subset_linearization  # noqa: E402
from neural_residual import port_maps                          # noqa: E402
from vector_cross import PsiField                               # noqa: E402
from cert9 import Cert9                                         # noqa: E402
from c8_neural_residual import pick_train_pairs, build_data, EVAL_PAIRS, ACTIVE, REF  # noqa: E402
from c9_vector_cross import (train, rigorous_slices, bab_dimension_wall,   # noqa: E402
                             local_check, max_valid_c, slices_report, adversarial_h_max)

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
OUT = os.path.join(RES, "c16_global_field.json")


def run():
    t0 = time.time()
    torch.manual_seed(0)
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    lin = subset_linearization(s, ACTIVE)
    ce = Cert9(ec, ACTIVE)

    C_local, _, _ = port_maps(s, ACTIVE, ref=REF, n_nbr=3)
    C_global, idx, nbrs = port_maps(s, ACTIVE, ref=REF, n_nbr=9)
    print("=== c16: GLOBAL non-integrable vector cross term (no locality restriction) ===")
    print(f"local port width was {C_local.shape[1]} (own + 3 nbrs); "
          f"global port width is {C_global.shape[1]} (own + all 8 other active generators)")

    Ls = torch.tensor(lin["Ls"], dtype=ce.dt); Ma = torch.tensor(lin["Ma"], dtype=ce.dt)
    Amat = torch.tensor(lin["A"], dtype=ce.dt); Om = s["omega_scale"]
    P0 = torch.cat([torch.cat([Ls / Om, eps * Ma], 1), torch.cat([eps * Ma, Ma], 1)], 0)
    W0 = Amat.T @ P0 + P0 @ Amat
    p_base = float(torch.linalg.eigvalsh(P0)[0])
    w_base = float(torch.linalg.eigvalsh(0.5 * (W0 + W0.T))[-1])
    print(f"physics LMI baseline: P_min={p_base:.4f} W_max={w_base:.4f}")

    def lmi_terms(psi):
        J = psi.jac0()
        P = torch.cat([torch.cat([Ls / Om, J.T @ Ma], 1), torch.cat([Ma @ J, Ma], 1)], 0)
        W = Amat.T @ P + P @ Amat
        W = 0.5 * (W + W.T)
        return torch.linalg.eigvalsh(P)[0], torch.linalg.eigvalsh(W)[-1]

    def lmi_fn(psi):
        pmin, wmax = lmi_terms(psi)
        return Fn.relu(0.5 * p_base - pmin) + Fn.relu(wmax - 0.5 * w_base)

    train_pairs = pick_train_pairs(s)
    print(f"eval slices (c7's) {EVAL_PAIRS} | train slices {train_pairs}")
    ev_x, ev_st, tr_x, tr_st = build_data(s, ec, train_pairs)

    # physics arm: reuse c9's cache verbatim. Psi=eps*Delta's value depends only on
    # C's "own angle" column (always present regardless of n_nbr), so it is bit-for-
    # bit identical to the local case and does not need to be recomputed.
    PCACHE = os.path.join(RES, "c9_vector_cross_physics_cache.json")
    with open(PCACHE) as f:
        cached = json.load(f)
    print("(reusing c9's cached physics arm -- Psi=eps*Delta is identical regardless of C)")

    print("\ntraining the GLOBAL vector field (hidden=48, sees all 9 active generators):")
    psi = PsiField(C_global, eps, hidden=48, scale0=0.0, seed=0)
    hist, sel = train(ce, psi, lmi_fn, tr_x, tr_st, c_start=cached["c_adversarial"],
                      steps=900, lr=1.5e-3)
    pmin, wmax = lmi_terms(psi)
    print(f"  LMI after training: P_min={float(pmin):.4f} ({100*float(pmin)/p_base:.0f}%) "
          f"W_max={float(wmax):.4f} ({100*float(wmax)/w_base:.0f}%)")

    print("\nadversarial check:")
    t = time.time()
    c_adv = max_valid_c(ce, psi, 1.30)
    adv_row = slices_report(ce, ev_x, ev_st, c_adv)
    print(f"  [global] adversarial valid c={c_adv:.4f} -> {adv_row['mean_coverage_pct']}% "
          f"({time.time()-t:.0f}s)  (local c9/c11 adversarial was 14.7%/16.9%)")

    result = dict(title="c16: global (non-local) vector cross term", eps=round(eps, 5),
                 port_width_local=int(C_local.shape[1]), port_width_global=int(C_global.shape[1]),
                 hidden=48, physics_adversarial_pct=cached["rigorous_slices"]["mean_coverage_pct"],
                 c11_local_best_proved_pct=24.8, c12_local_best_ceiling_pct=25.3,
                 global_adversarial_pct=adv_row["mean_coverage_pct"],
                 global_adversarial_c=round(c_adv, 5),
                 lmi=dict(P_min=round(float(pmin), 6), W_max=round(float(wmax), 6),
                         P_retained=round(float(pmin) / p_base, 4),
                         W_retained=round(float(wmax) / w_base, 4)),
                 train_history=hist, model_selection=sel)

    # decide whether the rigorous (expensive) BaB pass is warranted
    if adv_row["mean_coverage_pct"] <= cached["rigorous_slices"]["mean_coverage_pct"] + 1.0:
        print(f"\nSIGNAL: adversarial number ({adv_row['mean_coverage_pct']}%) does not clear "
              f"the local physics baseline's OWN adversarial number "
              f"({cached['rigorous_slices']['mean_coverage_pct']}%) by a meaningful margin.")
        print("NOT running the expensive rigorous slice-BaB -- global visibility alone did not help.")
        result["verdict"] = "NEGATIVE: global visibility did not beat the local architecture."
    else:
        print(f"\nSIGNAL: POSITIVE. Running rigorous slice-BaB (this is the real, sound claim)...")
        rig = rigorous_slices(ce, psi, "global", ev_x, ev_st, max_boxes=800_000)
        loc = local_check(ce, psi)
        wall = bab_dimension_wall(ce, psi)
        print(f"  PROVED (rigorous slice-BaB, global field): {rig['mean_coverage_pct']}%")
        result.update(rigorous_slices=rig, local_cube=loc, full_9d_bab_wall=wall)
        result["verdict"] = (f"proved {rig['mean_coverage_pct']}% vs local c11's 24.8%")

    result["seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n{result['seconds']}s  wrote {OUT}")


if __name__ == "__main__":
    run()
