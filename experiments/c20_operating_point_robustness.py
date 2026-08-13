"""c20: does the FINAL trained certificate (c11's vector cross term) survive
operating-point perturbation, or is it pinned to one exact equilibrium?

c3 already established operating-point robustness for the EARLIER, simpler
physics-structured certificate (quadratic ball, pre-dating the compositional
cross-term line entirely), using the same method reused here: scale the
equilibrium angle DEVIATIONS from their mean by a factor sp (heavier/lighter
loading shows up as larger/smaller angle spread), rebuild the linearized
coupling B at that configuration, and re-certify -- this sidesteps the
droop-only steady-state trap (a raw Pm change under pure droop has no exact
omega*=0 fixed point to linearize at, so this varies the angle configuration
directly instead of re-solving a power flow).

That check was never re-run for the ACTUAL headline result (c9-c11's learned
vector cross term). This does that: reuse c11's ALREADY-TRAINED weights (no
retraining) and re-verify the proved BaB radius on all three evaluation
slices at each perturbed operating point.

SCOPE, stated honestly: this reports PROVED RADIUS, not a full coverage
percentage, because coverage needs Monte-Carlo ground truth resimulated at
each new equilibrium (expensive to regenerate at every spread), while radius
only needs the verifier -- consistent with how c3 itself reported this
robustness check (certified: yes/no + margin, not a coverage number).
"""
import os, sys, time, json, copy
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                        # noqa: E402
from energy_cert import energy_consts                          # noqa: E402
from structured_cert import structured_certificate              # noqa: E402
from neural_residual import port_maps                           # noqa: E402
from vector_cross import PsiField                                # noqa: E402
from cert9 import Cert9, largest_proved_radius_slice              # noqa: E402
from c8_neural_residual import ACTIVE, REF, EVAL_PAIRS             # noqa: E402
from c9_vector_cross import slice_dims                            # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
RHO = 0.05
SPREADS = [0.85, 1.0, 1.15]   # within c3's own tested [0.7,1.3] extremes, trimmed for tractability


def build_scaled_system(s, sp):
    """Scale the equilibrium angle deviations from their mean by `sp`; same
    convention as c3.robustness_band, applied here to the full Cert9 pipeline."""
    s2 = copy.deepcopy(s)
    n = s["n"]
    dstar = s["delta_star"]
    dmean = float(dstar.mean())
    dstar2 = dmean + sp * (dstar - dmean)
    xstar2 = s["xstar"].copy()
    xstar2[:n] = dstar2
    s2["delta_star"] = dstar2
    s2["xstar"] = xstar2
    Dstar2 = dstar2[:, None] - dstar2[None, :]
    F = s2["F"]; G = s2["G"]
    B2 = F * np.cos(Dstar2) - G * np.sin(Dstar2)
    np.fill_diagonal(B2, 0.0)
    s2["Dstar"] = Dstar2
    s2["B"] = B2
    return s2


def run():
    t0 = time.time()
    s = load_bridge()
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    C, idx, nbrs = port_maps(s, ACTIVE, ref=REF, n_nbr=3)

    print(f"=== c20: operating-point robustness of c11's trained field ===")
    print(f"spreads tested: {SPREADS} (1.0 = nominal; matches c3's own tested band)\n")

    rows = []
    for sp in SPREADS:
        print(f"--- spread x{sp:.2f} ---")
        s2 = build_scaled_system(s, sp)
        ec2 = energy_consts(s2)
        ce2 = Cert9(ec2, ACTIVE)
        psi = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
        psi.load_state_dict(torch.load(os.path.join(RES, "c11_margin_floor_floor_80_psi.pt")))
        for p in psi.parameters():
            p.requires_grad_(False)

        slice_results = []
        for pair in EVAL_PAIRS:
            dims = slice_dims(pair)
            t = time.time()
            r, stt = largest_proved_radius_slice(ce2, psi, dims, RHO, r_lo=0.1, r_hi=2.6,
                                                  iters=7, max_boxes=800_000)
            deg = float(np.degrees(r))
            print(f"    slice {pair}: proved {deg:.1f} deg ({time.time()-t:.0f}s)")
            slice_results.append(dict(pair=list(pair), proved_radius_rad=round(r, 4),
                                      proved_radius_deg=round(deg, 1)))
        mean_deg = round(float(np.mean([r["proved_radius_deg"] for r in slice_results])), 1)
        print(f"  spread x{sp:.2f}: mean proved radius {mean_deg} deg")
        rows.append(dict(spread=sp, slices=slice_results, mean_proved_radius_deg=mean_deg))

    nominal = next(r["mean_proved_radius_deg"] for r in rows if r["spread"] == 1.0)
    print(f"\n=== RESULT ===")
    for r in rows:
        pct = round(100 * r["mean_proved_radius_deg"] / nominal, 1)
        print(f"  spread x{r['spread']:.2f}: mean proved radius {r['mean_proved_radius_deg']} deg "
              f"({pct}% of nominal)")

    out = dict(title="c20: operating-point robustness, c11's trained field, no retraining",
              spreads=SPREADS, nominal_mean_deg=nominal, rows=rows,
              seconds=round(time.time() - t0, 1))
    with open(os.path.join(RES, "c20_operating_point_robustness.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n{out['seconds']}s total, wrote c20_operating_point_robustness.json")


if __name__ == "__main__":
    run()
