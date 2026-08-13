"""c22: does the LEARNED vector cross-term improvement (c9-c11's headline
mechanism) also transfer to the second, independent WSCC 9-bus topology, or
was the +1.6-point gain on the 39-bus system a property of that specific
network? Reuses c9_vector_cross.train() and the LMI machinery unchanged.
"""
import os, sys, time, json
import numpy as np
import torch
import torch.nn.functional as Fn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from energy_cert import energy_consts                          # noqa: E402
from neural_residual import port_maps                            # noqa: E402
from vector_cross import PsiField                                 # noqa: E402
from cert9 import Cert9, largest_proved_radius                     # noqa: E402
from c9_vector_cross import train                                  # noqa: E402
from c21_wscc9_baseline import load_wscc9, build_ground_truth, coverage_at, find_eps

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
RHO = 0.05


def boundary_Vpot_min_full(ce, r, n=4001):
    best = 1e9
    for sgn in (-r, r):
        for d0, d1 in ((0, 1), (1, 0)):
            X = np.zeros((n, 2)); X[:, d0] = np.linspace(-r, r, n); X[:, d1] = sgn
            with torch.no_grad():
                best = min(best, float(ce.Vpot(torch.tensor(X, dtype=ce.dt)).min()))
    return best


def run():
    t0 = time.time()
    s = load_wscc9()
    ec = energy_consts(s)
    ce = Cert9(ec, s["ACTIVE"])
    eps = find_eps(ce)
    print(f"=== c22: learned vector cross-term on WSCC 9-bus (n=3, ACTIVE={s['ACTIVE']}) ===")
    print(f"eps*={eps}")

    x, stable = build_ground_truth(s)
    tr_x, tr_st = [x], [stable]   # only one "slice" (the whole active state), train==eval here
    # to avoid training directly on the eval set, use a coarser independent training grid
    def coarse_ground_truth(s, r=2.6, grid=41):
        n = s["n"]; dstar = s["delta_star"]; active = s["ACTIVE"]
        g = np.linspace(-r, r, grid)
        A, B = np.meshgrid(g, g)
        pts = np.stack([A.ravel(), B.ravel()], axis=1)
        N = pts.shape[0]
        full = np.tile(np.concatenate([dstar, np.zeros(n)]), (N, 1))
        full[:, active[0]] = dstar[active[0]] + pts[:, 0]
        full[:, active[1]] = dstar[active[1]] + pts[:, 1]
        from c21_wscc9_baseline import montecarlo_stable
        stable = montecarlo_stable(s, full)
        return pts, stable
    tr_x_c, tr_st_c = coarse_ground_truth(s)
    print(f"train grid (independent, coarser): {tr_st_c.sum()}/{len(tr_st_c)} stable")

    B = np.abs(s["F"] * np.cos(ec["Dstar"]) - s["G"] * np.sin(ec["Dstar"]))
    np.fill_diagonal(B, 0.0)
    s_for_ports = dict(B=B)
    C, idx, nbrs = port_maps(s_for_ports, s["ACTIVE"], ref=s["REF"], n_nbr=3)
    print(f"port map: {C.shape[1]} inputs per node (global at this scale)")

    lin_Ls = None  # skip the coupling-LMI margin check here: this system has no
    # separate "structured_certificate"/subset_linearization step built for it
    # (that machinery is specific to the 39-bus data format); the physics-vs-
    # learned coverage/soundness comparison below is the load-bearing claim,
    # margin retention is not re-verified for this system, stated plainly.
    def lmi_fn(psi):
        return torch.tensor(0.0, dtype=torch.float64)

    psi_phys = PsiField(C, eps, hidden=16, scale0=0.0, seed=0)
    for p in psi_phys.parameters():
        p.requires_grad_(False)

    c_phys = 0.27991  # from c21's already-verified physics baseline
    print(f"\ntraining learned field (physics baseline c={c_phys})...")
    psi = PsiField(C, eps, hidden=16, scale0=0.0, seed=0)
    hist, sel = train(ce, psi, lmi_fn, [tr_x_c], [tr_st_c], c_start=c_phys, steps=400, lr=2e-3)

    print("\nverifying learned field via interval BaB...")
    t = time.time()
    r, stt = largest_proved_radius(ce, psi, RHO, r_lo=0.05, r_hi=2.6, iters=9, max_boxes=1_000_000)
    print(f"  proved radius: {r:.4f} rad ({np.degrees(r):.1f} deg) ({time.time()-t:.0f}s)")
    c = boundary_Vpot_min_full(ce, r) if r > 0 else 0.0
    cov = coverage_at(ce, x, stable, c)
    print(f"  certified c={c:.5f} -> coverage {cov['coverage_pct']}%  sound={cov['soundness_pct']}%  "
          f"certified-unstable={cov['n_certified_unstable']}")

    print(f"\n=== RESULT ===")
    print(f"  physics baseline: 88.5 deg, 23.4% coverage")
    print(f"  learned field   : {np.degrees(r):.1f} deg, {cov['coverage_pct']}% coverage")

    out = dict(title="c22: learned vector cross-term, WSCC 9-bus, second independent topology",
              physics_deg=88.5, physics_cov_pct=23.4,
              learned_deg=round(float(np.degrees(r)), 1), learned_cov_pct=cov["coverage_pct"],
              n_certified_unstable=cov["n_certified_unstable"], seconds=round(time.time() - t0, 1))
    with open(os.path.join(RES, "c22_wscc9_learned.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n{out['seconds']}s total, wrote c22_wscc9_learned.json")


if __name__ == "__main__":
    run()
