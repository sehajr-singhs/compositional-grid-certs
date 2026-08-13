"""c21: physics-only baseline certificate on a SECOND, independent benchmark
topology -- the IEEE/WSCC 9-bus 3-machine system (build_wscc9.py), reference-
grounded to 2 active generators. Reuses the EXISTING Cert9/BaB machinery
completely unchanged (n=3, REF=0, ACTIVE=[1,2] instead of n=10, REF=0,
ACTIVE=[1..9]) -- the whole point of building the system in this project's own
data format.

SCOPE, stated honestly: this runs the physics-only (Psi=eps*Delta) baseline
certificate and its interval-BaB-proved coverage against dense Monte Carlo
ground truth -- the SAME first rigorous number this whole project started
from on the 39-bus system (c7/c9's physics arm) -- not the full learned-
cross-term / SOS / shape-search pipeline, which was not re-run here given
the time already spent validating the underlying physics model itself. This
is offered as evidence the compositional REDUCTION and VERIFICATION method
transfers to an independent topology, not a second full experimental arc.

Because there are only 2 active generators, the full relative state IS the
2-D angle space -- no slicing needed, unlike the 39-bus system where 2-D
slices are cut out of a 9-D active state.
"""
import os, sys, time, json
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from energy_cert import energy_consts                          # noqa: E402
from exact_field import EpsDeltaField                            # noqa: E402
from cert9 import Cert9, bab_certify, largest_proved_radius       # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
RHO = 0.05


def load_wscc9():
    d = np.load(os.path.join(_HERE, "wscc9_system.npz"))
    return dict(n=3, F=d["F"], G=d["G"], M=d["M"], omega_scale=float(d["Om"]),
               linear_coff=d["coff"], Pm=d["Pm"], delta_star=d["dstar"],
               REF=int(d["REF"]), ACTIVE=[int(x) for x in d["ACTIVE"]])


def simulate_true_dynamics(s, ic_full, T=12.0, dt=0.02):
    """RK4 integration of the TRUE nonlinear swing equations for this system,
    independent of cnl-work's SwingDynamics class (which is specific to the
    39-bus data format) -- a direct, minimal reimplementation of exactly the
    physics in build_wscc9.py's own equilibrium-verification formula."""
    n = s["n"]; F = s["F"]; G = s["G"]; M = s["M"]; Om = s["omega_scale"]
    coff = s["linear_coff"]; Pm = s["Pm"]
    x = ic_full.copy()   # (B, 2n): [delta, omega]

    def deriv(x):
        d = x[:, :n]; w = x[:, n:]
        dij = d[:, :, None] - d[:, None, :]
        Fsin = np.einsum("ij,bij->bi", F, np.sin(dij))
        Gcos = np.einsum("ij,bij->bi", G, np.cos(dij))
        Gii = np.diag(G)[None, :]
        Pelec = Fsin + Gcos - Gii
        omega_dot = (Pm[None, :] - Pelec - coff[None, :] * w) / M[None, :]
        delta_dot = Om * w
        return np.concatenate([delta_dot, omega_dot], axis=1)

    steps = int(T / dt)
    for _ in range(steps):
        k1 = deriv(x); k2 = deriv(x + 0.5 * dt * k1)
        k3 = deriv(x + 0.5 * dt * k2); k4 = deriv(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def montecarlo_stable(s, ic_full, T=12.0, dt=0.02):
    n = s["n"]
    xf = simulate_true_dynamics(s, ic_full, T, dt)
    dstar = s["delta_star"]
    dang = xf[:, :n] - dstar
    dang = dang - dang.mean(axis=1, keepdims=True)
    ang_ok = np.abs(dang).max(axis=1) < 0.5
    omega_ok = np.abs(xf[:, n:]).max(axis=1) < 0.05
    return ang_ok & omega_ok


def build_ground_truth(s, r=2.6, grid=71):
    n = s["n"]; dstar = s["delta_star"]; active = s["ACTIVE"]
    g = np.linspace(-r, r, grid)
    A, B = np.meshgrid(g, g)
    pts = np.stack([A.ravel(), B.ravel()], axis=1)
    N = pts.shape[0]
    full = np.tile(np.concatenate([dstar, np.zeros(n)]), (N, 1))
    full[:, active[0]] = dstar[active[0]] + pts[:, 0]
    full[:, active[1]] = dstar[active[1]] + pts[:, 1]
    stable = montecarlo_stable(s, full)
    x = pts   # already exactly the 2-D active-relative coordinates
    return x, stable


def coverage_at(ce, x, stable, c):
    with torch.no_grad():
        V = ce.Vpot(torch.tensor(x, dtype=ce.dt)).numpy()
    cert = V <= c
    inter = cert & stable
    return dict(coverage_pct=round(100.0 * inter.sum() / max(stable.sum(), 1), 1),
               soundness_pct=round(100.0 * inter.sum() / max(cert.sum(), 1), 1),
               n_stable=int(stable.sum()), n_certified=int(cert.sum()),
               n_certified_unstable=int((cert & (~stable)).sum()))


def find_eps(ce):
    """Smallest reasonable eps keeping Q < 0 (elimination valid) with margin,
    same role eps plays throughout this project (structured_certificate)."""
    for eps in [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
        q = ce.coffa - eps * ce.Om * ce.Ma
        if bool((q > 0.3 * ce.coffa).all()):
            return eps
    return 0.02


def run():
    t0 = time.time()
    s = load_wscc9()
    ec = energy_consts(s)
    ce = Cert9(ec, s["ACTIVE"])
    print(f"=== c21: physics-only baseline on WSCC 9-bus (n=3, REF={s['REF']}, "
          f"ACTIVE={s['ACTIVE']}) ===")

    eps = find_eps(ce)
    print(f"eps* = {eps} (Q-feasibility search, same role as structured_certificate elsewhere)")
    psi = EpsDeltaField(eps, len(s["ACTIVE"]), ce.dt)

    print("building dense Monte Carlo ground truth (71x71 grid, T=12s RK4)...")
    t = time.time()
    x, stable = build_ground_truth(s)
    print(f"  {stable.sum()}/{len(stable)} stable ({time.time()-t:.0f}s)")

    print("interval BaB: largest proved radius (full 2-D active state, no slicing needed)...")
    t = time.time()
    r, stt = largest_proved_radius(ce, psi, RHO, r_lo=0.05, r_hi=2.6, iters=9, max_boxes=1_000_000)
    print(f"  proved radius: {r:.4f} rad ({np.degrees(r):.1f} deg) ({time.time()-t:.0f}s)")

    # certified sublevel value = min Vpot on the proved box boundary (dense scan,
    # same convention as boundary_Vpot_min elsewhere in this project)
    n_scan = 4001
    best = 1e9
    for sgn in (-r, r):
        for d0, d1 in ((0, 1), (1, 0)):
            X = np.zeros((n_scan, 2))
            X[:, d0] = np.linspace(-r, r, n_scan)
            X[:, d1] = sgn
            with torch.no_grad():
                best = min(best, float(ce.Vpot(torch.tensor(X, dtype=ce.dt)).min()))
    c = best if r > 0 else 0.0
    cov = coverage_at(ce, x, stable, c)
    print(f"  certified sublevel c={c:.5f} -> coverage {cov['coverage_pct']}%  "
          f"soundness {cov['soundness_pct']}%  certified-unstable={cov['n_certified_unstable']}")

    out = dict(title="c21: physics-only baseline, WSCC 9-bus system, second independent topology",
              eps=eps, n=3, REF=s["REF"], ACTIVE=s["ACTIVE"],
              proved_radius_rad=round(r, 4), proved_radius_deg=round(float(np.degrees(r)), 1),
              c_certified=round(c, 5), coverage=cov, seconds=round(time.time() - t0, 1))
    with open(os.path.join(RES, "c21_wscc9_baseline.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n{out['seconds']}s total, wrote c21_wscc9_baseline.json")


if __name__ == "__main__":
    run()
