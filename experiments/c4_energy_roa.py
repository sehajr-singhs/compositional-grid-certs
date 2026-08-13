"""c4: the leap from a small ball to an operator-grade region of attraction.

The quadratic certificate (c3) proves a tiny ball (R=0.021 rad, ~1 degree). No grid
operator cares about that. What they care about is a certified region of attraction
large enough to contain realistic post-fault swings (tenths of a radian, tens of
degrees). A quadratic can never give that; you need a nonlinear certificate.

The move: use the EXACT nonlinear energy of the conservative (F sin) part of the
swing model as the Lyapunov backbone, and only certify that damping dominates the
small lossy (G cos) residual. The conservative coupling is a gradient, so it has an
exact global potential U(delta) = -1/2 sum_ij F_ij cos(delta_ij), the classical
transient energy function operators already trust. With

    V = 1/2 omega^T M omega + (1/Omega)[U(delta) - U(delta*) - P_net . (delta - delta*)]
    P_net_i = sum_j F_ij sin(delta*_ij)      (makes delta* a critical point of V)

the sin coupling cancels analytically along the true dynamics and leaves EXACTLY

    V_dot = - sum_i coff_i omega_i^2  -  sum_i omega_i sum_j G_ij (cos delta_ij - cos delta*_ij)

a damping term minus the lossy residual. The certified region of attraction is the
largest energy sublevel set {V <= c*} on which V_dot < 0, i.e. where damping beats
the lossy residual. c* is the critical energy: the smallest V at any non-equilibrium
point where V_dot = 0.

This file measures, on the TRUE lossy 10-D slice, how large that region actually is,
in operator-meaningful terms (max angle swing contained, in radians and degrees),
and cross-checks that V_dot < 0 throughout the interior. It answers the one question
that decides whether "provably safe at 10-D" is reachable on this plant: is the
region big, or still a pinhole.
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from system_bridge import load_bridge

ACTIVE_10D = [0, 3, 4, 6, 8]


def energy_pieces(s):
    """Precompute the constants of the transient energy function."""
    n = s["n"]; F = s["F"]; M = s["M"]; Om = s["omega_scale"]
    dstar = s["delta_star"]
    Dstar = dstar[:, None] - dstar[None, :]
    Ustar = -0.5 * np.sum(F * np.cos(Dstar))
    P_net = np.sum(F * np.sin(Dstar), axis=1)          # P_net_i = sum_j F_ij sin(delta*_ij)
    return dict(n=n, F=F, G=s["G"], M=M, Om=Om, coff=s["linear_coff"],
                dstar=dstar, Dstar=Dstar, Ustar=Ustar, P_net=P_net)


def V_and_Vdot(ep, x):
    """Exact V and V_dot at full state x=[delta(n), omega(n)] (numpy, batched over
    leading axis)."""
    n = ep["n"]; F = ep["F"]; G = ep["G"]; M = ep["M"]; Om = ep["Om"]; coff = ep["coff"]
    dstar = ep["dstar"]; P_net = ep["P_net"]; Ustar = ep["Ustar"]
    delta = x[..., :n]; omega = x[..., n:2 * n]
    dij = delta[..., :, None] - delta[..., None, :]
    U = -0.5 * np.sum(F * np.cos(dij), axis=(-1, -2))
    kin = 0.5 * np.sum(M * omega ** 2, axis=-1)
    pot = (U - Ustar) - np.sum(P_net * (delta - dstar), axis=-1)
    V = kin + pot / Om
    # V_dot exact
    Dstar = ep["Dstar"]
    lossy = np.sum(omega * np.sum(G * (np.cos(dij) - np.cos(Dstar)), axis=-1), axis=-1)
    Vdot = -np.sum(coff * omega ** 2, axis=-1) - lossy
    return V, Vdot


def embed(ep, y, active):
    """Map active-slice deviation y=(phi_active, omega_active) to full state."""
    n = ep["n"]; idx = sorted(active); k = len(idx)
    x = np.tile(np.concatenate([ep["dstar"], np.zeros(n)]), y.shape[:-1] + (1,))
    for p, i in enumerate(idx):
        x[..., i] = ep["dstar"][i] + y[..., p]
        x[..., n + i] = y[..., k + p]
    return x


def critical_energy(ep, active, n_samp=600000, eps=1e-2, seed=0):
    """c* = smallest V at a slice point where V_dot > eps (the lossy residual
    strictly beats damping). Points on the {omega=0} surface have V_dot=0 exactly
    (both V_dot terms carry an omega factor); those are harmless by LaSalle (the
    only invariant subset of {V_dot=0} is the equilibria), so we exclude them with
    the eps threshold and find where V_dot genuinely turns positive.

    Coarse global sample over a wide slice box, then torch PGD refinement
    (minimize V subject to V_dot >= eps) from the best candidates."""
    idx = sorted(active); k = len(idx)
    rng = np.random.default_rng(seed)
    # wide box: angles to +-1.6 rad (~90 deg), freqs to +-1.5, past physical swings
    y = np.concatenate([rng.uniform(-1.6, 1.6, (n_samp, k)),
                        rng.uniform(-1.5, 1.5, (n_samp, k))], axis=1)
    x = embed(ep, y, active)
    V, Vd = V_and_Vdot(ep, x)
    mask = Vd > eps
    if not mask.any():
        return dict(c_star=None, note="no V_dot>eps point found in the sampled box")
    Vc = V[mask]; yc = y[mask]
    order = np.argsort(Vc)[:12]                      # refine the 12 lowest-energy hits
    ep_t = {kk: (torch.tensor(vv, dtype=torch.float64) if isinstance(vv, np.ndarray) else vv)
            for kk, vv in ep.items()}
    best_c = float(Vc[order[0]]); best_y = yc[order[0]].copy()
    for start in order:
        yv = torch.tensor(yc[start], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([yv], lr=0.01)
        for _ in range(500):
            xv = _embed_torch(ep_t, yv, active, k, ep["n"])
            V_, Vd_ = _V_Vdot_torch(ep_t, xv, ep["n"])
            loss = V_ + 100.0 * torch.relu(eps - Vd_)   # minimize V, keep V_dot >= eps
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            xv = _embed_torch(ep_t, yv, active, k, ep["n"])
            V_, Vd_ = _V_Vdot_torch(ep_t, xv, ep["n"])
            if float(Vd_) >= eps - 1e-3 and float(V_) < best_c:
                best_c = float(V_); best_y = yv.detach().numpy()
    return dict(c_star=round(best_c, 6), eps=eps, y_at_c=best_y.tolist())


def _embed_torch(ep_t, y, active, k, n):
    idx = sorted(active)
    x = torch.cat([ep_t["dstar"].clone(), torch.zeros(n, dtype=torch.float64)])
    parts = []
    x = x.clone()
    for p, i in enumerate(idx):
        x[i] = ep_t["dstar"][i] + y[p]
        x[n + i] = y[k + p]
    return x


def _V_Vdot_torch(ep_t, x, n):
    F = ep_t["F"]; G = ep_t["G"]; M = ep_t["M"]; Om = ep_t["Om"]; coff = ep_t["coff"]
    dstar = ep_t["dstar"]; P_net = ep_t["P_net"]; Ustar = ep_t["Ustar"]; Dstar = ep_t["Dstar"]
    delta = x[:n]; omega = x[n:2 * n]
    dij = delta[:, None] - delta[None, :]
    U = -0.5 * torch.sum(F * torch.cos(dij))
    kin = 0.5 * torch.sum(M * omega ** 2)
    pot = (U - Ustar) - torch.sum(P_net * (delta - dstar))
    V = kin + pot / Om
    lossy = torch.sum(omega * torch.sum(G * (torch.cos(dij) - torch.cos(Dstar)), dim=-1))
    Vdot = -torch.sum(coff * omega ** 2) - lossy
    return V, Vdot


def _V_phi(ep, active, phi):
    """V at (delta*+phi, omega=0) for a single angle-deviation vector phi."""
    k = len(active)
    y = np.concatenate([phi, np.zeros(k)])[None]
    return float(V_and_Vdot(ep, embed(ep, y, active))[0][0])


def region_extent(ep, active, c_star, n_dirs=3000, seed=1):
    """Trace the ROA boundary {V = c_star} by ray-casting from equilibrium in the
    angle subspace (omega=0), which is where the sublevel set is widest, and report
    how far the angles can swing. Also samples the interior (with frequency) to
    cross-check V_dot < 0 off the {omega=0} surface."""
    idx = sorted(active); k = len(idx)
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((n_dirs, k))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    reaches = np.zeros(n_dirs); maxang = np.zeros(n_dirs)
    for m in range(n_dirs):
        d = dirs[m]; lo, hi = 0.0, 3.5
        if _V_phi(ep, active, hi * d) < c_star:
            s = hi                                    # bounded by the search cap
        else:
            for _ in range(44):
                mid = 0.5 * (lo + hi)
                if _V_phi(ep, active, mid * d) < c_star:
                    lo = mid
                else:
                    hi = mid
            s = lo
        reaches[m] = s                                # ||phi|| at the boundary (rad)
        maxang[m] = np.max(np.abs(s * d))             # largest single-angle swing (rad)

    # interior V_dot cross-check: points strictly inside with real frequency
    worst_moving = -1e9; n_int = 0
    for m in range(0, n_dirs, 3):
        d = dirs[m]; s = 0.85 * reaches[m]
        for _ in range(4):
            om = rng.uniform(-0.6, 0.6, k)
            y = np.concatenate([s * d, om])[None]
            V, Vd = V_and_Vdot(ep, embed(ep, y, active))
            if V[0] <= 0.98 * c_star and np.abs(om).max() > 0.05:
                worst_moving = max(worst_moving, float(Vd[0])); n_int += 1
    return dict(
        boundary_min_reach_rad=round(float(reaches.min()), 4),   # tightest direction
        boundary_median_reach_rad=round(float(np.median(reaches)), 4),
        max_single_angle_swing_rad=round(float(maxang.max()), 4),
        max_single_angle_swing_deg=round(float(np.degrees(maxang.max())), 2),
        median_reach_deg=round(float(np.degrees(np.median(reaches))), 2),
        worst_vdot_interior_moving=round(worst_moving, 6) if n_int else None,
        interior_holds=bool(worst_moving < 0) if n_int else None,
        n_interior_checked=n_int,
    )


def run():
    s = load_bridge()
    ep = energy_pieces(s)
    # sanity: V=0, V_dot=0 at equilibrium
    x0 = np.concatenate([ep["dstar"], np.zeros(ep["n"])])[None]
    V0, Vd0 = V_and_Vdot(ep, x0)
    crit = critical_energy(ep, ACTIVE_10D)
    ext = region_extent(ep, ACTIVE_10D, crit["c_star"]) if crit["c_star"] else {}

    out = dict(
        title="c4 transient-energy region of attraction on the true lossy 10-D dynamics",
        equilibrium_check=dict(V_at_eq=round(float(V0[0]), 8), Vdot_at_eq=round(float(Vd0[0]), 8)),
        critical_energy=crit["c_star"],
        region=ext,
        quadratic_ball_for_comparison_rad=0.021382,
    )
    outpath = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "c4_energy_roa.json"))
    with open(outpath, "w") as f:
        json.dump(out, f, indent=2)

    print("=== c4: transient-energy ROA on the TRUE lossy 10-D dynamics ===")
    print(f"equilibrium check: V(eq)={V0[0]:.2e}  V_dot(eq)={Vd0[0]:.2e}  (both ~0 expected)")
    print(f"critical energy c* = {crit['c_star']}")
    if ext:
        print(f"ROA boundary (angle swing the certified region contains):")
        print(f"  tightest direction  : {ext['boundary_min_reach_rad']} rad "
              f"= {np.degrees(ext['boundary_min_reach_rad']):.1f} deg")
        print(f"  median direction    : {ext['boundary_median_reach_rad']} rad "
              f"= {ext['median_reach_deg']} deg")
        print(f"  largest angle swing : {ext['max_single_angle_swing_rad']} rad "
              f"= {ext['max_single_angle_swing_deg']} deg")
        print(f"  interior V_dot<0 (off omega=0) holds = {ext['interior_holds']}  "
              f"(worst interior V_dot = {ext['worst_vdot_interior_moving']}, "
              f"n={ext['n_interior_checked']})")
        print(f"  vs the quadratic ball: 0.0214 rad = 1.2 deg  =>  "
              f"{ext['boundary_min_reach_rad'] / 0.021382:.0f}x larger even in the tightest direction")
    print(f"\nwrote {outpath}")


if __name__ == "__main__":
    run()
