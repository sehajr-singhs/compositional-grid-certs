"""c17 EXPLORATORY (adversarial search, NOT sound BaB): drop the quadratic-in-omega
restriction entirely. V is a genuinely free function of the FULL 18-D state.

Every certificate in this project through c16 has the form
    V = 1/2 omega^T M omega + U(delta) + Psi(delta)^T M omega
which is *quadratic in omega by construction* -- that is what makes the closed-form
`h = max_omega V_dot` elimination possible, which is what makes 9-D BaB possible at
all instead of 18-D. Five independent attempts to reshape U or Psi within that family
(c14, c14b, c15, c15b, c16) all converged on ~15-25% coverage. This experiment asks
the one remaining structural question: is the quadratic-in-omega restriction ITSELF
part of the ceiling, i.e. would a fully free V(delta, omega) -- no algebraic
elimination available, V_dot computed exactly by autograd and evaluated pointwise
over the FULL (delta, omega) box -- do meaningfully better in the EASIEST possible
verification setting (adversarial search, no soundness yet)?

If adversarial coverage does not clear the existing ceiling by a wide margin here,
building the (expensive, genuinely new) sound 18-D interval-BaB machinery this would
need for a real proof is not justified -- the same "cheap signal first" logic used at
every stage of c14-c16.

V = 1/2 sum M_i omega_i^2 + Omega*V_pot,TEF(delta) + R(delta, omega)
R(z) = ||z||^2 * g(z), a 2-hidden-layer tanh MLP over the FULL 18-D z = (phi, omega)
       (own value AND gradient forced to zero at the equilibrium by construction)
V_dot computed EXACTLY via autograd against the true nonlinear swing dynamics
       (phi_dot = Omega*omega, M*omega_dot = P(phi) - coff*omega), no
       decomposition, no algebraic identity assumed -- correctness only depends on
       autograd and the already-verified physics in Cert9.L_and_P.

HONEST LIMITATION, stated up front: verifying V_dot<0 requires a BOUNDED domain for
omega (there is no more closed-form "for all omega" elimination). The bound used
(|omega_i| <= 2.0) is set from an empirical measurement -- simulating the true
nonlinear dynamics from 200 random ICs out to radius 2.0 rad, T=12s -- which found
max|omega| reached was 1.50, p95 1.10. This is a MEASURED envelope, not a proof that
trajectories never leave it; a fully rigorous version would need a separate
forward-invariance argument for this box (e.g. via the certificate's own sublevel
set, checked after the fact). Flagged here rather than glossed over.
"""
import os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                        # noqa: E402
from energy_cert import energy_consts                          # noqa: E402
from structured_cert import structured_certificate              # noqa: E402
from cert9 import Cert9                                         # noqa: E402
from c8_neural_residual import build_data, pick_train_pairs, EVAL_PAIRS, ACTIVE  # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
OMEGA_BOUND = 2.0   # empirically measured envelope (see docstring), generous margin over 1.50 max


class FullStateResidual(nn.Module):
    """R(phi, omega) = ||z||^2 * g(z), z=(phi,omega) in R^{2k}, g a 2-hidden-layer
    tanh MLP over the FULL state -- no locality, no restriction on omega-dependence.
    R(0)=0 and gradR(0)=0 by construction regardless of g, same trick as c8/c15's
    LocalResidual, so the equilibrium stays exactly where the physics puts it."""

    def __init__(self, k, hidden=64, out_scale=1e-2, seed=0):
        super().__init__()
        self.k = k
        g = torch.Generator().manual_seed(seed)
        d = torch.float64
        self.W1 = nn.Parameter(torch.randn(2 * k, hidden, generator=g, dtype=d) / np.sqrt(2 * k))
        self.b1 = nn.Parameter(torch.zeros(hidden, dtype=d))
        self.W2 = nn.Parameter(torch.randn(hidden, hidden, generator=g, dtype=d) / np.sqrt(hidden))
        self.b2 = nn.Parameter(torch.zeros(hidden, dtype=d))
        self.W3 = nn.Parameter(torch.randn(hidden, 1, generator=g, dtype=d) * out_scale / np.sqrt(hidden))
        self.b3 = nn.Parameter(torch.zeros(1, dtype=d))

    def g(self, z):
        h = torch.tanh(z @ self.W1 + self.b1)
        h = torch.tanh(h @ self.W2 + self.b2)
        return (h @ self.W3 + self.b3).squeeze(-1)

    def forward(self, phi, omega):
        z = torch.cat([phi, omega], dim=1)
        return (z ** 2).sum(1) * self.g(z)


def V_free(ce, phi, omega, net, eps):
    """V = kinetic + V_pot (already Omega-scaled by ce.Vpot itself -- multiplying by
    Omega again was the c17 bug: it silently reproduced c4's discarded pure-energy
    function, PROVEN invalid for the lossy grid in this project's own early history
    because max_omega V_dot > 0 near equilibrium without a cross term) + the
    ESTABLISHED eps*Delta^T M omega cross term every other experiment in this project
    uses as its baseline + a fully free additional correction net(phi, omega)."""
    kinetic = 0.5 * (ce.Ma * omega ** 2).sum(1)
    cross = eps * (ce.Ma * phi * omega).sum(1)
    return kinetic + ce.Vpot(phi) + cross + net(phi, omega)


def Vdot_free(ce, phi, omega, net, eps, create_graph=True):
    phil = phi if (phi.requires_grad and create_graph) else phi.detach().requires_grad_(True)
    omegal = omega if (omega.requires_grad and create_graph) else omega.detach().requires_grad_(True)
    V = V_free(ce, phil, omegal, net, eps)
    gphi, gomega = torch.autograd.grad(V.sum(), [phil, omegal], create_graph=create_graph)
    L, P = ce.L_and_P(phil)
    phi_dot = ce.Om * omegal
    omega_dot = (P - ce.coffa * omegal) / ce.Ma
    return (gphi * phi_dot).sum(1) + (gomega * omega_dot).sum(1)


def sample_box(k, n, rng, phi_scale=2.5, omega_bound=OMEGA_BOUND, dtype=torch.float64):
    dd = rng.standard_normal((n, k)); dd /= np.linalg.norm(dd, axis=1, keepdims=True)
    phi = torch.tensor(dd * rng.uniform(0.02, 1.0, (n, 1)) ** 0.5 * phi_scale, dtype=dtype)
    do = rng.standard_normal((n, k)); do /= np.linalg.norm(do, axis=1, keepdims=True)
    omega = torch.tensor(do * rng.uniform(0.0, 1.0, (n, 1)) * omega_bound, dtype=dtype)
    return phi, omega


def project_sublevel(ce, phi, omega, net, eps, c, iters=40, shrink=0.85):
    """Shrink (phi, omega) JOINTLY toward the origin until V_free(phi,omega) <= c.
    The correct verification/training domain for a Lyapunov sublevel-set argument is
    {0 < V <= c} ITSELF, not an independently-boxed (phi, omega) product -- omega and
    the potential both contribute to V, so a large omega at small phi can already sit
    far outside {V<=c} (dominated by kinetic energy) and checking V_dot there is
    checking an irrelevant point, not a counterexample."""
    with torch.no_grad():
        for _ in range(iters):
            bad = V_free(ce, phi, omega, net, eps) > c
            if not bool(bad.any()):
                break
            phi[bad] = shrink * phi[bad]
            omega[bad] = shrink * omega[bad]
    return phi, omega


def adversarial_Vdot_max(ce, net, eps, c, n_start=1024, steps=40, lr=0.05, seed=1):
    """Worst V_dot found inside the TRUE sublevel set {V_free(phi,omega) <= c}."""
    rng = np.random.default_rng(seed)
    k = len(ce.act)
    phi, omega = sample_box(k, n_start, rng)
    phi, omega = project_sublevel(ce, phi, omega, net, eps, c)
    worst = -np.inf
    for _ in range(steps):
        pv = phi.detach().requires_grad_(True); ov = omega.detach().requires_grad_(True)
        vd = Vdot_free(ce, pv, ov, net, eps, create_graph=True)
        gp, go = torch.autograd.grad(vd.sum(), [pv, ov])
        with torch.no_grad():
            worst = max(worst, float(vd.max()))
            phi = phi + lr * gp / (gp.norm(dim=1, keepdim=True) + 1e-12)
            omega = omega + lr * go / (go.norm(dim=1, keepdim=True) + 1e-12)
            phi, omega = project_sublevel(ce, phi, omega, net, eps, c, iters=30, shrink=0.9)
    worst = max(worst, float(Vdot_free(ce, phi.detach(), omega.detach(), net, eps, create_graph=False).max().detach()))
    return worst


def max_valid_c(ce, net, eps, c_hi, iters=12, tol=5e-3, seed=1):
    if adversarial_Vdot_max(ce, net, eps, c_hi, seed=seed) < 0:
        return c_hi
    lo, hi = 0.0, c_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if adversarial_Vdot_max(ce, net, eps, mid, seed=seed) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return lo


def coverage_at(ce, net, eps, x, stable, c):
    with torch.no_grad():
        omega0 = torch.zeros_like(torch.tensor(x, dtype=ce.dt))
        V = V_free(ce, torch.tensor(x, dtype=ce.dt), omega0, net, eps).numpy()
    cert = V <= c
    inter = cert & stable
    return round(100.0 * inter.sum() / max(stable.sum(), 1), 1)


def hard_points(ce, net, eps, c, rng, n=256, steps=6, lr=0.08):
    k = len(ce.act)
    phi, omega = sample_box(k, n, rng)
    phi, omega = project_sublevel(ce, phi, omega, net, eps, c)
    for _ in range(steps):
        pv = phi.detach().requires_grad_(True); ov = omega.detach().requires_grad_(True)
        vd = Vdot_free(ce, pv, ov, net, eps, create_graph=True)
        gp, go = torch.autograd.grad(vd.sum(), [pv, ov])
        with torch.no_grad():
            phi = phi + lr * gp / (gp.norm(dim=1, keepdim=True) + 1e-12)
            omega = omega + lr * go / (go.norm(dim=1, keepdim=True) + 1e-12)
            phi, omega = project_sublevel(ce, phi, omega, net, eps, c, iters=30, shrink=0.9)
    return phi.detach(), omega.detach()


def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    ce = Cert9(ec, ACTIVE)
    k = len(ACTIVE)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    train_pairs = pick_train_pairs(s)
    ev_x, ev_st, tr_x, tr_st = build_data(s, ec, train_pairs)

    print("=== c17 EXPLORATORY: FREE V(phi, omega), no quadratic-in-omega restriction ===")
    print(f"eps*={eps:.4f}  omega verification bound = {OMEGA_BOUND} "
          f"(measured max transient |omega| was 1.50)")
    print("adversarial search only -- NOT sound BaB. Go/no-go signal, not a coverage claim.\n")

    net0 = FullStateResidual(k, hidden=64, out_scale=0.0, seed=0)
    c0_adv = max_valid_c(ce, net0, eps, 1.30)
    cov0 = np.mean([coverage_at(ce, net0, eps, x, st, c0_adv) for x, st in zip(ev_x, ev_st)])
    print(f"[physics baseline, net=0] adversarial c={c0_adv:.4f}  mean coverage {cov0:.1f}%  "
          f"(kinetic + TEF potential + eps*Delta^T M omega, the SAME baseline c9-c16 use, "
          f"just evaluated by autograd+adversarial-search instead of the closed-form "
          f"quadratic-in-omega elimination -- should roughly match c9's 14.6-14.7% adversarial)")

    net = FullStateResidual(k, hidden=64, out_scale=1e-3, seed=1)
    opt = torch.optim.Adam(net.parameters(), lr=1.5e-3)
    rng = np.random.default_rng(0)
    X = torch.tensor(np.concatenate(tr_x), dtype=ce.dt)
    S = torch.tensor(np.concatenate(tr_st).astype(bool))
    Xs, Xu = X[S], X[~S]
    c_amb = float(c0_adv)
    best = dict(cov=-1.0, step=-1, state=None, c=c_amb)
    steps = 600
    for it in range(steps):
        if it % 25 == 0:
            w = adversarial_Vdot_max(ce, net, eps, c_amb, n_start=512, steps=25, seed=it)
            if w < 0:
                c_amb *= 1.10
            else:
                c_amb *= 0.90
            with torch.no_grad():
                omega0u = torch.zeros_like(Xu)
                c_cal = float(V_free(ce, Xu, omega0u, net, eps).min())
            c_eff = min(c_amb, c_cal)
            with torch.no_grad():
                omega0s = torch.zeros_like(Xs)
                tc = float((V_free(ce, Xs, omega0s, net, eps) <= c_eff).double().mean())
            if w < 0 and tc > best["cov"]:
                best = dict(cov=tc, step=it, c=c_eff,
                           state={n_: p.detach().clone() for n_, p in net.state_dict().items()})
            print(f"    step {it:3d} c_amb={c_amb:.4f} worst_Vdot={w:+.5f} train_cov={tc:.3f} "
                  f"best={best['cov']:.3f}", flush=True)
        xp, xo = hard_points(ce, net, eps, c_amb, rng, n=256, steps=6)
        xr, orand = sample_box(k, 384, rng)
        with torch.no_grad():
            xr, orand = project_sublevel(ce, xr, orand, net, eps, c_amb)
        pphi = torch.cat([xp, xr], 0); pomega = torch.cat([xo, orand], 0)
        vd = Vdot_free(ce, pphi, pomega, net, eps, create_graph=True)
        L_h = torch.logsumexp(30.0 * vd, dim=0) / 30.0
        L_floor = (Fn.relu(vd + 2e-2) ** 2).mean()
        loss = 60.0 * L_h + 600.0 * L_floor
        opt.zero_grad(); loss.backward(); opt.step()

    if best["state"] is not None:
        net.load_state_dict(best["state"])
        print(f"\nrestored step {best['step']} (best valid train coverage {100*best['cov']:.1f}%)")
    else:
        print("\nNO valid checkpoint ever found.")

    c_final = max_valid_c(ce, net, eps, 1.30)
    cov_final = np.mean([coverage_at(ce, net, eps, x, st, c_final) for x, st in zip(ev_x, ev_st)])
    print(f"\n[free V(phi,omega)] adversarial c={c_final:.4f}  mean coverage {cov_final:.1f}%")
    print(f"[physics baseline]   adversarial c={c0_adv:.4f}  mean coverage {cov0:.1f}%")
    print(f"reference: c11 (reduced family) BaB-proved 24.8%, its adversarial was 16.9%; "
          f"c16 (global, still reduced) adversarial was 17.4%")
    print(f"\nSIGNAL: {'POSITIVE, worth building 18-D sound bounds' if cov_final > cov0 + 5 else 'FLAT/NEGATIVE'}")
    print(f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    run()
