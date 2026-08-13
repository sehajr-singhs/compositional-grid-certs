"""c15 EXPLORATORY (NOT RIGOROUS): does a potential-reshaping residual help once a
working cross term is already doing the V_dot<0 job?

Two things this project has already established separately:
  c8:  Phi(delta) added to V_pot, alone (no cross term) -- FAILS. Its only lever on
       h is a GRADIENT contribution to b, and ~98% of the required correction is
       rotational (curl = 2 G_ij sin d_ij). Isolation test: strictly worse than
       physics (9.4% vs 14.6%).
  c9-c11: Psi(delta)^T M omega, a POINTWISE (non-gradient) cross term -- WORKS,
       24.8% BaB-proved, at full LMI margins.
  c12: coverage's certified region is ALWAYS a sublevel set of V_pot ALONE (Psi
       never appears in the coverage definition, only in whether a given V_pot
       threshold survives V_dot<0). The zero-relaxation ceiling for the BEST
       Psi, using the CLASSICAL transient-energy V_pot, is 25.3% -- a ceiling on
       THIS V_pot's level-set SHAPE, not on the verifier.

Nobody has combined them. With Psi already handling b's rotational burden (c9-c11),
adding Phi no longer needs to solve c8's curl problem alone -- it only has to spend
a SMALL gradient budget reshaping V_pot's level sets to better match the true (non-
elliptical, lossy-warped) ROA boundary, which is a different, weaker demand than
what c8 asked of it.

Q is unaffected by Phi (only Psi's Jacobian enters the omega^2 term -- verified by
the c9 derivation). So b = -L - coff*Psi_frozen + Omega*gradPhi, c0 is UNCHANGED,
V_pot,shaped = V_pot + Phi.

THIS SCRIPT IS EXPLORATORY, ON PURPOSE NOT RIGOROUS: gradPhi is taken by autograd at
points, not by sound interval bounds, exactly like c8's original torch_cert.py before
c9 built cert9.py's interval machinery. c8's own lesson #6 is that sampling-based
h<0 enforcement can read a false certificate. So nothing here is reported as a
coverage NUMBER -- only as a go/no-go signal for whether building the sound interval
bounds (a real engineering investment, mirroring vector_cross.py's tanh bounds) is
worth doing at all.
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as Fn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                        # noqa: E402
from energy_cert import energy_consts                         # noqa: E402
from structured_cert import structured_certificate            # noqa: E402
from neural_residual import port_maps, LocalResidual           # noqa: E402
from vector_cross import PsiField                              # noqa: E402
from cert9 import Cert9                                        # noqa: E402
from c8_neural_residual import build_data, pick_train_pairs, EVAL_PAIRS, ACTIVE, REF  # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))


def combined_pieces(ce, x, psi, phi, create_graph=True):
    """b, c0, negQ for V = energy backbone + Psi^T M omega + Phi(delta), Psi FROZEN,
    Phi trainable. negQ and c0 come from Psi alone (Phi contributes no omega^2 term,
    verified analytically: Phi's only route into V_dot is grad Phi . delta_dot, LINEAR
    in omega)."""
    Psi, b0, c0, negQ = ce.pieces(x, psi)
    xl = x if (x.requires_grad and create_graph) else x.detach().requires_grad_(True)
    Phi = phi(xl)
    gPhi, = torch.autograd.grad(Phi.sum(), xl, create_graph=create_graph)
    b = b0 + ce.Om * gPhi
    return b, c0, negQ, Phi if create_graph else Phi.detach()


def combined_h(ce, x, psi, phi, create_graph=False):
    b, c0, negQ, _ = combined_pieces(ce, x, psi, phi, create_graph=create_graph)
    k = len(ce.act)
    ev = torch.linalg.eigvalsh(negQ)
    ok = ev[:, 0] > 1e-9
    negQs = torch.where(ok[:, None, None], negQ, torch.eye(k, dtype=ce.dt).expand_as(negQ))
    sol = torch.linalg.solve(negQs, b.unsqueeze(-1)).squeeze(-1)
    hval = 0.25 * (b * sol).sum(1) + c0
    return torch.where(ok, hval, torch.full_like(hval, 1e3))


def Vpot_shaped(ce, x, phi):
    with torch.no_grad():
        v = ce.Vpot(x, ) if False else ce.Vpot(x)
    return v + phi(x)


def adversarial_h_max(ce, psi, phi, c, n_start=1024, steps=40, lr=0.06, seed=1):
    rng = np.random.default_rng(seed)
    k = len(ce.act)
    d = rng.standard_normal((n_start, k)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    x = torch.tensor(d * rng.uniform(0.02, 1.0, (n_start, 1)) ** 0.5 * 3.0, dtype=ce.dt)
    with torch.no_grad():
        for _ in range(40):
            bad = Vpot_shaped(ce, x, phi) > c
            if not bool(bad.any()):
                break
            x[bad] = 0.85 * x[bad]
    worst = -np.inf
    for _ in range(steps):
        xv = x.detach().requires_grad_(True)
        hh = combined_h(ce, xv, psi, phi, create_graph=True)
        g, = torch.autograd.grad(hh.sum(), xv)
        with torch.no_grad():
            worst = max(worst, float(hh.max()))
            x = x + lr * g / (g.norm(dim=1, keepdim=True) + 1e-12)
            for _ in range(30):
                bad = Vpot_shaped(ce, x, phi) > c
                if not bool(bad.any()):
                    break
                x[bad] = 0.9 * x[bad]
    worst = max(worst, float(combined_h(ce, x.detach(), psi, phi).max().detach()))
    return worst


def max_valid_c(ce, psi, phi, c_hi, iters=12, tol=5e-3, seed=1):
    if adversarial_h_max(ce, psi, phi, c_hi, seed=seed) < 0:
        return c_hi
    lo, hi = 0.0, c_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if adversarial_h_max(ce, psi, phi, mid, seed=seed) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return lo


def coverage_at(ce, phi, x, stable, c):
    with torch.no_grad():
        V = Vpot_shaped(ce, torch.tensor(x, dtype=ce.dt), phi).numpy()
    cert = V <= c
    inter = cert & stable
    return round(100.0 * inter.sum() / max(stable.sum(), 1), 1)


def hard_points(ce, psi, phi, c, rng, n=320, steps=8, lr=0.08):
    k = len(ce.act)
    d = rng.standard_normal((n, k)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    x = torch.tensor(d * rng.uniform(0.02, 1.0, (n, 1)) ** 0.5 * 3.0, dtype=ce.dt)
    with torch.no_grad():
        for _ in range(40):
            bad = Vpot_shaped(ce, x, phi) > c
            if not bool(bad.any()):
                break
            x[bad] = 0.85 * x[bad]
    for _ in range(steps):
        xv = x.detach().requires_grad_(True)
        hh = combined_h(ce, xv, psi, phi, create_graph=True)
        g, = torch.autograd.grad(hh.sum(), xv)
        with torch.no_grad():
            x = x + lr * g / (g.norm(dim=1, keepdim=True) + 1e-12)
            for _ in range(30):
                bad = Vpot_shaped(ce, x, phi) > c
                if not bool(bad.any()):
                    break
                x[bad] = 0.9 * x[bad]
    return x.detach()


def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    ce = Cert9(ec, ACTIVE)
    C, idx, nbrs = port_maps(s, ACTIVE, ref=REF, n_nbr=3)

    psi = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    psi.load_state_dict(torch.load(os.path.join(RES, "c11_margin_floor_floor_80_psi.pt")))
    for p in psi.parameters():
        p.requires_grad_(False)

    phi = LocalResidual(C, hidden=32, out_scale=1e-3, seed=2)

    train_pairs = pick_train_pairs(s)
    ev_x, ev_st, tr_x, tr_st = build_data(s, ec, train_pairs)

    print("=== c15 EXPLORATORY: frozen c11 Psi (24.8% BaB-proved) + trainable Phi ===")
    print("adversarial search only -- NOT sound BaB. Go/no-go signal, not a coverage claim.\n")

    # baseline: psi alone (phi = 0 network), for a like-for-like adversarial number
    with torch.no_grad():
        phi.W3.zero_(); phi.b3.zero_()
    c0_adv = max_valid_c(ce, psi, phi, 1.30)
    cov0 = np.mean([coverage_at(ce, phi, x, st, c0_adv) for x, st in zip(ev_x, ev_st)])
    print(f"[psi-only, phi=0]  adversarial c={c0_adv:.4f}  mean coverage {cov0:.1f}%  "
          f"(c11's own adversarial number was 16.9% at BaB-proved 24.8%)")

    # re-init phi with real capacity
    phi = LocalResidual(C, hidden=32, out_scale=1e-3, seed=2)
    opt = torch.optim.Adam(phi.parameters(), lr=2e-3)
    rng = np.random.default_rng(0)
    X = torch.tensor(np.concatenate(tr_x), dtype=ce.dt)
    S = torch.tensor(np.concatenate(tr_st).astype(bool))
    Xs, Xu = X[S], X[~S]
    c_amb = float(c0_adv)
    best = dict(cov=-1.0, step=-1, state=None, c=c_amb)
    steps = 300
    for it in range(steps):
        if it % 20 == 0:
            w = adversarial_h_max(ce, psi, phi, c_amb, n_start=512, steps=25, seed=it)
            if w < 0:
                c_amb *= 1.12
            else:
                c_amb *= 0.92
            with torch.no_grad():
                c_cal = float(Vpot_shaped(ce, Xu, phi).min())
            c_eff = min(c_amb, c_cal)
            with torch.no_grad():
                tc = float((Vpot_shaped(ce, Xs, phi) <= c_eff).double().mean())
            if w < 0 and tc > best["cov"]:
                best = dict(cov=tc, step=it, c=c_eff,
                           state={n: p.detach().clone() for n, p in phi.state_dict().items()})
            print(f"    step {it:3d} c_amb={c_amb:.4f} worst_h={w:+.5f} "
                  f"train_cov={tc:.3f} best={best['cov']:.3f}", flush=True)
        xc = hard_points(ce, psi, phi, c_amb, rng, n=256, steps=6)
        dd = rng.standard_normal((384, len(ACTIVE))); dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        xr = torch.tensor(dd * rng.uniform(0.02, 1.0, (384, 1)) ** 0.5 * 2.5, dtype=ce.dt)
        with torch.no_grad():
            xr = xr[Vpot_shaped(ce, xr, phi) <= c_amb]
        xh = torch.cat([xc, xr], 0)
        hs = combined_h(ce, xh, psi, phi, create_graph=True)
        L_h = torch.logsumexp(30.0 * hs, dim=0) / 30.0
        L_floor = (Fn.relu(hs + 2e-2) ** 2).mean()
        loss = 60.0 * L_h + 600.0 * L_floor
        opt.zero_grad(); loss.backward(); opt.step()

    if best["state"] is not None:
        phi.load_state_dict(best["state"])
        print(f"\nrestored step {best['step']} (best valid train coverage {100*best['cov']:.1f}%)")

    c_final = max_valid_c(ce, psi, phi, 1.30)
    cov_final = np.mean([coverage_at(ce, phi, x, st, c_final) for x, st in zip(ev_x, ev_st)])
    print(f"\n[psi+phi combined] adversarial c={c_final:.4f}  mean coverage {cov_final:.1f}%")
    print(f"[psi-only baseline]  adversarial c={c0_adv:.4f}  mean coverage {cov0:.1f}%")
    print(f"\nSIGNAL: {'POSITIVE, worth building sound bounds' if cov_final > cov0 + 2 else 'FLAT/NEGATIVE, not worth the investment'}")
    print(f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    run()
