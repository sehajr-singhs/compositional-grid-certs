"""c15b EXPLORATORY (adversarial search, NOT sound BaB): joint (Psi, Phi) training.

c15 froze Psi at c11's fixed point and only trained Phi on top -- a fair first test,
but it locks Psi into a shape that was optimized for a DIFFERENT objective (minimize
h with no Phi in the picture) and never lets it move to accommodate whatever Phi
wants to do to V_pot's shape. This lets both co-adapt: Psi warm-started from c11
(so we never do worse than the known-good point), Phi from near-zero, both trainable,
one combined loss.

Still exploratory / adversarial-search only, for the same reason as c15: sound
interval bounds for Phi's gradient are a real implementation investment (mirroring
vector_cross.py's tanh propagation, extended through the ||u||^2 prefactor and a
2-hidden-layer net) and are only worth building if there is a real signal here.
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
from structured_cert import structured_certificate, subset_linearization  # noqa: E402
from neural_residual import port_maps, LocalResidual           # noqa: E402
from vector_cross import PsiField                              # noqa: E402
from cert9 import Cert9                                        # noqa: E402
from c8_neural_residual import build_data, pick_train_pairs, EVAL_PAIRS, ACTIVE, REF  # noqa: E402
from c15_phi_psi_exploratory import (combined_h, Vpot_shaped, adversarial_h_max,  # noqa: E402
                                     max_valid_c, coverage_at, hard_points)

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))


def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    lin = subset_linearization(s, ACTIVE)
    ce = Cert9(ec, ACTIVE)
    C, idx, nbrs = port_maps(s, ACTIVE, ref=REF, n_nbr=3)

    psi = PsiField(C, eps, hidden=24, scale0=0.0, seed=0)
    psi.load_state_dict(torch.load(os.path.join(RES, "c11_margin_floor_floor_80_psi.pt")))
    phi = LocalResidual(C, hidden=32, out_scale=1e-3, seed=2)

    train_pairs = pick_train_pairs(s)
    ev_x, ev_st, tr_x, tr_st = build_data(s, ec, train_pairs)

    # LMI baseline + soft constraint (same c9/c11 metric; Phi never enters Q, so this
    # is exactly c9's lmi_fn, just re-derived here to avoid importing its closure)
    Ls = torch.tensor(lin["Ls"], dtype=ce.dt); Ma = torch.tensor(lin["Ma"], dtype=ce.dt)
    Amat = torch.tensor(lin["A"], dtype=ce.dt); Om = s["omega_scale"]
    P0 = torch.cat([torch.cat([Ls / Om, eps * Ma], 1), torch.cat([eps * Ma, Ma], 1)], 0)
    W0 = Amat.T @ P0 + P0 @ Amat
    p_base = float(torch.linalg.eigvalsh(P0)[0])
    w_base = float(torch.linalg.eigvalsh(0.5 * (W0 + W0.T))[-1])

    def lmi_terms():
        J = psi.jac0()
        P = torch.cat([torch.cat([Ls / Om, J.T @ Ma], 1), torch.cat([Ma @ J, Ma], 1)], 0)
        W = Amat.T @ P + P @ Amat; W = 0.5 * (W + W.T)
        return torch.linalg.eigvalsh(P)[0], torch.linalg.eigvalsh(W)[-1]

    def lmi_loss():
        pmin, wmax = lmi_terms()
        return Fn.relu(0.8 * p_base - pmin) + Fn.relu(wmax - 0.8 * w_base)

    print("=== c15b EXPLORATORY: JOINT (Psi warm-started from c11, Phi from near-0) ===")
    print("adversarial search only -- NOT sound BaB. Go/no-go signal, not a coverage claim.\n")

    with torch.no_grad():
        phi.W3.zero_(); phi.b3.zero_()
    c0_adv = max_valid_c(ce, psi, phi, 1.30)
    cov0 = np.mean([coverage_at(ce, phi, x, st, c0_adv) for x, st in zip(ev_x, ev_st)])
    print(f"[start point, phi=0] adversarial c={c0_adv:.4f} mean coverage {cov0:.1f}% "
          f"(== c11's own 16.9% adversarial number, small numerical differences expected)")

    phi = LocalResidual(C, hidden=32, out_scale=1e-3, seed=2)
    opt = torch.optim.Adam(list(psi.parameters()) + list(phi.parameters()), lr=1.5e-3)
    rng = np.random.default_rng(0)
    X = torch.tensor(np.concatenate(tr_x), dtype=ce.dt)
    S = torch.tensor(np.concatenate(tr_st).astype(bool))
    Xs, Xu = X[S], X[~S]
    c_amb = float(c0_adv)
    best = dict(cov=-1.0, step=-1, state=None, c=c_amb)
    steps = 800
    for it in range(steps):
        if it % 25 == 0:
            w = adversarial_h_max(ce, psi, phi, c_amb, n_start=512, steps=25, seed=it)
            if w < 0:
                c_amb *= 1.10
            else:
                c_amb *= 0.90
            with torch.no_grad():
                c_cal = float(Vpot_shaped(ce, Xu, phi).min())
            c_eff = min(c_amb, c_cal)
            with torch.no_grad():
                tc = float((Vpot_shaped(ce, Xs, phi) <= c_eff).double().mean())
            pmin, wmax = lmi_terms()
            if w < 0 and tc > best["cov"]:
                best = dict(cov=tc, step=it, c=c_eff,
                           state_psi={n: p.detach().clone() for n, p in psi.state_dict().items()},
                           state_phi={n: p.detach().clone() for n, p in phi.state_dict().items()})
            print(f"    step {it:3d} c_amb={c_amb:.4f} worst_h={w:+.5f} train_cov={tc:.3f} "
                  f"best={best['cov']:.3f}  P={100*float(pmin)/p_base:.0f}% W={100*float(wmax)/w_base:.0f}%",
                  flush=True)
        xc = hard_points(ce, psi, phi, c_amb, rng, n=256, steps=6)
        dd = rng.standard_normal((384, len(ACTIVE))); dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        xr = torch.tensor(dd * rng.uniform(0.02, 1.0, (384, 1)) ** 0.5 * 2.5, dtype=ce.dt)
        with torch.no_grad():
            xr = xr[Vpot_shaped(ce, xr, phi) <= c_amb]
        xh = torch.cat([xc, xr], 0)
        hs = combined_h(ce, xh, psi, phi, create_graph=True)
        L_h = torch.logsumexp(30.0 * hs, dim=0) / 30.0
        L_floor = (Fn.relu(hs + 2e-2) ** 2).mean()
        loss = 60.0 * L_h + 600.0 * L_floor + 15.0 * lmi_loss()
        opt.zero_grad(); loss.backward(); opt.step()

    if best["state_psi"] is not None:
        psi.load_state_dict(best["state_psi"]); phi.load_state_dict(best["state_phi"])
        print(f"\nrestored step {best['step']} (best valid train coverage {100*best['cov']:.1f}%)")
    else:
        print("\nNO valid checkpoint ever found -- training never beat the h<0 constraint.")

    c_final = max_valid_c(ce, psi, phi, 1.30)
    cov_final = np.mean([coverage_at(ce, phi, x, st, c_final) for x, st in zip(ev_x, ev_st)])
    pmin, wmax = lmi_terms()
    print(f"\n[psi+phi JOINT] adversarial c={c_final:.4f}  mean coverage {cov_final:.1f}%  "
          f"LMI P={100*float(pmin)/p_base:.0f}% W={100*float(wmax)/w_base:.0f}%")
    print(f"[start point]     adversarial c={c0_adv:.4f}  mean coverage {cov0:.1f}%")
    print(f"reference: c11 BaB-proved 24.8% (its own adversarial number was 16.9%)")
    print(f"\nSIGNAL: {'POSITIVE, worth building sound bounds' if cov_final > cov0 + 3 else 'FLAT/NEGATIVE'}")
    print(f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    run()
