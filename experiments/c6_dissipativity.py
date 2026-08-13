"""c6: does DISSIPATIVITY composition certify the lossy 10-D grid where SMALL-GAIN
(c1) failed? The decisive, neural-net-free test of the port-Hamiltonian /
dissipativity direction.

Setup. c1 built a compositional certificate with worst-case |B_ij| gains (small-gain)
and it went positive past 4-D: it treats the structural power lines as adversarial
noise. c3 fixed the numbers but with a CENTRALIZED potential (the full matrix L_sym
couples every node), which is not a decentralized/compositional object. The open
question the dissipativity direction rests on: is a DECENTRALIZED, per-node storage
certificate, composed through the real signed interconnection, enough?

Decentralized storage (dissipativity composition in Lyapunov form): give each
generator its own local storage
    V_i = 1/2 M_i omega_i^2 + 1/2 k_i phi_i^2 + eps M_i phi_i omega_i
so V = sum_i V_i = 1/2 omega^T M omega + 1/2 phi^T K omega-cross + ..., with K =
diag(k_i) DIAGONAL (each subsystem owns its stiffness; no shared potential). Along
the true lossy linearized dynamics (phi_dot = Omega omega, M omega_dot = -D omega
- L phi, L = L_sym + L_skew the signed grounded stiffness),

    V_dot = z^T W z,  z = [phi; omega],
    W = [[ -eps L_sym          , 1/2(Omega K - eps D - L^T) ],
         [ 1/2(Omega K - eps D - L^T)^T ,  eps Omega M - D          ]].

The certificate holds (V_dot < 0) iff W < 0 with V > 0 (needs K_i > eps^2 M_i). W is
affine in K, so lambda_max(W) is CONVEX in (K), and "exists diagonal K, eps making
W < 0" is a convex feasibility problem, solved here per eps by minimizing
lambda_max(W) over K (no SDP solver needed; convexity makes any minimum global).

Crucially W uses the SIGNED interconnection L (with its symmetric-cancellation
structure), not worst-case |B_ij|. That is the whole difference between dissipativity
and small-gain. If decentralized W < 0 is feasible where small-gain's spectral
abscissa was positive, the dissipativity direction has a foundation. If it fails, the
lossy coupling genuinely needs a shared potential and pure per-node composition does
not close, an equally important (and honest) finding.

We report, per dimension: small-gain abscissa (c1), decentralized-dissipativity
feasibility (c6), and centralized structured margin (c3), side by side.
"""
import os, sys, json
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigvalsh

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from system_bridge import load_bridge
from structured_cert import subset_linearization, structured_certificate
from compositional import comparison_matrix, certify_subset


def W_matrix(lin, K, eps):
    """Assemble the decentralized-storage V_dot matrix W for diagonal K, scalar eps."""
    k = lin["k"]; Ma = lin["Ma"]; Da = lin["Da"]; L = lin["L"]; Ls = lin["Ls"]
    Om = lin["Om"] if "Om" in lin else OMEGA
    Wff = -eps * Ls
    Wfw = 0.5 * (Om * np.diag(K) - eps * Da - L.T)
    Www = eps * Om * Ma - Da
    return np.block([[Wff, Wfw], [Wfw.T, Www]])


def dissipativity_feasible(s, active, n_eps=24):
    """Convex search: exists diagonal K>0, eps in (0, eps_cap) with W<0 and V>0?
    Returns best (most negative) achievable lambda_max(W) and the eps that gives it."""
    lin = subset_linearization(s, active)
    lin["Om"] = s["omega_scale"]
    k = lin["k"]; Om = s["omega_scale"]; Mvec = np.diag(lin["Ma"]); Dvec = np.diag(lin["Da"])
    ls_min = float(eigvalsh(lin["Ls"])[0])
    eps_cap = float(np.min(Dvec / (Om * Mvec)))          # V_dot omega-block needs eps<this
    best = dict(w_max=1e9, eps=None)
    for eps in np.linspace(0.02 * eps_cap, 0.98 * eps_cap, n_eps):
        # positivity of V (P=[[K,eps M],[eps M,M]]>0) needs K_i > eps^2 M_i; add margin
        Kfloor = eps ** 2 * Mvec * 1.001 + 1e-6

        def obj(logk):
            K = Kfloor + np.exp(logk)                     # K_i > Kfloor, unconstrained param
            return float(eigvalsh(W_matrix(lin, K, eps))[-1])

        x0 = np.log(np.maximum(Dvec / Om, 1e-3))          # natural start K ~ D/Om
        res = minimize(obj, x0, method="Nelder-Mead",
                       options=dict(maxiter=4000, xatol=1e-4, fatol=1e-6))
        wmax = float(res.fun)
        if wmax < best["w_max"]:
            best = dict(w_max=round(wmax, 5), eps=round(float(eps), 5))
    return dict(active=[int(i) for i in lin["idx"]], slice_dim=2 * k,
                Ls_pd=bool(ls_min > 0), eps_cap=round(eps_cap, 4),
                feasible=bool(best["w_max"] < 0), **best)


def run():
    s = load_bridge(); n = s["n"]
    S_sg, _ = comparison_matrix(s)                       # c1 small-gain

    rungs = [[4], [4, 8], [0, 4, 8], [0, 4, 6, 8], [0, 3, 4, 6, 8],
             [0, 3, 4, 5, 6, 8], [0, 1, 3, 4, 5, 6, 8], [0, 1, 2, 3, 4, 5, 6, 8],
             [0, 1, 2, 3, 4, 5, 6, 7, 8], list(range(n))]

    rows = []
    for active in rungs:
        sg = certify_subset(S_sg, active)                # c1
        cen = structured_certificate(s, active)          # c3 centralized
        dis = dissipativity_feasible(s, active)          # c6 decentralized
        rows.append(dict(
            slice_dim=dis["slice_dim"], n_active=len(active),
            smallgain_abscissa=sg["spectral_abscissa"], smallgain_ok=sg["certified"],
            centralized_Wmax=(cen["cert"]["W_max_eig"] if cen["certified"] else None),
            centralized_ok=cen["certified"],
            dissip_decentralized_Wmax=dis["w_max"], dissip_ok=dis["feasible"],
            dissip_eps=dis["eps"],
        ))

    out = dict(
        title="c6 small-gain vs decentralized dissipativity vs centralized, on the lossy plant",
        question="does per-node dissipativity composition certify where small-gain failed?",
        rows=rows,
    )
    outpath = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "c6_dissipativity.json"))
    with open(outpath, "w") as f:
        json.dump(out, f, indent=2)

    print("small-gain (c1) vs decentralized dissipativity (c6) vs centralized (c3)\n")
    print(f"{'dim':>4} {'sg_absc':>9} {'sg?':>4} {'dis_Wmax':>10} {'dis?':>5} "
          f"{'cen_Wmax':>10} {'cen?':>5}")
    for r in rows:
        cw = r["centralized_Wmax"]
        print(f"{r['slice_dim']:>4} {r['smallgain_abscissa']:>9.3f} "
              f"{str(r['smallgain_ok']):>4} {r['dissip_decentralized_Wmax']:>10.4f} "
              f"{str(r['dissip_ok']):>5} {('%.4f'%cw) if cw is not None else 'n/a':>10} "
              f"{str(r['centralized_ok']):>5}")
    print(f"\nwrote {outpath}")


if __name__ == "__main__":
    run()
