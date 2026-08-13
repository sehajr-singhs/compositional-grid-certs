"""Combined transient-energy + cross-term Lyapunov for the LOSSY grid, with the
omega dimension eliminated analytically.

The pure transient energy V_E = 1/2 omega^T M omega + (1/Omega) U_pot(delta) is not a
valid Lyapunov function for the lossy system: max_omega V_dot = O(phi^2) > 0
arbitrarily close to equilibrium, because the lossy term -omega^T L(delta) with
L = O(phi) beats the (absent) angle damping. Add the c3 cross term:

    V = 1/2 omega^T M omega + (1/Omega) U_pot(delta) + eps (delta-delta*)^T M omega

which injects angle damping. V_dot along the true lossy dynamics is quadratic in
omega, so the worst omega is closed-form and the certification collapses from 2k
(delta, omega) dimensions to k (delta only):

    V_dot(delta, omega) = omega^T Q omega + b(delta)^T omega + c0(delta)
    Q_ii   = eps*Omega*M_i - coff_i            (< 0 for small eps: concave in omega)
    b_i    = -( L_i(delta) + eps*coff_i*(delta_i-delta*_i) )
    c0     = eps * sum_i (delta_i-delta*_i)(Pm_i - Fsin_i(delta) - Gcos_i(delta))
    L_i    = sum_j G_ij (cos delta_ij - cos delta*_ij)          (lossy residual)

    h(delta) := max_omega V_dot = 1/4 sum_i b_i^2/(coff_i - eps*Omega*M_i) + c0(delta)

The certified region of attraction is the largest energy sublevel set on which
h(delta) < 0. Certifying h(delta) < 0 over a 5-D angle box is tractable where a
monolithic 10-D branch-and-bound is not: this is the structural win that makes an
operator-grade region provable at 10-D. All sums over the active (slice) generators.
"""
import numpy as np


def energy_consts(s):
    n = s["n"]; F = s["F"]; G = s["G"]
    dstar = s["delta_star"]; Dstar = dstar[:, None] - dstar[None, :]
    P_net = np.sum(F * np.sin(Dstar), axis=1)          # P_net_i = sum_j F_ij sin(d*_ij)
    Ustar = -0.5 * np.sum(F * np.cos(Dstar))
    GcosStar = np.sum(G * np.cos(Dstar), axis=1)       # sum_j G_ij cos(d*_ij)
    return dict(n=n, F=F, G=G, M=s["M"], Om=s["omega_scale"], coff=s["linear_coff"],
                Pm=s["Pm"], dstar=dstar, Dstar=Dstar, P_net=P_net, Ustar=Ustar,
                GcosStar=GcosStar)


def h_of_delta(ec, active, eps, delta):
    """h(delta) = max_omega V_dot for one full angle vector delta (numpy)."""
    n = ec["n"]; F = ec["F"]; G = ec["G"]; M = ec["M"]; Om = ec["Om"]; coff = ec["coff"]
    Pm = ec["Pm"]; dstar = ec["dstar"]; Dstar = ec["Dstar"]
    idx = sorted(active)
    dij = delta[:, None] - delta[None, :]
    Fsin = np.sum(F * np.sin(dij), axis=1)
    # effective cos coupling matches the dynamics: sum_j G_ij cos(dij) - G_ii
    Gcos_eff = np.sum(G * np.cos(dij), axis=1) - np.diag(G)
    L = np.sum(G * (np.cos(dij) - np.cos(Dstar)), axis=1)       # lossy residual (G_ii cancels)
    Delta = delta - dstar
    b = -(L[idx] + eps * coff[idx] * Delta[idx])
    q = coff[idx] - eps * Om * M[idx]                           # = -Q_ii > 0
    quad_max = 0.25 * np.sum(b ** 2 / q)                        # 1/4 b^T (-Q)^-1 b > 0
    c0 = eps * np.sum(Delta[idx] * (Pm[idx] - Fsin[idx] - Gcos_eff[idx]))
    return quad_max + c0, q.min()


def V_combined(ec, active, eps, delta, omega):
    """The Lyapunov value (used for sublevel-set extent). Full delta, omega."""
    n = ec["n"]; F = ec["F"]; M = ec["M"]; Om = ec["Om"]
    dstar = ec["dstar"]; P_net = ec["P_net"]; Ustar = ec["Ustar"]
    dij = delta[:, None] - delta[None, :]
    U = -0.5 * np.sum(F * np.cos(dij))
    Delta = delta - dstar
    pot = (U - Ustar) - np.sum(P_net * Delta)
    return 0.5 * np.sum(M * omega ** 2) + pot / Om + eps * np.sum(Delta * (M * omega))
