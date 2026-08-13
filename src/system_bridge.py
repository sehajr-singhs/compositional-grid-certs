"""Bridge to the cnl-work physics, so this project certifies the SAME plant.

We do not re-derive the swing model. We import Cui and Zhang's lossy Kron-reduced
NE39 constants and the closed-loop equilibrium straight out of ../cnl-work, and
build only the things the compositional certificate needs on top of them:

  - the equilibrium angle differences Delta*_ij = delta_i* - delta_j*,
  - the linearized angle-coupling stiffness B_ij = F_ij cos(Delta*_ij)
    - G_ij sin(Delta*_ij), the derivative of the (sin + lossy cos) coupling in
    the relative angle at the operating point,
  - the local droop damping d_i = linear_coff_i that the closed loop supplies.

Everything here is deterministic and analytic. No sampling, no training.
"""
import os
import numpy as np

# --- locate cnl-work and reuse its loaders verbatim -------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_CNL = os.path.abspath(os.path.join(_HERE, "..", "..", "cnl-work", "src"))
if _CNL not in os.sys.path:
    os.sys.path.insert(0, _CNL)

from data import load_system  # noqa: E402  (cnl-work/src/data.py)

_EQ_PATH = os.path.abspath(
    os.path.join(_HERE, "..", "..", "cnl-work", "results", "equilibrium.npy"))


def load_bridge():
    """Return the shared system dict augmented with linearization constants."""
    s = load_system()
    n = s["n"]
    xstar = np.load(_EQ_PATH).ravel()          # (2n,) = [delta*, omega*]
    delta_star = xstar[:n]
    omega_star = xstar[n:]

    F = s["F"]; G = s["G"]                       # (n,n) sin- and cos-term coeffs
    # equilibrium angle differences
    Dstar = delta_star[:, None] - delta_star[None, :]      # Delta*_ij
    # linearized angle-coupling stiffness:
    #   d/dphi_j [ F_ij sin(Delta_ij) + G_ij cos(Delta_ij) ] at equilibrium,
    #   with Delta_ij = (delta_i+phi_i) - (delta_j+phi_j); wrt (phi_i - phi_j)
    #   this is F_ij cos(Delta*_ij) - G_ij sin(Delta*_ij).
    B = F * np.cos(Dstar) - G * np.sin(Dstar)
    np.fill_diagonal(B, 0.0)                     # self term handled separately

    s.update(dict(
        xstar=xstar, delta_star=delta_star, omega_star=omega_star,
        Dstar=Dstar, B=B,
        d=s["linear_coff"].copy(),              # local droop damping d_i
    ))
    return s


if __name__ == "__main__":
    s = load_bridge()
    n = s["n"]
    B = s["B"]
    print("n =", n)
    print("droop damping d_i:", np.round(s["d"], 3))
    print("self stiffness a_i = sum_j B_ij:", np.round(B.sum(axis=1), 3))
    print("|B| offdiag: max %.3f  mean %.3f" % (np.abs(B).max(), np.abs(B[B != 0]).mean()))
    # sanity: linearized self stiffness should be positive (restoring) at a stable eq
    a = B.sum(axis=1)
    print("all self-stiffness a_i > 0 :", bool((a > 0).all()))
