"""Localized neural residual for the per-node storage functions, with the c6
decentralized-dissipativity coupling condition enforced as a HARD constraint.

Why a residual at all. c7 measured it: the pure-physics certificate (transient
energy + c3 cross term) captures only ~22% of the true ROA on the 10-generator
lossy grid. The reason is structural, not numerical. The coupling term splits as

    F_ij sin(delta_ij)   <- a gradient, exact potential U = -1/2 sum F_ij cos(delta_ij)
    G_ij cos(delta_ij)   <- NOT a gradient, no potential exists

so the lossy conductance leaves a residual L_i(delta) = sum_j G_ij (cos delta_ij
- cos delta*_ij) sitting in the linear-in-omega coefficient of V_dot. With
V_dot = omega^T Q omega + b^T omega + c0 and

    b_i = -( L_i(delta) + eps coff_i Delta_i ),   h(delta) = max_omega V_dot
                                                           = 1/4 sum b_i^2/q_i + c0

that residual enters SQUARED and positive. It is exactly what pushes h up, caps
the critical energy, and leaves 78% of the safe region uncertified.

What the net does. Add a residual storage term Phi(x) to V. Since x_dot = Omega
omega (relative angles), Phi contributes Omega * dPhi/dx_i to b_i and nothing
else: V_dot stays QUADRATIC in omega, so the closed-form omega elimination that
makes 10-D tractable survives intact. The net's job is then completely explicit:

    b_i = -( L_i + eps coff_i Delta_i ) + Omega dPhi/dx_i

find the best integrable approximation to the non-integrable lossy residual, so
that b shrinks and h drops toward c0 < 0. This is the missing potential, learned.
No exact one exists (that is the whole difficulty of lossy transient stability);
a neural approximant is the right object.

Structure, matching c6's decentralized composition:

  * Phi = sum_i Phi_i, one term per generator, and Phi_i sees only node i's PORT
    variables: its own relative angle and the angle differences to its strongest
    electrical neighbours. No shared potential, no global feature vector.
  * Phi_i(u) = ||u||^2 g_i(u) with g_i a shallow MLP. The ||u||^2 prefactor makes
    Phi_i(0) = 0 AND grad Phi_i(0) = 0 BY CONSTRUCTION, not by a penalty: the
    equilibrium stays a critical point of V, and the physics backbone alone still
    fixes the local behaviour. Hessian at the equilibrium is then closed form,
    Hess Phi = 2 sum_i g_i(0) C_i^T C_i, which is what the LMI constraint acts on.
  * Everything is a function of ANGLE DIFFERENCES only, so the residual is
    invariant to the rotational symmetry that killed the 20-D case in c6.

Hard constraint. The net perturbs the certificate metric P by its Hessian at the
equilibrium. Feasibility of the c6/c3 coupling condition (P > 0 and W = A^T P +
P A < 0) must not be traded away for coverage, so it is enforced by PROJECTION,
not by a loss term: Phi is scaled by gamma, W and P are affine in gamma, their
feasible set is therefore an interval [0, gamma*] containing 0, and gamma* is
found by bisection after every optimizer step. gamma = 0 recovers c7 exactly, so
a feasible point always exists and the constraint can never be violated.
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import eigvalsh


def port_maps(s, active, ref=0, n_nbr=3):
    """Linear port map C (k, m, k): u_i = C_i x, x the relative-angle deviations
    of the active generators. Features for node i are its own relative angle plus
    the deviations of the angle differences to its n_nbr strongest neighbours
    (by |B_ij|), so every feature is an angle difference and the whole residual
    is rotation invariant. A neighbour that is the grounded reference contributes
    x_ref = 0 identically."""
    B = np.abs(s["B"]).copy()
    np.fill_diagonal(B, 0.0)
    idx = sorted(active)
    pos = {g: p for p, g in enumerate(idx)}
    k = len(idx)
    m = 1 + n_nbr
    C = np.zeros((k, m, k))
    nbrs = []
    for p, i in enumerate(idx):
        C[p, 0, p] = 1.0                                   # own relative angle
        order = np.argsort(-B[i])
        picked = [int(j) for j in order if j != i][:n_nbr]
        nbrs.append(picked)
        for a, j in enumerate(picked, start=1):
            C[p, a, p] += 1.0                              # x_i - x_j
            if j != ref and j in pos:
                C[p, a, pos[j]] -= 1.0
    return C, idx, nbrs


class LocalResidual(nn.Module):
    """Phi(x) = sum_i ||C_i x||^2 g_i(C_i x), per-node shallow MLPs, scaled by the
    projection factor gamma."""

    def __init__(self, C, hidden=32, out_scale=1e-2, seed=0):
        super().__init__()
        k, m, _ = C.shape
        self.k, self.m, self.H = k, m, hidden
        self.register_buffer("C", torch.tensor(C, dtype=torch.float64))
        self.register_buffer("gamma", torch.tensor(1.0, dtype=torch.float64))
        g = torch.Generator().manual_seed(seed)

        def par(*shape, scale):
            return nn.Parameter(torch.randn(*shape, generator=g, dtype=torch.float64) * scale)

        self.W1 = par(k, m, hidden, scale=1.0 / np.sqrt(m))
        self.b1 = nn.Parameter(torch.zeros(k, hidden, dtype=torch.float64))
        self.W2 = par(k, hidden, hidden, scale=1.0 / np.sqrt(hidden))
        self.b2 = nn.Parameter(torch.zeros(k, hidden, dtype=torch.float64))
        self.W3 = par(k, hidden, 1, scale=out_scale / np.sqrt(hidden))
        self.b3 = nn.Parameter(torch.zeros(k, 1, dtype=torch.float64))

    def _g(self, u):
        """u: (B, k, m) -> (B, k). Per-node MLPs evaluated in one batched einsum."""
        h = torch.tanh(torch.einsum("bkm,kmh->bkh", u, self.W1) + self.b1)
        h = torch.tanh(torch.einsum("bkh,khj->bkj", h, self.W2) + self.b2)
        return (torch.einsum("bkh,kho->bko", h, self.W3) + self.b3).squeeze(-1)

    def ports(self, x):
        return torch.einsum("bk,jak->bja", x, self.C)

    def forward(self, x):
        """x: (B, k) relative-angle deviations -> Phi: (B,)"""
        u = self.ports(x)
        return self.gamma * ((u ** 2).sum(-1) * self._g(u)).sum(-1)

    def hess0(self, scaled=True):
        """Hessian of Phi at the equilibrium, closed form: 2 sum_i g_i(0) C_i^T C_i.
        Differentiable, so the LMI margin doubles as a soft loss. `scaled=False`
        returns the UNSCALED (gamma=1) Hessian: the soft penalty must see the raw
        net, otherwise the projection hides the violation it is meant to fix."""
        u0 = torch.zeros(1, self.k, self.m, dtype=self.C.dtype)
        g0 = self._g(u0)[0]                                   # (k,)
        H = 2.0 * torch.einsum("j,jak,jal->kl", g0, self.C, self.C)
        return self.gamma * H if scaled else H

    def sparsity_ok(self, adj, tol=1e-12):
        """The Hessian must only couple nodes that share a physical port. This is
        the decentralization check: if it fails, the residual is not local."""
        H = self.hess0().detach().numpy()
        return bool(np.all(np.abs(H[~adj]) <= tol))


def port_adjacency(C, tol=1e-12):
    """Boolean (k,k): which node pairs the port maps can couple in the Hessian."""
    k = C.shape[0]
    adj = np.zeros((k, k), bool)
    for j in range(k):
        sup = np.any(np.abs(C[j]) > tol, axis=0)
        adj |= np.outer(sup, sup)
    return adj


class CouplingLMI:
    """The c6/c3 decentralized coupling condition, as a hard feasibility test on
    the neural Hessian.

        P = [[ Ls/Omega + H_Phi , eps M ],
             [ eps M            , M     ]],      W = A^T P + P A

    Feasible when lambda_min(P) and lambda_max(W) keep at least `retain` of the
    margins the pure-physics certificate (H_Phi = 0, i.e. c7) achieves. Both
    lambda_min(P) and -lambda_max(W) are concave in the scaling gamma, so the
    feasible gamma set is an interval [0, gamma*] and bisection is exact."""

    def __init__(self, lin, Om, eps, retain=0.5):
        self.A = lin["A"]; self.Ma = lin["Ma"]; self.Ls = lin["Ls"]
        self.Om = Om; self.eps = eps; self.retain = retain
        k = lin["k"]; self.k = k
        p0, w0 = self._eig(np.zeros((k, k)))
        self.P_min_base, self.W_max_base = p0, w0
        if not (p0 > 0 and w0 < 0):
            raise RuntimeError(f"physics baseline LMI infeasible: P_min={p0}, W_max={w0}")
        self.p_floor = retain * p0                            # > 0
        self.w_ceil = retain * w0                             # < 0

    def _PW(self, H):
        P = np.block([[self.Ls / self.Om + H, self.eps * self.Ma],
                      [self.eps * self.Ma, self.Ma]])
        W = self.A.T @ P + P @ self.A
        return P, 0.5 * (W + W.T)

    def _eig(self, H):
        P, W = self._PW(H)
        return float(eigvalsh(P)[0]), float(eigvalsh(W)[-1])

    def margins(self, H):
        p, w = self._eig(H)
        return dict(P_min_eig=p, W_max_eig=w,
                    feasible=bool(p >= self.p_floor and w <= self.w_ceil),
                    P_retained=p / self.P_min_base, W_retained=w / self.W_max_base)

    def max_gamma(self, H_unit, iters=50):
        """Largest gamma in [0,1] with gamma*H_unit feasible."""
        if self.margins(H_unit)["feasible"]:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if self.margins(mid * H_unit)["feasible"]:
                lo = mid
            else:
                hi = mid
        return lo


def project(res, lmi):
    """Hard projection onto the LMI-feasible set: rescale gamma so the coupling
    condition holds. Returns the applied gamma. Called after every step."""
    with torch.no_grad():
        res.gamma.fill_(1.0)
        H_unit = res.hess0().numpy()
        g = lmi.max_gamma(H_unit)
        res.gamma.fill_(g)
    return g
