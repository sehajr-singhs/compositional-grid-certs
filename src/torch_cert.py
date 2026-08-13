"""Differentiable (torch) version of the c5/c7 energy certificate, extended with
the neural residual, in RELATIVE coordinates.

State is x = the relative-angle deviations of the ACTIVE generators, i.e. the
reference machine is grounded and the rotational zero mode that killed the 20-D
case in c6 is quotiented out by construction. The full angle vector is rebuilt as
delta = delta* with delta[active] += x.

The certificate objects, identical in form to c7 except for the residual:

    V_pot,theta(x) = V_pot(delta(x)) + Phi(x)
    h_theta(x)     = max_omega V_dot = 1/4 sum_i b_i^2/q_i + c0,
                     b_i = -( L_i + eps coff_i Delta_i ) + Omega dPhi/dx_i

so V_dot stays quadratic in omega and the omega dimension is still eliminated in
closed form: the neural term rides entirely in b. Setting the residual to None
reproduces the c7 pure-physics certificate bit for bit, which is how the control
arm of the experiment is run through the exact same code path.
"""
import numpy as np
import torch


class TorchEnergy:
    def __init__(self, ec, active, eps, dtype=torch.float64):
        self.dt = dtype
        self.act = sorted(active)
        self.n = ec["n"]
        self.eps = float(eps)
        t = lambda a: torch.tensor(np.asarray(a), dtype=dtype)
        self.F = t(ec["F"]); self.G = t(ec["G"]); self.M = t(ec["M"])
        self.coff = t(ec["coff"]); self.Pm = t(ec["Pm"])
        self.dstar = t(ec["dstar"]); self.Dstar = t(ec["Dstar"])
        self.P_net = t(ec["P_net"]); self.Om = float(ec["Om"])
        self.Gdiag = torch.diag(self.G)
        self.cosDstar = torch.cos(self.Dstar)
        self.Ustar = float(ec["Ustar"])
        self.aidx = torch.tensor(self.act, dtype=torch.long)
        self.q = self.coff[self.aidx] - self.eps * self.Om * self.M[self.aidx]
        if not bool((self.q > 0).all()):
            raise ValueError("eps too large: V_dot lost concavity in omega")

    # --- coordinates ------------------------------------------------------
    def delta_of_x(self, x):
        """x: (B,k) relative deviations -> full angle vector (B,n)."""
        d = self.dstar.expand(x.shape[0], self.n).clone()
        d[:, self.aidx] = d[:, self.aidx] + x
        return d

    # --- physics pieces ---------------------------------------------------
    def _pairs(self, d):
        dij = d[:, :, None] - d[:, None, :]
        return torch.sin(dij), torch.cos(dij)

    def Vpot_phys(self, d):
        _, cosd = self._pairs(d)
        U = -0.5 * (self.F * cosd).sum(dim=(1, 2))
        Delta = d - self.dstar
        return ((U - self.Ustar) - (self.P_net * Delta).sum(1)) / self.Om

    def b_c0_phys(self, d):
        """Linear-in-omega coefficient b (B,k) and constant c0 (B,) of V_dot."""
        sind, cosd = self._pairs(d)
        Fsin = torch.einsum("ij,bij->bi", self.F, sind)
        Gcos_eff = torch.einsum("ij,bij->bi", self.G, cosd) - self.Gdiag
        L = torch.einsum("ij,bij->bi", self.G, cosd - self.cosDstar)
        Delta = d - self.dstar
        a = self.aidx
        b = -(L[:, a] + self.eps * self.coff[a] * Delta[:, a])
        c0 = self.eps * (Delta[:, a] * (self.Pm[a] - Fsin[:, a] - Gcos_eff[:, a])).sum(1)
        return b, c0

    # --- certificate with residual ---------------------------------------
    def Vpot(self, x, res=None):
        v = self.Vpot_phys(self.delta_of_x(x))
        return v if res is None else v + res(x)

    def h(self, x, res=None, create_graph=False):
        """h_theta(x) = max_omega V_dot. Gradient of Phi enters b directly.
        The physics part is left in the graph so that an x that requires grad (the
        adversarial V_dot search) differentiates through it too; for plain data
        tensors nothing extra is built."""
        b, c0 = self.b_c0_phys(self.delta_of_x(x))
        if res is not None:
            xl = x if (x.requires_grad and create_graph) else x.detach().requires_grad_(True)
            Phi = res(xl)
            gPhi, = torch.autograd.grad(Phi.sum(), xl, create_graph=create_graph)
            b = b + self.Om * gPhi
        return 0.25 * (b ** 2 / self.q).sum(1) + c0

    def V_and_h(self, x, res=None, create_graph=False):
        return self.Vpot(x, res), self.h(x, res, create_graph)


def critical_energy(te, res=None, n_dirs=4000, smax=3.5, ns=300, seed=0, chunk=4000,
                    return_points=False):
    """Certified critical energy, same rule as c7 but on (V_pot,theta, h_theta):
    along each ray out of the equilibrium take the first ridge of V_pot,theta (the
    PEBS potential barrier, which keeps the sublevel component bounded) and the
    energy at the first h_theta >= 0 crossing (which keeps V_dot < 0), and take the
    min over both and over all directions. No Monte-Carlo data is used here: this
    is the certificate's own threshold."""
    k = len(te.act)
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((n_dirs, k))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    D = torch.tensor(dirs, dtype=te.dt)
    svals = np.linspace(0.0, smax, ns)

    barrier = torch.full((n_dirs,), -1e9, dtype=te.dt)
    hcross = torch.full((n_dirs,), float("inf"), dtype=te.dt)
    prevV = torch.zeros(n_dirs, dtype=te.dt)
    rising = torch.ones(n_dirs, dtype=torch.bool)

    for si in svals[1:]:
        Vp = torch.empty(n_dirs, dtype=te.dt)
        hh = torch.empty(n_dirs, dtype=te.dt)
        for a in range(0, n_dirs, chunk):
            xb = (si * D[a:a + chunk]).clone()
            with torch.no_grad():
                Vp[a:a + chunk] = te.Vpot(xb, res)
            hh[a:a + chunk] = te.h(xb, res, create_graph=False).detach()
        now_falling = (Vp < prevV) & rising
        barrier = torch.where(now_falling, prevV, barrier)
        rising = rising & (~now_falling)
        newcross = (hh >= 0) & torch.isinf(hcross)
        hcross = torch.where(newcross, Vp, hcross)
        prevV = Vp
    barrier = torch.where(barrier < -1e8, prevV, barrier)      # no ridge -> ray endpoint
    per_dir = torch.minimum(barrier, hcross)
    return float(per_dir.min()), dict(
        c_barrier=float(barrier.min()), c_hcross=float(hcross.min()),
        frac_capped_by_h=float((hcross < barrier).double().mean()))
