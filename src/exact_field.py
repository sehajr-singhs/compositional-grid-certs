"""c14: the EXACT closed-form cross term, no network, no training.

c9's own derivation says the cancellation condition on b is a pointwise algebraic
assignment, not an integrability condition:

    b_i = -L_i - coff_i * Psi_i  =  0   for every delta,  iff  Psi_i(delta) = -L_i(delta)/coff_i

L_i is already computed exactly by Cert9.L_and_P -- it is pure physics (G, the lossy
conductance matrix, and the trig of the current angles), zero learned parameters. c9
approximated this assignment with a trained tanh network because the assignment was
suspected to blow up dPsi/ddelta far from equilibrium and break the two things that
have to hold everywhere for the certificate to mean anything:

    Q < 0     (the omega-elimination `h = max_omega V_dot` must be a genuine max)
    V_eff > 0 (V itself must stay positive definite: V_eff = V_pot - 1/2 Psi^T M Psi)

Neither was proven to survive the exact assignment -- c9 hedged with a bounded,
verifiable network instead of testing the closed form directly. This module tests it
directly: same Cert9.h / h_upper / V_eff / V_eff_lower machinery, same interval BaB,
zero free parameters. If it works, b=0 identically (not just at training points), so
h(delta) collapses to c0(delta) alone with NO relaxation gap from an MLP Jacobian --
the only Lipschitz-ness is genuine physics (sin/cos of a graph with n=10 nodes).
"""
import torch

from vector_cross import interval_mul


class ExactCancelField:
    """Psi_i(delta) = -L_i(delta) / coff_i, exact, closed form, no parameters.

    Implements the same interface cert9.py needs from a psi_field: __call__(x),
    .jacobian(x), .bounds(xlo, xhi), .jac0(). Wraps a Cert9 instance to reuse its
    G, coff, active-index bookkeeping, and its interval trig primitives verbatim
    (no independent re-derivation of the sound bounds).
    """

    def __init__(self, ce):
        self.ce = ce
        self.dt = ce.dt
        k = len(ce.act)
        self.k = k
        self._eye = torch.eye(k, dtype=ce.dt)

    # --------------------------------------------------------------- point values
    def __call__(self, x):
        L, _ = self.ce.L_and_P(x)
        return -L / self.ce.coffa

    def jacobian(self, x):
        """Analytic dPsi_i/dx_j.

        L_i = sum_m G_im (cos(d_i-d_m) - cos(d*_i-d*_m)), sum over ALL m (active and
        the grounded reference), so:
            dL_i/dd_i = -sum_m G_im sin(d_i-d_m)             (full row sum)
            dL_i/dd_j = +G_ij sin(d_i-d_j)   for active j != i (single term)
        and dPsi_i/dx_j = -(dL_i/dd_j)/coff_i.
        """
        ce = self.ce
        d = ce.delta_of_x(x)                                   # (B,n)
        dij = d[:, :, None] - d[:, None, :]                     # (B,n,n)
        sind = torch.sin(dij)
        Dfull = (ce.G * sind).sum(dim=2)                        # (B,n): sum_m G_im sin(d_im)
        a = ce.aidx
        D_active = Dfull[:, a]                                  # (B,k)
        Gsub = ce.G[a][:, a]                                    # (k,k)
        sind_sub = sind[:, a][:, :, a]                          # (B,k,k)
        off = -(Gsub[None] * sind_sub) / ce.coffa[None, :, None]
        diag = D_active / ce.coffa                              # (B,k)
        return off * (1.0 - self._eye) + torch.diag_embed(diag)

    def jac0(self):
        return self.jacobian(torch.zeros(1, self.k, dtype=self.dt))[0]

    # --------------------------------------------------------------- sound bounds
    def bounds(self, xlo, xhi):
        """Sound bounds on Psi and dPsi/dx over the box, reusing ce's own interval
        primitives: ce.L_P_bounds for Psi itself, ce._trig_box's sin bounds for the
        Jacobian (same sum-of-independent-interval-terms style already used for the
        Gershgorin row sums and for L_P_bounds -- sound, not necessarily tight)."""
        ce = self.ce
        a = ce.aidx
        Lc_lo, Lc_hi, _, _ = ce.L_P_bounds(xlo, xhi)            # (B,k), active rows already
        psi_lo = -Lc_hi / ce.coffa
        psi_hi = -Lc_lo / ce.coffa

        _, (smin, smax), _, _ = ce._trig_box(xlo, xhi)          # (B,n,n) sin bounds
        Glo, Ghi = interval_mul(smin, smax, ce.G, ce.G)         # (B,n,n) bounds on G_im sin(d_im)

        D_lo = Glo[:, a, :].sum(dim=2)                          # (B,k) diag numerator bounds
        D_hi = Ghi[:, a, :].sum(dim=2)
        jac_diag_lo = D_lo / ce.coffa
        jac_diag_hi = D_hi / ce.coffa

        Glo_sub = Glo[:, a][:, :, a]                            # (B,k,k)
        Ghi_sub = Ghi[:, a][:, :, a]
        jac_off_lo = -Ghi_sub / ce.coffa[None, :, None]
        jac_off_hi = -Glo_sub / ce.coffa[None, :, None]

        eye = self._eye[None]
        jac_lo = jac_off_lo * (1.0 - eye) + torch.diag_embed(jac_diag_lo)
        jac_hi = jac_off_hi * (1.0 - eye) + torch.diag_embed(jac_diag_hi)
        return psi_lo, psi_hi, jac_lo, jac_hi


class EpsDeltaField:
    """The established physics baseline Psi = eps*Delta, as a standalone field object
    (same interface), so it can be linearly combined with ExactCancelField below."""

    def __init__(self, eps, k, dt=torch.float64):
        self.eps, self.k, self.dt = float(eps), k, dt

    def __call__(self, x):
        return self.eps * x

    def jacobian(self, x):
        return self.eps * torch.eye(self.k, dtype=self.dt).expand(x.shape[0], -1, -1)

    def bounds(self, xlo, xhi):
        psi_lo, psi_hi = self.eps * xlo, self.eps * xhi
        jac = (self.eps * torch.eye(self.k, dtype=self.dt)).expand(xlo.shape[0], -1, -1)
        return psi_lo, psi_hi, jac.clone(), jac.clone()

    def jac0(self):
        return self.eps * torch.eye(self.k, dtype=self.dt)


class SinCrossField:
    """c18: Psi_i(x) = eps * sin(x_i), a BOUNDED, trig-polynomial-compatible cross
    term replacing the established eps*x_i (raw angle, unbounded and NOT a polynomial
    in sin/cos of x_i -- an obstruction for the SOS/Positivstellensatz certificate,
    which requires everything expressed as a polynomial in sin/cos). For small x_i,
    sin(x_i) approx x_i, so this is a legitimate, physically-reasonable alternative
    baseline, not a weakened one -- and it is exactly what makes h(delta) restricted
    to a 2-D angle slice a genuine POLYNOMIAL in (sin, cos) of the two slice angles,
    which the affine eps*Delta baseline is not."""

    def __init__(self, eps, k, dt=torch.float64):
        self.eps, self.k, self.dt = float(eps), k, dt

    def __call__(self, x):
        return self.eps * torch.sin(x)

    def jacobian(self, x):
        return torch.diag_embed(self.eps * torch.cos(x))

    def bounds(self, xlo, xhi):
        from cert9 import sin_int, cos_int
        slo, shi = sin_int(xlo, xhi)
        clo, chi = cos_int(xlo, xhi)
        psi_lo, psi_hi = self.eps * slo, self.eps * shi
        jlo, jhi = self.eps * clo, self.eps * chi
        k = self.k
        eye = torch.eye(k, dtype=self.dt)[None]
        jac_lo = torch.diag_embed(jlo) if jlo.dim() == 2 else jlo
        jac_hi = torch.diag_embed(jhi) if jhi.dim() == 2 else jhi
        return psi_lo, psi_hi, jac_lo, jac_hi

    def jac0(self):
        return torch.diag_embed(self.eps * torch.cos(torch.zeros(1, self.k, dtype=self.dt)))[0]


class BlendField:
    """Psi = fieldA + lam * fieldB, lam >= 0 assumed (bound combination direction
    depends on sign; this project only scans lam >= 0). Used to interpolate between
    the established eps*Delta baseline (lam=0) and adding an amount of the exact
    L-cancellation term (lam=1 fully adds it on top of eps*Delta, not in place of it)."""

    def __init__(self, fieldA, fieldB, lam):
        assert lam >= 0, "bound combination below assumes lam >= 0"
        self.A, self.B, self.lam = fieldA, fieldB, float(lam)

    def __call__(self, x):
        return self.A(x) + self.lam * self.B(x)

    def jacobian(self, x):
        return self.A.jacobian(x) + self.lam * self.B.jacobian(x)

    def bounds(self, xlo, xhi):
        alo, ahi, ajlo, ajhi = self.A.bounds(xlo, xhi)
        blo, bhi, bjlo, bjhi = self.B.bounds(xlo, xhi)
        lam = self.lam
        return (alo + lam * blo, ahi + lam * bhi,
                ajlo + lam * bjlo, ajhi + lam * bjhi)

    def jac0(self):
        return self.A.jac0() + self.lam * self.B.jac0()
