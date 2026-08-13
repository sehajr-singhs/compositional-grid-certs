"""c9: a learned NON-INTEGRABLE vector field in the Lyapunov cross term.

c8 established, by measurement, why a scalar storage residual Phi(delta) cannot
help on the lossy grid. The residual could only add a GRADIENT to the linear-in-
omega coefficient b, while the field it needed to cancel,

    F_req = L + eps*coff*Delta,   L_i = sum_j G_ij (cos d_ij - cos d*_ij),

has curl exactly 2 G_ij sin(d_ij) -- pure lossy transfer conductance -- which was
measured to be ~98% of the field's magnitude. No potential exists for it. The only
part a gradient could supply was the angle damping the certificate depends on, and
cancelling that collapsed the certified region to zero.

c9 removes the integrability constraint by putting the network somewhere else. Keep
the transient-energy backbone, but replace the FIXED cross term eps*Delta^T M omega
with a learned VECTOR FIELD:

    V = 1/2 omega^T M omega + (1/Omega) U_pot(delta) + Psi(delta)^T M omega

Differentiating along the swing dynamics (delta_dot = Omega omega,
M omega_dot = P(delta) - coff omega) gives

    V_dot = omega^T Q(delta) omega + b(delta)^T omega + c0(delta)
    Q     = -diag(coff) + Omega * sym(M dPsi/ddelta)
    b_i   = -L_i - coff_i Psi_i                       <-- THE POINT
    c0    = sum_i Psi_i(delta) P_i(delta)

b is now cancelled by the POINTWISE assignment Psi_i = -L_i/coff_i. That is an
algebraic condition on the value of a function, not a condition that some field be
a gradient, so the rotational part of L is reachable. Psi_i = eps*Delta_i recovers
c8/c7 exactly, which is the regression test and also the initialisation: training
starts at the physics certificate and can only be banked if it improves on it.

V_dot is still QUADRATIC in omega, so the closed-form omega elimination survives and
certification stays 9-D rather than 18-D:

    h(delta) = max_omega V_dot = 1/4 b^T (-Q)^-1 b + c0     (needs Q < 0)

Two conditions the fixed cross term got for free now have to be watched:
  * Q < 0 (the net's Jacobian must not overwhelm the damping), needed for the
    elimination to be a max at all;
  * V > 0, which by Schur complement is V_eff := V_pot - 1/2 Psi^T M Psi > 0, the
    same object as the c3/c6 condition P = [[Hess V_pot, J^T M],[M J, M]] > 0.

Architecture is deliberately ONE hidden layer with tanh, per node, over the same
local port variables as c8. Shallow and analytic is what makes the interval
branch-and-bound bounds in cert9.py tight: tanh is monotone so its interval image is
exact, and the Jacobian is a closed-form sech^2 expression rather than an autograd
graph. c8 proved sampling-based verification yields false certificates, so the
architecture is chosen for verifiability first.
"""
import numpy as np
import torch
import torch.nn as nn


def interval_matmul(lo, hi, W):
    """Sound [lo,hi] @ W for a constant matrix W, sign-split. Shapes (...,m) @ (m,h)."""
    Wp = torch.clamp(W, min=0.0)
    Wn = torch.clamp(W, max=0.0)
    return lo @ Wp + hi @ Wn, hi @ Wp + lo @ Wn


def interval_mul(alo, ahi, blo, bhi):
    """Sound elementwise product of two intervals."""
    c = torch.stack([alo * blo, alo * bhi, ahi * blo, ahi * bhi])
    return c.min(0).values, c.max(0).values


def sq_interval(lo, hi):
    """Sound image of t -> t^2 on [lo,hi]."""
    a, b = lo ** 2, hi ** 2
    hi2 = torch.maximum(a, b)
    lo2 = torch.where((lo <= 0) & (hi >= 0), torch.zeros_like(a), torch.minimum(a, b))
    return lo2, hi2


class PsiField(nn.Module):
    """Psi_i(u) = eps*u_0 + scale * sum_h c_ih ( tanh(w_ih . u + b_ih) - tanh(b_ih) )

    The subtracted tanh(b) makes Psi_i(0) = 0 exactly, so the equilibrium stays an
    equilibrium of V (grad V at (delta*,0) is [0; M Psi(delta*)]). The gradient at
    the origin is deliberately NOT forced to zero -- the physics baseline itself has
    dPsi/dx = eps, and that linear part is the angle damping.

    `scale` starts at 0 so the field is EXACTLY the c7/c8 physics cross term at
    initialisation.
    """

    def __init__(self, C, eps, hidden=24, scale0=0.0, seed=0):
        super().__init__()
        k, m, _ = C.shape
        self.k, self.m, self.H = k, m, hidden
        self.eps = float(eps)
        self.register_buffer("C", torch.tensor(C, dtype=torch.float64))
        g = torch.Generator().manual_seed(seed)
        self.Wh = nn.Parameter(torch.randn(k, m, hidden, generator=g, dtype=torch.float64)
                               / np.sqrt(m))
        self.bh = nn.Parameter(torch.zeros(k, hidden, dtype=torch.float64))
        self.co = nn.Parameter(torch.randn(k, hidden, generator=g, dtype=torch.float64)
                               / np.sqrt(hidden))
        self.scale = nn.Parameter(torch.tensor(float(scale0), dtype=torch.float64))

    # ---------------------------------------------------------------- forward
    def ports(self, x):
        return torch.einsum("bk,jak->bja", x, self.C)

    def forward(self, x):
        """x: (B,k) relative-angle deviations -> Psi: (B,k)"""
        u = self.ports(x)
        z = torch.einsum("bja,jah->bjh", u, self.Wh) + self.bh
        net = ((torch.tanh(z) - torch.tanh(self.bh)) * self.co).sum(-1)
        return self.eps * u[:, :, 0] + self.scale * net

    def jacobian(self, x):
        """Analytic dPsi_i/dx_j, shape (B,k,k). No autograd: the closed form is what
        the interval bounder needs, and it is cheaper here too."""
        u = self.ports(x)
        z = torch.einsum("bja,jah->bjh", u, self.Wh) + self.bh
        d = 1.0 - torch.tanh(z) ** 2                                    # (B,j,h)
        # dPsi_i/du_m = eps*[m==0] + scale * sum_h co_ih Wh_imh d_ih
        dPdu = self.scale * torch.einsum("jh,jmh,bjh->bjm", self.co, self.Wh, d)
        dPdu = dPdu.clone()
        dPdu[:, :, 0] = dPdu[:, :, 0] + self.eps
        return torch.einsum("bjm,jmk->bjk", dPdu, self.C)

    # --------------------------------------------------------------- intervals
    def bounds(self, xlo, xhi):
        """Sound bounds on Psi and on dPsi/dx over the box [xlo,xhi] (B,k).
        Returns (psi_lo, psi_hi, jac_lo, jac_hi)."""
        Cp = torch.clamp(self.C, min=0.0)
        Cn = torch.clamp(self.C, max=0.0)
        ulo = torch.einsum("bk,jak->bja", xlo, Cp) + torch.einsum("bk,jak->bja", xhi, Cn)
        uhi = torch.einsum("bk,jak->bja", xhi, Cp) + torch.einsum("bk,jak->bja", xlo, Cn)

        Wp = torch.clamp(self.Wh, min=0.0)
        Wn = torch.clamp(self.Wh, max=0.0)
        zlo = torch.einsum("bja,jah->bjh", ulo, Wp) + torch.einsum("bja,jah->bjh", uhi, Wn) + self.bh
        zhi = torch.einsum("bja,jah->bjh", uhi, Wp) + torch.einsum("bja,jah->bjh", ulo, Wn) + self.bh

        # tanh is monotone -> exact interval image
        tlo, thi = torch.tanh(zlo), torch.tanh(zhi)
        slo, shi = tlo - torch.tanh(self.bh), thi - torch.tanh(self.bh)
        plo, phi_ = interval_mul(slo, shi, self.co, self.co)
        sc = self.scale
        net_lo, net_hi = plo.sum(-1), phi_.sum(-1)
        if float(sc) < 0:
            net_lo, net_hi = sc * net_hi, sc * net_lo
        else:
            net_lo, net_hi = sc * net_lo, sc * net_hi
        psi_lo = self.eps * ulo[:, :, 0] + net_lo
        psi_hi = self.eps * uhi[:, :, 0] + net_hi

        # derivative: 1 - tanh(z)^2 with tanh(z) in [tlo,thi]
        t2lo, t2hi = sq_interval(tlo, thi)
        dlo, dhi = 1.0 - t2hi, 1.0 - t2lo                                # (B,j,h)
        cw = self.co[:, None, :] * self.Wh.permute(0, 1, 2)              # (j,m,h)
        cw = self.co[:, None, :] * self.Wh                               # (j,m,h)
        a_lo, a_hi = interval_mul(dlo[:, :, None, :].expand(-1, -1, self.m, -1),
                                  dhi[:, :, None, :].expand(-1, -1, self.m, -1),
                                  cw[None], cw[None])
        dPdu_lo, dPdu_hi = a_lo.sum(-1), a_hi.sum(-1)                    # (B,j,m)
        if float(sc) < 0:
            dPdu_lo, dPdu_hi = sc * dPdu_hi, sc * dPdu_lo
        else:
            dPdu_lo, dPdu_hi = sc * dPdu_lo, sc * dPdu_hi
        dPdu_lo = dPdu_lo.clone(); dPdu_hi = dPdu_hi.clone()
        dPdu_lo[:, :, 0] += self.eps
        dPdu_hi[:, :, 0] += self.eps
        jac_lo = (torch.einsum("bjm,jmk->bjk", dPdu_lo, Cp)
                  + torch.einsum("bjm,jmk->bjk", dPdu_hi, Cn))
        jac_hi = (torch.einsum("bjm,jmk->bjk", dPdu_hi, Cp)
                  + torch.einsum("bjm,jmk->bjk", dPdu_lo, Cn))
        return psi_lo, psi_hi, jac_lo, jac_hi

    def jac0(self):
        """dPsi/dx at the equilibrium, for the c6/c3 coupling LMI."""
        return self.jacobian(torch.zeros(1, self.k, dtype=self.C.dtype))[0]
