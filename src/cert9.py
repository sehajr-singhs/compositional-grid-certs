"""c9 certificate: energy backbone + learned vector cross term, with a SOUND
interval branch-and-bound verifier that runs through the network.

    V      = 1/2 omega^T M omega + (1/Omega) U_pot(delta) + Psi(delta)^T M omega
    V_dot  = omega^T Q omega + b^T omega + c0
    Q      = -diag(coff) + Omega sym(M dPsi/ddelta)
    b_i    = -L_i - coff_i Psi_i
    c0     = sum_i Psi_i P_i
    h      = max_omega V_dot = 1/4 b^T (-Q)^-1 b + c0            (requires Q < 0)
    V_eff  = V_pot - 1/2 Psi^T M Psi      (V > 0 off equilibrium iff V_eff > 0)

Why the verifier does not interval-invert Q. Bounding (-Q)^-1 elementwise over a box
is both painful and hopelessly loose. Instead split -Q into its diagonal and the
rest, -Q = D - E with D_ii = coff_i - Omega M_i dPsi_i/dx_i, dominate E by its
per-row off-diagonal sums (Gershgorin in Loewner form, S - E being symmetric and
diagonally dominant hence PSD), and use

    -Q >= D - S,  S = diag_i(sum_{j!=i}|E_ij|)
                  =>  b^T (-Q)^-1 b <= sum_i b_i^2 / (D_ii - sum_{j!=i}|E_ij|)

which keeps the PER-COMPONENT scaling of the exact c5 expression (coff ranges 6.6 to
80 here, so a single lambda_min would throw away more than an order of magnitude on
most components) and degrades gracefully: with the physics field Psi = eps*Delta the
Jacobian is exactly eps*I, E = 0, and the bound is EXACT, reproducing c5's
h = 1/4 sum b_i^2/q_i + c0. The off-diagonal coupling a network introduces is the only
looseness, and it stays small because the ports are local.

An earlier version subtracted a single global ||E||_F from every component. c9c showed
that charging each component for the entire matrix's off-diagonal mass declared the
trained field indefinite at every slice point tested, where the true -Q had lambda_min
~ 3.35, so the first c9 neural run proved nothing for a reason that was purely an
artefact of the relaxation. See the note in `h_upper`.

Every bound below is a sound outer approximation, so h_upper < 0 over a box is a
genuine proof for that box, subject only to floating point.
"""
import numpy as np
import torch

from vector_cross import interval_mul, sq_interval


def cos_int(lo, hi):
    """Sound cos bounds over intervals (torch). Mirrors src/interval_bab.py."""
    full = (hi - lo) >= 2 * np.pi
    clo, chi = torch.cos(lo), torch.cos(hi)
    has_plus = torch.floor(hi / (2 * np.pi)) >= torch.ceil(lo / (2 * np.pi))
    has_minus = (torch.floor((hi - np.pi) / (2 * np.pi))
                 >= torch.ceil((lo - np.pi) / (2 * np.pi)))
    cmax = torch.where(has_plus | full, torch.ones_like(clo), torch.maximum(clo, chi))
    cmin = torch.where(has_minus | full, -torch.ones_like(clo), torch.minimum(clo, chi))
    return cmin, cmax


def sin_int(lo, hi):
    return cos_int(lo - np.pi / 2, hi - np.pi / 2)


class Cert9:
    def __init__(self, ec, active, dtype=torch.float64):
        self.dt = dtype
        self.act = sorted(active)
        self.n = ec["n"]
        t = lambda a: torch.tensor(np.asarray(a), dtype=dtype)
        self.F = t(ec["F"]); self.G = t(ec["G"]); self.M = t(ec["M"])
        self.coff = t(ec["coff"]); self.Pm = t(ec["Pm"])
        self.dstar = t(ec["dstar"]); self.Dstar = t(ec["Dstar"])
        self.P_net = t(ec["P_net"]); self.Om = float(ec["Om"])
        self.cosDstar = torch.cos(self.Dstar)
        self.Ustar = float(ec["Ustar"])
        self.aidx = torch.tensor(self.act, dtype=torch.long)
        self.Ma = self.M[self.aidx]
        self.coffa = self.coff[self.aidx]

    # ------------------------------------------------------------- coordinates
    def delta_of_x(self, x):
        d = self.dstar.expand(x.shape[0], self.n).clone()
        d[:, self.aidx] = d[:, self.aidx] + x
        return d

    # ------------------------------------------------------------ exact pieces
    def Vpot(self, x):
        d = self.delta_of_x(x)
        dij = d[:, :, None] - d[:, None, :]
        U = -0.5 * (self.F * torch.cos(dij)).sum(dim=(1, 2))
        Delta = d - self.dstar
        return ((U - self.Ustar) - (self.P_net * Delta).sum(1)) / self.Om

    def L_and_P(self, x):
        """Lossy residual L_i and net accelerating power P_i on the active set."""
        d = self.delta_of_x(x)
        dij = d[:, :, None] - d[:, None, :]
        sind, cosd = torch.sin(dij), torch.cos(dij)
        Fsin = torch.einsum("ij,bij->bi", self.F, sind)
        Gcos_eff = torch.einsum("ij,bij->bi", self.G, cosd) - torch.diag(self.G)
        L = torch.einsum("ij,bij->bi", self.G, cosd - self.cosDstar)
        P = self.Pm - Fsin - Gcos_eff
        a = self.aidx
        return L[:, a], P[:, a]

    def pieces(self, x, psi_field):
        Psi = psi_field(x)
        J = psi_field.jacobian(x)
        L, P = self.L_and_P(x)
        b = -L - self.coffa * Psi
        c0 = (Psi * P).sum(1)
        MJ = self.Ma[None, :, None] * J
        negQ = torch.diag(self.coffa).expand(x.shape[0], -1, -1) \
            - self.Om * 0.5 * (MJ + MJ.transpose(1, 2))
        return Psi, b, c0, negQ

    def h(self, x, psi_field):
        """Exact h = 1/4 b^T (-Q)^-1 b + c0. Large positive sentinel where -Q loses
        positive definiteness, since the omega elimination is invalid there."""
        _, b, c0, negQ = self.pieces(x, psi_field)
        ev = torch.linalg.eigvalsh(negQ)
        ok = ev[:, 0] > 1e-9
        negQs = torch.where(ok[:, None, None], negQ,
                            torch.eye(len(self.act), dtype=self.dt).expand_as(negQ))
        sol = torch.linalg.solve(negQs, b.unsqueeze(-1)).squeeze(-1)
        hval = 0.25 * (b * sol).sum(1) + c0
        return torch.where(ok, hval, torch.full_like(hval, 1e3))

    def V_eff(self, x, psi_field):
        """V minimised over omega: V_pot - 1/2 Psi^T M Psi. Positive off the
        equilibrium is exactly positive definiteness of V."""
        Psi = psi_field(x)
        return self.Vpot(x) - 0.5 * (self.Ma * Psi ** 2).sum(1)

    # -------------------------------------------------------- sound box bounds
    def _trig_box(self, xlo, xhi):
        dlo = self.dstar.expand(xlo.shape[0], self.n).clone()
        dhi = dlo.clone()
        dlo[:, self.aidx] = dlo[:, self.aidx] + xlo
        dhi[:, self.aidx] = dhi[:, self.aidx] + xhi
        pij_lo = dlo[:, :, None] - dhi[:, None, :]
        pij_hi = dhi[:, :, None] - dlo[:, None, :]
        return cos_int(pij_lo, pij_hi), sin_int(pij_lo, pij_hi), dlo, dhi

    def L_P_bounds(self, xlo, xhi):
        (cmin, cmax), (smin, smax), dlo, dhi = self._trig_box(xlo, xhi)
        a = self.aidx
        Glo, Ghi = interval_mul(cmin, cmax, self.G, self.G)
        Lc_lo = (Glo - self.G * self.cosDstar).sum(2)
        Lc_hi = (Ghi - self.G * self.cosDstar).sum(2)
        Fs_lo, Fs_hi = interval_mul(smin, smax, self.F, self.F)
        Fsin_lo, Fsin_hi = Fs_lo.sum(2), Fs_hi.sum(2)
        Gc_lo = Glo.sum(2) - torch.diag(self.G)
        Gc_hi = Ghi.sum(2) - torch.diag(self.G)
        P_lo = self.Pm - Fsin_hi - Gc_hi
        P_hi = self.Pm - Fsin_lo - Gc_lo
        return Lc_lo[:, a], Lc_hi[:, a], P_lo[:, a], P_hi[:, a]

    def h_upper(self, xlo, xhi, psi_field):
        """Sound UPPER bound on h over the box. h_upper < 0 proves V_dot < 0 there."""
        psi_lo, psi_hi, jac_lo, jac_hi = psi_field.bounds(xlo, xhi)
        L_lo, L_hi, P_lo, P_hi = self.L_P_bounds(xlo, xhi)

        # b_i = -L_i - coff_i Psi_i
        cb_lo, cb_hi = interval_mul(psi_lo, psi_hi, self.coffa, self.coffa)
        b_lo, b_hi = -L_hi - cb_hi, -L_lo - cb_lo
        b2 = torch.maximum(b_lo ** 2, b_hi ** 2)

        # c0 = sum_i Psi_i P_i
        p_lo, p_hi = interval_mul(psi_lo, psi_hi, P_lo, P_hi)
        c0_hi = p_hi.sum(1)

        # -Q = D - E, D_ii = coff_i - Omega M_i dPsi_i/dx_i, E the rest of
        # Omega sym(M dPsi/ddelta). Lower-bound D_ii, then dominate E by its PER-ROW
        # off-diagonal sums rather than by a single global norm:
        #
        #     -Q >= D - S,   S = diag_i( sum_{j!=i} |E_ij| )
        #
        # because S - E is symmetric, has non-negative diagonal and is diagonally
        # dominant by construction, hence PSD. This is Gershgorin in Loewner form.
        #
        # c9c measured why this matters. With the old bound (subtract ||E||_F from every
        # component) the trained field was declared indefinite at 3721/3721 slice points
        # where the TRUE -Q had lambda_min ~ 3.35 -- median D_ii 3.54 against ||E||_F
        # 4.60 -- so BaB proved nothing and the failure was entirely relaxation gap. A
        # global norm charges every component for the whole matrix's off-diagonal mass;
        # the row sums charge each component only for its own couplings, which is the
        # right unit when the ports are local. E is exactly symmetric here (S is built
        # as a symmetrised product), so the row sums are the honest Gershgorin radii.
        #
        # For the physics field dPsi/dx = eps*I gives E = 0 and both forms collapse to
        # q_i = D_ii, so the exactness of the physics arm -- and its cached result -- is
        # unchanged; this only relaxes the penalty a LEARNED field pays.
        di = torch.arange(len(self.act))
        MJ_lo = self.Ma[None, :, None] * torch.where(self.Ma[None, :, None] > 0, jac_lo, jac_hi)
        MJ_hi = self.Ma[None, :, None] * torch.where(self.Ma[None, :, None] > 0, jac_hi, jac_lo)
        S_lo = 0.5 * (MJ_lo + MJ_lo.transpose(1, 2))
        S_hi = 0.5 * (MJ_hi + MJ_hi.transpose(1, 2))
        D_lo = self.coffa - self.Om * S_hi[:, di, di]
        Emag = torch.maximum(S_lo.abs(), S_hi.abs()).clone()
        Emag[:, di, di] = 0.0

        # Neither dominator wins everywhere (c9d measured the row-sum form losing by up
        # to 0.52 on some boxes), and they do not combine at the matrix level: A >= B1
        # and A >= B2 does not give A >= max(B1,B2) in Loewner order. They DO combine one
        # level up, where it is legitimate: each q yields a sound upper bound on h, so the
        # pointwise MINIMUM of those two bounds is itself sound. Take both, keep the better.
        def _hu(q):
            bad = (q <= 1e-9).any(dim=1)
            hv = 0.25 * (b2 / torch.clamp(q, min=1e-9)).sum(1) + c0_hi
            return torch.where(bad, torch.full_like(hv, 1e3), hv)

        q_row = D_lo - self.Om * Emag.sum(dim=2)                                  # Gershgorin
        q_frob = D_lo - self.Om * torch.sqrt((Emag ** 2).sum(dim=(1, 2)))[:, None]  # global norm
        return torch.minimum(_hu(q_row), _hu(q_frob))

    # ------------------------------------------------- differentiable surrogates
    # c10. Everything below is TRAINING ONLY. None of it is sound and none of it is
    # ever used to certify -- verification stays on h_upper / V_eff_lower above. The
    # point is that c9 trained against the exact h while the verifier reads h_upper,
    # so the optimiser was free to shape a field that is fine physically and opaque to
    # interval arithmetic. These give the trainer the verifier's view of the world.

    def gershgorin_slack(self, x, psi_field):
        """Per-component slack q_i = D_ii - sum_{j!=i}|E_ij| at POINTS, differentiable.

        This is the exact quantity c9c found binding: the first c9 neural run had true
        lambda_min(-Q) ~ 3.35 while the relaxation's q went negative at every point
        tested, so BaB proved nothing. Penalising q_i <= 0 during training is a direct
        instruction to keep the field inside what the row-sum bound can see."""
        J = psi_field.jacobian(x)
        MJ = self.Ma[None, :, None] * J
        S = 0.5 * (MJ + MJ.transpose(1, 2))
        k = len(self.act)
        di = torch.arange(k)
        D = self.coffa - self.Om * S[:, di, di]
        off = 1.0 - torch.eye(k, dtype=self.dt)
        return D - ((self.Om * S).abs() * off).sum(dim=2)

    def h_upper_soft(self, xlo, xhi, psi_field, beta=8.0, qfloor=1e-2):
        """Smooth stand-in for h_upper over a box: same construction, but the hard
        `q <= 0 -> +1e3 sentinel` is replaced by a softplus floor.

        The sentinel is a constant, so the rigorous bound has ZERO gradient exactly on
        the boxes that fail -- the ones the network needs to fix. Softplus keeps the
        blow-up as q -> 0 (so the pressure to stay verifiable is real) while passing
        gradient through. Uses the Gershgorin q only; the min-with-Frobenius in h_upper
        is a non-smooth branch that would just shuttle gradient between two bounds."""
        psi_lo, psi_hi, jac_lo, jac_hi = psi_field.bounds(xlo, xhi)
        L_lo, L_hi, P_lo, P_hi = self.L_P_bounds(xlo, xhi)
        cb_lo, cb_hi = interval_mul(psi_lo, psi_hi, self.coffa, self.coffa)
        b_lo, b_hi = -L_hi - cb_hi, -L_lo - cb_lo
        b2 = torch.maximum(b_lo ** 2, b_hi ** 2)
        p_lo, p_hi = interval_mul(psi_lo, psi_hi, P_lo, P_hi)
        c0_hi = p_hi.sum(1)
        k = len(self.act)
        di = torch.arange(k)
        MJ_lo = self.Ma[None, :, None] * torch.where(self.Ma[None, :, None] > 0, jac_lo, jac_hi)
        MJ_hi = self.Ma[None, :, None] * torch.where(self.Ma[None, :, None] > 0, jac_hi, jac_lo)
        S_lo = 0.5 * (MJ_lo + MJ_lo.transpose(1, 2))
        S_hi = 0.5 * (MJ_hi + MJ_hi.transpose(1, 2))
        D_lo = self.coffa - self.Om * S_hi[:, di, di]
        Emag = torch.maximum(S_lo.abs(), S_hi.abs()) * (1.0 - torch.eye(k, dtype=self.dt))
        q = D_lo - self.Om * Emag.sum(dim=2)
        q_soft = torch.nn.functional.softplus(beta * q) / beta + qfloor
        return 0.25 * (b2 / q_soft).sum(1) + c0_hi

    def V_eff_lower(self, xlo, xhi, psi_field):
        """Sound LOWER bound on V_eff (positive definiteness check over a box)."""
        (cmin, cmax), _, dlo, dhi = self._trig_box(xlo, xhi)
        Fc_lo, Fc_hi = interval_mul(cmin, cmax, self.F, self.F)
        U_lo = -0.5 * Fc_hi.sum(dim=(1, 2))
        Dlo = dlo - self.dstar; Dhi = dhi - self.dstar
        pn_lo, pn_hi = interval_mul(Dlo, Dhi, self.P_net, self.P_net)
        Vp_lo = ((U_lo - self.Ustar) - pn_hi.sum(1)) / self.Om
        psi_lo, psi_hi, _, _ = psi_field.bounds(xlo, xhi)
        ps_lo, ps_hi = sq_interval(psi_lo, psi_hi)
        return Vp_lo - 0.5 * (self.Ma * ps_hi).sum(1)


def bab_certify(cert, psi_field, radius, rho, min_width=3e-3, max_boxes=3_000_000,
                chunk=20_000, verbose=False):
    """Sound interval branch-and-bound: prove h < 0 over the box |x_i| <= radius,
    excluding the central cube |x_i| <= rho where h -> 0 at the equilibrium and no
    box can show strict negativity (that neighbourhood is covered by the local
    Hessian/LMI argument, exactly as in c5).

    Returns (certified, stats). Certified means every box outside the central cube
    has a sound UPPER bound on h below zero."""
    k = len(cert.act)
    lo = torch.full((1, k), -radius, dtype=cert.dt)
    hi = torch.full((1, k), radius, dtype=cert.dt)
    touched = 0
    it = 0
    peak = 1
    while lo.shape[0] > 0:
        it += 1
        hus = []
        for a in range(0, lo.shape[0], chunk):
            hus.append(cert.h_upper(lo[a:a + chunk], hi[a:a + chunk], psi_field))
        hu = torch.cat(hus)
        inside = ((lo >= -rho) & (hi <= rho)).all(dim=1)
        keep = (hu >= 0) & (~inside)
        lo, hi = lo[keep], hi[keep]
        if lo.shape[0] == 0:
            return True, dict(certified=True, iterations=it, boxes_touched=touched,
                              peak_boxes=peak)
        touched += lo.shape[0]
        w = hi - lo
        if float(w.max(dim=1).values.min()) < min_width:
            worst = float(cert.h_upper(lo, hi, psi_field).max())
            return False, dict(certified=False, reason="min_width", worst_h_upper=worst,
                               boxes_touched=touched, remaining=int(lo.shape[0]))
        if lo.shape[0] * 2 > max_boxes:
            return False, dict(certified=False, reason="max_boxes",
                               worst_h_upper=float(hu.max()), boxes_touched=touched,
                               remaining=int(lo.shape[0]))
        peak = max(peak, lo.shape[0] * 2)
        dim = w.argmax(dim=1)
        rows = torch.arange(lo.shape[0])
        mid = 0.5 * (lo[rows, dim] + hi[rows, dim])
        lo1, hi1 = lo.clone(), hi.clone(); hi1[rows, dim] = mid
        lo2, hi2 = lo.clone(), hi.clone(); lo2[rows, dim] = mid
        lo = torch.cat([lo1, lo2]); hi = torch.cat([hi1, hi2])
        if verbose and it % 5 == 0:
            print(f"      bab it {it}: {lo.shape[0]} boxes, touched {touched}")
    return True, dict(certified=True, iterations=it, boxes_touched=touched)


def bab_certify_slice(cert, psi_field, dims, radius, rho, min_width=2e-4,
                      max_boxes=2_000_000, chunk=20_000):
    """Sound BaB restricted to a 2-D angle slice: the coordinates in `dims` range
    over [-radius, radius] and the rest are pinned at the equilibrium. This is the
    subspace the coverage metric is actually measured on.

    Scope, stated plainly: proving h < 0 here proves V_dot < 0 at every state whose
    ANGLES lie on this slice (for every omega, since omega was eliminated as a max).
    It does NOT prove invariance of the 9-D sublevel set, because trajectories leave
    the slice. Full 9-D BaB is what the wall in `bab_dimension_wall` rules out."""
    k = len(cert.act)
    lo = torch.zeros(1, k, dtype=cert.dt)
    hi = torch.zeros(1, k, dtype=cert.dt)
    for d in dims:
        lo[0, d] = -radius; hi[0, d] = radius
    dsel = torch.tensor(list(dims), dtype=torch.long)
    touched = 0; it = 0
    while lo.shape[0] > 0:
        it += 1
        hus = []
        for a in range(0, lo.shape[0], chunk):
            hus.append(cert.h_upper(lo[a:a + chunk], hi[a:a + chunk], psi_field))
        hu = torch.cat(hus)
        inside = ((lo[:, dsel] >= -rho) & (hi[:, dsel] <= rho)).all(dim=1)
        keep = (hu >= 0) & (~inside)
        lo, hi = lo[keep], hi[keep]
        if lo.shape[0] == 0:
            return True, dict(certified=True, iterations=it, boxes_touched=touched)
        touched += lo.shape[0]
        w = (hi - lo)[:, dsel]
        if float(w.max(dim=1).values.min()) < min_width:
            return False, dict(certified=False, reason="min_width",
                               worst_h_upper=float(hu.max()), boxes_touched=touched)
        if lo.shape[0] * 2 > max_boxes:
            return False, dict(certified=False, reason="max_boxes",
                               worst_h_upper=float(hu.max()), boxes_touched=touched)
        local = w.argmax(dim=1)
        dim = dsel[local]
        rows = torch.arange(lo.shape[0])
        mid = 0.5 * (lo[rows, dim] + hi[rows, dim])
        lo1, hi1 = lo.clone(), hi.clone(); hi1[rows, dim] = mid
        lo2, hi2 = lo.clone(), hi.clone(); lo2[rows, dim] = mid
        lo = torch.cat([lo1, lo2]); hi = torch.cat([hi1, hi2])
    return True, dict(certified=True, iterations=it, boxes_touched=touched)


def largest_proved_radius_slice(cert, psi_field, dims, rho, r_lo=0.1, r_hi=2.6,
                                iters=8, **kw):
    """Bisect for the largest slice half-width whose h < 0 is PROVED."""
    if not bab_certify_slice(cert, psi_field, dims, r_lo, rho, **kw)[0]:
        return 0.0, dict(certified=False, reason="even r_lo failed")
    lo, hi, best, stats = r_lo, r_hi, r_lo, None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok, st = bab_certify_slice(cert, psi_field, dims, mid, rho, **kw)
        if ok:
            lo, best, stats = mid, mid, st
        else:
            hi = mid
    return best, stats


def largest_proved_radius(cert, psi_field, rho, r_lo=0.05, r_hi=1.6, iters=7, **kw):
    """Bisect for the largest box half-width whose h < 0 is PROVED by BaB."""
    best, stats = 0.0, None
    if bab_certify(cert, psi_field, r_lo, rho, **kw)[0]:
        best = r_lo
    else:
        return 0.0, dict(certified=False, reason="even r_lo failed")
    lo, hi = r_lo, r_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok, st = bab_certify(cert, psi_field, mid, rho, **kw)
        if ok:
            lo, best, stats = mid, mid, st
        else:
            hi = mid
    return best, stats
