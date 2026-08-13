"""Sound, BATCHED interval branch-and-bound to certify h(delta) < 0 over an angle
box. h(delta) = max_omega V_dot depends only on the active angles (omega was
eliminated in closed form, energy_cert.py), so this is a 5-D certification, which
is what makes an operator-grade region provable at 10-D where a monolithic 2N-D
branch-and-bound is not.

All bounds are SOUND (natural interval extension of sin/cos): the returned upper
bound on h is >= the true max over the box, so h_upper < 0 is a genuine proof.
Everything is vectorized over many boxes at once for speed.
"""
import numpy as np


def cos_int_b(lo, hi):
    """Sound cos bounds over intervals [lo, hi] (arrays). Returns (cmin, cmax)."""
    full = (hi - lo) >= 2 * np.pi
    clo = np.cos(lo); chi = np.cos(hi)
    has_plus = np.floor(hi / (2 * np.pi)) >= np.ceil(lo / (2 * np.pi))            # cos=+1
    has_minus = np.floor((hi - np.pi) / (2 * np.pi)) >= np.ceil((lo - np.pi) / (2 * np.pi))  # cos=-1
    cmax = np.where(has_plus | full, 1.0, np.maximum(clo, chi))
    cmin = np.where(has_minus | full, -1.0, np.minimum(clo, chi))
    return cmin, cmax


def sin_int_b(lo, hi):
    return cos_int_b(lo - np.pi / 2, hi - np.pi / 2)


class HBounder:
    def __init__(self, ec, active, eps):
        self.ec = ec; self.active = sorted(active); self.eps = eps
        self.n = ec["n"]; self.F = ec["F"]; self.G = ec["G"]; self.M = ec["M"]
        self.Om = ec["Om"]; self.coff = ec["coff"]; self.Pm = ec["Pm"]
        self.dstar = ec["dstar"]; self.Dstar = ec["Dstar"]; self.Gdiag = np.diag(ec["G"])
        self.q = self.coff[self.active] - eps * self.Om * self.M[self.active]
        assert (self.q > 0).all(), "eps too large: concavity in omega lost"
        self.cosDstar = np.cos(self.Dstar)
        self.gsum = np.sum(np.abs(self.G), axis=1)     # sum_j |G_ij|
        self.fsum = np.sum(np.abs(self.F), axis=1)

    def h_center(self, c):
        """Exact h at box centers c (B, n) -> (B,)."""
        F = self.F; G = self.G; eps = self.eps; act = self.active
        dij = c[:, :, None] - c[:, None, :]
        sind = np.sin(dij); cosd = np.cos(dij)
        Fsin = np.einsum('ij,bij->bi', F, sind)
        Gcos_eff = np.einsum('ij,bij->bi', G, cosd) - self.Gdiag
        L = np.einsum('ij,bij->bi', G, cosd - self.cosDstar)
        Delta = c - self.dstar
        b = -(L[:, act] + eps * self.coff[act] * Delta[:, act])
        quad = 0.25 * np.sum(b ** 2 / self.q, axis=1)
        c0 = eps * np.sum(Delta[:, act] * (self.Pm[act] - Fsin[:, act] - Gcos_eff[:, act]), axis=1)
        return quad + c0

    def h_upper(self, lo, hi):
        """Sound upper bound on h over boxes [lo,hi] (B,n): exact h(center) plus a
        PER-BOX mean-value correction. Every Lipschitz factor is a TIGHT per-box
        interval bound (not a global sum-of-magnitudes), which near the synchronized
        equilibrium is far smaller because the angle differences are small."""
        G = self.G; F = self.F; eps = self.eps; act = self.active; n = self.n
        c = 0.5 * (lo + hi)
        hc = self.h_center(c)
        dlo = lo[:, :, None] - hi[:, None, :]; dhi = hi[:, :, None] - lo[:, None, :]
        cmin, cmax = cos_int_b(dlo, dhi); smin, smax = sin_int_b(dlo, dhi)   # (B,n,n)
        sabs = np.maximum(np.abs(smin), np.abs(smax))                       # (B,n,n)
        cabs = np.maximum(np.abs(cmin), np.abs(cmax))
        Dlo = lo - self.dstar; Dhi = hi - self.dstar
        Deltamax = np.maximum(np.abs(Dlo), np.abs(Dhi))                     # (B,n)
        B = lo.shape[0]

        # per-active-i box quantities
        bmax = np.zeros((B, len(act)))
        GsinAbs = np.zeros((B, len(act)))     # |sum_j G_ij sin(dij)|_max  (tight |dL_i/dd_i|)
        FcosAbs = np.zeros((B, len(act)))     # |sum_j F_ij cos(dij)|_max
        for a_i, i in enumerate(act):
            ta = G[i] * (cmin[:, i, :] - self.cosDstar[i]); tb = G[i] * (cmax[:, i, :] - self.cosDstar[i])
            Llo = np.sum(np.minimum(ta, tb), axis=1); Lhi = np.sum(np.maximum(ta, tb), axis=1)
            ecf = eps * self.coff[i]
            dl = np.minimum(ecf * Dlo[:, i], ecf * Dhi[:, i]); dh = np.maximum(ecf * Dlo[:, i], ecf * Dhi[:, i])
            bmax[:, a_i] = np.maximum(np.abs(-(Lhi + dh)), np.abs(-(Llo + dl)))
            gsa = G[i] * smin[:, i, :]; gsb = G[i] * smax[:, i, :]
            GsL = np.sum(np.minimum(gsa, gsb), axis=1); GsH = np.sum(np.maximum(gsa, gsb), axis=1)
            GsinAbs[:, a_i] = np.maximum(np.abs(GsL), np.abs(GsH))
            fca = F[i] * cmin[:, i, :]; fcb = F[i] * cmax[:, i, :]
            FcL = np.sum(np.minimum(fca, fcb), axis=1); FcH = np.sum(np.maximum(fca, fcb), axis=1)
            FcosAbs[:, a_i] = np.maximum(np.abs(FcL), np.abs(FcH))

        # force_i interval magnitude (all i, for c0 derivative term |force_m|)
        forcemax = np.zeros((B, n))
        for i in range(n):
            fa = F[i] * smin[:, i, :]; fb = F[i] * smax[:, i, :]
            Fslo = np.sum(np.minimum(fa, fb), axis=1); Fshi = np.sum(np.maximum(fa, fb), axis=1)
            ga = G[i] * cmin[:, i, :]; gb = G[i] * cmax[:, i, :]
            Gclo = np.sum(np.minimum(ga, gb), axis=1) - self.Gdiag[i]
            Gchi = np.sum(np.maximum(ga, gb), axis=1) - self.Gdiag[i]
            forcemax[:, i] = np.maximum(np.abs(self.Pm[i] - Fshi - Gchi), np.abs(self.Pm[i] - Fslo - Gclo))

        w = hi[:, act] - lo[:, act]                                        # (B,k)
        corr = np.zeros(B)
        for a_m, m in enumerate(act):
            t1 = np.zeros(B)
            for a_i, i in enumerate(act):
                if i == m:
                    dbi = GsinAbs[:, a_i] + eps * self.coff[i]              # tight |dL_i/dd_i|
                else:
                    dbi = abs(G[i, m]) * sabs[:, i, m]                      # tight |G_im sin(d_im)|
                t1 += (bmax[:, a_i] / self.q[a_i]) * dbi
            t1 *= 0.5
            t2 = forcemax[:, m].copy()
            for a_i, i in enumerate(act):
                if i == m:
                    dfi = FcosAbs[:, a_i] + GsinAbs[:, a_i]                 # |dFsin_i/dd_i|+|dGcos_i/dd_i|
                else:
                    dfi = abs(F[i, m]) * cabs[:, i, m] + abs(G[i, m]) * sabs[:, i, m]
                t2 += Deltamax[:, i] * dfi
            t2 *= eps
            corr += (t1 + t2) * (0.5 * w[:, a_m])
        return hc + corr


def certify_radius(bounder, radius, min_width=2e-3, max_boxes=4_000_000):
    """Certify h < 0 over the box delta in [dstar-r, dstar+r] on active dims, by
    batched interval BaB. Returns (certified, stats)."""
    n = bounder.n; act = bounder.active; dstar = bounder.dstar
    rho = certify_radius.rho_lin
    lo = np.tile(dstar, (1, 1)).astype(float).copy(); hi = lo.copy()
    for i in act:
        lo[0, i] = dstar[i] - radius; hi[0, i] = dstar[i] + radius
    total = 0; it = 0; peak = 1
    act_arr = np.array(act)
    while lo.shape[0] > 0:
        it += 1
        hu = bounder.h_upper(lo, hi)
        # a box fully inside the central inf-box |delta_i-delta*_i|<=rho (all active)
        # is covered by the local (Hessian-negative-definite) certificate, skip it
        inside = np.all((lo[:, act_arr] >= dstar[act_arr] - rho) &
                        (hi[:, act_arr] <= dstar[act_arr] + rho), axis=1)
        keep = (hu >= 0) & (~inside)
        lo = lo[keep]; hi = hi[keep]
        if lo.shape[0] == 0:
            return True, dict(certified=True, iterations=it, boxes_touched=total, peak_boxes=peak)
        total += lo.shape[0]
        # widest active dim per box
        w_act = hi[:, act] - lo[:, act]              # (B, k)
        wmax = w_act.max(axis=1)
        if wmax.min() < min_width:
            worst = float(bounder.h_upper(lo, hi).max())
            return False, dict(certified=False, reason="min_width",
                               worst_h_upper=worst, boxes_touched=total)
        if lo.shape[0] * 2 > max_boxes:
            return False, dict(certified=False, reason="max_boxes",
                               worst_h_upper=float(hu.max()), boxes_touched=total)
        peak = max(peak, lo.shape[0] * 2)
        dim_local = w_act.argmax(axis=1)
        dim = np.array(act)[dim_local]               # (B,)
        rows = np.arange(lo.shape[0])
        mid = 0.5 * (lo[rows, dim] + hi[rows, dim])
        lo1 = lo.copy(); hi1 = hi.copy(); hi1[rows, dim] = mid
        lo2 = lo.copy(); hi2 = hi.copy(); lo2[rows, dim] = mid
        lo = np.concatenate([lo1, lo2], axis=0); hi = np.concatenate([hi1, hi2], axis=0)
    return True, dict(certified=True, iterations=it, boxes_touched=total)
