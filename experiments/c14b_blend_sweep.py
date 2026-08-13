"""c14b: does a SMALL physics-only admixture of the exact cancellation term help?

c14 showed the pure exact assignment Psi=-L/coff zeroes b identically (confirmed to
1.78e-15) but its zero-relaxation ceiling COLLAPSES (0.1% mean) because c0 = sum Psi_i
P_i grows fast with radius -- b was never the binding constraint, c0 was. That
diagnosis suggests a natural next physics-only (still zero trained parameters) test:
blend a SMALL, scalar amount of the same closed-form term on TOP of the established
eps*Delta baseline instead of replacing it:

    Psi_lam(delta) = eps*Delta(delta) + lam * ( -L(delta)/coff )

lam=0 is exactly the c7/c9/c11 physics baseline. lam=1 is eps*Delta with the full
exact term ALSO added (not the c14 case, which had no eps*Delta at all). This is a
1-D scalar search, not a trained network -- still "physics based, no learning" in
the sense the direction cares about, just no longer zero-parameter.

Cheap first: the same zero-relaxation ceiling diagnostic as c12/c14, swept over lam,
on all three held-out slices. Only escalate to full BaB if some lam beats c11's own
ceiling (25.3%).
"""
import os, sys, json, time
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                       # noqa: E402
from energy_cert import energy_consts                        # noqa: E402
from structured_cert import structured_certificate           # noqa: E402
from exact_field import ExactCancelField, EpsDeltaField, BlendField  # noqa: E402
from cert9 import Cert9                                       # noqa: E402
from c8_neural_residual import build_data, pick_train_pairs, EVAL_PAIRS, ACTIVE  # noqa: E402
from c9_vector_cross import slice_dims, boundary_Vpot_min, coverage_at  # noqa: E402
from c12_relaxation_ceiling import zero_relaxation_radius     # noqa: E402

RES = os.path.abspath(os.path.join(_HERE, "..", "results"))
OUT = os.path.join(RES, "c14b_blend_sweep.json")

LAMBDAS = [-0.5, -0.3, -0.15, -0.05, 0.05, 0.15, 0.3, 0.5, 0.75, 1.0]


def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    ce = Cert9(ec, ACTIVE)
    k = len(ACTIVE)
    ev_x, ev_st, _, _ = build_data(s, ec, pick_train_pairs(s))

    fieldA = EpsDeltaField(eps, k, ce.dt)
    fieldB = ExactCancelField(ce)

    print("=== c14b: scalar-blend sweep, Psi = eps*Delta + lam*(-L/coff) ===")
    print(f"lam=0 is the exact c7/c9/c11 physics baseline (ceiling 23.3% from c12)\n")

    out = {}
    for lam in LAMBDAS:
        # BlendField.bounds() assumes lam >= 0; for lam < 0 blend with B scaled by |lam|
        # and flip its sign inside a tiny wrapper reusing ExactCancelField's own bounds
        # (Psi = -L/coff), i.e. build B' = -|lam|*L/coff by scaling fieldB's output.
        if lam >= 0:
            field = BlendField(fieldA, fieldB, lam)
        else:
            neg_field = _NegScale(fieldB, -lam)
            field = BlendField(fieldA, neg_field, 1.0)
        rows = []
        for pair, x, st in zip(EVAL_PAIRS, ev_x, ev_st):
            dims = slice_dims(pair)
            t = time.time()
            r = zero_relaxation_radius(ce, field, dims)
            c = boundary_Vpot_min(ce, dims, r) if r > 0 else 0.0
            cov = coverage_at(ce, x, st, c)
            rows.append(dict(pair=list(pair), ceiling_radius_deg=round(float(np.degrees(r)), 1),
                             coverage_pct=cov["coverage_pct"]))
            print(f"    lam={lam:+.2f} slice {pair}: ceiling {np.degrees(r):.1f}deg -> "
                  f"{cov['coverage_pct']}% ({time.time()-t:.0f}s)", flush=True)
        mean_cov = round(float(np.mean([r["coverage_pct"] for r in rows])), 1)
        out[str(lam)] = dict(slices=rows, mean_ceiling_coverage_pct=mean_cov)
        print(f"  lam={lam:+.2f}  MEAN CEILING = {mean_cov}%\n")

    best_lam = max(out, key=lambda k_: out[k_]["mean_ceiling_coverage_pct"])
    print(f"BEST lam = {best_lam}, ceiling {out[best_lam]['mean_ceiling_coverage_pct']}% "
          f"vs physics baseline (lam=0) 23.3% and c11-learned ceiling 25.3%")

    result = dict(
        title="c14b: scalar physics-only blend sweep on top of eps*Delta",
        lambdas=LAMBDAS,
        results=out,
        best_lambda=best_lam,
        best_ceiling_pct=out[best_lam]["mean_ceiling_coverage_pct"],
        reference=dict(physics_ceiling_pct=23.3, c11_learned_ceiling_pct=25.3,
                       c11_proved_pct=24.8, c14_pure_exact_ceiling_pct=0.1),
        seconds=round(time.time() - t0, 1),
    )
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n{result['seconds']}s  wrote {OUT}")


class _NegScale:
    """Wraps a field to return -scale * field(x) (and matching jac/bounds), so a
    negative-lam blend can reuse BlendField's lam>=0 assumption."""
    def __init__(self, field, scale):
        self.f, self.s = field, float(scale)

    def __call__(self, x):
        return -self.s * self.f(x)

    def jacobian(self, x):
        return -self.s * self.f.jacobian(x)

    def bounds(self, xlo, xhi):
        lo, hi, jlo, jhi = self.f.bounds(xlo, xhi)
        return -self.s * hi, -self.s * lo, -self.s * jhi, -self.s * jlo

    def jac0(self):
        return -self.s * self.f.jac0()


if __name__ == "__main__":
    run()
