# compositional-grid-certs

**[Results website](https://sehajr-singhs.github.io/compositional-grid-certs/)**

Compositional stability certificates for the lossy IEEE New England 39-bus swing model
(Kron-reduced to its 10 generator buses), the sibling to `cnl-work`. Where `cnl-work`
proves one Lyapunov function over a 2N-D box by branch-and-bound (cost exponential in
dimension), this splits the grid into N per-generator 2-D subsystems, certifies each
locally, and composes them with a single linear-algebra coupling test (cost polynomial
in dimension).

**Read `RESEARCH.md` first.** It has the full result, the literature positioning, and the
honesty status, including several negative results reported in full rather than hidden.
Current honest headline: a learned non-integrable vector cross-term reaches **24.8%
BaB-proved coverage** of the true region of attraction on the 39-bus system (physics-only
baseline ~23.2%), cross-validated by an independent SOS/Positivstellensatz semidefinite
program, and the same mechanism transfers to a second, independently-built topology (the
IEEE/WSCC 9-bus 3-machine system: 23.4% baseline -> 32.3% learned, +38% relative). Six
independent architecture searches (interval BaB, SOS, adversarial search) all cap the
provable radius near 93-106 degrees on this certificate family regardless of verifier; a
convex shape-fit shows real, separate +56%-relative gains are available in how well the
certified region's *shape* uses a given proven radius, which is a genuinely different axis
from extending the radius itself. `paper/` has two full manuscript writeups (IEEE
Transactions style and Nature Machine Intelligence style) covering this in detail,
including a from-scratch dimensional-climb exploration of an independent CROWN-based
certified-training verifier (see `cnl-work`) as a cross-paradigm comparison.

## Layout

```
src/system_bridge.py   reuse cnl-work physics + equilibrium; build linearized coupling B
src/compositional.py   per-gen local quadratic ISS-Lyapunov + Metzler comparison certificate
src/structured_cert.py closed-form physics-structured Lyapunov that isolates the lossy skew coupling
experiments/c1_sweep.py            dimensional climb 2-D..20-D: naive composition, conservatism gap, cost
experiments/c2_conservative_core.py  conservative-core fix: certified region + skew-gain composition
experiments/c3_bulletproof_10d.py    10-D quadratic certificate made solid: proof + cross-check + robustness
experiments/c4_energy_roa.py         transient-energy region (large but the pure energy fn is invalid for lossy; superseded by c5)
experiments/c5_certified_roa.py      RIGOROUS 10-D certificate: energy+cross-term, omega-eliminated to 5-D, interval-BaB proof
src/energy_cert.py, src/interval_bab.py   the combined Lyapunov + sound branch-and-bound
results/*.json         the numbers
paper/manuscript.tex(.pdf)      IEEE Transactions-style manuscript
paper/manuscript_nmi.tex(.pdf)  Nature Machine Intelligence-style manuscript
RESEARCH.md            the log, literature, honesty status (Sec 6b = 10-D reached, Sec 6c = bulletproofed,
                        Sec 10 = SOS cross-check + shape/radius decomposition, Sec 11 = second topology)
```

**10-D status: operator-scale region PROVEN (c5).** Using the exact transient-energy Lyapunov
plus the c3 cross term, with omega eliminated in closed form (10-D -> 5-D condition h(delta)<0),
sound interval branch-and-bound PROVES V_dot < 0 for all frequencies over |phi_i| <= 74.5 deg per
machine on the true lossy dynamics (339k boxes, 201s). The certified invariant region of attraction
reaches ~38 deg (worst direction) to ~47 deg (median) of angle swing (c_roa=0.53) -- real post-fault
transient-stability territory. The earlier small-region result (c3, a 1-deg quadratic ball) was
certifier looseness; tight per-box interval bounds closed the gap so the proven region equals the
sampled region. Honest caveats (not the headline): per-machine box, one operating point (c3
robustness not re-run on the large region), eps=0.3 fixed. See RESEARCH.md Sec 6f.

## Run

Requires the `cnl-work` sibling directory (physics + saved equilibrium) and numpy/scipy.

```
cd experiments
python c1_sweep.py        # deterministic, sub-second, writes results/c1_sweep.json
```

`python ../src/compositional.py` prints the full 20-D verdict on its own;
`python ../src/system_bridge.py` prints the linearization sanity checks.

## Status

Rung 0 (linear/quadratic compositional certificate) runs and is honest, cross-checked
against an independent SOS/Positivstellensatz verifier (0 contradictions), and reproduced
on a second, independently-built topology. See `RESEARCH.md` for the full negative-result
ledger: what was tried and did not work is reported alongside what did.
