# compositional-grid-certs

**[Project page](https://sehajr-singhs.github.io/compositional-grid-certs/)**

Compositional stability certificates for the lossy IEEE New England 39-bus swing model
(Kron-reduced to its 10 generator buses), the sibling to `cnl-work`. Where `cnl-work`
proves one Lyapunov function over a 2N-D box by branch-and-bound (cost exponential in
dimension), this splits the grid into N per-generator 2-D subsystems, certifies each
locally, and composes them with a single linear-algebra coupling test (cost polynomial
in dimension).

> **Correction (December 2026).** A soundness audit of the interval branch-and-bound behind the large-signal
> numbers found three problems in how the certificate was assembled (the sublevel threshold, the model the
> Monte-Carlo ground truth simulated, and floating-point / NaN handling). The earlier 24.8% coverage figure, and
> the coverage numbers in `paper/manuscript*.pdf` and `RESEARCH.md`, are **retracted**. After correction, on three
> two-machine angle slices of the 39-bus system the certified sublevel sets cover **22.8%** (physics cross term)
> and **23.0%** (learned cross term) of the stable initial conditions, with zero certified-unstable points, so the
> learned term's advantage on the 39-bus system is negligible. On the WSCC 9-bus system the corrected figures are
> **23.8%** and **29.8%**.
> Audited paper: https://sehajr-singhs.github.io/papers/compositional-transient-certificates-audit.pdf

What still stands: a decentralized dissipativity composition certifies the linearized lossy interconnection on
nested grounded subsystems up to 18 states, where worst-case small-gain composition fails beyond 4; and a learned
*scalar* correction can't cancel the lossy coupling (the residual it would need to cancel is rotational), which is
why the learned term is a vector cross term. `RESEARCH.md` is the original research log and predates the audit.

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

**10-D status (pre-audit log, superseded by the correction at the top).** Using the exact transient-energy Lyapunov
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
