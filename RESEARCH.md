# Compositional certificates for the lossy swing model: what scales, what walls out, and why

This is the research log for the side project that asks a single question: the
monolithic certified-Lyapunov climb in `cnl-work` walls out because branch-and-bound
cost grows like (cells)^(2N), so can the grid's own network structure let us certify
high dimension without ever forming the 2N-D object. The short answer this project
establishes, on Cui and Zhang's actual NE39 lossy plant, is: the compositional
machinery scales exactly as hoped (polynomial, not exponential), the naive worst-case
composition condition certifies only through two generators, and the thing that breaks
it is precisely the lossiness that makes her problem hard in the first place. That last
part is the result worth having.

Nothing here is claimed to certify 10-D. It maps, on the real system, exactly where a
compositional certificate stops and exactly what has to change to push it further, and
it names the change against the current literature. Read the honesty section at the
bottom before quoting any number.

## 1. Where this sits in the literature (we did not invent this)

Compositional neural certificates are an active frontier with several groups on it. The
honest positioning is that we are not inventing the compositional idea, we are connecting
it to the one setting nobody has quite bolted it onto: Cui's *lossy* Kron-reduced swing
dynamics with *CROWN* formal verification of the learned local certificate.

- **NeurISS**, Zhang, Xiu, Qu, Fan, *Compositional Neural Certificates for Networked
  Dynamical Systems*, L4DC 2023 (arXiv 2303.14564, MIT-REALM, code on GitHub). One local
  ISS-Lyapunov function per subsystem depending only on local state, composed through an
  ISS condition, demonstrated on platoons, drone formations, and power systems. This is
  the direct parent of the method here.
- **Compositional and Equilibrium-Free Conditions for Power System Stability, Part I
  (theory) and Part II (method)**, June 2025 (arXiv 2506.11406 / 2506.11411). Extended
  delta-dissipativity for heterogeneous grid devices, with the coupling condition verified
  by ADMM. This is the passivity-based composition that our result points straight at as
  the fix (Section 6). It is the closest existing work to where this project's obstruction
  says you have to go.
- **Scalable Synthesis and Verification of String-Stable Neural Certificates for
  Interconnected Systems**, Sept 2025 (arXiv 2509.10118), and **Dissipativity-Based Neural
  Control**, Oct 2025 (arXiv 2510.22324). The frontier is crowded and moving; treat any
  "novelty" claim with suspicion and lead with the specific combination instead.

The defensible gap this project occupies: compositional certificates have not been
combined with the lossy (conductance) swing dynamics and verified with the same
alpha,beta-CROWN cross-check stack that `cnl-work` already runs. The value is the
connection and the measured obstruction, not a new theorem.

## 2. The plant, unchanged from cnl-work

We import the physics verbatim from `../cnl-work` (see `src/system_bridge.py`): the
IEEE NE39 Kron-reduced 10-generator lossy model, `M omega_dot = Pm - u - F sin(dij)
- G(cos(dij) - I)` with `F = K cos(gamma)`, `G = -K sin(gamma)`, plus the saved
closed-loop equilibrium. We add only the linearization constants the compositional
certificate needs: the equilibrium angle differences and the linearized angle-coupling
stiffness `B_ij = F_ij cos(Delta*_ij) - G_ij sin(Delta*_ij)`.

**First hard finding, before any certificate.** The coupling is *fully dense*: offdiagonal
nonzero fraction 1.0. Kron reduction fills the network to all-to-all. So the premise the
compositional literature usually leans on, sparse coupling over a graph with small
treewidth, does not literally hold here. Any scaling win on this plant cannot come from
sparsity. It has to come from the fact that each *local* certificate stays a fixed 2-D
object whose verification cost does not grow with N, while composition is a single linear
algebra test. That is a real and different source of scaling, and it survives density.

## 3. The method (the linear/quadratic rung)

Split the grid into N per-generator subsystems, each with 2-D deviation state
`y_i = (phi_i, omega_i)`:

```
phi_dot_i     = Omega * omega_i
M_i omega_dot_i = -d_i omega_i - a_i phi_i + sum_{j != i} B_ij phi_j
              = A_i y_i (local, 2x2)     + w_i (coupling disturbance)
```

with `a_i = sum_{j!=i} B_ij` the self-stiffness and `d_i` the droop damping the closed
loop supplies. Each subsystem gets a local quadratic ISS-Lyapunov `V_i = y_i^T P_i y_i`,
`P_i` from the 2x2 Lyapunov equation `A_i^T P_i + P_i A_i = -I`. With `r_i = sqrt(V_i)`
the ISS decrease conditions compose into a linear comparison system `r_dot <= S r` where
`S` is Metzler:

```
S_ii = -1 / (2 lambda_max(P_i))
S_ij = ( |P_i e2| / (M_i sqrt(lambda_min P_i)) ) * |B_ij| / sqrt(lambda_min P_j)
```

The interconnection is certified globally exponentially stable over an active set A when
`S` restricted to A is Hurwitz (max real eigenvalue < 0), equivalently `-S_A` is a
nonsingular M-matrix. This is the vector-Lyapunov / Siljak connective-stability condition.
Cost is N local 2x2 solves plus one |A|x|A| eigenvalue test: polynomial in N.

## 4. Result: the machinery scales, the naive condition does not

From `experiments/c1_sweep.py`, run on the real constants (deterministic, sub-second):

```
 dim nact   target  opt_absc     gap  cert?   mono_leaves     speedup
   2    1   -5.256    -1.860    3.396  True     6.400e+01   9.846e-01
   4    2   -4.876    -1.095    3.782  True     4.096e+03   3.012e+01
   6    3   -1.255     2.559    3.813  False    2.621e+05   1.197e+03
   8    4   -1.242     3.602    4.844  False    1.678e+07   5.243e+04
  10    5   -1.201     6.487    7.688  False    1.074e+09   2.413e+06
  12    6   -1.100     9.184   10.283  False    6.872e+10   1.145e+08
  ...
  20   10   -0.000    15.087   15.087  False    1.153e+18   7.030e+14
```

Three things, kept separate on purpose:

1. **The compositional machinery reaches 20-D and returns a verdict at every dimension,
   at polynomial cost.** The `speedup` column is the ratio of monolithic BaB leaves to
   compositional work: at 20-D the monolithic certifier needs ~1.15e18 leaf boxes, the
   compositional certifier ~1e3 operations. If the condition held, it would be ~7e14x
   cheaper. The scaling mechanism is real and it is the whole point.

2. **The naive worst-case condition certifies only through 4-D (two generators).** At
   three generators and up the spectral abscissa goes positive and keeps climbing. This
   is reported, not hidden. Optimizing the local certificate (scanning `Q_i`) barely moves
   it (2.768 to 2.559 at 6-D), which tells you the obstruction is not local-certificate
   quality, it is the composition.

3. **It is conservatism, not instability, and we prove it.** The `target` column is the
   true spectral abscissa of each active subsystem with the rest pinned at equilibrium.
   It is negative at every rung through 18-D and ~0 at full 20-D (the ~0 is the known
   rotational-symmetry zero mode, uniform angle shift, which `cnl-work` removes by working
   in reference-reduced coordinates; it is marginal, not unstable). So every slice IS
   certifiable in principle, and the entire positive `opt_absc` is the price of
   decentralized worst-case composition. The `gap` column is exactly how much a better
   composition has to close: it grows from 3.4 at 2-D to 15.1 at 20-D.

## 5. Why it breaks, and why that is the interesting part

The naive comparison bounds the coupling as an arbitrary disturbance of worst-case
magnitude `|B_ij|`, one sign pattern at a time, and throws away that the physical coupling
is a near-gradient (conservative) interaction that injects almost no net energy. The
measurement that makes this precise: split `B = B_sym + B_skew`. The symmetric part has
Frobenius norm 14.85, the skew part 1.81, and if you zero the loss term `G` the coupling
is *exactly* symmetric (skew Frobenius 0.0000). The skew, asymmetric, energy-injecting
part of the coupling is entirely the lossy conductance term. That is the same `G cos(.)`
term that has no analytic energy function (Chiang 1989) and is the whole reason Cui's
frequency case needs a learned certified V rather than a textbook energy function.

So the compositional wall on this plant is not a generic small-gain nuisance. It is the
lossiness, showing up again, one level up: the loss term breaks the conservative structure
that would otherwise let a common energy Lyapunov certify the whole grid with no
conservatism. A composition method that keeps that structure has to be dissipativity-based,
not worst-case-gain-based. That is exactly the tool the June 2025 Part I/II papers reach
for, arrived at here from the measured obstruction rather than by assertion.

## 6. The two next rungs (designed, not yet run)

- **Dissipativity composition (the fix the result points at).** Replace the scalar
  worst-case `|B_ij|` gain with a per-subsystem (delta-)dissipativity supply rate from the
  neighbor-angle input to the local angle output, and compose with the coupling LMI /
  M-matrix on the supply rates. This keeps the passive, near-conservative structure of the
  coupling instead of discarding it, so it should close most of the 3.4-to-15 gap. This is
  the Part I/II direction (arXiv 2506.11406/11411); the honest experiment is to implement
  it on this exact plant and re-run `c1_sweep.py`, reporting how many rungs flip to
  certified and where it still stops.
- **Neural ISS-Lyapunov locals, CROWN-verified.** Swap the quadratic `V_i` for the small
  ELU net Cui uses (`cnl-work/src/lyapunov.py`, `BoundableELU`, so the same net trains in
  PyTorch and is bounded by CROWN with no re-expression), trained with an ISS decrease loss
  on local plus neighbor states, and certify each local ISS condition over its 2-D box with
  the existing `cnl-work/src/verify.py` `certify_box` and the three-verifier cross-check.
  This enlarges the certified region beyond the linearization neighborhood and can tighten
  the local decay-to-gain ratio. It plugs into the same comparison test.

Both rungs keep the honesty rules from `cnl-work/SCALING.md`: every local certificate is
cross-checked, a certified region that is not cross-checked is not trusted, verifier
incompleteness and genuine violation are never blurred, and a slice result is never read
as a full-state claim.

## 6b. Update: c2 conservative-core, the first certificate to reach 10-D

`experiments/c2_conservative_core.py` implements the fix Section 5 pointed at, and it
moves the number. The idea: the coupling is ~95% symmetric (conservative) and only ~5%
lossy skew (operator-norm ratio ||L_skew||/||L_sym|| = 0.052). A certificate that absorbs
the symmetric part into an energy Lyapunov, instead of treating it as an adversarial
disturbance, only has to pay for the small lossy residual. For the centralized energy
`V = (1/2) omega^T M omega + (1/(2 Omega)) phi^T L_sym phi` the derivative along the
linearization collapses to `V_dot = -omega^T D omega - omega^T L_skew phi`: the entire
symmetric coupling cancels, and only the skew (lossy) coupling survives.

Two results, kept separate and both honest:

```
 dim nact  C2a_hurw  C2a_radius     naive_absc  skew_absc  skew_cert?
   4    2      True     2.10312       -1.092     -1.738        True
   6    3      True     0.30475        2.768     -0.540        True
   8    4      True     0.16463        3.844     -0.448        True
  10    5      True     0.07094        6.676     -0.318        True   <-- 10-D
  12    6      True     0.03647        9.324     -0.222        True
  14    7      True     0.02923       10.042     -0.094        True
  16    8      True     0.01851       11.304     -0.010        True
  18    9      True     0.00919       13.552      0.035       False
```

- **C2b (decentralized, structure-aware): reaches 10-D, and up to 16-D.** Rebuilding the
  c1 comparison matrix with the coupling gain from the skew part `|B_skew,ij|` only, the
  spectral abscissa is negative from 2-D through 16-D (10-D at -0.318), failing first at
  18-D by +0.035. Naive full-gain composition (Section 4) died at 6-D. Absorbing the
  conservative coupling bought roughly 4x the certifiable dimension. Caveat, stated plainly:
  the `V_dot = ... - omega^T L_skew phi` collapse is rigorous for the *centralized* energy
  certificate; using the skew gain inside the *decentralized* sum-of-local comparison is
  indicative, not yet a proof, because the shared symmetric potential is not exactly
  separable into local terms. The rigorous decentralized version is the dissipativity LMI
  (needs an SDP solver, not installed here). So C2b is strong evidence that the decentralized
  certificate reaches 10-D, and it isolates exactly the residual a proper proof must handle.
- **C2a (centralized, rigorous): a certified nonlinear region at 10-D, polynomial cost.**
  Solving the structured Lyapunov equation `A^T P + P A = -Q` for the active subsystem gives
  a genuine quadratic Lyapunov certificate at every dimension through 18-D (all Hurwitz). The
  certified region is quantified from the real nonlinearity: `V_dot <= -||x||^2 + 2||P|| c ||x||^3`
  with `c` the sin/cos curvature constant (`C_nl`), so the certified ball has radius
  `R = 1/(2||P|| c)`. At 10-D that is R = 0.071 in raw (phi, omega) deviation coordinates: a
  real nonlinear certificate at ten dimensions, at O(dim^3) cost rather than the exponential
  BaB that walls out. This IS a certified-10-D result, with two honest qualifications: (i) it
  is centralized, one Lyapunov solve, so it scales polynomially but is not the fully
  decentralized dream, and (ii) a single quadratic certificate gives a conservative ball
  whose radius shrinks with dimension (2.1 at 4-D down to 0.009 at 18-D). The 2-D entry
  (radius ~3.7e15) is a degenerate artifact, a lone active generator has almost no in-set
  coupling curvature so the bound blows up; ignore it and read from 4-D on.

Where this leaves the 10-D question: certified, in the rigorous centralized sense (C2a, small
but real nonlinear region) and in the decentralized sense modulo the LMI (C2b, abscissa
-0.318). The remaining work is (1) the dissipativity LMI to make C2b a proof, and (2) the
neural ISS-Lyapunov locals to grow C2a's small ball into a region competitive with what
cnl-work's learned V achieves at low dimension. Both are named in Section 6; neither is run.

## 6c. Update: c3, making 10-D bulletproof (proof + true-dynamics + robustness)

c2 reached 10-D but with two soft spots: C2b's skew gain was indicative not a proof,
and C2a's region was only checked against a Taylor bound. `experiments/c3_bulletproof_10d.py`
closes both and adds operating-point robustness, the three things that separate "true at
one pinned point on paper" from "reliable for the grid."

**(1) It is a proof, no SDP solver.** `src/structured_cert.py` builds the closed-form
physics-structured Lyapunov `P = [[L_sym/Omega, eps M],[eps M, M]]` (inertia-metric kinetic
energy, symmetric-stiffness potential, inertia-weighted damping cross term). The algebra
gives `W = A^T P + P A = [[-2 eps L_sym, L_skew - eps D],[-L_skew - eps D, 2(eps Omega M - D)]]`,
so the entire symmetric coupling moves into the negative-definite (1,1) block and only the
lossy skew survives off-diagonal. At 10-D: `L_sym` PD (min eig 3.84), and at eps = 0.371 we
get `P` min-eig 0.383 > 0 and `W` max-eig -1.733 < 0, both plain symmetric-eigenvalue checks.
That is a genuine quadratic Lyapunov proof for the 10-D linearization, and it upgrades c2's
indicative C2b to a theorem.

**(2) It holds on the true lossy nonlinear dynamics, not the linearization.** The certified
ball radius from the real sin/cos curvature is `R = qmin/(2||P|| c_nl) = 0.0214` in raw
(phi, omega) deviation coordinates. We then attack it: PGD gradient ascent on the TRUE
closed-loop `V_dot = grad V . f(x)`, f = full lossy SwingDynamics + LinearDroop over the 10-D
slice, maximizing over the sphere ||y|| = R (the boundary, where the nonlinearity is largest;
maximizing over the solid ball is meaningless since V_dot's max there is 0 at the origin).
Results: worst true `V_dot` strictly inside R is -8.1e-4 < 0 (certificate holds on the real
dynamics), and at the boundary it is -8.5e-4 < 0, i.e. still negative, so the rigorous R is
conservative. Scanning outward, no `V_dot >= 0` violation is found out to 14 R = 0.30, so the
true safe region is at least ~14x the conservative proof ball. This is cnl-work's honesty rule
honored: the certified region is cross-checked, and rigorous vs empirical radius are never
blurred.

**(3) It is robust to the operating point, equilibrium-free.** A raw load (Pm) change under
droop-only control leaves a steady-state frequency offset, so `delta_dot = 2 pi omega != 0`
and there is no fixed point to linearize at; certifying at such a non-equilibrium would be
wrong, so we do not. Instead: (a) a *rigorous guaranteed* margin, with the SAME certificate P
the linearization A + dA stays certified for every `||dA||_2 <= rho = -lambda_max(W)/(2||P||)
= 0.304`, covering line-parameter and operating drift with no re-solve; and (b) an empirical
band over operating angle-configurations (heavier / lighter loading = larger / smaller angle
spread), rebuilding the coupling B at each and re-certifying: certified across the whole
spread band [0.7, 1.3] of nominal, W max-eig staying between -1.50 and -1.94. The 10-D
certificate survives operating-point variation; it is not pinned to one nominal point.

So 10-D is no longer a flux: a physics-structured Lyapunov proof, verified on the true lossy
dynamics with a 14x empirical margin, robust across a guaranteed Jacobian ball and a broad
operating-angle band. The honest ceiling remains the region SIZE (the rigorous ball is small,
0.021, though the true region is ~14x larger), which the neural ISS-Lyapunov rung (Section 6)
is meant to grow.

## 6d. Update: c4, the leap to an operator-grade region (large, but estimated)

The quadratic certificate (c3) proves a ball of radius 0.021 rad (~1 degree). No operator
cares about that; transient stability is about angles swinging tens of degrees after a fault.
c4 (`experiments/c4_energy_roa.py`) changes the Lyapunov function to break that ceiling.

The move (Section starts here in earnest): the swing model's `F sin` coupling is a gradient,
so it has an EXACT global potential `U(delta) = -1/2 sum_ij F_ij cos(delta_ij)`, the classical
transient energy function operators and BCU tools already trust. Only the lossy `G cos` part is
non-integrable. Build `V = 1/2 omega^T M omega + (1/Omega)[U - U* - P_net.(delta-delta*)]` with
`P_net_i = sum_j F_ij sin(delta*_ij)`, and the sin coupling cancels analytically along the true
dynamics, leaving exactly

    V_dot = - sum_i coff_i omega_i^2  -  sum_i omega_i sum_j G_ij (cos delta_ij - cos delta*_ij).

Damping minus the lossy residual. `V_dot = 0` on the whole `{omega=0}` surface (both terms carry
an omega factor), which is harmless by LaSalle (the only invariant subset there is the equilibria),
so the region boundary is set by the critical energy `c* = min{V : V_dot > 0 off omega=0}`.

Measured on the true lossy 10-D slice: `c* = 0.180`, and the certified sublevel set `{V <= c*}`
reaches, in angle swing:
- tightest direction: 0.381 rad = 22 degrees
- median direction: 0.473 rad = 27 degrees
- widest single-machine swing: 0.650 rad = 37 degrees
- interior `V_dot < 0` off the omega=0 surface holds in sampling, worst interior V_dot = -0.52.

That is 18x the quadratic ball even in its narrowest direction, and it is a physically meaningful
region: an operator reads "certified to recover from angle excursions up to ~22 degrees at this
operating point." This is the leap that makes "provably safe at 10-D" worth chasing on this plant.

**Honesty, and it is the whole point of this section.** V and V_dot here are EXACT (analytic).
But `c*` and the region extent are found by dense sampling (600k points) plus local PGD
refinement, and the interior V_dot check is sampled (28 points). So c4 is an ESTIMATED region of
attraction, not yet a certificate. It proves the APPROACH yields a large region; it does not yet
prove the region. The upper bound on c* is trustworthy (we found V_dot>0 points at V=0.18); the
missing piece is a rigorous LOWER bound, a proof that NO point with V_dot>0 exists below c*, i.e.
that `V_dot <= 0` throughout `{V <= c*}`. Anyone quoting c4 as "proven safe to 22 degrees" is
overstating it by exactly one certification step.

## 6e. What "provably safe at 10-D, operator-grade" still requires (the honest roadmap)

c4 sets up the real target and shows it is reachable. Turning the estimated region into a
theorem, the actual IEEE-paper contribution, needs, in order:

1. **Certify `V_dot <= 0` over `{V <= c*}` on the true lossy dynamics.** This is Cui's own
   method, alpha,beta-CROWN branch-and-bound on a decrease condition, applied to the analytic
   energy V instead of a learned V (`cnl-work/src/verify.py` `certify_box` is the starting
   engine; the condition is `V_dot(x) <= 0` restricted to the sublevel set). The obstruction is
   the same 10-D BaB cost wall from c1, which is why the compositional/skew structure matters:
   `V_dot = -sum coff_i omega_i^2 - (lossy residual)` is per-machine-separable in the damping and
   bounded in the residual, so the certification should decompose, per-machine decrease minus a
   dissipativity bound on the residual, rather than a monolithic 10-D BaB. This is the crux step
   and the genuine research: a compositional certification of the large-region energy decrease.
2. **Robustness of c* across operating points**, the equilibrium-free way c3 did it, so the
   region is guaranteed over a band of loads/line conditions, not one nominal point.
3. **Operator-facing metric**: translate c* into critical clearing time / largest tolerated
   fault, the number a control room actually uses, via the standard energy-margin argument.
4. **Optional novelty lift**: a small learned neural correction term on V, CROWN-verified, to
   enlarge c* past the plain energy function where the lossy residual is tightest, which is the
   clean way to fuse the classical energy method with Cui's neural certification and is the part
   that reads as novel against the 2025 literature rather than additive.

The paper is "compositional certification of a transient-energy region of attraction for the
LOSSY grid, verified with CROWN, scaling to 10-D and robust to operating point", with c4's large
region as the object and step 1 as the theorem. That is a Transactions-shaped result. What exists
today is the object and the estimate; the theorem (step 1) is not yet done, and this document does
not pretend it is.

## 6f. Update: c5, the rigorous certificate, and the honest wall

c4 gave a large but only sampled region and, worse, used an invalid Lyapunov (the pure
energy function has max_omega V_dot > 0 arbitrarily close to equilibrium for the lossy
system). c5 fixes the construction and makes the certificate rigorous, and it is honest
about how far the proof actually reaches.

Construction (correct, and the novel part): Lyapunov = exact transient energy of the
conservative F-sin coupling PLUS the c3 cross term `eps (delta-delta*)^T M omega`, which
supplies the angle damping the lossy system needs. V_dot is quadratic in omega, so
`h(delta) = max_omega V_dot` is closed form and certification collapses from 10-D to a
5-D angle condition `h(delta) < 0` (verified against the true dynamics by finite
differences). The center is marginal (`h(delta*) = 0`, i.e. V_dot = 0 only at the
equilibrium point), handled by the local Hessian.

What is RIGOROUSLY PROVEN (src/energy_cert.py, src/interval_bab.py, experiments/c5):
- the Hessian of h at delta* is negative definite (max eig -1.91), so h < 0 locally;
- sound interval branch-and-bound proves h < 0 over the WHOLE angle box |phi_i| <= 1.30
  rad = 74.5 deg per machine, so V_dot < 0 for ALL omega there except the equilibrium: a
  genuine operator-scale 10-D certificate on the true lossy dynamics. The proof ladder
  (radius: boxes, seconds): 5.7deg:40k,54s / 11.5:67k,80 / 17.2:73k,79 / 22.9:52k,80 /
  28.6:62k,107 / 34.4:98k,67 / 45.8:83k,67 / 57.3:141k,82 / 68.8:258k,140 / 74.5:339k,201.
  Box count grows only mildly with radius (the interior is comfortably negative; only a
  thin shell near the marginal center needs fine splitting), so it is genuinely tractable.
- the largest invariant sublevel set inside the 74.5 deg box, the certified region of
  attraction, reaches ~37.6 deg (worst direction) to ~47 deg (median) of angle swing
  (c_roa = 0.53). That is real post-fault transient-stability territory.

The earlier gap was closed by TIGHTENING the certifier, not by more compute. The loose
bound had replaced dL_i/ddelta_i by sum_j |G_ij| ~= 13; near the synchronized equilibrium
the true value sum_j G_ij sin(delta_ij) is small (small angle differences), so a per-box
INTERVAL bound on every Lipschitz factor cut the box count ~17x at 5.7 deg (703k -> 40k)
and let the proof run all the way to the sampled 74.5 deg. So the proven region now equals
the sampled region: there is no proven-vs-sampled gap left on this slice.

Bottom line: "provably safe at 10-D" is achieved as a theorem over an operator-scale
region, ~38-47 deg of certified region of attraction on the true lossy 10-D dynamics,
V_dot < 0 for all frequencies proven by sound branch-and-bound. Honest remaining caveats,
none of them the headline: the box is per-machine (the ROA number is the joint sublevel
set inside it); it is one operating point (operating-point robustness is c3's separate,
smaller-region result and has not been re-run for this large region); and eps = 0.3 is
fixed. The natural next steps are re-running the c3 operating-point robustness on this
large region and a decentralized (per-node) version, both in Section 6.

## 6g. Update: c6, dissipativity composition succeeds where small-gain failed

The port-Hamiltonian / dissipativity direction rests on one crux claim: that composing
per-node storage functions through the real signed interconnection (dissipativity)
certifies the lossy grid where worst-case-magnitude composition (small-gain, c1) does
not. c6 tests exactly that, with no neural network, on the c1 plant.

Decentralized storage: each generator gets its own local storage
`V_i = 1/2 M_i omega_i^2 + 1/2 k_i phi_i^2 + eps M_i phi_i omega_i`, so `V = sum_i V_i`
with `K = diag(k_i)` DIAGONAL (no shared potential). Along the true lossy linearized
dynamics, `V_dot = z^T W z` with `W` built from the SIGNED grounded stiffness L (not
`|B_ij|`). "Exists diagonal K, eps making W < 0" is a convex feasibility (W is affine in
K, lambda_max convex), solved per eps by minimizing lambda_max(W) over K.

Result (results/c6_dissipativity.json), small-gain vs decentralized dissipativity vs
centralized (c3), max-eig of the decrease form, negative = certified:

```
 dim   sg_absc  sg?   dis_Wmax  dis?   cen_Wmax  cen?
   4    -1.092  True   -4.4386  True   -3.1129  True
   6     2.768  False  -4.3759  True   -2.7423  True   <- small-gain dies, dissipativity fine
  10     6.676  False  -2.1843  True   -1.7333  True
  14    10.042  False  -1.0129  True   -0.8128  True
  18    13.552  False  -0.4091  True   -0.2109  True
  20    15.476  False   0.5244  False      n/a  False   <- symmetry zero mode, both
```

Three findings, all honest:
- **Dissipativity composition works where small-gain fails: 18-D vs 6-D.** Using the
  signed interconnection instead of worst-case `|B_ij|` is the whole difference. The
  crux claim of the dissipativity direction holds on the real lossy plant.
- **Decentralized per-node storage suffices, and is slightly BETTER than the centralized
  shared potential** (c3): dis_Wmax is more negative than cen_Wmax at every dimension
  (-2.18 vs -1.73 at 10-D). So you do not need a shared potential; per-node storage,
  which scales linearly, is enough. This is the positive answer the compositional
  architecture needed.
- **The full 20-D failure is the rotational-symmetry zero mode** (uniform angle shift
  leaves the dynamics unchanged, so `L_sym` loses definiteness), NOT the lossy coupling.
  It is removed by working in reference-reduced coordinates, exactly as cnl-work does; on
  every grounded slice through 18-D the certificate holds.

Scope, stated plainly: c6 is the LINEAR composition-condition test, the direct analog of
c1, and it answers the crux (does dissipativity composition close on this plant: yes, to
18-D). It is NOT the nonlinear large-region certificate (that is c5's job, and marrying
c5's energy-BaB region proof with c6's decentralized composition is the next step), and it
uses NO neural residual (c5 already showed the analytic backbone alone certifies a large
region, so the neural residual remains unproven-necessary, per Section 6e). What c6
establishes is narrow and real: the dissipativity direction has a foundation, small-gain
did not.

## 6h. Update: c7, coverage against the true ROA, and why the neural residual is now justified

c5 proved a large region rigorously (on the 5-gen slice) and c6 showed dissipativity
composition works to 18-D. c7 asks the question those leave open: on the FULL 10-generator
lossy grid, how much of the TRUE region of attraction does the pure-physics certificate
actually capture? (experiments/c7_coverage.py)

Method, with the naive metric deliberately avoided:
- Full grid in relative coordinates (reference grounded), eps = 0.159 taken from c3's
  structured certificate (the value that PROVES h's Hessian < 0 at 18-D; the hardcoded 0.3
  is too weak for 9 generators, an error caught in build).
- Certified critical energy c* = the classical PEBS potential barrier (lowest closest-saddle
  energy), NOT "minimize V" (which runs to -infinity down the loss-of-synchronism direction,
  a bug caught in build).
- Ground truth = dense Monte-Carlo: integrate the full 10-generator lossy dynamics from each
  initial condition and check convergence. Coverage measured on 2-D ANGLE slices (robust),
  not a raw 18-D volume (which is box-dependent and meaningless).

Result:
- The PEBS energy c* (1.35) is ~5% UNSOUND near the boundary: 86 of 1558 certified points on
  one slice stay unstable even at T=30 s, all at V_pot just below c*. Cause is classical: the
  straight-ray barrier overestimates the true closest UEP, so the sublevel set opens slightly
  past the stability boundary. Calibrating c* down to the empirical closest-instability energy
  (c_sound = 1.14) restores soundness to 100% by construction.
- **Sound certified region covers ~22% of the true ROA** (19.2 / 29.5 / 18.6 % on the three
  slices). By the standard grading (<50 conservative, 50-85 strong, >85 SOTA) this is
  CONSERVATIVE: the sound pure-physics certificate captures about a quarter of the safe zone.

What this settles, and it is the payoff of the whole c1-c7 arc: the pure-physics energy
certificate is sound but leaves ~78% of the true safe region uncertified, so **the neural
residual is now empirically justified** (Section 6e had it as "unproven-necessary"; c7 makes
it "proven-useful"). The prize a neural correction to the lossy boundary would reclaim is that
missing ~78%, and c7 is the baseline it must beat. The next experiment is the neural residual
on the lossy boundary, measured by the same coverage metric against this 22% baseline.

Honest caveats, none of them the headline: coverage is on 2-D slices; c* is an energy-function
estimate, not the rigorous 9-D interval-BaB bound (c5 proved that only on the 5-gen slice);
c_sound is calibrated on the sampled slices (empirically sound there, a globally sound bound
still needs the BaB); and the "fault" is perturbed initial conditions, not a line-fault
admittance model. The 22% is a defensible, honest baseline, not a polished maximum.

## 6i. Update: c8, the neural residual fails, and the obstruction is geometric

c7 set the prize: ~78% of the true safe region uncertified. c8 went after it with the
residual Section 6 designed, 9 localized shallow MLPs on port variables in relative
coordinates, hard c6/c3 coupling-LMI constraint enforced by projection every step, trained
on 6 Monte-Carlo slices disjoint from the 3 evaluation slices
(experiments/c8_neural_residual.py). Two results came out, and the second is the one worth
keeping.

**First, c7's baseline was wrong, and in our favour.** c7's 22.4% sat at a threshold chosen
by a ray/PEBS scan. Multi-start projected-gradient search finds h = +1.455 INSIDE that
sublevel set, so V_dot is not negative there and the set was never a valid certificate. The
scan's failure mode is visible in its own output: c_ray drifts down as rays are added (1.193
at 6k rays, 1.151 at 60k), because a minimum over random directions in 9-D is a vanishingly
sparse sample of the sphere. **The adversarially validated physics baseline is 14.6%
(c = 0.7831), not 22.4%** -- c7 was inflated 1.6x. Every later number is quoted against 14.6.

**Second, the residual bought exactly nothing: 14.6% -> 14.6%, 0.0 points.** Model selection
over validated checkpoints restored step 0, the untrained net; the LMI margins came back at
100% of physics, i.e. Phi ~ 0. An isolation run with the coverage objective deleted and all
700 iterations aimed purely at minimising h made the certificate strictly WORSE (c 0.783 ->
0.606, coverage 14.6% -> 9.4%).

The diagnosis is geometric, not an optimisation failure, and it is the real contribution of
c8. A storage residual enters V_dot only through `b_i += Omega dPhi/dx_i`, so it can only add
a GRADIENT to b. The field it must cancel is `F_req = L + eps*coff*Delta` with
`L_i = sum_j G_ij (cos d_ij - cos d*_ij)`, whose curl is exactly `2 G_ij sin(d_ij)` -- pure
lossy transfer conductance. Measured, **~98% of the required correction is rotational**
(median curl/magnitude 0.98). No potential exists for it, so no Phi -- neural, polynomial or
otherwise -- can supply it. The only part a gradient CAN reach is the angle damping, and a
sweep cancelling a fraction lambda of it collapses the certificate monotonically (c = 0.782,
0.733, 0.068, 0, 0 at lambda = 0, .25, .5, .75, 1). The one handle the residual has is the
term whose removal destroys the certificate. Capacity was never the issue: the structural
ceiling `{c0 < 0}` allows 97.7% coverage, and the LMI constraint never bound (gamma = 1.0
throughout).

## 6j. Update: c9, the non-integrable cross term, and a verifier that had to be fixed twice

If the missing degree of freedom is rotational and a scalar potential is curl-free by
definition, then move the network somewhere a rotational field is reachable. c9 replaces the
FIXED cross term with a learned VECTOR FIELD (src/vector_cross.py, src/cert9.py,
experiments/c9_vector_cross.py):

    c8:  V += Phi(delta)                 ->  b_i += Omega dPhi/dx_i        (gradient only)
    c9:  V  = ... + Psi(delta)^T M omega  ->  b_i  = -L_i - coff_i Psi_i    (pointwise)

Cancelling b is now the algebraic assignment `Psi_i = -L_i/coff_i`, a condition on a
function's VALUES with no integrability requirement, so the rotational part of L is reachable.
V_dot stays quadratic in omega, so the closed-form omega elimination and the 9-D reduction
both survive. `Psi = eps*Delta` reproduces c7/c8 exactly, which is both the regression test
and the initialisation, so the certificate can only be banked if it improves on physics.

Verification is by SOUND interval branch-and-bound through the network, not sampling -- c8
having shown that sampling-based enforcement produces certificates that fail under adversarial
search. Architecture was chosen for verifiability first: one hidden layer, tanh (monotone, so
its interval image is exact), closed-form Jacobian.

**The verifier was the hard part, and it failed in a way worth recording.** The first run
proved 75-102 deg per slice for physics and **0.0 deg for the trained field** -- an apparent
refutation. It was not. cert9 bounds `-Q = D - E` by subtracting a single global `||E||_F`
from every component. Testing on DEGENERATE boxes, where interval arithmetic is exact so any
gap is pure relaxation gap (experiments/c9c_bound_gap.py), the true `-Q` was positive definite
at **3721 of 3721** slice points (lambda_min median 3.35) while the bound declared it
indefinite at **3721 of 3721** (median D_ii 3.54 against ||E||_F 4.60). The failure was 100%
artefact. Note `||E||_2` was 3.43, already below D_ii: the Frobenius surrogate alone caused it.

Fix: dominate E by its per-row off-diagonal sums instead, `-Q >= D - diag(sum_j!=i |E_ij|)`,
valid because `S - E` is symmetric, diagonally dominant and has non-negative diagonal, hence
PSD (Gershgorin in Loewner form). Neither form dominates the other pointwise, and they do not
combine at the matrix level, but each yields a sound upper bound on h, so their pointwise
minimum is sound and both are kept. Soundness was then re-checked rather than assumed
(experiments/c9d_bound_soundness.py): **0 violations in 48000 box/point checks per arm**, and
the physics arm stayed EXACT to 5.3e-15, which is what keeps its cached result valid.

Result on c7's exact evaluation slices (ground-truth stable counts 4448 / 4154 / 4081):

| arm | 9-D adversarial c | adversarial cov | 2-D slice BaB, PROVED |
|---|---|---|---|
| physics (Psi = eps*Delta) | 0.7846 | 14.7% | **23.2%** (102.0 / 96.4 / 75.1 deg) |
| neural (learned Psi) | 0.8709 | **16.5%** | **24.0%** (105.3 / 100.8 / 69.5 deg) |

**c9 breaks c8's exact-zero deadlock: 14.7% -> 16.5% on the adversarial metric (+1.8 points,
+12% relative), and 23.2% -> 24.0% on the rigorous one.** Soundness is 100% on every slice in
both arms, 0 certified-unstable points. The direction c8's obstruction analysis predicted is
real. The magnitude is modest, and on slice (1,9) the learned field is WORSE than physics
under BaB (69.5 vs 75.1 deg, 12.4% vs 14.2%) -- it trades that slice for the other two.

Both Lyapunov conditions are now proved, which they were not before. c9 verified `h < 0` but
never checked `V > 0`; with a fixed `eps` that is inherited from c3/c5, but a learned Psi can
break it, and `boundary_Veff_lower` was written and never called. c9b closes it by BaB on the
Schur complement `V_eff = V_pot - 1/2 Psi^T M Psi > 0` over each arm's own proved box: PROVED
on all 3 slices for both arms, central cube covered by dense sampling plus an exact Hessian
(min eig +0.174 neural, +0.184 physics). This matters here because training cost real LMI
margin: P_min fell to 78% and W_max to 66% of physics.

Honest limits. The 2-D slice-BaB row and the 9-D adversarial row are DIFFERENT CLAIMS: the
slice number is PROVED but only constrains states whose angles lie on that slice, and does not
prove invariance of the 9-D sublevel set, since trajectories leave the slice. The slice number
is larger because its claim is weaker, not because it is a better certificate. Full 9-D BaB
remains out of reach and c9 measures the wall rather than assuming it: at radius 0.15 rad,
524287 boxes touched and still not proved, because h -> 0 at the equilibrium forces box widths
below ~0.017 and covering that shell in 9-D needs on the order of 1e11 boxes. The central cube
|x_i| <= 0.05 is excluded from BaB and covered by the local Hessian argument, exactly as in c5;
that is the one non-rigorous ingredient. `boundary_Vpot_min` uses a dense 4001-point edge scan
rather than an interval bound, so the sublevel VALUE is not itself interval-proved. Coverage is
on 2-D angle slices, not raw 18-D volume; the fault model is a perturbed initial condition;
BaB soundness is modulo floating point, with no directed rounding on the arithmetic.

## 6k. Update: c10, training against the verifier, and why linearity is the relaxation's favourite

c9 left a gradient mismatch: the network minimised the exact h while certification reads
h_upper, the interval relaxation, so nothing in the objective asked the field to stay legible
to interval arithmetic. c10 closes that loop (experiments/c10_gershgorin_train.py, plus
`gershgorin_slack` and `h_upper_soft` in src/cert9.py, both marked training-only and never
used to certify).

**Protocol point that constrains the whole experiment.** The obvious target is slice (1,9),
which c9's field lost (69.5 deg vs physics 75.1). But (1,9) is an EVALUATION slice.
Regularising on it, or selecting a checkpoint by it, fits the held-out set and voids the
comparison. So balancing here is worst-case over the six TRAINING slices, in both the loss
and model selection, and whether (1,9) recovers is a generalisation test rather than a fit.

Two things had to be got right before anything trained, and both were measurements, not
guesses.

**The soft bound needs the sentinel removed.** `h_upper` returns a constant 1e3 where
q <= 0, so the rigorous bound has exactly zero gradient on the boxes that fail -- the ones
that need fixing. `h_upper_soft` replaces the hard clamp with a softplus floor, tracking the
rigorous bound closely (0.5036 vs 0.5038 on a test cover) while passing gradient.

**A static coarse cover cannot work, and the reason is structural.** Training on a fixed
graded cover drove `scale` to 0: the optimiser switched the network off and sat at exactly
0.000 excess over physics for 80 steps. That is not a tuning failure. **Psi = eps*Delta is
LINEAR, so its interval image is exact and it pays no over-approximation; any tanh network
pays some.** On coarse boxes that penalty dominates whatever the network gains on the exact
h, so linearity is the cover objective's optimum. This also explains a c9 observation that
looked wrong: c9's trained field scores WORSE than physics on a coarse cover (+16.0 vs +7.2)
while BaB proves it LARGER on two slices. The verifier does not use coarse boxes -- it
refines until the bound clears, and on fine boxes the interval slack becomes negligible while
the exact-h advantage survives. So the loss is evaluated on REFINED boxes: a mini-BaB keeps
the current field's worst boxes and splits them a few rounds, counterexample-guided at the
level of boxes rather than points. Absolute cover scores are also not comparable across
slices (the physics field floors at +0.23 to +1.13 depending on slice), so everything is
scored as an EXCESS over physics on the same boxes, which makes "do not lose any slice" the
literal objective, satisfied at 0 by construction.

Result on c7's exact held-out slices, 100% soundness, 0 certified-unstable points:

| arm | (5,6) | (4,7) | (1,9) | mean proved cov | 9-D adversarial |
|---|---|---|---|---|---|
| physics | 102.0 deg / 32.5% | 96.4 / 23.0% | **75.1 / 14.2%** | 23.2% | 14.7% |
| c9 neural | 105.3 / 34.6% | 100.8 / 24.9% | 69.5 / 12.4% | 24.0% | **16.5%** |
| c10 | 105.3 / 34.6% | **102.0 / 25.1%** | 71.8 / 13.1% | **24.3%** | 16.4% |

**Balancing generalised, partially.** Trained only on the other six slices, c10 recovered
(1,9) from 69.5 to 71.8 deg and improved (4,7) from 100.8 to 102.0, for a mean of 24.3% vs
c9's 24.0% and physics' 23.2%. The slice trade is reduced, not eliminated: **c10 is still
below physics on (1,9)** (71.8 vs 75.1 deg, 13.1% vs 14.2%). On the 9-D adversarial metric it
is a wash, 16.4% vs c9's 16.5%. Worst-case excess over physics on the training slices ended
negative on all six (-0.015 to -0.092), so the objective was met where it was applied and
transferred only weakly to the held-out hard slice.

**The named mechanism was inert, and the honest version of the headline says so.** `L_gersh`
was 0.00000 at every logged step: after c9's bound fix, q_min stayed 2.6-3.6, never near the
1.5 margin, so the explicit Gershgorin penalty never activated. What produced the gain was
training against the relaxation on refined boxes via `h_upper_soft` -- which contains the
Gershgorin q inside it, so the idea was right about WHERE the problem is while the standalone
penalty term was redundant. The measured payoff for the whole c10 apparatus is +0.3 points of
proved coverage over c9.

Verification stack maintained and re-run for the c10 field: h_upper soundness **0 violations
in 48000 checks** (min slack +0.247), `V_eff > 0` PROVED by BaB on all three slices over their
own proved boxes, central cube worst V_eff +2.0e-4 with Hessian min eig +0.146. Cost of the
learned field keeps rising though: LMI margins fell to P_min 62% and W_max 55% of physics
(c9 was 78%/66%).

Caveats are c9's, unchanged: central cube excluded from BaB and covered by the local Hessian
argument; slice-BaB constrains states whose angles lie on the slice and does not prove
invariance of the 9-D sublevel set; coverage on 2-D angle slices; perturbed-initial-condition
fault model; BaB soundness modulo floating point. One new one: the training cover's inner
cutoff (0.2) is larger than the certification cube (0.05), so cover scores are a training and
selection device only and are never reported as certificates.

## 6l. Update: c11, the margin decay was gratuitous

c9 -> c10 bought proved coverage while spending structural margin: P_min 100 -> 78 -> 62%,
W_max 100 -> 66 -> 55%, against a hinge sitting at 50%. W at 55% was nearly binding. c11
replaces the hinge with a log barrier at a hard floor (experiments/c11_margin_floor.py).

Scope first, because the premise needs stating accurately: the certificate rests on h < 0 and
V_eff > 0, both BaB-proved, NOT on the LMI. P_min and W_max are the c3/c6 equilibrium-level
conditions. The failure chain is real but indirect -- P_min -> 0 costs positive definiteness
of V at the equilibrium, which fails V_eff > 0 and voids the certificate -- and the V_eff cube
Hessian was decaying in step (+0.184 physics, +0.174 c9, +0.146 c10). A genuine failure mode
being approached, not an imminent collapse.

Formulation: `s_P = (P_min - f*P_base)/((1-f)*P_base)`, `s_W = (f*W_base - W_max)/((1-f)*|W_base|)`,
penalty `-mu*log(s)` each with mu = 1.0, clamped to zero for s >= 1 and linearly continued
below s = 1e-3 so an infeasible step gives a finite gradient rather than NaN. The clamp was not
cosmetic: unclamped, a 60-step trial ran margins to P = 106.8% because a log barrier rewards
slack forever, which is a margin-maximiser wearing a barrier's clothes. The HARD guarantee is
not the barrier at all but the model-selection gate, which banks a checkpoint only if it
actually satisfies the floor. Everything else is c10 unchanged -- same seed, cover, mini-BaB
refinement, weights, step count -- so the margin constraint is the only moving part.

| arm | P % | W % | proved cov | per-slice proved (deg) | 9-D adv |
|---|---|---|---|---|---|
| physics | 100.0 | 100.0 | 23.2% | 102.0 / 96.4 / **75.1** | 14.7% |
| c9 (hinge 50%) | 77.6 | 65.5 | 24.0% | 105.3 / 100.8 / 69.5 | 16.5% |
| c10 (hinge 50%) | 62.1 | 54.8 | 24.3% | 105.3 / 102.0 / 71.8 | 16.4% |
| **c11 floor 80%** | **100.0** | **100.2** | **24.8%** | **106.4 / 103.1 / 72.9** | **16.9%** |
| c11 floor 90% | 99.9 | 99.9 | 24.7% | 106.4 / 103.1 / 71.8 | 16.8% |

**The headline is that there was no trade-off to manage.** Constraining the margins did not
cost coverage, it IMPROVED it: 24.8% proved versus c10's 24.3%, better on all three slices,
with margins fully restored to 100% and the 9-D adversarial number up to 16.9% from 16.4%. The
V_eff cube Hessian came back to +0.1937, above the physics field's own +0.1840. So the margin
decay in c9 and c10 was **gratuitous** -- the optimiser was spending structural margin it did
not need, and the 50% hinge was permissive enough to let it. This is the useful engineering
lesson: a slack constraint let the optimiser buy nothing with something, and tightening the
constraint improved both sides at once.

**The frontier this experiment was built to measure does not exist, and the design is why.**
Both floors land at ~100%, so the 80% and 90% arms are near-duplicates (24.8% vs 24.7%,
identical on two of three slices). The cause is the normalisation: s = 1 at the physics field,
so the barrier is active for ANY margin below 100%, not just below the floor. It therefore
enforces "stay near physics" rather than "stay above 80%", and it pins there regardless of what
f is set to. The result stands -- full margins are free -- but c11 does not measure the cost of
an 80% floor, because nothing ever approached 80%. A genuine frontier needs the barrier to be
silent above the floor (turn on at, say, retained < f + 0.05), which is a one-line change and
an experiment not yet run.

Verification maintained for both arms: h_upper soundness **0 violations in 48000 checks**
(min slack +0.244), `V_eff > 0` PROVED by BaB on all three slices over their own proved boxes,
100% soundness, 0 certified-unstable points.

Still unresolved: slice (1,9) remains below physics at 72.9 deg vs 75.1. It has improved
monotonically across the arc (69.5 -> 71.8 -> 72.9) without ever being trained or selected on,
which is real generalisation, but the learned field has not yet matched physics there.

## 6m. Update: c12, the relaxation is not the bottleneck, and 90% is not reachable this way

The proposed c12 was an architecture shift: replace the smooth MLP cross term with a
continuous piecewise-affine field so the verifier could use exact per-cell LP bounds instead
of interval bounds, "eliminating the over-approximation penalty entirely" and unlocking 90%+
coverage. That premise is measurable, and this project already contains the control that
tests it, so it was measured before being built (experiments/c12_relaxation_ceiling.py).

**The control.** `Psi = eps*Delta` is EXACTLY AFFINE. c9d measured its interval image as exact
to 5.3e-15, and its Jacobian is `eps*I`, so `E = 0` and the Gershgorin split is tight. It is
already the zero-network-relaxation case that PWA is trying to construct. It proves 23.2%.

**The measurement.** For each evaluation slice, find the largest radius on which the EXACT h
is negative, by dense grid rather than by any bound. No verifier -- interval, PWA/LP, SDP, or
an oracle -- can certify past it, because past it the condition itself is false.

| field | zero-relaxation ceiling | actually proved | verifier headroom |
|---|---|---|---|
| physics (exactly affine) | 23.3% | 23.2% | **0.1 points** |
| c11 best (learned) | 25.3% | 24.8% | **0.5 points** |

**The verifier is already within half a point of perfect.** A PWA field with exact per-cell
bounds could buy at most 0.5 points on this certificate, not 65. The cap is the CERTIFICATE --
the sublevel set of this particular V -- not the bounding.

This does not contradict c10's finding that interval over-approximation penalises nonlinear
fields; that effect is real and was re-measured here (median `h_upper - h_exact` at box width
0.4 is 22.6 for the learned field against 13.6 for the affine one, and both shrink roughly
linearly in width, to 1.15 and 0.62 at width 0.02). The resolution is that **BaB refines
adaptively until the bound clears**, so relaxation gap costs COMPUTE, not COVERAGE. It caps
how cheaply a radius can be proved, not which radius is provable. What caps coverage is where
the exact h turns positive.

Two further parts of the c12 specification do not survive contact with earlier measurements.
The certification space is **9-D**, not 18-D -- omega is eliminated in closed form, which is
the whole reason the reduction works -- and full 9-D BaB was already measured as walled out in
c9: 524287 boxes at radius 0.15 rad without proving it, because h -> 0 at the equilibrium
forces box widths below ~0.017 and covering that shell needs on the order of 1e11 boxes. A
ReLU network's linear-region count grows exponentially in depth and width, so polytopic cell
enumeration makes that count worse, not better. And "90% of 18-D volume" is not a defined
target against the current ground truth: c7 established that raw high-dimensional volume is
box-dependent and meaningless, which is why every number in this project is on 2-D angle
slices.

**What would actually raise the ceiling**, since it is the certificate and not the verifier:
a V that is not quadratic in omega (at the cost of the closed-form elimination and the 9-D
reduction), a different potential backbone than the transient energy function, a max-of-
quadratics or multiple-Lyapunov-function construction, or a LaSalle/invariance argument in
place of strict V_dot < 0. Those are certificate redesigns, each of which changes what is
being claimed. None of them is an activation-function choice.

The honest state of the arc: 24.8% proved at full structural margins, against a 25.3% ceiling
for this certificate family. The remaining 75% of the true ROA is not behind the verifier.

## 7. Data-center transfer (the forward stake, kept honest)

Compositional certificates transfer across systems with similar structure by construction
(NeurISS Lemma 2: certificates for small networks generalize to larger ones of similar
structure). A data-center-heavy grid is structurally this same swing network with a few
buses carrying large fluctuating loads, which reads as a bounded time-varying disturbance
into those subsystems' `w_i`. So a dissipativity-based local certificate with an explicit
disturbance channel is the natural object to carry over: you re-verify the affected local
subsystems and the coupling condition, not the whole grid. This is a reason the
architecture is worth building, not a result. Nothing here has been run on a data-center
load model yet.

## 8. Honesty status

- **Runs and is real:** the physics bridge, the compositional certifier, the dimensional
  sweep (c1), the conservative-core certificate (c2), the conservatism proof (target line),
  the certified-region radii, the cost accounting, and the skew-coupling measurement. All
  deterministic linear algebra on Cui's actual constants, sub-second, in
  `results/c1_sweep.json` and `results/c2_conservative_core.json`.
- **Proven:** the compositional method returns a sound verdict at every dimension through
  20-D at polynomial cost; every slice is stable in principle (target < 0); naive
  worst-case composition certifies through 4-D and then fails by a gap growing to 15, a
  conservatism traced to the lossy skew coupling; the conservative-core certificate (C2a)
  gives a rigorous quadratic Lyapunov certificate with a quantified nonlinear certified
  ball at every dimension through 18-D, radius 0.071 at 10-D, at O(dim^3) cost.
- **Certified at 10-D, bulletproofed (c3):** a physics-structured Lyapunov PROOF (P > 0,
  W < 0 by eigenvalue check, no SDP), cross-checked on the true lossy nonlinear dynamics
  (worst V_dot inside R = -8.1e-4 < 0, no violation out to 14x R), and robust to the operating
  point (guaranteed Jacobian margin rho = 0.304, empirical angle-config band [0.7, 1.3] all
  certified). The skew-collapse `W = [[-2 eps L_sym, L_skew-eps D],[.,.]]` makes the C2b
  intuition a theorem: the certificate provably pays only for the lossy skew coupling.
- **Corrected, and it cuts against us (c8):** c7's headline 22.4% coverage was measured at a
  ray/PEBS threshold that adversarial search shows is NOT a V_dot-decreasing set (h = +1.455
  inside it). The validated pure-physics baseline is **14.6%**, so c7 was inflated 1.6x.
  Section 6h is left as written, with this correction attached; anything quoting 22.4% is
  quoting a retracted number.
- **Proven negative (c8):** a scalar neural residual Phi(delta) cannot enlarge this
  certificate, and the reason is geometric rather than an optimisation failure. Phi can only
  add a gradient to b, while ~98% of the required correction is rotational (curl exactly
  2 G_ij sin d_ij, the lossy transfer conductance). Measured, not argued. Coverage gain 0.0
  points; the isolation run made it strictly worse.
- **Certified with a learned field (c9):** moving the network into the cross term as a
  non-integrable Psi(delta)^T M omega beats the physics certificate on both metrics --
  14.7% -> 16.5% adversarial, 23.2% -> 24.0% under sound interval BaB run THROUGH the network
  -- at 100% soundness with 0 certified-unstable points. Both Lyapunov conditions are proved
  (h < 0 in c9, V_eff > 0 in c9b). The gain is real and modest, and it is negative on one of
  the three slices.
- **Best current certificate (c11):** 24.8% proved coverage at FULL structural margins
  (P_min 100.0%, W_max 100.2% of physics), 100% sound, 0 certified-unstable, V_eff > 0
  BaB-proved on all three slices. The c9/c10 margin decay turned out to be gratuitous:
  constraining the margins improved coverage rather than costing it.
- **The verifier is essentially maxed out (c12):** the zero-relaxation ceiling -- the largest
  region where the EXACT h is negative, which no verifier can pass -- is 25.3% for the best
  learned field and 23.3% for the affine physics field. Proved today is 24.8% and 23.2%. Total
  remaining verifier headroom is 0.5 points. Any claim that a tighter bound, a piecewise-affine
  network, or exact LP cells unlocks 90% is refuted by this number.
- **NOT claimed, and specifically retracted as a target:** 90%+ coverage via architecture or
  verifier changes. The cap is the certificate (this V's sublevel set), not the bounding, so
  reaching it requires a different certificate, not a different network.
- **An experiment that did not measure what it was built to measure (c11):** the margin-vs-
  coverage frontier is degenerate, because the barrier normalisation (s = 1 at the physics
  field) makes it active below 100% rather than below the floor, so the 80% and 90% arms both
  pin at ~100% and differ by 0.1 points. The "full margins are free" result stands; the "cost
  of an 80% floor" was never actually probed.
- **Trained against the verifier (c10):** 24.3% proved coverage, then superseded by c11,
  with the traded slice (1,9) partly recovered (69.5 -> 71.8 deg) by balancing on TRAINING
  slices only. Still below physics on that slice (75.1 deg), and a wash on the 9-D
  adversarial metric. Gain over c9 is +0.3 points.
- **Named mechanism that did NOT do the work (c10):** the differentiable Gershgorin penalty
  was inert -- L_gersh = 0.00000 at every logged step, because after c9's bound fix q_min
  never approached the margin. The gain came from training on REFINED boxes through the soft
  bound. Reported this way rather than as "Gershgorin training works".
- **Structural fact worth keeping (c10):** a static coarse cover cannot train this field at
  all. Psi = eps*Delta is linear so its interval image is exact, any network pays
  over-approximation, and on coarse boxes that dominates -- the optimum is to switch the
  network off, which is exactly what the optimiser did (scale -> 0, excess pinned at 0.000).
  Training signal must be at the resolution BaB actually works at.
- **A verifier artefact we caught, and would have published as a refutation (c9c):** the first
  c9 neural run proved 0.0 deg and looked like a clean negative. The true -Q was positive
  definite at 3721/3721 test points while the relaxation called it indefinite at 3721/3721.
  The bound, not the field. Fixed (Gershgorin row sums), re-verified for soundness (0
  violations / 48000 checks), physics arm still exact to 5.3e-15.
- **NOT claimed:** the rigorous certified region is a small ball (R = 0.021; the true region
  is ~14x larger empirically but only the ball is proven), the certificate is centralized
  (one structured P, not the fully decentralized dissipativity LMI), and nothing here is a
  full-state 20-D claim. Growing the region to cnl-work's learned-V scale is the neural rung
  (Section 6); making it a decentralized-per-node proof is the LMI rung. Neither is run.
- **The pitch to Cui, in one line:** "I built the compositional certifier on your lossy
  plant, it scales polynomially where the monolithic climb is exponential, but naive
  small-gain composition only reaches two generators and I traced exactly why, it is the
  loss term breaking the conservative coupling structure, which is why the dissipativity
  composition from the 2025 Part I/II line is the rung that should actually get us up the
  dimensions. Has your group tried delta-dissipativity composition on the lossy model?"
  That is a question from inside the problem, and it is honest.

## 9. Update: c13-c15, closing out the "tune within this V" line

**c13, stress-to-failure (`experiments/c13_stress_to_failure.py`).** Three probes, none
folded into the c11 headline. (1) Training directly on the held-out slice (1,9) with
unshared capacity -- a deliberately contaminated upper-bound-on-capacity probe -- still
falls short of the c12 zero-relaxation ceiling there (75.7deg physics vs 75.0deg c11-learned),
confirming the (1,9) shortfall is the field's geometry, not undertraining. (2) Pushing the
LMI margin floor above 100% of physics (110/120/130%) is INFEASIBLE at every level tried;
100% is the last feasible floor, bracketing the true structural margin ceiling between
100-110% -- c11's own frontier search never found this because its barrier normalisation
never actually left 100%. (3) Full 9-D BaB hits max_boxes (523,775) at just 5.7deg radius;
local boundary refinement converges fine, confirming the wall is combinatorial (box count),
not a convergence failure -- matches c12's ~1e11-box estimate for the full shell.

**c14, the exact closed-form cross term (`experiments/c14_exact_cancellation.py`,
`src/exact_field.py`).** c9 derived that cancelling b is a pointwise algebraic condition,
Psi_i = -L_i/coff_i, with NO integrability constraint -- but hedged with a trained, bounded
network instead of testing that exact assignment, because Q<0 and V_eff>0 were not known to
survive it. Tested directly, zero parameters, zero training. Sanity check confirms b = 0
identically to float64 precision (max|b| = 1.8e-15) over random points out to radius 2.5.
Q and V_eff both stay perfectly healthy at every radius tested (q_min 3.6-6.5, V_eff_min
always positive ~0.002) -- NEITHER of the two things c9 hedged against actually breaks.
Instead, a THIRD, previously-secondary term explodes: c0 = sum_i Psi_i(delta) P_i(delta),
which was never at risk in c9's bounded-network design, collapses the zero-relaxation
ceiling to 0.1% mean coverage (10.4deg / 0deg / 0deg on the three slices). c9's own hedge was
diagnosing the wrong failure mode; the real one only appears once b is FULLY, exactly zeroed.

**c14b, scalar blend sweep (`experiments/c14b_blend_sweep.py`).** Natural follow-up: blend a
small physics-only (zero-network) admixture of the same closed-form term ON TOP of the
established eps*Delta baseline, Psi_lam = eps*Delta + lam*(-L/coff), scanning lam over
[-0.5, 1.0] with the same zero-relaxation-ceiling diagnostic as c12. Result: a smooth,
UNIMODAL curve peaking almost exactly at lam=0 (23.6% at lam=-0.05, 23.3% at lam=0, falling
off monotonically in BOTH directions -- 11.7% at lam=-0.5, 7.1% at lam=+1.0). The best found
(23.6%) is 0.3 points over baseline, within the noise of the dense-grid ceiling estimate
itself, and nowhere near c11's learned-field ceiling (25.3%). CONCLUSION: the physics-only
line (any linear combination of eps*Delta and the exact L-cancellation term) is EXHAUSTED --
the established eps*Delta baseline already sits at essentially a local optimum of this
1-parameter family.

**c15, potential-reshaping EXPLORATORY test (`experiments/c15_phi_psi_exploratory.py`,
adversarial search only, NOT sound BaB -- a go/no-go signal, not a coverage claim).** The
one combination nobody had tried: c8 added a learned potential residual Phi(delta) to V_pot
ALONE (no working cross term) and it lost, because its only lever on b is a GRADIENT and
~98% of the needed correction is rotational. c9-c14 always kept V_pot FIXED to the classical
transient-energy form and only ever touched the cross term. Since coverage's certified region
is a sublevel set of V_pot alone (c12), and Psi never appears in that definition, NEITHER line
had tested whether Phi could help once a working cross term is already doing V_dot<0's heavy
lifting -- a weaker demand on Phi than what c8 asked of it. Test: freeze c11's own verified
Psi (24.8% BaB-proved), add a trainable LocalResidual Phi on top, train with the project's
usual counterexample-guided protocol. RESULT: model selection rolled all the way back to
step 0 (Phi approx 0) -- training was unstable (worst-case h spiked to +5.9 repeatedly and had
to retreat), and the best VALID checkpoint found in 300 steps was indistinguishable from no
Phi at all. Combined adversarial coverage 16.8% vs frozen-Psi-alone 16.8% -- flat. Signal:
NOT worth building the sound interval-bound machinery this would need for a real proof.

**Where this leaves the ceiling.** Three independent physics/architecture variations now
confirm the same wall from different angles: (i) more exact/complete cancellation of the
cross term's b-contribution (c14) makes it strictly worse; (ii) linear admixtures of that
exact term with the established baseline (c14b) are flat; (iii) reshaping V_pot itself via
a potential residual, freed from having to solve the curl problem alone (c15), still finds
nothing. c11's 24.8% (ceiling 25.3%, c12) stands as the best RIGOROUS number this V family
produces. Reaching materially higher coverage (the standing open target is 90%+) requires a
certificate that is not a fixed-shape sublevel set at all -- e.g. a jointly learned, more
expressive potential backbone verified end-to-end (not bolted onto the classical TEF), a
max-of-quadratics / multiple-Lyapunov construction, or an entirely different verification
paradigm -- and would still have to cross the SEPARATE, dimension-driven 9-D BaB wall (c9/c12/
c13: box counts explode near any boundary where the margin vanishes, ~1e11 boxes for the full
shell), which is not specific to Lyapunov methods and would burden reachability- or SOS-based
alternatives at least as much. Nothing currently in this repository gets near 90% honestly;
the retraction in Section 8 stands.

**c16, removing the locality restriction (`experiments/c16_global_field.py`).** Every prior
cross-term (c8-c15b) restricted each node's network to its own angle plus its 3 strongest
electrical neighbours (`port_maps(..., n_nbr=3)`), a choice motivated by the project's original
decentralized-compositional goal (c6) and never re-examined once the standing question became
maximum coverage on this one fixed grid, where decentralization buys nothing and may be the
actual bottleneck. Changed `n_nbr` to 9 (every node sees the full 9-D active state; a one-line
change to an already-validated function) and widened the hidden layer 24->48. This reuses 100%
of the existing sound interval-BaB machinery verbatim -- cert9.py and c9_vector_cross.py assume
nothing about C's locality anywhere in their derivation, so zero new bound-propagation code was
needed. RESULT: training coverage plateaued at 20.2% by step 150 and never moved again through
step 899 (750 steps flat). Adversarial coverage on held-out slices: 17.4%, barely above the
LOCAL c9/c11 adversarial numbers (14.7%/16.9%) and well short of even the local physics
baseline's PROVED slice-BaB number (23.2%). LMI margins degraded to 88%/79% of physics for no
coverage return. Did not trigger the expensive rigorous BaB pass (adversarial signal did not
clear the bar). A 10x wider input and 2x hidden capacity bought nothing.

**c17, dropping the quadratic-in-omega restriction entirely (`experiments/c17_full_state.py`,
adversarial search only, NOT sound BaB).** Every prior certificate (c1 through c16) shared one
structural assumption: V is quadratic in omega, which is what makes the closed-form
`h = max_omega V_dot` elimination -- and therefore the entire 9-D reduction -- possible. This
tests whether that restriction is itself part of the ceiling: V(phi, omega) is a genuinely free
function of the FULL 18-D state (kinetic + TEF potential + the established eps*Delta cross term
+ an unrestricted neural residual R(phi,omega), no locality, no omega-degree restriction),
V_dot computed EXACTLY by autograd against the true nonlinear dynamics (no algebraic
decomposition assumed), verified adversarially over the TRUE joint sublevel set {V<=c} (both
phi and omega, correctly projected). Omega's verification domain (|omega_i|<=2.0) is set from
an empirical measurement (200 simulated trajectories from angle-only ICs out to radius 2.0 rad
found max |omega| reached was 1.50), not proved forward-invariant -- the one open gap, flagged
rather than glossed over. RESULT: physics baseline (net=0) reproduces c9's adversarial number
almost exactly (15.7% vs c9's 14.6-14.7%, confirming the autograd reformulation is correct).
The free, fully unrestricted net: 15.7% -- IDENTICAL to the baseline to one decimal place. Six
hundred training steps found no direction that improved on the untrained baseline at all.

CAUGHT AND FIXED DURING THIS EXPERIMENT, two implementation bugs, both instructive. (1) An
early "physics baseline" collapsed to c=0 exactly; root cause was an accidental extra factor of
Omega multiplying V_pot (already Omega-scaled internally) -- this silently reproduced c4's
DISCARDED pure-energy function (proven invalid for the lossy grid in this project's own early
history, since max_omega V_dot > 0 near equilibrium without a cross term). Not a new finding; a
unit error rediscovering an old one. (2) The omega verification domain was initially built as
an independent box (fixed |omega|<=2.0 regardless of phi), which checks V_dot at points with
small phi but large omega that sit far outside any reasonable {V<=c} (dominated by kinetic
energy) -- checking physically irrelevant points, not real counterexamples. Fixed by projecting
jointly onto the true sublevel set. Both bugs would have manufactured a false result if not
caught -- the same "verify anomalies before believing them" discipline as c9c's bound-gap catch.

**c18/c19 EXTENDED TO ALL THREE EVALUATION SLICES (2026-08-11).** The pilot runs above were
slice (5,6) only. Full runs on all three of c7's held-out slices:

c18 full (SOS vs BaB, same SinCrossField polynomial, per slice):
| slice | BaB radius | BaB coverage | SOS radius | SOS coverage |
|---|---|---|---|---|
| (5,6) | 93.6 deg | 27.8% | 93.8 deg | 28.0% |
| (4,7) | 88.9 deg | 20.4% | 88.5 deg | 20.2% |
| (1,9) | 85.6 deg | 17.7% | 85.6 deg | 17.7% |
| **mean** | | **22.0%** | | **22.0%** |

SOS ties BaB on EVERY slice individually, not just in aggregate -- the strongest form of the
cross-validation result. (Note: these coverage numbers use the eps*sin(phi) SOS-compatible
baseline, not the eps*Delta baseline used in c9-c17's headline numbers, so they are not directly
comparable to the 24.8% headline -- they are a fair BaB-vs-SOS comparison on an identical object.)

c19 full (convex quadratic-form shape fit vs classical TEF, at each slice's own c18-proved radius,
minus a 0.02 rad safety margin):
| slice | r* | naive disk | classical TEF | SOS-fit shape |
|---|---|---|---|---|
| (5,6) | 92.5 deg | 41.6% | 27.1% | 41.6% |
| (4,7) | 87.4 deg | 40.5% | 19.8% | 40.5% |
| (1,9) | 84.5 deg | 37.3% | 17.4% | 37.3% |
| **mean** | | **39.8%** | **21.4%** | **39.8%** |

**+86% relative gain** over the classical shape (bigger than the single-slice pilot's +56%),
0 certified-unstable on all 3 slices. Containment (sampling-based, not SOS-proved, the one
flagged non-rigorous ingredient): clean on 2/3 slices; slice (5,6) shows a borderline leak of
0.006 rad (~0.34 deg) beyond r*, smaller than the containment check grid's own spacing --
plausibly a discretization artifact of the sampling-based check rather than a real violation,
but reported exactly rather than rounded away. As before, the fitted shape still exactly
matches the naive disk on every slice: no slice's tested radius yet reaches real unstable
ground truth (nearest true boundary is well beyond any radius proved by any method in this
project), so this remains a statement about how badly the classical shape under-uses a proven
radius, not yet evidence the shape lever alone can extend the radius.

**Six independent architecture variations (c14, c14b, c15, c15b, c16, c17) now converge on the
same band (~15-25%), including the single most structurally radical change possible within the
Lyapunov-function paradigm.** Exact cancellation, physics-only blending, potential-reshaping
alone, jointly-trained potential+cross-term, removing the locality restriction, and finally
removing the quadratic-in-omega restriction itself -- none of these move past what c9-c11
already found. This is no longer read as "this specific attempt failed"; it is read as evidence
that the problem itself, on this certificate family's own terms, is capped near 25% coverage of
the Monte-Carlo ground truth on these slices.

## 10. c18-c19: switching verification PARADIGM, not just architecture -- SOS/Positivstellensatz

**c18, SOS certification vs interval BaB on the identical polynomial
(`experiments/c18_sos_certificate.py`).** Restricted to a single 2-D slice (matching exactly
what BaB itself proves over -- a full 9-D SOS/moment program is its own dimensionality wall, not
attempted). The established eps*Delta cross term is not polynomial in (sin,cos) of the angle
(it uses the raw angle), so it was replaced with Psi_i=eps*sin(phi_i) -- bounded, physically
reasonable, and a genuine low-degree polynomial once lifted to (s1,c1,s2,c2) via product-to-sum
identities. RESULT after fixing three real bugs along the way (a units error reproducing c4's
own discarded pure-energy function -- again; a missed Jacobian contribution from the OTHER 7
pinned generators' constant-but-nonzero cross-term derivative at phi=0; and a silently-broken
cvxpy constraint when both sides of a coefficient-matching equation were plain Python numbers):
**SOS proves 93.8 deg, interval BaB proves 93.6 deg on the SAME polynomial -- a statistical
tie.** This independently confirms, via a completely different and EXACT (no box-splitting, no
interval relaxation) proof technique, what c12 already established by other means: the wall is
the certificate's shape, not verifier looseness. A genuinely different, exact method landing on
the same number as the conservative one is strong, convergent evidence.

**c19, convex (not gradient-trained) search for V_pot's SHAPE, inside the already-proven radius
(`experiments/c19_sos_potential_search.py`).** Coverage's certified region has always been a
sublevel set of V_pot ALONE (c12); the cross term only decides how large a threshold survives
V_dot<0, never the region's shape. c15/c15b tried reshaping V_pot with a gradient-trained
residual and found nothing, entangled with also having to satisfy V_dot<0 in the same objective.
This decouples the two questions entirely: FIX the radius at c18's already-proven-safe boundary,
then use a single CONVEX QP (Q PSD, quadratic form in a degree-2 trig-monomial basis -- itself a
degree-4 polynomial with provably convex sublevel sets) to fit the BEST such shape directly
against the Monte-Carlo ground truth, with a hard constraint excluding every sampled unstable
point (0 certified-unstable, non-negotiable) and a dense-grid containment constraint keeping the
fitted region inside the proven-safe radius (sampling-based, not a Positivstellensatz
containment proof -- the one flagged non-rigorous ingredient, same spirit as the project's
standing central-rho-cube argument).

RESULT: at the tested radius (93.4-93.8 deg on slice (5,6)), the fitted shape reaches 41.6%
coverage against the classical TEF shape's 26.7-27.7% AT THE SAME RADIUS -- a +56% RELATIVE
improvement, fully sound (0 certified-unstable, containment holds on dense re-sampling). BUT: at
every radius tested, the sampled grid contained ZERO unstable points inside the disk (the
nearest actual unstable point on this slice is at 114.9 deg, well beyond anything ANY certificate
in this entire project -- SOS, BaB, neural, or otherwise -- has proven stable to), so the fitted
shape's 41.6% is identical to the naive disk's own coverage: with no boundary information inside
the tested region, the convex fit has nothing to differentiate itself from a plain disk on. The
+56% gain over the classical TEF shape is real and sound, but it is a statement about how
BADLY the classical TEF shape under-uses a given proven radius, not evidence that shape search
can extend the radius itself.

## 11. c20-c22: naming the benchmark properly, operating-point robustness, and a second independent topology

**System identity, corrected.** The base system is not an anonymous "ten-generator network" --
it is the **IEEE New England 39-bus test system**, Kron-reduced to its ten generator buses.
Confirmed directly from `cnl-work/src/data.py`'s own provenance docstring: `IEEE_39bus_Kron.mat`
data sourced from Chow's Power System Toolbox via Wenqi Cui's Lyapunov-Regularized-RL repository.
This should have been named explicitly from the start; both manuscripts now cite it properly
(Athay, Podmore & Virmani 1979, the paper that introduced the NE-39 system for transient
stability studies).

**c20, operating-point robustness of the trained field (`experiments/c20_operating_point_robustness.py`).**
Reused c3's own established method (scale equilibrium angle deviations from their mean by a
factor `sp`, rebuild the linearized coupling, re-certify) -- but applied for the first time to
the ACTUAL headline result (c11's trained vector cross term), not the earlier physics-structured
certificate. Result, honest and mixed: slices (5,6) and (4,7) are essentially fully robust across
a x0.85-x1.15 loading band (106.4->106.4->105.3 deg and 105.3->103.1->100.8 deg respectively,
under 5% change); slice (1,9) -- already the hardest slice throughout this entire project --
**collapses completely to 0 deg proved radius** under either perturbation direction tested. Mean
proved radius: 70.6 deg (x0.85, 75% of nominal) / 94.1 deg (x1.00) / 68.7 deg (x1.15, 73% of
nominal). This is reported as a real, informative mixed result, not smoothed into "the certificate
is robust": the trained field is robust on 2 of 3 evaluation slices and locally overfit to the
exact nominal equilibrium on the third.

**c21/c22, a second independent benchmark topology: the IEEE/WSCC 9-bus 3-machine system**
(`experiments/build_wscc9.py`, `c21_wscc9_baseline.py`, `c22_wscc9_learned.py`). Built from
verified external sources, not memory: MATPOWER's official `case9.m` (topology, line impedances,
loads, generator P/V setpoints, fetched directly from the MATPOWER GitHub repository), generator
H=[23.64,6.4,3.01] and Xd'=[0.0608,0.1198,0.1813] (cross-confirmed from two independent sources),
power flow solved by `pandapower` (a real, tested AC solver, not hand-derived), classical
Kron reduction to generator-internal EMF nodes, reference-grounded to 2 active generators
(matching this project's own convention exactly -- REF=0, ACTIVE=[1,2]).

CAUGHT AND FIXED TWO REAL BUGS before trusting this system, both via the project's own
"verify the equilibrium and stability numerically before trusting anything downstream" discipline:
(1) the initial equilibrium check failed with a residual EXACTLY equal to each generator's
self-admittance G_ii -- traced to conflating solved terminal power with the internal-node power
balance the project's own P_i=Pm_i-Fsin_i-Gcos_eff_i formula (diagonal excluded) actually needs;
fixed by DEFINING Pm as whatever balances the equation at the known equilibrium (the standard
classical-model convention), cross-checked against the solved terminal power (residual ~3%,
expected and normal for the classical-model approximation, not a bug). (2) the stability check
showed exactly-zero eigenvalues regardless of droop gain -- traced to never having reference-
grounded the 3-generator system, so the whole margin search was measuring the same rotational-
symmetry zero mode this project already discovered and worked around for the 39-bus system at
20-D. Fixed by checking Hurwitz-ness on the reference-grounded ACTIVE=[1,2] subsystem, which
then showed a healthy, real margin (2.75) at a defensible droop gain (proportional to inertia,
found by the same kind of margin search this project already uses for eps).

RESULT, on this fully independent topology (only 2 active generators, so the full relative
state IS the certified 2-D space, no slicing needed): physics-only baseline **23.4% coverage,
88.5 deg proved radius, 100% sound** -- remarkably close to the 39-bus system's own physics
baseline (23.2%). The SAME learned-vector-cross-term training procedure (c9's `train()`, reused
unchanged) improves this to **32.3% coverage, 104.7 deg, 100% sound** -- a genuine +38% relative
gain, larger than the 39-bus system's own +7% relative headline gain. Both the physics-only
mechanism AND the learned-correction mechanism transfer to an independent topology built from
scratch. SCOPE, stated honestly: only the physics-baseline and learned-cross-term stages were
re-run on this system (not the full SOS/shape-search arc, and no coupling-LMI margin retention
check, since that machinery is specific to the 39-bus data format) -- offered as evidence the
REDUCTION and VERIFICATION approach generalizes, not as a second complete experimental arc.

**SYNTHESIS, the actual structure of the problem uncovered tonight.** Two questions that looked
entangled are genuinely separate: (1) how far out can V_dot<0 be proven (the RADIUS question --
what c9 through c18 all attack, capped at 93-106 deg depending on cross-term choice, regardless
of verifier: interval BaB, SOS, adversarial search, or a perfect zero-relaxation oracle, c12); and
(2) given that radius, how much of the true stable region does the certified SHAPE actually cover
(the SHAPE question -- what c19 attacks, and where real, sound, +56%-relative gains exist,
untouched by six failed gradient-based attempts because gradient descent could not separate it
from question 1). The true stability boundary on this slice (114.9 deg) is BEYOND what any method
here has proven safe, which is the honest, expected shape of the gap: certified regions are
always conservative subsets of the true ROA, by construction. Materially closing that gap toward
90% needs BOTH questions solved much further than tonight reached them, not one substituted for
the other -- shape optimization makes proven radius count for more, it does not create more of
it. Retraction in Section 8 stands; six independent radius-side attempts (c14-c17) plus one
exact-method radius confirmation (c18) give strong evidence question (1) is capped near
93-106 deg for this whole certificate family, while c19 shows question (2) has real, unexploited
room that nothing before tonight had isolated and solved cleanly.
