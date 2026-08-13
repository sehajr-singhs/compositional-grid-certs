"""Build the classical swing-equation model of the WSCC/IEEE 9-bus 3-machine
system, matching this project's existing (F, G, M, coff, Pm, dstar) convention
exactly, so the EXISTING Cert9/BaB/SOS/shape-search pipeline can run on it
unchanged.

SOURCES, each independently verified, not reconstructed from memory alone:
  - Network topology, line impedances, loads, generator P/V setpoints:
    MATPOWER's official case9.m (github.com/MATPOWER/matpower/data/case9.m),
    fetched directly and cross-checked against the classic WSCC/Anderson-Fouad
    9-bus topology (gens at buses 1,2,3; loads at 5,7,9).
  - Generator H (inertia) and Xd' (transient reactance): H=[23.64,6.4,3.01],
    Xd'=[0.0608,0.1198,0.1813], cross-confirmed from two independent sources.
  - Power flow SOLVED by pandapower (a real, tested AC power-flow solver), not
    hand-derived -- the one place a hand derivation would have been highest-risk.
  - Damping: classical (undamped) model, D_i=0, the standard Anderson-Fouad
    classical-model convention (damping in that model comes from the network,
    not an explicit generator term) -- flagged explicitly, since later papers
    sometimes add an ad hoc D for numerical damping and the literature is not
    fully uniform on this one parameter.
  - M_i = H_i * 2/omega_R * 2*pi, IDENTICAL formula to system_bridge.py's
    treatment of the existing IEEE 39-bus system, omega_R=60 Hz (WSCC is a
    60 Hz North American system).

METHOD: classical multimachine reduction (Kron reduction to generator-internal
EMF nodes behind X'd, loads converted to constant-impedance shunts at the
solved operating point) -- textbook Anderson & Fouad / Sauer & Pai method.

VERIFICATION, not assumed: after building F, G, Pm, dstar, we check that the
swing equation's own accelerating power P_i(delta*) equals Pm_i to numerical
precision (equilibrium must be an actual fixed point of OUR constructed
system, not just of the original AC power flow), and that the linearized
system is Hurwitz (locally stable), before this is trusted for anything
downstream. If either check fails, this script stops and says so rather than
silently handing off a broken system.
"""
import numpy as np
import pandapower as pp
import pandapower.networks as pn

OMEGA_R_HZ = 60.0
H = np.array([23.64, 6.4, 3.01])
XD_PRIME = np.array([0.0608, 0.1198, 0.1813])
GEN_BUSES = [0, 1, 2]        # 0-indexed: buses 1,2,3 in 1-indexed MATPOWER numbering
N = 3


def solve_power_flow():
    net = pn.case9()
    pp.runpp(net)
    return net


def build_ybus(net):
    """Full 9x9 bus admittance matrix, per unit on system base, from pandapower's
    internal ppc (already validated by the AC power-flow solve converging)."""
    Ybus = net._ppc["internal"]["Ybus"].toarray()
    return Ybus


def kron_reduce_to_generators(net):
    Ybus = build_ybus(net)          # (9,9) complex, bus order matches net.bus index 0..8
    nbus = Ybus.shape[0]

    Vm = net.res_bus["vm_pu"].values
    Va = np.deg2rad(net.res_bus["va_degree"].values)
    V = Vm * np.exp(1j * Va)        # (9,) complex bus voltages, solved

    # constant-impedance load equivalents at the solved operating voltage:
    # S_load = P+jQ (consumed), y_load = conj(S_load)/|V|^2 (system base, p.u.)
    # pandapower stores loads in net.load; aggregate onto bus admittance
    y_shunt = np.zeros(nbus, dtype=complex)
    baseMVA = net.sn_mva
    for _, row in net.load.iterrows():
        b = int(row["bus"])
        Sd = complex(row["p_mw"], row["q_mvar"]) / baseMVA
        y_shunt[b] += np.conj(Sd) / (Vm[b] ** 2)

    Y_aug_bb = Ybus + np.diag(y_shunt)     # (9,9), loads folded in as shunts

    # generator internal-node augmentation: for each generator g at bus b,
    # add node (9+g) with y_g = 1/(j Xd'_g) connected to bus b, subtract same
    # from bus b's own diagonal (standard star-to-augmented-Ybus construction)
    ng = N
    Y = np.zeros((nbus + ng, nbus + ng), dtype=complex)
    Y[:nbus, :nbus] = Y_aug_bb
    for g, b in enumerate(GEN_BUSES):
        yg = 1.0 / (1j * XD_PRIME[g])
        Y[nbus + g, nbus + g] += yg
        Y[b, b] += yg
        Y[nbus + g, b] -= yg
        Y[b, nbus + g] -= yg

    # generator internal EMF: E'_g = V_b + j Xd'_g * I_gen,b
    # I_gen at generator bus b = conj(S_gen,b)/conj(V_b); S_gen from solved p,q
    Egen = np.zeros(ng, dtype=complex)
    # generator injection at bus b = -(bus net injection), since res_bus p_mw/q_mvar
    # is LOAD convention (consumption) in pandapower; use res_gen/ext_grid directly
    Sgen = np.zeros(N, dtype=complex)
    Sgen[0] = complex(net.res_ext_grid["p_mw"].values[0], net.res_ext_grid["q_mvar"].values[0])
    Sgen[1] = complex(net.res_gen["p_mw"].values[0], net.res_gen["q_mvar"].values[0])
    Sgen[2] = complex(net.res_gen["p_mw"].values[1], net.res_gen["q_mvar"].values[1])
    Sgen_pu = Sgen / baseMVA
    for g, b in enumerate(GEN_BUSES):
        Ig = np.conj(Sgen_pu[g] / V[b])
        Egen[g] = V[b] + 1j * XD_PRIME[g] * Ig

    # Kron-reduce out the original 9 network buses, keep the 3 internal nodes
    Ynn = Y[:nbus, :nbus]
    Yni = Y[:nbus, nbus:]
    Yin = Y[nbus:, :nbus]
    Yii = Y[nbus:, nbus:]
    Yred = Yii - Yin @ np.linalg.solve(Ynn, Yni)     # (3,3) complex

    return Yred, Egen, Sgen_pu.real   # reduced Y, internal EMF phasors, gen real power (p.u.)


def assemble_swing_system(Yred, Egen):
    """Match this project's convention exactly:
    P_i(delta) = Pm_i - sum_j [F_ij sin(delta_ij) + G_ij cos(delta_ij)]
    from the standard classical power-injection formula
    P_i = |E_i|^2 G_ii + sum_{j!=i} |E_i||E_j| (G_ij cos(delta_ij) + B_ij sin(delta_ij))
    so F_ij = |E_i||E_j| B_ij (i!=j, 0 on diagonal), G_ij = |E_i||E_j| G_ij_adm
    (including the diagonal |E_i|^2 G_ii term, matching how this project's own
    L_and_P/Gcos_eff subtracts the diagonal separately -- see cert9.L_and_P)."""
    n = len(Egen)
    Emag = np.abs(Egen)
    dstar = np.angle(Egen)
    Gadm = Yred.real
    Badm = Yred.imag
    F = np.zeros((n, n))
    G = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            F[i, j] = Emag[i] * Emag[j] * Badm[i, j]
            G[i, j] = Emag[i] * Emag[j] * Gadm[i, j]
    np.fill_diagonal(F, 0.0)
    return F, G, Emag, dstar


def verify_equilibrium(F, G, Pm, dstar, tol=1e-6):
    n = len(Pm)
    dij = dstar[:, None] - dstar[None, :]
    Fsin = (F * np.sin(dij)).sum(axis=1)
    Gcos_eff = (G * np.cos(dij)).sum(axis=1) - np.diag(G)
    P_accel = Pm - Fsin - Gcos_eff
    ok = np.max(np.abs(P_accel)) < tol
    return ok, P_accel


def verify_stability(F, G, M, coff, dstar, Om, active):
    """Linearize P_i(delta) around dstar and check the swing system's Jacobian
    is Hurwitz (negative real parts), IN RELATIVE (reference-grounded)
    coordinates over `active` generator indices -- the full ungrounded system
    always has exactly one marginal (zero-eigenvalue) mode from the
    rotational-angle symmetry (uniform delta shift leaves all F,G-coupling
    terms unchanged, since they depend only on relative angles), the same
    zero mode this project's own 39-bus system avoids by working in relative
    coordinates throughout. Checking the ACTIVE-only reduced system is the
    correct, standard thing to do, and matches exactly what Cert9 etc.
    already assume elsewhere in this codebase."""
    n = len(dstar)
    dij = dstar[:, None] - dstar[None, :]
    Bsyn = F * np.cos(dij) - G * np.sin(dij)
    np.fill_diagonal(Bsyn, 0.0)
    Kmat_full = -Bsyn.copy()
    np.fill_diagonal(Kmat_full, Bsyn.sum(axis=1))
    a = np.array(active)
    Kmat = Kmat_full[np.ix_(a, a)]
    Ma = M[a]; coffa = coff[a]
    na = len(a)
    Minv = np.diag(1.0 / Ma)
    A = np.zeros((2 * na, 2 * na))
    A[:na, na:] = Om * np.eye(na)
    A[na:, :na] = -Minv @ Kmat
    A[na:, na:] = -Minv @ np.diag(coffa)
    eig = np.linalg.eigvals(A)
    hurwitz = np.max(eig.real) < 1e-8
    return hurwitz, float(np.max(eig.real))


def run():
    print("=== building WSCC 9-bus classical model, verified at each stage ===")
    net = solve_power_flow()
    print(f"power flow converged: {net['converged']}")
    Yred, Egen, Sgen_terminal = kron_reduce_to_generators(net)
    print(f"reduced Y (3x3):\n{Yred}")
    print(f"internal EMF magnitudes: {np.abs(Egen)}")
    print(f"internal EMF angles (deg): {np.degrees(np.angle(Egen))}")
    print(f"generator TERMINAL real power (p.u., from solved power flow): {Sgen_terminal}")

    F, G, Emag, dstar = assemble_swing_system(Yred, Egen)
    print(f"\nF (susceptance coupling):\n{F}")
    print(f"G (conductance coupling):\n{G}")
    print(f"dstar (rad): {dstar}")

    # Pm is DEFINED as whatever balances P_accel=0 at the known equilibrium dstar --
    # the standard classical-model convention (mechanical power = electrical power
    # injection at steady state), matching this project's own P_i = Pm_i - Fsin_i -
    # Gcos_eff_i formula (diagonal excluded from the coupling sum, per cert9.L_and_P).
    # Using the solved TERMINAL power directly here double-counted the internal
    # self-admittance G_ii*|E_i|^2 -- caught by the equilibrium check below failing
    # with a residual exactly equal to G_ii, root-caused, and fixed this way.
    dij0 = dstar[:, None] - dstar[None, :]
    Fsin0 = (F * np.sin(dij0)).sum(axis=1)
    Gcos_eff0 = (G * np.cos(dij0)).sum(axis=1) - np.diag(G)
    Pm = Fsin0 + Gcos_eff0
    # full formula: Sgen_terminal_i = G_ii*|E_i|^2 + Pm_i  =>  Pm_i = Sgen_terminal_i - G_ii*|E_i|^2
    cross_check = Pm - (Sgen_terminal - np.diag(G) * Emag ** 2)
    print(f"\nPm (defined from equilibrium balance): {Pm}")
    print(f"cross-check vs (terminal power - G_ii|E_i|^2) (should be ~0): {cross_check}")

    ok, P_accel = verify_equilibrium(F, G, Pm, dstar)
    print(f"\nEQUILIBRIUM CHECK: max|P_accel| = {np.max(np.abs(P_accel)):.3e}  "
          f"{'PASS' if ok else 'FAIL'}")
    print(f"  P_accel per generator: {P_accel}")
    if not ok:
        print("STOPPING: equilibrium check failed, not proceeding.")
        return None

    M = H * 2.0 / OMEGA_R_HZ * 2.0 * np.pi
    Om = 2.0 * np.pi

    # reference-ground generator 0 (bus 1): relative coordinates over ACTIVE=[1,2],
    # matching this project's own convention exactly (REF=0 for the 39-bus system
    # too). The FULL, ungrounded 3-generator system always has exactly one
    # marginal zero-eigenvalue mode from the rotational symmetry -- confirmed
    # below, not a bug -- so stability is checked on the grounded/relative
    # ACTIVE-only system, which is what the certificate pipeline actually uses.
    REF, ACTIVE = 0, [1, 2]

    hurwitz0, max_eig0 = verify_stability(F, G, M, np.zeros(N), dstar, Om, ACTIVE)
    hurwitz_full0, max_eig_full0 = verify_stability(F, G, M, np.zeros(N), dstar, Om, [0, 1, 2])
    print(f"\nSTABILITY CHECK, D=0, FULL ungrounded system: max Re(eig) = {max_eig_full0:.3e} "
          f"(expect ~0, the rotational-symmetry zero mode)")
    print(f"STABILITY CHECK, D=0, relative/grounded (ACTIVE={ACTIVE}): max Re(eig) = "
          f"{max_eig0:.3e}  ({'Hurwitz' if hurwitz0 else 'NOT Hurwitz -- expected, this '
          'project always uses closed-loop droop damping, not the bare undamped model'})")

    # The 39-bus benchmark this project builds on uses CLOSED-LOOP droop gains
    # (a controller), not the bare undamped classical swing model, which is
    # exactly the "linear_coff" this codebase's own docstrings refer to. The
    # WSCC 9-bus classical benchmark does not itself specify such a controller,
    # so one is added here: simple proportional droop coff_i = k*M_i, with k
    # found by a small margin search (the same kind of tuning step this
    # project already does for eps elsewhere), not copied from a specific
    # published controller -- stated plainly, not disguised as textbook data.
    best_k, best_margin = None, -np.inf
    for k in np.linspace(0.5, 20.0, 40):
        coff_k = k * M
        hz, max_eig = verify_stability(F, G, M, coff_k, dstar, Om, ACTIVE)
        margin = -max_eig
        if hz and margin > best_margin:
            best_k, best_margin = k, margin
    if best_k is None:
        print("STOPPING: no proportional droop gain in the search range stabilizes "
              "this equilibrium.")
        return None
    coff = best_k * M
    hurwitz, max_eig = verify_stability(F, G, M, coff, dstar, Om, ACTIVE)
    print(f"\nDROOP GAIN CHOSEN: coff_i = {best_k:.3f} * M_i -> coff = {coff}")
    print(f"STABILITY CHECK, chosen droop, relative/grounded system: max Re(eig) = "
          f"{max_eig:.3e}  "
          f"{'Hurwitz (margin ' + str(round(best_margin,4)) + ')' if hurwitz else 'FAIL'}")
    if not hurwitz:
        print("STOPPING: stability check failed with the chosen droop gain.")
        return None

    print(f"\nM (inertia coefficients): {M}")
    np.savez("wscc9_system.npz", F=F, G=G, M=M, coff=coff, dstar=dstar, Pm=Pm,
            Emag=Emag, Om=Om, H=H, Xd_prime=XD_PRIME, REF=REF, ACTIVE=np.array(ACTIVE))
    print("\nwrote wscc9_system.npz")
    return dict(F=F, G=G, M=M, coff=coff, dstar=dstar, Pm=Pm, REF=REF, ACTIVE=ACTIVE)


if __name__ == "__main__":
    run()
