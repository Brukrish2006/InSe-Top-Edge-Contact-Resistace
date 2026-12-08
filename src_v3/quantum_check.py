"""Two-dimensional quantum-transport check of the WKB contact-injection model.

For a top and an edge contact on the band-edge map of a drift-diffusion run, the script solves the
effective-mass Schroedinger equation for holes with an anisotropic mass tensor (x in-plane, y along c)
by the quantum transmitting boundary method (QTBM):

    -hbar^2/2 [d/dx (1/m_x) d/dx + d/dy (1/m_y) d/dy] psi + (V - i eta) psi = E psi

The contact is an ideal reservoir lead of the same material (hole potential V_lead below the metal Fermi
level), attached through the vdW gap (top contact: 0.3 nm, 2 eV, free-electron mass) or directly (edge).
A weak absorbing potential eta in the semiconductor represents scattering; the injected current is the
absorbed flux, summed over lead modes and energies with a Boltzmann supply. The same quantity is computed
with the straight-path WKB model of the paper (most favourable of the 0-75 degree paths from each contact
node, parabolic tensor mass). The script compares the top/edge ratio of the two models.

Usage:  python quantum_check.py [data_v3/qmaps]      (numpy + scipy only)
"""
import glob
import math
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HB2_2M0 = 0.0380998  # hbar^2/(2 m0) in eV nm^2
KT = 0.025852


# ----------------------------------------------------------------------------- lattice Hamiltonian
def build_H(V, mx, my, ax, ay):
    """Finite-difference Hamiltonian on an (nx, ny) grid with hard walls (psi = 0 beyond the edges, so every
    site carries four bond terms on its diagonal); bond masses are harmonic means of the site masses. A lead
    attached to an edge replaces the hard wall there through its self-energy."""
    nx, ny = V.shape
    idx = np.arange(nx * ny).reshape(nx, ny)
    txs = HB2_2M0 / (mx * ax * ax); tys = HB2_2M0 / (my * ay * ay)  # site hoppings (used for wall bonds)
    tx = HB2_2M0 / (2.0 / (1.0 / mx[:-1, :] + 1.0 / mx[1:, :]) * ax * ax)
    ty = HB2_2M0 / (2.0 / (1.0 / my[:, :-1] + 1.0 / my[:, 1:]) * ay * ay)
    diag = V.astype(complex).copy()
    diag[:-1, :] += tx; diag[1:, :] += tx; diag[0, :] += txs[0, :]; diag[-1, :] += txs[-1, :]
    diag[:, :-1] += ty; diag[:, 1:] += ty; diag[:, 0] += tys[:, 0]; diag[:, -1] += tys[:, -1]
    rows = [idx[:-1, :].ravel(), idx[1:, :].ravel(), idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx.ravel()]
    cols = [idx[1:, :].ravel(), idx[:-1, :].ravel(), idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx.ravel()]
    vals = [-tx.ravel(), -tx.ravel(), -ty.ravel(), -ty.ravel(), diag.ravel()]
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny, nx * ny))
    return H, idx


def lead_modes(Vl, m_long, m_tr, a_long, a_tr, n_tr):
    """Transverse eigenmodes of a uniform lead (hard walls) and its longitudinal hopping."""
    t_tr = HB2_2M0 / (m_tr * a_tr * a_tr)
    T = np.diag(np.full(n_tr, 2 * t_tr)) - np.diag(np.full(n_tr - 1, t_tr), 1) - np.diag(np.full(n_tr - 1, t_tr), -1)
    eps, chi = np.linalg.eigh(T)
    t_l = HB2_2M0 / (m_long * a_long * a_long)
    return eps + Vl, chi, t_l


def solve_energy(E, H, eta_sites, bnodes, eps_n, chi, t_l):
    """QTBM at energy E: returns absorbed fraction for each propagating lead mode (unit incident flux).
    eta_sites may be an array or a function of E (energy-dependent absorption)."""
    N = H.shape[0]
    if callable(eta_sites):
        eta_sites = eta_sites(E)
    # longitudinal wavevectors of every lead mode: E = eps_n + 2 t_l (1 - cos ka)
    c = 1.0 - (E - eps_n) / (2 * t_l)
    ka = np.arccos(np.clip(c, -1, 1)).astype(complex)
    ev = np.abs(c) > 1  # evanescent modes
    ka[ev] = 1j * np.arccosh(np.abs(c[ev])) + (np.pi if np.any(c[ev] < -1) else 0) * (c[ev] < -1)
    # self-energy of the lead on its boundary nodes
    Sig_n = -t_l * np.exp(1j * ka)
    Sig = (chi * Sig_n) @ chi.T
    A = (sp.identity(N, dtype=complex) * E - H + 1j * sp.diags(eta_sites)).tolil()
    bi = np.asarray(bnodes)
    sub = A[np.ix_(bi, bi)].toarray() - Sig
    for a_, i in enumerate(bi):
        for b_, j in enumerate(bi):
            A[i, j] = sub[a_, b_]
    A = A.tocsc()
    lu = spla.splu(A)
    prop = np.where(~ev & (np.abs(np.sin(ka.real)) > 1e-9))[0]
    out = []
    for n in prop:
        s = np.zeros(N, dtype=complex)
        s[bi] = chi[:, n] * (-t_l) * (np.exp(-1j * ka[n]) - np.exp(1j * ka[n]))
        psi = lu.solve(s)
        absorbed = np.sum(eta_sites * np.abs(psi) ** 2)
        inc = t_l * np.sin(ka[n].real)  # unit-amplitude incident flux (energy units; 2/hbar cancels)
        out.append(absorbed / inc)
    return np.array(out)


# ----------------------------------------------------------------------------- WKB counterpart
METRIC = "action"  # "action": m = m_x cx^2 + m_y cy^2 (least-action, correct); "harmonic": 1/m = cx^2/m_x + cy^2/m_y


def wkb_node(Vgrid, x, y, i0, j0, nvec, mx, my, E, angles=(0, 15, 30, 45, 60, 75), h=0.05, Lmax=40.0):
    """Largest straight-path WKB transmission from node (i0, j0) at energy E (parabolic tensor mass)."""
    from scipy.interpolate import RegularGridInterpolator
    f = wkb_node.interp
    best = 0.0
    tan = np.array([abs(nvec[1]), abs(nvec[0])])
    s = np.arange(0, Lmax, h)
    for deg in angles:
        for sg in ((1.0,) if deg == 0 else (1.0, -1.0)):
            th = math.radians(deg)
            d = math.cos(th) * nvec + sg * math.sin(th) * tan
            px, py = x[i0] + s * d[0], y[j0] + s * d[1]
            ok = (px >= x[0]) & (px <= x[-1]) & (py >= y[0]) & (py <= y[-1])
            if not ok.any():
                continue
            stop = np.argmin(ok) if not ok.all() else len(ok)
            if stop < 3:
                continue
            U = f(np.c_[px[:stop], py[:stop]]) - E
            m = (mx * d[0] ** 2 + my * d[1] ** 2) if METRIC == "action" else 1.0 / (d[1] ** 2 / my + d[0] ** 2 / mx)
            kap = np.sqrt(np.clip(U, 0, None) * m / HB2_2M0)
            # integrate only up to the classical turning point (first point where U < 0 after the barrier)
            neg = np.where(U < 0)[0]
            if not len(neg):
                continue  # no turning point on this path: energy not reachable along it (as in the TCAD model)
            end = neg[0]
            if end < 2:
                return 1.0
            T = math.exp(-2 * np.trapezoid(kap[:end], dx=h))
            best = max(best, T)
    return best


# ----------------------------------------------------------------------------- driver
def load_map(fn):
    d = np.genfromtxt(fn, delimiter=",", names=True)
    x = np.unique(np.round(d["x_nm"], 5)); y = np.unique(np.round(d["y_nm"], 5))
    Ev = np.full((len(x), len(y)), np.nan)
    Ev[np.searchsorted(x, np.round(d["x_nm"], 5)), np.searchsorted(y, np.round(d["y_nm"], 5))] = d["Ev_eV"]
    meta = dict(l.strip().split("=") for l in open(fn.replace(".csv", "_meta.txt")) if "=" in l)
    return x, y, Ev, meta


def regrid(x, y, B, ax, ay, x0, x1):
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((x, y), B, bounds_error=False, fill_value=None)
    xs = np.arange(x0, x1 + 1e-9, ax); ys = np.arange(y[0], y[-1] + 1e-9, ay)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return xs, ys, f(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)


def cap_ramp(n, a, length, emax):
    """Smooth absorbing ramp over the last `length` nm of an axis of n sites (spacing a)."""
    u = np.arange(n) * a
    return emax * np.clip((u - (u[-1] - length)) / length, 0, 1) ** 2


# Six-layer InSe topmost valence subband, in-plane (Ceferino et al., PRB 101, 245432 (2020), Table I, L = 6):
# electron energy eps_v(k) = A2 k^2 + A4 k^4 + A6 k^6 + A8 k^8 (eV, k in 1/Angstrom); inverted (sombrero) near Gamma.
CEF6 = (0.487, -34.556, 368.254, -1745.505)
_H2M = 3.80998  # hbar^2 / (2 m0) in eV Angstrom^2


def flatband_mass_table(A=CEF6, e_lo=-2.0, e_hi=1.0, n=1201, m_min=0.05, m_max=10.0):
    """Energy-dependent in-plane hole mass (units of m0) versus local hole kinetic energy eps (eV) for the
    polynomial dispersion A. eps > 0: m = hbar^2 k^2 / (2 eps) on the outer real branch. eps < 0 (in a barrier):
    m = hbar^2 (Im k)^2 / (2 |eps|) for the slowest-decaying complex root, i.e. the decay of the evanescent wave
    only; its in-plane oscillation (Re k) is dropped, which ignores the momentum mismatch and so favours edge
    injection, as does the light mass of the polynomial's complex roots deep in the gap."""
    kk = np.linspace(0.0, 0.8, 80001)
    ev = sum(a * kk ** (2 * (i + 1)) for i, a in enumerate(A))
    i0 = int(np.argmax(ev[:40000]))
    Etop = ev[i0]
    eps = np.linspace(e_lo, e_hi, n)
    m = np.empty(n)
    out_k, out_e = kk[i0:], Etop - ev[i0:]  # outer branch, hole energy increasing with k
    good = np.r_[True, np.diff(out_e) > 0]
    out_k, out_e = out_k[good], out_e[good]
    for j, e in enumerate(eps):
        if e > 1e-4:
            k = np.interp(e, out_e, out_k)
            m[j] = _H2M * k * k / e
        elif e < -1e-4:
            u = np.roots([A[3], A[2], A[1], A[0], -(Etop - e)]).astype(complex)
            kr = np.sqrt(u)
            kr = np.concatenate([kr, -kr])
            kr = kr[kr.imag > 1e-9]
            m[j] = _H2M * kr.imag.min() ** 2 / abs(e)
        else:
            m[j] = m_max
    return eps, np.clip(m, m_min, m_max)


def contact_current(kind, x, y, Ev, m_par, m_c, Lc=50.0, ax=0.2, ay=0.1, eta=0.002, V_lead=-0.5, m_lead=None,
                    d_gap=0.3, phi_gap=2.0, buf=1.0, x_after=40.0, cap_len=25.0, cap_max=0.05, nE=36, do_wkb=True,
                    lead="matched", edge_cover=None, nonpar=None, Eg_np=1.39, np_floor=0.1):
    """lead="matched": reservoir with the film's own mass tensor (no mass step at the contact);
    lead="metal": isotropic metal-like reservoir (mass m_lead, default 1.0 m0, potential V_lead) for both
    geometries, so the mass steps at the metal/film (edge) and gap/film (top) interfaces are physical.
    nonpar: None (parabolic), "kane_x" or "kane_xy": two-band (Kane) energy-dependent mass in the film,
    m(eps) = m (1 + eps/Eg_np) with eps = E - V the local hole kinetic energy (negative in barriers), clipped at
    np_floor*m, applied to the in-plane mass only (kane_x) or to both masses (kane_xy). In a barrier this gives the
    two-band decay kappa^2 = 2 m U (1 - U/Eg) / hbar^2, which lightens tunnelling deep in the gap."""
    if lead == "metal" and m_lead is None:
        m_lead = 1.0
    """Quantum (QTBM) and WKB injected current, in common arbitrary units, of one contact on a hole-barrier map.

    The reservoir lead and a `buf`-nm buffer have the isotropic mass m_lead (default: DOS mass) and potential
    V_lead for both geometries, so the supply per unit contact length is the same and only the tunnelling
    region differs. eta: weak uniform absorption in the semiconductor (scattering); cap_*: absorbing ramp at
    the far end of the domain."""
    # the lead and buffer carry the film's own mass tensor, so lead modes and film modes have the same transverse
    # energies and the comparison isolates the tunnelling region; currents are compared per lead mode
    B = -Ev  # hole potential energy (metal Fermi level at 0)
    from scipy.interpolate import RegularGridInterpolator
    if kind == "edge":
        xs, ys, Bq = regrid(x, y, B, ax, ay, 0.0, x_after)
        nb = int(round(buf / ax))
        nx0, ny = Bq.shape
        V = np.concatenate([np.full((nb, ny), V_lead), Bq], axis=0)
        mx = np.full((nb + nx0, ny), m_par); my = np.full((nb + nx0, ny), m_c)
        if lead == "metal":
            mx[:nb, :] = m_lead; my[:nb, :] = m_lead
        j0, j1 = 0, ny
        if edge_cover is not None:  # metal touches only part of the end face (fractions of t from the top surface)
            j0 = int(round(edge_cover[0] * (ny - 1))); j1 = int(round(edge_cover[1] * (ny - 1))) + 1
            out_ = np.ones(ny, bool); out_[j0:j1] = False
            V[:nb, out_] = phi_gap; mx[:nb, out_] = 1.0; my[:nb, out_] = 1.0  # vacuum-like gap elsewhere
        etas = np.concatenate([np.zeros((nb, ny)), np.full((nx0, ny), eta)], axis=0)
        etas += cap_ramp(nb + nx0, ax, cap_len, cap_max)[:, None]
        H, idx = build_H(V, mx, my, ax, ay)
        bnodes = idx[0, j0:j1]
        eps_n, chi, t_l = (lead_modes(V_lead, m_lead, m_lead, ax, ay, j1 - j0) if lead == "metal"
                           else lead_modes(V_lead, m_par, m_c, ax, ay, j1 - j0))
        nvec = np.array([1.0, 0.0]); cnodes = [(0, j) for j in range(j0, j1)]; Tg = 1.0
        wkb_grid = (xs, ys, Bq)
    else:
        xs, ys, Bq = regrid(x, y, B, ax, ay, 0.0, Lc + x_after)
        nx, ny0 = Bq.shape
        ng = int(round(d_gap / ay)); nb = int(round(buf / ay))
        ic = int(round(Lc / ax)) + 1  # contact columns 0..ic-1
        V = np.concatenate([np.full((nx, nb), V_lead), np.full((nx, ng), phi_gap), Bq], axis=1)
        mbx, mby = (m_lead, m_lead) if lead == "metal" else (m_par, m_c)
        mx = np.concatenate([np.full((nx, nb), mbx), np.ones((nx, ng)), np.full((nx, ny0), m_par)], axis=1)
        my = np.concatenate([np.full((nx, nb), mby), np.ones((nx, ng)), np.full((nx, ny0), m_c)], axis=1)
        # buffer exists only above the contact; elsewhere it is part of the gap barrier
        V[ic:, :nb] = phi_gap; mx[ic:, :nb] = 1.0; my[ic:, :nb] = 1.0
        etas = np.concatenate([np.zeros((nx, nb + ng)), np.full((nx, ny0), eta)], axis=1)
        etas[:, nb + ng:] += cap_ramp(nx, ax, cap_len, cap_max)[:, None]
        H, idx = build_H(V, mx, my, ax, ay)
        bnodes = idx[:ic, 0]
        eps_n, chi, t_l = (lead_modes(V_lead, m_lead, m_lead, ay, ax, ic) if lead == "metal"
                           else lead_modes(V_lead, m_c, m_par, ay, ax, ic))
        nvec = np.array([0.0, 1.0]); cnodes = [(i, 0) for i in range(ic)]
        Tg = math.exp(-2 * math.sqrt(phi_gap / HB2_2M0) * d_gap)  # vdW-gap WKB factor, as in the TCAD model
        wkb_grid = (xs, ys, Bq)
    semi = (etas > 0).ravel()          # semiconductor sites (uniform eta was set there)
    cap = np.zeros(V.size)
    if kind == "edge":
        cap = np.repeat(cap_ramp(V.shape[0], ax, cap_len, cap_max)[:, None], V.shape[1], axis=1).ravel()
    else:
        c2 = np.zeros(V.shape); c2[:, nb + ng:] = cap_ramp(V.shape[0], ax, cap_len, cap_max)[:, None]; cap = c2.ravel()
    Vflat = V.ravel().real
    film = etas > 0  # film sites: only they carry scattering or the far-end absorber

    if nonpar == "flat6":
        _te, _tm = flatband_mass_table()

    def H_at(E):
        if nonpar is None:
            return H
        if nonpar == "flat6":  # in-plane mass from the six-layer dispersion; c-axis mass unchanged
            mxE = np.where(film, np.interp(E - V.real, _te, _tm), mx)
            return build_H(V, mxE, my, ax, ay)[0]
        f = np.clip(1.0 + (E - V.real) / Eg_np, np_floor, None)
        mxE = np.where(film, mx * f, mx)
        myE = np.where(film, my * f, my) if nonpar == "kane_xy" else my
        return build_H(V, mxE, myE, ax, ay)[0]

    def eta_sites(E):  # scattering only where holes are classically allowed, plus the far-end absorber
        return np.where(semi & (Vflat < E), eta, 0.0) + cap
    B0 = float(np.nanmax(B))
    Es = np.linspace(0.0, max(B0, 0.05) + 6 * KT, nE)
    dE = Es[1] - Es[0]
    Jq = 0.0
    for E in Es:
        A = solve_energy(E, H_at(E), eta_sites, bnodes, eps_n, chi, t_l)
        if len(A):
            Jq += (np.sum(A) if lead == "metal" else np.mean(A)) * math.exp(-E / KT) * dE
    Jw = None
    if do_wkb:
        xs_, ys_, Bq_ = wkb_grid
        wkb_node.interp = RegularGridInterpolator((xs_, ys_), Bq_, bounds_error=False, fill_value=None)
        sub = cnodes[::max(1, len(cnodes) // 50)]
        Eg = np.linspace(float(np.nanmin(Bq_)) - 0.6, B0 + 6 * KT, 70)
        Tn = np.array([[wkb_node(Bq_, xs_, ys_, i, j, nvec, m_par, m_c, e) for e in Eg] for (i, j) in sub])
        Tbar = Tn.mean(axis=0)
        Etr = eps_n - V_lead  # transverse energies of the lead modes
        Jw = 0.0
        for E in Es:
            El = E - Etr[Etr < E - V_lead]
            if len(El):
                Tm = np.exp(np.interp(El, Eg, np.log(np.clip(Tbar, 1e-300, None))))
                Jw += Tg * (np.sum(Tm) if lead == "metal" else np.mean(Tm)) * math.exp(-E / KT) * dE
    return Jq, Jw


if __name__ == "__main__":
    qd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_v3", "qmaps")
    for m_par, m_c in ((0.9, 0.17), (0.17, 0.17)):
        print(f"\n== masses m_par={m_par} m_c={m_c}")
        for case in ("phiB0.8", "interlayer", "unpinned"):
            res = {}
            for kind in ("top", "edge"):
                fn = os.path.join(qd, f"{kind}_{case}.csv")
                if not os.path.exists(fn):
                    continue
                x, y, Ev, meta = load_map(fn)
                Lc = float(meta.get("x_ch0_nm", 50.0)) if kind == "top" else 0.0
                res[kind] = contact_current(kind, x, y, Ev, m_par, m_c, Lc=Lc)
            if len(res) == 2:
                rq = res["edge"][0] / res["top"][0]; rw = res["edge"][1] / res["top"][1]
                print(f"{case:12s} edge/top injected current: quantum {rq:.3g}  WKB {rw:.3g}  ratio quantum/WKB {rq / rw:.3g}")
