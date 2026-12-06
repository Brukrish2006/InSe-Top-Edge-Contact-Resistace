"""Validation and robustness of the QTBM contact-injection solver (quantum_check.py).

  python quantum_validation.py exact        -> data_v3/quantum_validation.csv
      one-dimensional rectangular barriers: QTBM transmission against the exact continuum result
  python quantum_validation.py robust [n]   -> data_v3/quantum_robustness.csv
      edge/top injected-current ratio for the interlayer-pinned Pt maps (anisotropic 0.9/0.17 m0 and
      isotropic 0.17 m0 hole masses) under changes of the lead, grid, absorption and buffer (n workers)
"""
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_check as qc  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_v3")


def exact_T(El, U0, d, m1, m2, Vl=-1.0):
    """Exact transmission from a lead (mass m1, potential Vl) through a rectangular barrier (height U0,
    width d) into a region at 0, barrier and region of mass m2, longitudinal energy El; BenDaniel-Duke
    matching (psi and psi'/m continuous), transfer matrices."""
    k1 = np.sqrt(complex((El - Vl) * m1 / qc.HB2_2M0)); q = np.sqrt(complex((El - U0) * m2 / qc.HB2_2M0))
    k3 = np.sqrt(complex(El * m2 / qc.HB2_2M0))

    def M(k, x, m):
        return np.array([[np.exp(1j * k * x), np.exp(-1j * k * x)],
                         [1j * k / m * np.exp(1j * k * x), -1j * k / m * np.exp(-1j * k * x)]])
    T3 = M(q, 0, m2) @ np.linalg.inv(M(q, d, m2)) @ M(k3, d, m2)
    M10 = M(k1, 0, m1)
    r, t = np.linalg.solve(np.array([[-M10[0, 1], T3[0, 0]], [-M10[1, 1], T3[1, 0]]]), M10[:, 0])
    return float((k3.real / m2) / (k1.real / m1) * abs(t) ** 2)


def run_exact():
    """QTBM against the exact result for 1D barriers, with a long absorber and with the absorber settings of
    the device calculations (0.1 nm grid, 40 nm after the barrier, 25-nm ramp, eta = 2 meV), for a lead of
    the film mass (0.17 m0) and a metal-like lead (1 m0, 1 eV deep)."""
    m, ay, nbuf = 0.17, 1e3, 10
    rows = []
    for ax, L, after, eta0, lab in ((0.05, 150.0, 200.0, 0.0, "long absorber"), (0.1, 25.0, 40.0, 0.002, "device absorber")):
        for m1 in (0.17, 1.0):
            for d, U0 in ((3.0, 0.3), (2.0, 0.5), (1.0, 1.0)):
                nx = int(round((d + after) / ax)) + nbuf; nb = int(round(d / ax))
                V = np.zeros((nx, 1)); V[:nbuf] = -1.0; V[nbuf:nbuf + nb] = U0
                mm = np.full((nx, 1), m); mm[:nbuf] = m1
                cap = qc.cap_ramp(nx, ax, L, 0.05)
                H, idx = qc.build_H(V, mm, mm, ax, ay)
                eps_n, chi, t_l = qc.lead_modes(-1.0, m1, m1, ax, ay, 1)
                for El in (0.03, 0.1, 0.2):
                    E = El + eps_n[0] + 1.0
                    e = np.where((V[:, 0] < E) & (np.arange(nx) >= nbuf + nb), eta0, 0.0) + cap
                    A = qc.solve_energy(E, H, e, idx[0, :], eps_n, chi, t_l)
                    ex = exact_T(El, U0, d, m1, m)
                    rows.append((lab, m1, d, U0, El, A[0], ex, A[0] / ex))
                    print(f"{lab:16s} lead {m1} m0  d={d} nm U0={U0} eV E={El} eV: QTBM/exact {A[0] / ex:.3f}", flush=True)
    with open(os.path.join(D, "quantum_validation.csv"), "w") as fh:
        fh.write("absorber,m_lead,d_nm,U0_eV,E_eV,T_qtbm,T_exact,ratio\n")
        for r in rows:
            fh.write(f"{r[0]}," + ",".join(f"{v:.6g}" for v in r[1:]) + "\n")


VARIANTS = [("baseline", {}), ("V_lead -2 eV, 0.05 nm grid", dict(V_lead=-2.0, ax=0.05, ay=0.05)),
            ("V_lead -0.5 eV", dict(V_lead=-0.5)), ("lead mass 0.5 m0", dict(m_lead=0.5)),
            ("lead mass 2 m0", dict(m_lead=2.0)), ("absorption x5", dict(eta=0.01)), ("buffer 3 nm", dict(buf=3.0)),
            ("film-mass lead", dict(lead="matched", V_lead=-0.5)),
            ("edge lead on oxide-side half", dict(edge_cover=(0.5, 1.0))), ("edge lead on top half", dict(edge_cover=(0.0, 0.5))),
            ("edge lead on middle 60%", dict(edge_cover=(0.2, 0.8)))]
MASSES = ((0.9, 0.17), (0.17, 0.17))


def job(a):
    vi, (m_par, m_c) = a
    label, kw = VARIANTS[vi]
    r = {}
    for kind in ("top", "edge"):
        x, y, Ev, meta = qc.load_map(os.path.join(D, "qmaps", f"{kind}_interlayer.csv"))
        Lc = float(meta["x_ch0_nm"]) if kind == "top" else 0.0
        k = dict(ax=0.1, ay=0.1, nE=20, lead="metal", V_lead=-1.0, do_wkb=False); k.update(kw)
        if kind == "top":
            k.pop("edge_cover", None)
        r[kind] = qc.contact_current(kind, x, y, Ev, m_par, m_c, Lc=Lc, **k)[0]
    return label, m_par, m_c, r["edge"] / r["top"]


def run_robust(n, only=None):
    """only: list of variant labels to (re)run and append to an existing CSV."""
    jobs = [(vi, mm) for vi in range(len(VARIANTS)) for mm in MASSES if only is None or VARIANTS[vi][0] in only]
    with Pool(n) as p:
        res = p.map(job, jobs)
    fn = os.path.join(D, "quantum_robustness.csv")
    with open(fn, "a" if only else "w") as fh:
        if not only:
            fh.write("variant,m_par,m_c,edge_over_top_quantum\n")
        for label, m_par, m_c, rq in res:
            fh.write(f"\"{label}\",{m_par},{m_c},{rq:.6g}\n")
            print(f"{label:28s} ({m_par},{m_c}) edge/top {rq:.3g}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "exact"
    if what == "exact":
        run_exact()
    elif what == "robust":
        run_robust(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    else:  # robust_only <n> <variant label>[;<variant label>...]
        run_robust(int(sys.argv[2]), only=sys.argv[3].split(";"))
