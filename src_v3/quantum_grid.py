"""Quantum (QTBM) vs straight-path WKB edge/top comparison over the hole-mass grid, in parallel.

Usage (from src_v3):  python quantum_grid.py <n_workers> [fine] [case,case,...]
(with a case list the output is quantum_grid_metal_fine_<cases>.csv, e.g. python quantum_grid.py 20 fine direct)
Reads data_v3/qmaps/{top,edge}_{case}.csv (written by run_revision.py qmaps) and writes
data_v3/quantum_grid.csv with the injected currents of both models for every (case, m_c, m_par).
Both geometries inject from the same metal-like lead (isotropic m0, 1 eV below the metal Fermi level).
'fine' uses ay = 0.05 nm and 30 energies (default: ay = 0.1 nm, 20 energies).
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_check as qc  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_v3")
QD = os.path.join(D, "qmaps")
CASES = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("unpinned", "interlayer", "phiB0.8")
M_C = (0.078, 0.12, 0.17, 0.25, 0.4, 0.6, 0.9)
M_PAR = (0.3, 0.45, 0.6, 0.9, 1.3, 1.9, 3.0, 5.35)
FINE = len(sys.argv) > 2 and sys.argv[2] == "fine"


def job(a):
    case, m_c, m_par = a
    # metal-like lead (isotropic m0, 1 eV deep) for both geometries; edge lead needs ax <= 0.1 nm
    kw = dict(ax=0.1, ay=0.05, nE=30, lead="metal", V_lead=-1.0) if FINE else dict(ax=0.1, ay=0.1, nE=20, lead="metal", V_lead=-1.0)
    r = {}
    for kind in ("edge", "top"):
        x, y, Ev, meta = qc.load_map(os.path.join(QD, f"{kind}_{case}.csv"))
        Lc = float(meta["x_ch0_nm"]) if kind == "top" else 0.0
        r[kind] = qc.contact_current(kind, x, y, Ev, m_par, m_c, Lc=Lc, **kw)
    return f"{case},{m_c},{m_par},{r['edge'][0]},{r['top'][0]},{r['edge'][1]},{r['top'][1]}\n"


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [(c, mc, mp) for mc in M_C for mp in M_PAR for c in CASES]
    sfx = "" if len(sys.argv) <= 3 else "_" + "_".join(CASES)
    out = os.path.join(D, ("quantum_grid_metal_fine" if FINE else "quantum_grid_metal") + sfx + ".csv")
    with open(out, "w") as fh:
        fh.write("case,m_c,m_par,J_edge_q,J_top_q,J_edge_w,J_top_w\n")
    print(f"{len(jobs)} jobs on {n} workers -> {out}", flush=True)
    with Pool(n) as p:
        for i, line in enumerate(p.imap_unordered(job, jobs), 1):
            with open(out, "a") as fh:
                fh.write(line)
            print(f"[{i}/{len(jobs)}] {line.strip()}", flush=True)
