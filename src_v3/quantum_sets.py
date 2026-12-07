"""Quantum (QTBM) and WKB injection for the published InSe hole-mass sets on band-edge maps that are
self-consistent with each set's own masses, from classical and from density-gradient drift-diffusion
(written by run_revision.py dg_sets as data_v3/qmaps/{classical,dg}_{edge,top}_{case}_{set}.csv).

Usage (from src_v3):  python quantum_sets.py <n_workers> [variant:case:set,...]  ->  data_v3/quantum_sets.csv
(with a list, only those entries are computed and appended, e.g. after rerunning maps that were missing)
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_check as qc  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_v3")
QD = os.path.join(D, "qmaps")
SETS = {"PL": (0.73, 0.17), "ARPES": (0.95, 0.17), "calcGWc": (0.9, 0.078), "GW": (5.35, 0.078)}
CASES = ("unpinned", "interlayer", "phiB0.8", "direct")
VARIANTS = ("classical", "dg")
KW = dict(ax=0.1, ay=0.05, nE=30, lead="metal", V_lead=-1.0)


def job(a):
    var, case, sk = a
    m_par, m_c = SETS[sk]
    r = {}
    for kind in ("edge", "top"):
        fn = os.path.join(QD, f"{var}_{kind}_{case}_{sk}.csv")
        if not os.path.exists(fn):
            return None
        x, y, Ev, meta = qc.load_map(fn)
        Lc = float(meta["x_ch0_nm"]) if kind == "top" else 0.0
        r[kind] = qc.contact_current(kind, x, y, Ev, m_par, m_c, Lc=Lc, **KW)
    return f"{var},{case},{sk},{m_par},{m_c},{r['edge'][0]},{r['top'][0]},{r['edge'][1]},{r['top'][1]}\n"


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [(v, c, k) for v in VARIANTS for c in CASES for k in SETS]
    out = os.path.join(D, "quantum_sets.csv")
    if len(sys.argv) > 2:  # only the listed variant:case:set entries, appended to the existing file
        want = {tuple(w.split(":")) for w in sys.argv[2].split(",")}
        jobs = [j for j in jobs if j in want]
    else:
        with open(out, "w") as fh:
            fh.write("variant,case,set,m_par,m_c,J_edge_q,J_top_q,J_edge_w,J_top_w\n")
    print(f"{len(jobs)} jobs on {n} workers -> {out}", flush=True)
    with Pool(n) as p:
        for i, line in enumerate(p.imap_unordered(job, jobs), 1):
            if line:
                with open(out, "a") as fh:
                    fh.write(line)
            print(f"[{i}/{len(jobs)}] {line.strip() if line else 'missing map'}", flush=True)
