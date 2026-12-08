"""Quantum injection with a non-parabolic (two-band) hole dispersion, and a numerical-refinement check.

Repeats the QTBM injection of quantum_sets.py on the same band-edge maps with the two-band energy-dependent
mass of quantum_check.contact_current (nonpar="kane_x": in-plane only; "kane_xy": both directions), and the
parabolic calculation on a grid twice as fine with twice as many energies ("refine").

Usage (from src_v3):  python quantum_nonpar.py <n_workers> [variant,...]  ->  data_v3/quantum_nonpar.csv (appends)
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_check as qc  # noqa: E402
from quantum_sets import SETS, CASES, KW, QD, D  # noqa: E402

OUT = os.path.join(D, "quantum_nonpar.csv")
REFINE = dict(ax=0.05, ay=0.025, nE=60, lead="metal", V_lead=-1.0)


def jobs(variants):
    out = []
    for v in variants:
        maps = ("classical", "dg") if v.startswith(("kane", "flat")) else ("classical",)
        cases = CASES if v.startswith(("kane", "flat")) else ("interlayer", "phiB0.8")
        # flat6 sets the in-plane mass itself, so only the c-axis mass (0.17 or 0.078) distinguishes the sets
        sets = ("PL", "calcGWc") if v.startswith("flat") else (SETS if v.startswith("kane") else ("PL", "GW"))
        out += [(v, mp, c, k) for mp in maps for c in cases for k in sets]
    return out


def job(a):
    v, mp, case, sk = a
    m_par, m_c = SETS[sk]
    kw = dict(REFINE) if v == "refine" else dict(KW, nonpar=v)
    if v == "flat6":
        m_par = 1.0  # placeholder: the in-plane film mass is set by the six-layer dispersion
    r = {}
    for kind in ("edge", "top"):
        fn = os.path.join(QD, f"{mp}_{kind}_{case}_{sk}.csv")
        if not os.path.exists(fn):
            return None
        x, y, Ev, meta = qc.load_map(fn)
        Lc = float(meta["x_ch0_nm"]) if kind == "top" else 0.0
        r[kind] = qc.contact_current(kind, x, y, Ev, m_par, m_c, Lc=Lc, do_wkb=False, **kw)[0]
    return f"{v},{mp},{case},{sk},{m_par},{m_c},{r['edge']},{r['top']}\n"


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    variants = sys.argv[2].split(",") if len(sys.argv) > 2 else ["kane_x", "kane_xy", "refine"]
    J = jobs(variants)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT).read().splitlines()[1:]:
            done.add(tuple(l.split(",")[:4]))
    else:
        open(OUT, "w").write("variant,map,case,set,m_par,m_c,J_edge_q,J_top_q\n")
    J = [j for j in J if j not in done]
    print(f"{len(J)} jobs on {n} workers -> {OUT}", flush=True)
    with Pool(n) as p:
        for i, line in enumerate(p.imap_unordered(job, J), 1):
            if line:
                open(OUT, "a").write(line)
            print(f"[{i}/{len(J)}] {line.strip() if line else 'missing map'}", flush=True)
