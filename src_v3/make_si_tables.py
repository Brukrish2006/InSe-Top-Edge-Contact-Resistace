"""Write the data tables of the Supplementary Information from data_v3/*.csv.

Run:  python src_v3/make_si_tables.py      ->  paper_v3/si_tables/*.tex  (\\input by InSe_v3_SI.tex)
"""
import math
import os

import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "data_v3")
O = os.path.join(H, "..", "paper_v3", "si_tables")
os.makedirs(O, exist_ok=True)

CASES6 = [("phiB=0.2", "fixed barrier", 0.20), ("unpinned", "Pt, unpinned", 0.25), ("interlayer (measured)", "Pt, interlayer", 0.52),
          ("phiB=0.6", "fixed barrier", 0.60), ("phiB=1.0", "fixed barrier", 1.00), ("direct (measured)", "Pt, direct", 1.05)]


def rd(n):
    d = pd.read_csv(os.path.join(D, n + ".csv"))
    if "failed" in d:
        d = d[d["failed"].fillna(0) == 0]
    return d


def f(v, sig=3):
    """Number for a table: 3 significant figures, powers of ten from 1e4 and below 1e-3; -- if missing."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    a = abs(v)
    if a >= 1e4 or (0 < a < 1e-3):
        e = int(math.floor(math.log10(a)))
        m = v / 10 ** e
        ms = f"{m:.{sig - 1}f}".rstrip("0").rstrip(".")
        if float(ms) >= 10:
            e += 1; ms = f"{v / 10 ** e:.{sig - 1}f}".rstrip("0").rstrip(".")
        return f"${ms}\\times10^{{{e}}}$" if ms != "1" else f"$10^{{{e}}}$"
    if a >= 100:
        return f"{float(f'{v:.3g}'):.0f}"
    return f"{v:.{sig}g}"


def write(name, body):
    with open(os.path.join(O, name + ".tex"), "w") as fh:
        fh.write(body)
    print("wrote", name)


def pv(d, idx):
    return d.pivot_table(index=idx, columns="geom", values="R_tot")


def crossing(x, y):
    lx, ly = np.asarray(x, float), np.log(np.asarray(y, float))
    for i in range(len(lx) - 1):
        if ly[i] > 0 >= ly[i + 1]:
            return lx[i] + (lx[i + 1] - lx[i]) * ly[i] / (ly[i] - ly[i + 1])
    return np.nan


# ---------------------------------------------------------------- Table S: mass variants (kane_map)
km = rd("kane_map")
r = pv(km, ["variant", "case", "m_par"]); r = (r["top50"] / r["edge"])
rows = []
for case, lab, pb in CASES6:
    xs = [crossing(r[v][case].sort_index().index, r[v][case].sort_index().values) for v in ("parabolic", "kane", "kane_oblique")]
    ys = [r[v][case][0.9] for v in ("parabolic", "kane", "kane_oblique")]
    rows.append(f"{lab} & {pb:.2f} & " + " & ".join("--" if not np.isfinite(x) else f"{x:.2f}" for x in xs) + " & " + " & ".join(f(y, 2) for y in ys) + r" \\")
write("tab_mass", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- thickness
to, tk = pv(rd("thickness_obl"), ["case", "layers"]), pv(rd("thickness_kane"), ["case", "layers"])
rows = []
for case, lab in (("interlayer (measured)", "Interlayer"), ("direct (measured)", "Direct")):
    for i, n in enumerate((3, 4, 6, 8, 12)):
        cells = []
        for t in (to, tk):
            e = t["edge"].get((case, n), np.nan); p_ = t["top50"].get((case, n), np.nan)
            cells += [f(e), f(p_), f(p_ / e, 2) if np.isfinite(e) and np.isfinite(p_) else "--"]
        if all(c == "--" for c in cells):
            continue
        rows.append(f"{lab if i == 0 or (case.startswith('direct') and n == 4) else ''} & {n} & " + " & ".join(cells) + r" \\")
write("tab_thickdir", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- metals (aniso_metals)
am = rd("aniso_metals")
am_m = am[am.metal.notna() & (am.study != "barrier") if "study" in am else am.metal.notna()]
p = am_m.pivot_table(index=["case", "metal"], columns="geom", values="R_tot")
pb_ = am_m.groupby(["case", "metal"]).phiBp.mean()
rows = []
for case, lab in (("direct (measured)", r"Direct ($S=0.05$)"), ("interlayer (measured)", r"Interlayer ($S=0.5$)"),
                  ("ideal MIGS (DFT)", r"Calculated ($S=0.18$)"), ("unpinned", r"Unpinned ($S=1$)")):
    first = True
    for m in ("Pt", "Pd", "Au", "Cr", "Ti"):
        if (case, m) not in p.index or p.loc[(case, m)].isna().any():
            continue
        e, t = p.loc[(case, m), "edge"], p.loc[(case, m), "top50"]
        rows.append(f"{lab if first else ''} & {m} & {pb_[(case, m)]:.2f} & {f(e)} & {f(t)} & {f(t / e, 2)} " + r"\\")
        first = False
write("tab_anisometals", "\n".join(rows) + "\n")
bs = am[am.metal.isna()] if "metal" in am else None
if bs is not None and len(bs):
    b = bs.pivot_table(index="phiB_set", columns="geom", values="R_tot")
    write("txt_barriersweep", ", ".join(f(v, 2) for v in (b["top50"] / b["edge"]).values) + "\n")

# separate pinning (Pt)
S_ = [("direct (measured)", "0.05"), ("ideal MIGS (DFT)", "0.18"), ("interlayer (measured)", "0.5"), ("unpinned", "1")]
rows = []
for ce, se in S_:
    cells = [f(p.loc[(ct, "Pt"), "top50"] / p.loc[(ce, "Pt"), "edge"], 2) for ct, _ in S_]
    rows.append(f"{se} & " + " & ".join(cells) + r" \\")
write("tab_seppin", "\n".join(rows) + "\n")
write("txt_seppin_header", " & ".join(f"{s} ({pb_[(c, 'Pt')]:.2f}~eV)" for c, s in S_) + "\n")

# ---------------------------------------------------------------- physics sensitivity
base = r["kane_oblique"].xs(0.9, level="m_par")
ia = pv(rd("image_aniso"), ["variant", "case"]); ia = ia["top50"] / ia["edge"]
ps = pv(rd("physics_sens"), ["variant", "case"]); ps = ps["top50"] / ps["edge"]
rows = []
for case, lab, pb in CASES6:
    rows.append(f"{lab} & {pb:.2f} & {f(base[case], 2)} & {f(ia['iso_6.4'][case], 2)} & {f(ia['eps_c_half'][case], 2)} & "
                f"{f(ia['eps_c_double'][case], 2)} & {f(ps['kane_c'][case], 2)} " + r"\\")
write("tab_physsens", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- hybrid
hy = pv(rd("hybrid"), ["variant", "case"]); ho = pv(rd("hybrid_overlap"), ["variant", "case"])
rows = []
for case, lab, pb in CASES6:
    vals = [ho.loc[("aniso", case), f"hybrid{L}"] for L in (2, 5, 10, 20)] + [hy.loc[("aniso", case), "hybrid50"]]
    e, t = hy.loc[("aniso", case), "edge"], hy.loc[("aniso", case), "top50"]
    best = min(vals + [e, t])
    cell = lambda v: (r"\textbf{" + f(v) + "}") if v == best else f(v)  # noqa: E731
    rows.append(f"{lab} & {pb:.2f} & " + " & ".join(cell(v) for v in vals) + f" & {cell(e)} / {cell(t)} " + r"\\")
write("tab_hybrid", "\n".join(rows) + "\n")

# Deylgat-like
dy = rd("deylgat_cond")
pd_ = pv(dy, ["variant", "case"])
names = [("deylgat", r"Deylgat-like (2 layers, $10^{20}$, 0.5~$m_0$)"), ("low_doping", r"$N_A=10^{16}$~cm$^{-3}$"),
         ("six_layer", "six layers"), ("aniso_mass", r"anisotropic mass (0.17/0.9~$m_0$)")]
rows = []
for v, lab in names:
    for i, (c, pb) in enumerate((("phiB=0.3", 0.3), ("phiB=0.7", 0.7))):
        e, t, h = pd_.loc[(v, c), "edge"], pd_.loc[(v, c), "top5"], pd_.loc[(v, c), "hybrid5"]
        rows.append(f"{lab if i == 0 else ''} & {pb} & {f(e)} & {f(t)} & {f(h)} & {f(t / e, 2)} " + r"\\")
write("tab_deylgat", "\n".join(rows) + "\n")

# T_edge scan
te = rd("hybrid_tedge")
tops = {("deylgat", "phiB=0.3"): pd_.loc[("deylgat", "phiB=0.3"), "top5"], ("deylgat", "phiB=0.7"): pd_.loc[("deylgat", "phiB=0.7"), "top5"]}
for c in ("unpinned", "interlayer (measured)"):
    tops[("inse_aniso", c)] = te[(te.variant == "inse_aniso") & (te.case == c) & (te.geom == "top5")].R_tot.mean()
cols = [("deylgat", "phiB=0.3"), ("deylgat", "phiB=0.7"), ("inse_aniso", "unpinned"), ("inse_aniso", "interlayer (measured)")]
rows = []
for T in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
    cells = []
    for v, c in cols:
        s = te[(te.variant == v) & (te.case == c) & np.isclose(te.T_edge, T)]
        e = s[s.geom == "edge"].R_tot.mean(); h = s[s.geom == "hybrid5"].R_tot.mean()
        best = np.nanmin([e, tops[(v, c)]]) if np.isfinite(e) else tops[(v, c)]
        hb = h / best if np.isfinite(h) else np.nan
        hbs = f(hb, 2) if np.isfinite(hb) else "--"
        if np.isfinite(hb) and hb < 1:
            hbs = r"\textbf{" + hbs + "}"
        cells += [f(e) if np.isfinite(e) else "--", hbs]
    rows.append(f"{T:g} & " + " & ".join(cells) + r" \\")
write("tab_tedge", "\n".join(rows) + "\n")
write("txt_tedge_tops", ", ".join(f(tops[k]) for k in cols) + "\n")

# ---------------------------------------------------------------- bottom
bo = pv(rd("bottom"), ["variant", "case"]); bl = pv(rd("bottom_lowbar"), ["variant", "case"])
rows = []
for c, lab, pb in [("phiB=0.0", "fixed barrier", 0.0), ("phiB=0.1", "fixed barrier", 0.1)]:
    rows.append(f"{lab} & {pb:.2f} & {f(bl.loc[('aniso', c), 'bottom50'])} & {f(bl.loc[('aniso', c), 'top50'])} & {f(bl.loc[('aniso', c), 'edge'])} & & & " + r"\\")
for case, lab, pb in CASES6:
    a = [bo["bottom50"].get(("aniso", case), np.nan), hy.loc[("aniso", case), "top50"], hy.loc[("aniso", case), "edge"]]
    i = [bo["bottom50"].get(("isotropic_baseline", case), np.nan), hy.loc[("isotropic_baseline", case), "top50"], hy.loc[("isotropic_baseline", case), "edge"]]
    rows.append(f"{lab} & {pb:.2f} & " + " & ".join(f(v) for v in a + i) + r" \\")
write("tab_bottom", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- semiclassical vs quantum thresholds and InSe mass sets
thr = pd.read_csv(os.path.join(D, "threshold_summary.csv"))
lab4 = {"unpinned": "Pt, unpinned (0.25~eV)", "interlayer (measured)": "Pt, interlayer (0.52~eV)",
        "phiB=0.8": "fixed barrier (0.80~eV)", "direct (measured)": "Pt, direct (1.05~eV)"}
rows = []
for case in ("unpinned", "interlayer (measured)", "phiB=0.8", "direct (measured)"):
    s = thr[thr.case == case].sort_values("m_c")
    for i, (_, rr) in enumerate(s.iterrows()):
        def g(col, mpmax=5.35):
            v = rr.get(col, np.nan)
            if np.isfinite(v):
                return f"{v:.2g}" if v < 10 else f"{v:.0f}"
            for c_, k_ in (("thr_q", "q"), ("thr_wkb", "w")):
                if col == c_ and np.isfinite(rr.get(f"{k_}_ratio_at_min", np.nan)):
                    return f"$<{0.3 / rr.m_c:.2g}$" if rr[f"{k_}_ratio_at_min"] < 1 else f"$>{5.35 / rr.m_c:.2g}$"
            if col == "thr_wkb" and case == "direct (measured)":
                return ""
            if col == "thr_q" and case == "direct (measured)":
                return ""
            if col == "thr_dd":
                return f"$<{0.3 / rr.m_c:.2g}$" if rr.dd_ratio_at_min < 1 else f"$>{5.35 / rr.m_c:.2g}$"
            return "--"
        rows.append(f"{lab4[case] if i == 0 else ''} & {rr.m_c:g} & {g('thr_dd')} & {g('thr_wkb')} & {g('thr_q')} " + r"\\")
    rows.append(r"\addlinespace")
write("tab_thr", "\n".join(rows[:-1]) + "\n")

sets = pd.read_csv(os.path.join(D, "inse_mass_sets.csv"))
st = sets.pivot_table(index=["case", "set"], columns="model", values="top_over_edge")
rows = []
for case in ("unpinned", "interlayer (measured)", "phiB=0.8", "direct (measured)"):
    for i, k in enumerate(("PL", "ARPES", "calc+GWc", "GW")):
        v = st.loc[(case, k)]
        cells = [f(v.get(m, np.nan), 2) if np.isfinite(v.get(m, np.nan)) else "" for m in ("drift-diffusion", "WKB injection", "quantum injection")]
        nm = {"PL": "PL (0.73, 0.17)", "ARPES": "ARPES (0.95, 0.17)", "calc+GWc": "calc.+GW$_c$ (0.9, 0.078)", "GW": "GW (5.35, 0.078)"}[k]
        rows.append(f"{lab4[case] if i == 0 else ''} & {nm} & " + " & ".join(cells) + r" \\")
    rows.append(r"\addlinespace")
write("tab_sets", "\n".join(rows[:-1]) + "\n")

# ---------------------------------------------------------------- quantum solver validation and robustness
qv = pd.read_csv(os.path.join(D, "quantum_validation.csv"))
g = qv.groupby(["absorber", "m_lead"]).ratio.agg(["min", "max"])
rows = [f"{a} & {m:g} & {r_['min']:.3f}--{r_['max']:.3f} " + r"\\" for (a, m), r_ in g.iterrows()]
write("tab_qval", "\n".join(rows) + "\n")
p_ = os.path.join(D, "quantum_robustness.csv")
if os.path.exists(p_):
    qr = pd.read_csv(p_).drop_duplicates(["variant", "m_par", "m_c"], keep="last").pivot_table(index="variant", columns="m_par", values="edge_over_top_quantum")
    order = ["baseline", "V_lead -2 eV, 0.05 nm grid", "V_lead -0.5 eV", "lead mass 0.5 m0", "lead mass 2 m0", "absorption x5", "buffer 3 nm", "edge lead on oxide-side half", "edge lead on top half",
             "edge lead on middle 60%", "film-mass lead"]
    names = {"baseline": "baseline (lead 1~$m_0$, 1~eV deep; 0.1-nm grid)", "V_lead -2 eV, 0.05 nm grid": "lead 2~eV deep, 0.05-nm grid",
             "V_lead -0.5 eV": "lead 0.5~eV deep", "lead mass 0.5 m0": "lead mass 0.5~$m_0$", "lead mass 2 m0": "lead mass 2~$m_0$",
             "absorption x5": r"absorption $\eta\times5$", "buffer 3 nm": "3-nm lead buffer",
             "film-mass lead": "lead with the film mass tensor, 0.5~eV deep",
             "edge lead on oxide-side half": "edge metal on the oxide-side half of the face", "edge lead on top half": "edge metal on the upper half of the face",
             "edge lead on middle 60%": r"edge metal on the middle 60\% of the face"}
    rows = [f"{names[v]} & {f(qr.loc[v, 0.9], 2)} & {f(qr.loc[v, 0.17], 2)} " + r"\\" for v in order if v in qr.index]
    write("tab_qrob", "\n".join(rows) + "\n")
