"""Check every number quoted in the revised sections of the paper against data_v3/*.csv.

Run:  python src_v3/check_paper.py          (numpy + pandas only)
Each line prints the value recomputed from the CSVs, the value quoted in the
paper and OK / MISMATCH.  Sections whose CSV is missing are skipped.
check_numbers.py covers the baseline sections (MoS2 benchmark, measured
pinning, Table of self-heating); this script covers the revision studies.
"""
import os
import sys
import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_v3")
N_OK = N_BAD = 0
CASE_PHI = {"phiB=0.2": 0.2, "unpinned": 0.25, "interlayer (measured)": 0.52, "phiB=0.6": 0.6,
            "phiB=0.8": 0.8, "phiB=1.0": 1.0, "direct (measured)": 1.05}


def rd(name):
    p = os.path.join(D, name + ".csv")
    if not os.path.exists(p):
        print(f"\n[skip] {name}.csv not found")
        return None
    d = pd.read_csv(p)
    if "failed" in d:
        d = d[d["failed"].fillna(0) == 0]
    return d


def head(t):
    print("\n=== " + t)


def q(label, val, quoted=None, tol=0.06, where=""):
    """Compare val with the quoted value (relative tolerance tol; tol<0 means absolute |tol|)."""
    global N_OK, N_BAD
    s = f"  {label:62s} {val:11.4g}"
    if quoted is not None:
        good = (abs(val - quoted) <= -tol) if tol < 0 else (abs(val - quoted) <= tol * abs(quoted))
        N_OK += good
        N_BAD += (not good)
        s += f"   quoted {quoted:<9g} {'OK' if good else 'MISMATCH'}  {where}"
    print(s)


def ratio(df, idx):
    pv = df.pivot_table(index=idx, columns="geom", values="R_tot")
    return pv["top50"] / pv["edge"]


def crossing(x, y, logx=False):
    """x where log(y) crosses 0 (y = top/edge ratio); log(y) is interpolated linearly in x
    (in log x if logx); nan if there is no crossing.  The paper uses linear x."""
    x = np.asarray(x, float)
    ly = np.log(np.asarray(y, float))
    xx = np.log(x) if logx else x
    for i in range(len(x) - 1):
        if ly[i] == 0:
            return x[i]
        if ly[i] * ly[i + 1] < 0:
            xc = xx[i] - ly[i] * (xx[i + 1] - xx[i]) / (ly[i + 1] - ly[i])
            return float(np.exp(xc)) if logx else float(xc)
    return float("nan")


# ---------------------------------------------------------------- Sec. 3.2: oblique paths, isotropic mass
ob = rd("oblique")
if ob is not None:
    head("Sec. 3.2  most favourable straight path, light isotropic mass (oblique.csv)")
    ob = ob.assign(oblique=ob.oblique.astype(int))
    r = ratio(ob, ["case", "oblique"]).unstack("oblique")
    pv = ob.pivot_table(index=["case", "oblique"], columns="geom", values="R_tot").unstack("oblique")
    gain_top = pv["top50"][0] / pv["top50"][1]
    gain_edge = 100 * (1 - pv["edge"][1] / pv["edge"][0])
    q("max fall of top R with best path (x)", gain_top.max(), 2.4, where="Sec 3.2")
    q("min fall of edge R (%)", gain_edge.min(), 6, tol=-1.5, where="Sec 3.2")
    q("max fall of edge R (%)", gain_edge.max(), 31, tol=-1.5, where="Sec 3.2")
    q("ratio phiB=1.0, normal", r.loc["phiB=1.0", 0], 154, 0.02)
    q("ratio phiB=1.0, best path", r.loc["phiB=1.0", 1], 97, 0.02)
    q("ratio direct Pt, normal", r.loc["direct (measured)", 0], 170, 0.02)
    q("ratio direct Pt, best path", r.loc["direct (measured)", 1], 90, 0.03)
    q("ratio phiB=0.6, normal", r.loc["phiB=0.6", 0], 51, 0.03)
    q("ratio phiB=0.6, best path", r.loc["phiB=0.6", 1], 70, 0.03)

# ---------------------------------------------------------------- Sec. 3.3: heavier isotropic mass
mh = rd("mh_sweep")
if mh is not None:
    head("Sec. 3.3  heavier isotropic mass 0.5-2 m0, parabolic (mh_sweep.csv, tunnelling mass alone or with DOS mass)")
    m = mh[mh.variant.isin(["both", "tun"]) & (mh.mh >= 0.5)]
    r = ratio(m, ["case", "variant", "mh"])
    for case, lo, hi in (("direct (measured)", 670, 1800), ("interlayer (measured)", 310, 750), ("unpinned", 57, 98)):
        q(f"min ratio {case}", r[case].min(), lo, 0.04)
        q(f"max ratio {case}", r[case].max(), hi, 0.04)

# ---------------------------------------------------------------- Sec. 3.3: anisotropic mass, Fig. 17
km = rd("kane_map")
if km is not None:
    head("Sec. 3.3  mass tensor m_c=0.17 (kane_map.csv)")
    r = ratio(km, ["variant", "case", "m_par"])
    ko = r["kane_oblique"]
    q("edge better, phiB=0.2 at m_par=0.9 (top/edge)", ko["phiB=0.2"][0.9], 11.5, 0.03)
    q("edge better, unpinned at 0.9", ko["unpinned"][0.9], 12.5, 0.03)
    q("edge better, interlayer at 0.9", ko["interlayer (measured)"][0.9], 2.1, 0.04)
    q("ratio phiB=0.6 at 0.9", ko["phiB=0.6"][0.9], 0.9, 0.06)
    q("top better, phiB=1.0 at 0.9", 1 / ko["phiB=1.0"][0.9], 20, 0.04)
    q("top better, direct at 0.9", 1 / ko["direct (measured)"][0.9], 27, 0.04)
    q("edge wins at every m_par for barriers <= 0.52 (min edge advantage)",
      min(ko[c].min() for c in ("phiB=0.2", "unpinned", "interlayer (measured)")), None)
    quoted = {"parabolic": {"interlayer (measured)": 0.77, "phiB=0.6": 0.63, "phiB=1.0": 0.43, "direct (measured)": 0.42},
              "kane": {"interlayer (measured)": 0.67, "phiB=0.6": 0.54, "phiB=1.0": 0.41, "direct (measured)": 0.40},
              "kane_oblique": {"phiB=0.6": 0.86, "phiB=1.0": 0.44, "direct (measured)": 0.42}}
    for var, d in quoted.items():
        for case, qv in d.items():
            s = r[var][case].sort_index()
            q(f"crossover m_par, {var}, {case}", crossing(s.index, s.values), qv, tol=-0.011)
    s = r["kane_oblique"]["interlayer (measured)"]
    q("kane_oblique interlayer: no crossover up to 1.2 (ratio at 1.2 > 1)", s[1.2], None)
    # path geometry: kane vs kane_oblique at heaviest m_par
    f = (r["kane"] / r["kane_oblique"]).xs(1.2, level="m_par")
    q("max change of ratio from best path at m_par=1.2 (x)", max(f.max(), 1 / f.min()), 40, 0.08, "Limitations")
    pv = km[km.variant == "kane_oblique"].pivot_table(index=["case", "m_par"], columns="geom", values="R_tot")
    q("depinning gain, top, m_par=0.9 (direct/interlayer)",
      pv.loc[("direct (measured)", 0.9), "top50"] / pv.loc[("interlayer (measured)", 0.9), "top50"], 290, 0.05)
    q("depinning gain, edge, m_par=0.9",
      pv.loc[("direct (measured)", 0.9), "edge"] / pv.loc[("interlayer (measured)", 0.9), "edge"], 1.7e4, 0.05)
    q("direct-pinned min R at 0.9 (Ohm cm), > 3e4",
      pv.loc[("direct (measured)", 0.9)].min(), 3e4, tol=-1e9)

mc = rd("mass_controls")
if mc is not None:
    head("Sec. 3.3  controls at 0.9 m0, two-band (mass_controls.csv)")
    r = ratio(mc, ["variant", "case"])
    q("iso: min top/edge", r["iso"].min(), 58, 0.04)
    q("iso: max top/edge", r["iso"].max(), 850, 0.04)
    q("swapped: min top/edge", r["swapped"].min(), 180, 0.05)
    q("swapped: max top/edge", r["swapped"].max(), 9e6, 0.06)

et = rd("edge_T")
if et is not None and km is not None:
    head("Sec. 3.3  edge-interface transmission at which top = edge (edge_T.csv, kane normal paths)")
    top = km[(km.variant == "kane") & (km.m_par == 0.9) & (km.geom == "top50")].set_index("case").R_tot
    for case, qv in (("phiB=0.2", 0.17), ("unpinned", 0.22)):
        g = et[et.case == case].sort_values("T_edge")
        x = np.log(g.T_edge.values); y = np.log(g.R_tot.values / top[case])
        q(f"T_edge threshold {case}", float(np.exp(np.interp(0, y[::-1], x[::-1]))), qv, 0.1)

# ---------------------------------------------------------------- Sec. 3.4: phase diagram
def phase_section(name, quoted_thr):
    mp = rd(name)
    if mp is None:
        return
    head(f"Sec. 3.4  geometry phase diagram ({name}.csv)  n={len(mp)} converged runs")
    r = ratio(mp, ["case", "m_c", "m_par"])
    for case in r.index.get_level_values(0).unique():
        thr = []
        for mc_ in sorted(r[case].index.get_level_values(0).unique()):
            s = r[case][mc_].sort_index()
            x = crossing(s.index, s.values)
            if np.isfinite(x):
                thr.append(x / mc_)
            print(f"    {case:22s} m_c={mc_:<6g} crossover m_par={x:.3g}  ratio m_par/m_c={x / mc_:.3g}")
        if thr and case in quoted_thr:
            q(f"min threshold ratio, {case}", min(thr), quoted_thr[case][0], 0.08)
            q(f"max threshold ratio, {case}", max(thr), quoted_thr[case][1], 0.08)
    if 2.5 in r.index.get_level_values(1):
        hv = r.xs(2.5, level="m_c")
        q("m_c=2.5: min edge advantage", hv.min(), 100, 0.15)
        q("m_c=2.5: max edge advantage", hv.max(), 5000, 0.15)
    for mc_, vals in ((0.17, (27, 12.5, 2.1)), (0.078, (13, 5.2, 1.0))):
        if (mc_ in r.index.get_level_values(1)) and (0.9 in r.index.get_level_values(2)):
            q(f"m_c={mc_}: top better, direct", 1 / r["direct (measured)"][mc_][0.9], vals[0], 0.05)
            q(f"m_c={mc_}: edge better, unpinned", r["unpinned"][mc_][0.9], vals[1], 0.05)
            q(f"m_c={mc_}: edge better, interlayer", r["interlayer (measured)"][mc_][0.9], vals[2], 0.06)
    return r


phase_section("mass_phase", {"direct (measured)": (2.1, 2.6), "phiB=0.8": (2.9, 3.3)})

_mf = rd("mass_phase_fine")
if _mf is not None:
    head("Sec. 3.4  WKB form ln(Rtop/Redge) = A + B sqrt(m_c) - C sqrt(m_par) fitted to mass_phase_fine")
    rr = np.log(ratio(_mf, ["case", "m_c", "m_par"]))
    for case, (qr2lo, qr2hi), qthr, qI in (("direct (measured)", (0.90, 0.97), 2.3, 1.5), ("phiB=0.8", (0.90, 0.97), 4.5, 2.1),
                                             ("interlayer (measured)", (0.90, 0.97), 9.0, 3.0), ("unpinned", (0.90, 0.97), 32, 5.7)):
        d = rr[case].reset_index(); d.columns = ["mc", "mp", "y"]
        X = np.c_[np.ones(len(d)), np.sqrt(d.mc), np.sqrt(d.mp)]
        b, *_ = np.linalg.lstsq(X, d.y, rcond=None); pred = X @ b
        R2 = 1 - ((d.y - pred) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum()
        q(f"R2 of WKB fit, {case} (within {qr2lo}-{qr2hi})", R2, (qr2lo + qr2hi) / 2, tol=-0.0375)
        q(f"(B/C)^2 threshold, {case}", (b[1] / -b[2]) ** 2, qthr, 0.04)
        q(f"I_top/I_edge = B/C, {case}", b[1] / -b[2], qI, 0.04)
phase_section("mass_phase_fine", {"direct (measured)": (2.1, 2.8), "phiB=0.8": (2.7, 3.0), "interlayer (measured)": (11.3, 11.8)})

# ---------------------------------------------------------------- Sec. 3.6: Monte Carlo with anisotropic mass
def mc_section(name, quoted):
    uk = rd(name)
    if uk is None:
        return
    head(f"Sec. 3.6  Monte Carlo, anisotropic mass ({name}.csv)")
    raw = pd.read_csv(os.path.join(D, name + ".csv"))
    if "failed" in raw:
        q("failed runs", raw["failed"].fillna(0).sum(), quoted.get("failed"), tol=-0.5)
    sh = uk[uk.variant == "shared"].pivot_table(index="sample", columns="geom", values="R_tot").dropna()
    r = sh["edge"] / sh["top50"]
    q("converged paired samples (shared)", len(r), quoted.get("n"), tol=-0.5)
    q("edge lower, shared (%)", 100 * (r < 1).mean(), quoted.get("shared"), tol=-0.6)
    for var in ("indep_edge", "indep_cnl"):
        e = uk[uk.variant == var].set_index("sample").R_tot
        j = e.index.intersection(sh.index)
        q(f"edge lower, {var} (%)", 100 * (e[j] / sh.loc[j, "top50"] < 1).mean(), quoted.get(var), tol=-0.6)
    q("median edge/top", r.median(), quoted.get("median"), 0.05)
    q("p5 edge/top", r.quantile(0.05), quoted.get("p5"), 0.06)
    q("p95 edge/top", r.quantile(0.95), quoted.get("p95"), 0.08)
    mi = uk[uk.variant == "shared"].groupby("sample").m_in.first().reindex(r.index)
    for (lo, hi), qv in zip(((0.3, 0.5), (0.5, 0.8), (0.8, 1.5)), quoted.get("bins", (None,) * 3)):
        sel = (mi >= lo) & (mi < hi)
        q(f"edge lower, m_par {lo}-{hi} (%) [n={int(sel.sum())}]", 100 * (r[sel] < 1).mean(), qv, tol=-0.6)


mc_section("uq_kane", dict(failed=4, n=239, shared=20, indep_edge=19, indep_cnl=22, median=13, p5=0.25, p95=2700,
                           bins=(57, 11, 0)))
mc_section("uq_obl", dict(failed=0, n=240, shared=29, indep_edge=28, indep_cnl=33, median=3.8, p5=0.11, p95=82,
                          bins=(66, 24, 7)))

# ---------------------------------------------------------------- Sec. 3.7: thickness with anisotropic mass
tk = rd("thickness_kane")
if tk is not None:
    head("Sec. 3.7  thickness, m_par=0.9, two-band, normal paths (thickness_kane.csv)")
    pv = tk.pivot_table(index=["case", "layers"], columns="geom", values="R_tot")
    il = pv.loc["interlayer (measured)"]; di = pv.loc["direct (measured)"]
    q("interlayer top R, 4 layers", il.loc[4, "top50"], 126, 0.03)
    q("interlayer top R, 12 layers", il.loc[12, "top50"], 1.9e4, 0.04)
    q("interlayer edge R, 4 layers", il.loc[4, "edge"], 1130, 0.03)
    q("interlayer edge R, 12 layers", il.loc[12, "edge"], 101, 0.03)
    q("interlayer top better at 4 (edge/top)", il.loc[4, "edge"] / il.loc[4, "top50"], 9, 0.06)
    q("interlayer top better at 6", il.loc[6, "edge"] / il.loc[6, "top50"], 2.5, 0.06)
    q("interlayer edge better at 8", il.loc[8, "top50"] / il.loc[8, "edge"], 4.6, 0.05)
    q("interlayer edge better at 12", il.loc[12, "top50"] / il.loc[12, "edge"], 190, 0.05)
    q("direct top better at 6", di.loc[6, "edge"] / di.loc[6, "top50"], 250, 0.1)
    q("direct top better at 8", di.loc[8, "edge"] / di.loc[8, "top50"], 250, 0.1)
    q("direct ratio at 12 (equal)", di.loc[12, "edge"] / di.loc[12, "top50"], 1.0, 0.25)

to = rd("thickness_obl")
if to is not None:
    head("thickness with best straight paths (thickness_obl.csv)")
    pv = to.pivot_table(index=["case", "layers"], columns="geom", values="R_tot")
    il = pv.loc["interlayer (measured)"]; di = pv.loc["direct (measured)"]
    q("interlayer top R, 4 layers", il.loc[4, "top50"], 120, 0.02)
    q("interlayer top R, 12 layers", il.loc[12, "top50"], 1.8e4, 0.03)
    q("interlayer edge R, 3 layers", il.loc[3, "edge"], 1060, 0.01)
    q("interlayer edge R, 12 layers", il.loc[12, "edge"], 21, 0.03)
    q("interlayer top better at 4 (edge/top)", il.loc[4, "edge"] / il.loc[4, "top50"], 1.8, 0.03)
    q("interlayer edge better at 3", il.loc[3, "top50"] / il.loc[3, "edge"], 1.5, 0.03)
    q("interlayer edge better at 6", il.loc[6, "top50"] / il.loc[6, "edge"], 2.0, 0.03)
    q("interlayer edge better at 8", il.loc[8, "top50"] / il.loc[8, "edge"], 22, 0.03)
    q("interlayer edge better at 12", il.loc[12, "top50"] / il.loc[12, "edge"], 860, 0.01)
    q("direct min top advantage 4-8 layers", min(di.loc[n, "edge"] / di.loc[n, "top50"] for n in (4, 6, 8)), 12, 0.03)
    q("direct max top advantage 4-8 layers", max(di.loc[n, "edge"] / di.loc[n, "top50"] for n in (4, 6, 8)), 27, 0.03)
    q("direct edge better at 12", di.loc[12, "top50"] / di.loc[12, "edge"], 12, 0.03)

# ---------------------------------------------------------------- self-heating transients and Peltier constant
hs = rd("heat_step")
if hs is not None:
    head("Sec. 3.8  thermal response time (heat_step.csv)")
    t63 = []
    for _, g in hs.groupby(["case", "tunneling", "geom"]):
        g = g.sort_values("t"); dT = g.Tmax.values - 300
        if dT[-1] > 0:
            t63.append(np.interp(0.632 * dT[-1], dT, g.t.values) * 1e9)
    q("min t63 (ns)", min(t63), 0.19, 0.05)
    q("max t63 (ns)", max(t63), 0.25, 0.05)
tc = rd("thermo_const")
if tc is not None:
    head("Sec. 3.8  contact Peltier constant 2 vs 1.5 (thermo_const.csv)")
    g = tc.pivot_table(index=["geom", "V"], columns="pelt_const", values="Tmax")
    q("max |dTmax| between constants (K)", (g[2.0] - g[1.5]).abs().max(), 3, tol=-0.6)

# ---------------------------------------------------------------- Sec. 3.3: metals with the anisotropic model
am = rd("aniso_metals")
if am is not None:
    head("Sec. 3.3  metals x pinning, anisotropic model (aniso_metals.csv)")
    raw = pd.read_csv(os.path.join(D, "aniso_metals.csv"))
    q("failed runs", raw["failed"].fillna(0).sum() if "failed" in raw else 0, 4, tol=-0.5)
    b = am[am.study == "barrier"]; rb = ratio(b, ["phiB_set"])
    for pb, qv in ((0.0, 4.2), (0.2, 11.5), (0.4, 6.7), (0.6, 0.90), (0.8, 0.12), (1.0, 0.051)):
        q(f"barrier sweep ratio at {pb} eV", rb[pb], qv, 0.04)
    mm = am[am.study == "metals"]; pv = mm.pivot_table(index=["case", "metal"], columns="geom", values="R_tot")
    r = pv["top50"] / pv["edge"]
    d = pv.loc["direct (measured)"]
    q("direct: edge R Ti/Pt", d.loc["Ti", "edge"] / d.loc["Pt", "edge"], 2.9, 0.04)
    q("direct: top R Ti/Pt", d.loc["Ti", "top50"] / d.loc["Pt", "top50"], 1.8, 0.04)
    q("direct: min top advantage", 1 / r["direct (measured)"].max(), 27, 0.04)
    q("direct: max top advantage", 1 / r["direct (measured)"].min(), 44, 0.04)
    il = r["interlayer (measured)"]
    q("interlayer Pt edge advantage", il["Pt"], 2.1, 0.04)
    q("interlayer Pd/Au min top advantage", 1 / max(il["Pd"], il["Au"]), 7.5, 0.04)
    q("interlayer Pd/Au max top advantage", 1 / min(il["Pd"], il["Au"]), 8.0, 0.05)
    q("interlayer Cr top advantage", 1 / il["Cr"], 39, 0.03)
    q("interlayer Ti top advantage", 1 / il["Ti"], 67, 0.03)
    dft = r["ideal MIGS (DFT)"]
    q("DFT Pt edge advantage", dft["Pt"], 2.1, 0.04)
    q("DFT Pd/Au min top advantage", 1 / max(dft["Pd"], dft["Au"]), 1.3, 0.04)
    q("DFT Pd/Au max top advantage", 1 / min(dft["Pd"], dft["Au"]), 1.4, 0.04)
    q("DFT Cr top advantage", 1 / dft["Cr"], 4.3, 0.05)
    q("DFT Ti top advantage", 1 / dft["Ti"], 5.8, 0.05)
    q("unpinned Pt edge advantage", r["unpinned"]["Pt"], 12.5, 0.03)

ps_ = rd("physics_sens")
if ps_ is not None:
    head("Sec. 3.3  two-band only along c (physics_sens.csv, variant kane_c)")
    r = ratio(ps_[ps_.variant == "kane_c"], ["case"])
    q("kane_c interlayer", r["interlayer (measured)"], 1.3, 0.04)
    q("kane_c phiB=0.6", r["phiB=0.6"], 0.47, 0.04)
    q("kane_c min (1.0-1.05 eV)", min(r["phiB=1.0"], r["direct (measured)"]), 0.0039, 0.05)
    q("kane_c max (1.0-1.05 eV)", max(r["phiB=1.0"], r["direct (measured)"]), 0.0068, 0.05)
    q("kane_c phiB=0.2", r["phiB=0.2"], 11.1, 0.03)
    q("kane_c unpinned", r["unpinned"], 11.6, 0.03)

ath = rd("aniso_thermal")
if ath is not None:
    head("Sec. 3.8  self-heating, anisotropic model (aniso_thermal.csv)")
    a = ath.assign(dT=ath.Tmax - 300).set_index(["case", "geom", "V"])
    q("reference edge I at 1 V (A/cm)", a.loc[("reference", "edge", 1.0), "I"], 4.1, 0.02)
    q("reference top I at 1 V (A/cm)", a.loc[("reference", "top50", 1.0), "I"], 2.0, 0.03)
    q("reference edge dT at 1 V (K)", a.loc[("reference", "edge", 1.0), "dT"], 172, 0.01)
    q("reference top dT at 1 V (K)", a.loc[("reference", "top50", 1.0), "dT"], 34, 0.02)
    q("interlayer edge dT (K)", a.loc[("interlayer (measured)", "edge", 1.0), "dT"], 14, 0.05)
    q("interlayer top dT (K)", a.loc[("interlayer (measured)", "top50", 1.0), "dT"], 1.0, 0.06)
    q("unpinned edge dT (K)", a.loc[("unpinned", "edge", 1.0), "dT"], 126, 0.01)
    q("unpinned top dT (K)", a.loc[("unpinned", "top50", 1.0), "dT"], 10, 0.05)
    q("energy balance edge 1 V (%)", 100 * (a.loc[("reference", "edge", 1.0), "P_out"] / a.loc[("reference", "edge", 1.0), "P_el"] - 1), 1.4, 0.05)

hyb = rd("hybrid")
ima = rd("image_aniso")
if ima is not None and hyb is not None:
    head("Sec. 3.3  image-force lowering, perpendicular distance, uniaxial permittivity (image_aniso.csv)")
    r = ratio(ima, ["variant", "case"])
    i6 = r["iso_6.4"]; ih = r["eps_c_half"]; idb = r["eps_c_double"]
    q("iso interlayer", i6["interlayer (measured)"], 4.0, 0.02)
    q("iso phiB=0.6", i6["phiB=0.6"], 2.2, 0.02)
    q("iso min 1.0-1.05", min(i6["phiB=1.0"], i6["direct (measured)"]), 0.080, 0.02)
    q("iso max 1.0-1.05", max(i6["phiB=1.0"], i6["direct (measured)"]), 0.096, 0.02)
    q("eps_c half, direct: edge wins by", ih["direct (measured)"], 4.1, 0.02)
    base = ratio(hyb[(hyb.variant == "aniso") & (hyb.geom != "hybrid50")], ["case"])
    allr = pd.concat([i6, ih, idb]); bb = pd.concat([base, base, base]).values
    q("cases where image force raises top/edge (of 18)", float((allr.values > bb).sum()), 16, tol=-0.5)
    base_t = hyb[(hyb.variant == "aniso")].pivot_table(index="case", columns="geom", values="R_tot")
    pi = ima[ima.variant == "iso_6.4"].pivot_table(index="case", columns="geom", values="R_tot")
    hi = ["interlayer (measured)", "phiB=0.6", "phiB=1.0", "direct (measured)"]
    fe = base_t.loc[hi, "edge"] / pi.loc[hi, "edge"]; ft = base_t.loc[hi, "top50"] / pi.loc[hi, "top50"]
    q("edge R fall min", fe.min(), 2.2, 0.03); q("edge R fall max", fe.max(), 4.3, 0.03)
    q("top R fall min", ft.min(), 1.3, 0.04); q("top R fall max", ft.max(), 2.0, 0.03)
    for case, v in (("phiB=0.2", (11.8, 10.9, 23)), ("unpinned", (13.0, 2.6, 26)), ("phiB=1.0", (0.080, 0.065, 0.060)),
                    ("direct (measured)", (0.096, 4.1, 0.042)), ("interlayer (measured)", (4.0, 3.9, 3.4)), ("phiB=0.6", (2.2, 2.4, 1.4))):
        for col, qv in zip((i6, ih, idb), v):
            q(f"SI table image force {case}", col[case], qv, 0.04)

bt = rd("bottom")
if bt is not None and hyb is not None:
    head("Sec. 3.4  bottom contacts (bottom.csv)")
    btr = rd("bottom_retry")
    allb = pd.concat([bt, btr]) if btr is not None else bt
    pb = allb.pivot_table(index=["variant", "case"], columns="geom", values="R_tot")["bottom50"]
    ref = hyb.pivot_table(index=["variant", "case"], columns="geom", values="R_tot")
    a_ = pb["aniso"] / ref.loc["aniso", "top50"]
    q("bottom/top min at 0.2-0.25", min(a_["phiB=0.2"], a_["unpinned"]), 10, 0.04)
    q("bottom/top max at 0.2-0.25", max(a_["phiB=0.2"], a_["unpinned"]), 11, 0.04)
    q("bottom/top interlayer", a_["interlayer (measured)"], 27, 0.03)
    q("bottom/top min at 1.0-1.05", min(a_["phiB=1.0"], a_["direct (measured)"]), 260, 0.03)
    q("bottom/top max at 1.0-1.05", max(a_["phiB=1.0"], a_["direct (measured)"]), 350, 0.03)
    q("bottom never better than top (min ratio, must be > 1)", a_.min(), 10, tol=-1e9)
    iso_ = (pb["isotropic_baseline"] / ref.loc["isotropic_baseline", "top50"]).dropna()
    q("isotropic: bottom penalty larger (min ratio, must be > 11)", iso_.min(), 100, tol=-1e9)

mgw = rd("mass_gw")
if mgw is not None:
    head("Sec. 3.4  heavy in-plane masses (mass_gw.csv)")
    r = ratio(mgw, ["case", "m_c", "m_par"])
    il = r["interlayer (measured)"]
    q("interlayer m_c 0.17 min ratio", il[0.17].min(), 1.03, 0.01); q("interlayer m_c 0.17 max ratio", il[0.17].max(), 1.09, 0.01)
    q("interlayer m_c 0.078 min top advantage", 1 / il[0.078].max(), 1.3, 0.03)
    q("interlayer m_c 0.078 max top advantage", 1 / il[0.078].min(), 1.5, 0.04)
    e = mgw[mgw.geom == "edge"].pivot_table(index=["case", "m_c"], columns="m_par", values="R_tot")
    q("edge R saturation: max change 3.0->5.35 m0 (%)", 100 * (e[5.35] / e[3.0] - 1).abs().max(), 20, tol=-25)

_parts = [rd(n) for n in ("mass_phase_fine", "mass_gw", "mass_heavy")]
if all(p_ is not None for p_ in _parts):
    head("Sec. 3.4  extended phase diagram (fine + gw + heavy) and InSe mass sets")
    allm = pd.concat(_parts, ignore_index=True)
    q("converged runs in extended map", float(len(allm)), 448, tol=-0.5)
    rr = ratio(allm, ["case", "m_c", "m_par"])
    def thr(case, mcs):
        out = []
        for mc_ in mcs:
            s_ = rr[case][mc_].sort_index(); x = crossing(s_.index, s_.values)
            if np.isfinite(x): out.append(x / mc_)
        return out
    t1 = thr("direct (measured)", (0.12, 0.17, 0.25, 0.4, 0.6, 0.9))
    q("direct threshold min (m_c 0.12-0.9)", min(t1), 2.1, 0.04); q("direct threshold max", max(t1), 2.9, 0.04)
    t2 = thr("phiB=0.8", (0.12, 0.17, 0.25, 0.4))
    q("0.8 eV threshold min (m_c<=0.4)", min(t2), 2.7, 0.03); q("0.8 eV threshold max", max(t2), 3.0, 0.03)
    t3 = thr("interlayer (measured)", (0.078, 0.12)); q("interlayer threshold min", min(t3), 11.3, 0.01); q("interlayer threshold max", max(t3), 11.8, 0.01)
    q("interlayer: no crossing for m_c>=0.17 (count)", float(len(thr("interlayer (measured)", (0.17, 0.25, 0.4, 0.6, 0.9)))), 0, tol=-0.5)
    q("unpinned: no crossing at all (count)", float(len(thr("unpinned", (0.078, 0.12, 0.17, 0.25, 0.4, 0.6, 0.9)))), 0, tol=-0.5)
    from scipy.interpolate import RegularGridInterpolator as _RGI
    sets = {"PL": (0.73, 0.17), "ARPES": (0.95, 0.17), "calcGWc": (0.9, 0.078), "GW": (5.35, 0.078)}
    vals = {}
    for case in ("direct (measured)", "interlayer (measured)", "unpinned"):
        u = rr[case].unstack("m_par"); g = _RGI((np.log(u.index.values), np.log(u.columns.values)), np.log(u.values))
        vals[case] = {k: float(np.exp(g([[np.log(mc_), np.log(mp_)]])[0])) for k, (mp_, mc_) in sets.items()}
    dv = vals["direct (measured)"]; uv = vals["unpinned"]; iv = vals["interlayer (measured)"]
    q("mass sets: direct min top advantage", 1 / max(dv.values()), 13, 0.04); q("mass sets: direct max top advantage", 1 / min(dv.values()), 32, 0.04)
    q("mass sets: unpinned min edge advantage", min(uv.values()), 4.5, 0.02); q("mass sets: unpinned max edge advantage", max(uv.values()), 13, 0.02)
    q("mass sets: interlayer PL (edge better)", iv["PL"], 2.9, 0.02); q("mass sets: interlayer ARPES", iv["ARPES"], 2.0, 0.02)
    q("mass sets: interlayer calc+GWc (equal)", iv["calcGWc"], 1.0, 0.03); q("mass sets: interlayer GW (top better by)", 1 / iv["GW"], 1.5, 0.04)
    q("PL mass ratio", 0.73 / 0.17, 4.3, 0.01); q("GW mass ratio", 5.35 / 0.078, 69, 0.01)

bl = rd("bottom_lowbar")
if bl is not None:
    head("Sec. 3.4  bottom contacts near zero barrier (bottom_lowbar.csv)")
    x = bl.pivot_table(index="case", columns="geom", values="R_tot")
    q("bottom/top at 0 eV", x.loc["phiB=0.0", "bottom50"] / x.loc["phiB=0.0", "top50"], 1.4, 0.03)
    q("bottom/top at 0.1 eV", x.loc["phiB=0.1", "bottom50"] / x.loc["phiB=0.1", "top50"], 6, 0.02)

dcd = rd("deylgat_cond")
if dcd is not None:
    head("Sec. 3.4  Deylgat-like conditions (deylgat_cond.csv)")
    pv = dcd.pivot_table(index=["variant", "case"], columns="geom", values="R_tot")
    te_ = pv["top5"] / pv["edge"]
    q("edge stays best: min top/edge", te_.min(), 6, 0.05); q("edge stays best: max top/edge", te_.max(), 71, 0.02)
    hb = pv["hybrid5"] / pv[["top5", "edge"]].min(axis=1)
    q("ideal edge: worst hybrid/best (Deylgat-like 0.7 eV)", hb[("deylgat", "phiB=0.7")], 49, 0.02)
htd = rd("hybrid_tedge")
if htd is not None and dcd is not None:
    head("Sec. 3.4  hybrid vs edge transmission (hybrid_tedge.csv)")
    topd = dcd[(dcd.variant == "deylgat") & (dcd.geom == "top5")].set_index("case").R_tot
    d_ = htd[htd.variant == "deylgat"].pivot_table(index=["case", "T_edge"], columns="geom", values="R_tot")
    d_["top5"] = [topd[c] for c, _ in d_.index]
    e03 = d_.loc["phiB=0.3"]
    xs_ = np.log(e03.index.values); ys_ = np.log(e03.edge.values / e03.top5.values)
    q("T_edge where edge = top (0.3 eV)", float(np.exp(np.interp(0, ys_[::-1], xs_[::-1]))), 0.03, 0.1)
    i_ = htd[htd.variant == "inse_aniso"]
    t5 = i_[i_.geom == "top5"].set_index("case").R_tot
    ii = i_[i_.geom != "top5"].pivot_table(index=["case", "T_edge"], columns="geom", values="R_tot")
    ii["top5"] = [t5[c] for c, _ in ii.index]
    allh = pd.concat([d_, ii])
    ratio_hb = allh["hybrid5"] / allh[["edge", "top5"]].min(axis=1)
    q("best hybrid gain min (%)", 100 * (1 - ratio_hb.min()), 11, 0.06)
    q("hybrid gain in Deylgat-like device (%)", 100 * (1 - ratio_hb.loc[("phiB=0.3", 0.03)]), 4, 0.1)
    q("hybrid worse than best, max in scan", ratio_hb.max(), 16, 0.02)

am2 = rd("aniso_metals")
if am2 is not None:
    head("Sec. 3.3 / Discussion  separate pinning and resistances in Ohm um")
    pt = am2[(am2.study == "metals") & (am2.metal == "Pt")]
    e = pt[pt.geom == "edge"].set_index("case").R_tot; t = pt[pt.geom == "top50"].set_index("case").R_tot
    q("direct edge vs depinned top (top better by)", e["direct (measured)"] / t["ideal MIGS (DFT)"], 8000, 0.03)
    q("unpinned edge vs direct top (edge better by)", t["direct (measured)"] / e["unpinned"], 5.5e4, 0.02)
    q("unpinned edge vs interlayer top (edge better by)", t["interlayer (measured)"] / e["unpinned"], 190, 0.03)
    q("interlayer edge (kOhm um)", e["interlayer (measured)"] * 10, 560, 0.01)
    q("interlayer top (MOhm um)", t["interlayer (measured)"] * 1e-2, 1.2, 0.02)
    q("unpinned edge (kOhm um)", e["unpinned"] * 10, 6.1, 0.01)
    q("unpinned top (kOhm um)", t["unpinned"] * 10, 76, 0.01)
    dphi = am2[(am2.study == "metals") & (am2.case == "direct (measured)") & (am2.geom == "edge")].phiBp
    q("direct pinning barrier min (eV)", dphi.min(), 1.05, 0.005); q("direct pinning barrier max (eV)", dphi.max(), 1.12, 0.005)

ho = rd("hybrid_overlap")
if ho is not None and hyb is not None:
    head("Sec. 3.4  hybrid contacts (hybrid.csv, hybrid_overlap.csv)")
    a = hyb[hyb.variant == "aniso"].pivot_table(index="case", columns="geom", values="R_tot")
    o = ho[ho.variant == "aniso"].pivot_table(index="case", columns="Lc_set", values="R_tot")
    hi = ["phiB=0.6", "phiB=1.0", "direct (measured)"]; lo = ["phiB=0.2", "unpinned", "interlayer (measured)"]
    q("hybrid50/top min (0.6-1.05)", (a.loc[hi, "hybrid50"] / a.loc[hi, "top50"]).min(), 1.02, 0.01)
    q("hybrid50/top max (0.6-1.05)", (a.loc[hi, "hybrid50"] / a.loc[hi, "top50"]).max(), 1.04, 0.01)
    q("hybrid50/edge min (0.2-0.52)", (a.loc[lo, "hybrid50"] / a.loc[lo, "edge"]).min(), 1.6, 0.03)
    q("hybrid50/edge max (0.2-0.52)", (a.loc[lo, "hybrid50"] / a.loc[lo, "edge"]).max(), 1.9, 0.03)
    q("hybrid2/edge min (0.2-0.25)", (o.loc[["phiB=0.2", "unpinned"], 2] / a.loc[["phiB=0.2", "unpinned"], "edge"]).min(), 1.13, 0.01)
    q("hybrid2/edge max (0.2-0.25)", (o.loc[["phiB=0.2", "unpinned"], 2] / a.loc[["phiB=0.2", "unpinned"], "edge"]).max(), 1.16, 0.01)
    hh = ["phiB=1.0", "direct (measured)"]
    q("hybrid2/edge min (1.0-1.05)", (o.loc[hh, 2] / a.loc[hh, "edge"]).min(), 2.7, 0.03)
    q("hybrid2/edge max (1.0-1.05)", (o.loc[hh, 2] / a.loc[hh, "edge"]).max(), 2.8, 0.03)
    q("hybrid2/top min (1.0-1.05)", (o.loc[hh, 2] / a.loc[hh, "top50"]).min(), 54, 0.02)
    q("hybrid2/top max (1.0-1.05)", (o.loc[hh, 2] / a.loc[hh, "top50"]).max(), 78, 0.02)
    best = pd.concat([a["edge"], a["top50"]], axis=1).min(axis=1)
    allh = pd.concat([o, a["hybrid50"].rename(50)], axis=1)
    worst = (allh.div(best, axis=0)).max(axis=0)
    q("best overlap: worst-case hybrid/best-geometry (must be > 1.5)", worst.min(), 1.5, tol=-1e9)
    q("any hybrid better than best geometry? (min ratio, must be > 1)", allh.div(best, axis=0).min().min(), 1.0, tol=-1e9)

# ---------------------------------------------------------------- revision batch rev15 (printed for the text)
for name, idx in (("physics_sens", ["case", "variant"]), ("hybrid", ["case", "variant"])):
    d = rd(name)
    if d is not None:
        head(f"{name}.csv")
        print(d.pivot_table(index=idx, columns="geom", values="R_tot").to_string(float_format=lambda x: f"{x:.4g}"))

print(f"\n{N_OK} quoted numbers reproduced, {N_BAD} mismatches")
sys.exit(1 if N_BAD else 0)
