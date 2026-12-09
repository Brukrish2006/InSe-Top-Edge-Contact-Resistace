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
    q("edge better, phiB=0.2 at m_par=0.9 (top/edge)", ko["phiB=0.2"][0.9], 8.2, 0.03)
    q("edge better, unpinned at 0.9", ko["unpinned"][0.9], 7.8, 0.03)
    q("top better, interlayer at 0.9", 1 / ko["interlayer (measured)"][0.9], 1.4, 0.04)
    q("top better, phiB=0.6 at 0.9", 1 / ko["phiB=0.6"][0.9], 3.6, 0.04)
    q("top better, phiB=1.0 at 0.9", 1 / ko["phiB=1.0"][0.9], 125, 0.04)
    q("top better, direct at 0.9", 1 / ko["direct (measured)"][0.9], 167, 0.04)
    q("edge wins at every m_par for 0.2-0.25 eV (min ratio, must be > 1)",
      min(ko[c].min() for c in ("phiB=0.2", "unpinned")), 5.9, tol=-1e9)
    quoted = {"parabolic": {"interlayer (measured)": 0.77, "phiB=0.6": 0.63, "phiB=1.0": 0.43, "direct (measured)": 0.42},
              "kane": {"interlayer (measured)": 0.67, "phiB=0.6": 0.54, "phiB=1.0": 0.41, "direct (measured)": 0.40},
              "kane_oblique": {"interlayer (measured)": 0.82, "phiB=0.6": 0.63, "phiB=1.0": 0.43, "direct (measured)": 0.42}}
    for var, d in quoted.items():
        for case, qv in d.items():
            s = r[var][case].sort_index()
            q(f"crossover m_par, {var}, {case}", crossing(s.index, s.values), qv, tol=-0.011)
    # path geometry: kane vs kane_oblique over all masses
    f = (r["kane"] / r["kane_oblique"])
    q("max change of ratio from best path, all m_par (x)", max(f.max(), 1 / f.min()), 1.9, 0.05, "Sec 3.3 / SI")
    pv = km[km.variant == "kane_oblique"].pivot_table(index=["case", "m_par"], columns="geom", values="R_tot")
    q("depinning gain, top, m_par=0.9 (direct/interlayer)",
      pv.loc[("direct (measured)", 0.9), "top50"] / pv.loc[("interlayer (measured)", 0.9), "top50"], 420, 0.03)
    q("depinning gain, edge, m_par=0.9",
      pv.loc[("direct (measured)", 0.9), "edge"] / pv.loc[("interlayer (measured)", 0.9), "edge"], 5.1e4, 0.03)
    q("direct-pinned min R at 0.9 (Ohm cm), > 5e4",
      pv.loc[("direct (measured)", 0.9)].min(), 5e4, tol=-1e9)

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
mp_c = rd("mass_phase")
if mp_c is not None:
    head(f"Sec. 3.4  coarse phase diagram (mass_phase.csv), heavy c-axis mass")
    r = ratio(mp_c, ["case", "m_c", "m_par"])
    hv = r.xs(2.5, level="m_c")
    q("coarse grid runs", float(len(mp_c)), 160, tol=-0.5)
    q("m_c=2.5: min edge advantage", hv.min(), 100, 0.08)
    q("m_c=2.5: max edge advantage (order 1e4)", hv.max(), 1e4, 0.05)

_mf = rd("mass_phase_fine")
if _mf is not None:
    head("Sec. 3.4  WKB form ln(Rtop/Redge) = A + B sqrt(m_c) - C sqrt(m_par) fitted to mass_phase_fine")
    rr = np.log(ratio(_mf, ["case", "m_c", "m_par"]))
    R2s = []
    for case, qthr, qI in (("direct (measured)", 2.1, 1.4), ("phiB=0.8", 3.4, 1.8),
                           ("interlayer (measured)", 5.5, 2.3), ("unpinned", 12, 3.4)):
        d = rr[case].reset_index(); d.columns = ["mc", "mp", "y"]
        X = np.c_[np.ones(len(d)), np.sqrt(d.mc), np.sqrt(d.mp)]
        b, *_ = np.linalg.lstsq(X, d.y, rcond=None); pred = X @ b
        R2s.append(1 - ((d.y - pred) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum())
        q(f"(B/C)^2 threshold, {case}", (b[1] / -b[2]) ** 2, qthr, 0.04)
        q(f"I_top/I_edge = B/C, {case}", b[1] / -b[2], qI, 0.04)
    q("R2 of WKB fits, min", min(R2s), 0.965, 0.002); q("R2 of WKB fits, max", max(R2s), 0.982, 0.002)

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
mc_section("uq_obl", dict(failed=1, n=240, shared=25, indep_edge=24, indep_cnl=27, median=8.2, p5=0.14, p95=1700,
                          bins=(63, 21, 0)))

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
    q("interlayer top R, 12 layers", il.loc[12, "top50"], 1.9e4, 0.03)
    q("interlayer edge R, 12 layers", il.loc[12, "edge"], 54, 0.02)
    q("interlayer edge better at 8", il.loc[8, "top50"] / il.loc[8, "edge"], 8.3, 0.02)
    q("interlayer edge better at 12", il.loc[12, "top50"] / il.loc[12, "edge"], 350, 0.02)
    q("direct top better at 8", di.loc[8, "edge"] / di.loc[8, "top50"], 170, 0.03)
    q("direct edge better at 12", di.loc[12, "top50"] / di.loc[12, "edge"], 1.7, 0.03)
    tk2 = rd("thickness_kane").pivot_table(index=["case", "layers"], columns="geom", values="R_tot").loc["interlayer (measured)"]
    f_ = tk2["edge"] / il["edge"]
    q("best path lowers interlayer edge R, min (x)", f_.min(), 1.6, 0.03); q("max (x)", f_.max(), 1.9, 0.03)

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
    for pb, qv in ((0.0, 4.1), (0.2, 8.2), (0.4, 2.8), (0.6, 0.28), (0.8, 0.025), (1.0, 0.008)):
        q(f"barrier sweep ratio at {pb} eV", rb[pb], qv, 0.04)
    mm = am[am.study == "metals"]; pv = mm.pivot_table(index=["case", "metal"], columns="geom", values="R_tot")
    r = pv["top50"] / pv["edge"]
    d = pv.loc["direct (measured)"]
    q("direct: edge R Ti/Pt", d.loc["Ti", "edge"] / d.loc["Pt", "edge"], 3.5, 0.03)
    q("direct: top R Ti/Pt", d.loc["Ti", "top50"] / d.loc["Pt", "top50"], 2.5, 0.03)
    q("direct: min top advantage", 1 / r["direct (measured)"].max(), 170, 0.03)
    q("direct: max top advantage", 1 / r["direct (measured)"].min(), 240, 0.03)
    il = r["interlayer (measured)"]
    q("interlayer Pt top advantage", 1 / il["Pt"], 1.4, 0.04)
    q("interlayer Pd/Au min top advantage", 1 / max(il["Pd"], il["Au"]), 35, 0.03)
    q("interlayer Pd/Au max top advantage", 1 / min(il["Pd"], il["Au"]), 39, 0.03)
    q("interlayer Cr top advantage", 1 / il["Cr"], 220, 0.03)
    q("interlayer Ti top advantage", 1 / il["Ti"], 320, 0.03)
    dft = r["ideal MIGS (DFT)"]
    q("DFT Pt top advantage", 1 / dft["Pt"], 1.4, 0.04)
    q("DFT Pd/Au min top advantage", 1 / max(dft["Pd"], dft["Au"]), 4.4, 0.03)
    q("DFT Pd/Au max top advantage", 1 / min(dft["Pd"], dft["Au"]), 4.7, 0.03)
    q("DFT Cr top advantage", 1 / dft["Cr"], 18, 0.03)
    q("DFT Ti top advantage", 1 / dft["Ti"], 26, 0.03)
    q("unpinned Pt edge advantage", r["unpinned"]["Pt"], 7.8, 0.03)

ps_ = rd("physics_sens")
if ps_ is not None:
    head("Sec. 3.3  two-band only along c (physics_sens.csv, variant kane_c)")
    r = ratio(ps_[ps_.variant == "kane_c"], ["case"])
    q("kane_c interlayer", r["interlayer (measured)"], 0.43, 0.03)
    q("kane_c phiB=0.6", r["phiB=0.6"], 0.13, 0.04)
    q("kane_c min (1.0-1.05 eV)", min(r["phiB=1.0"], r["direct (measured)"]), 5e-4, 0.03)
    q("kane_c max (1.0-1.05 eV)", max(r["phiB=1.0"], r["direct (measured)"]), 9e-4, 0.05)
    q("kane_c phiB=0.2 (7-8)", r["phiB=0.2"], 7.5, tol=-0.5)
    q("kane_c unpinned (7-8)", r["unpinned"], 7.5, tol=-0.5)

ath = rd("aniso_thermal")
if ath is not None:
    head("Sec. 3.8  self-heating, anisotropic model (aniso_thermal.csv)")
    a = ath.assign(dT=ath.Tmax - 300).set_index(["case", "geom", "V"])
    q("reference edge I at 1 V (A/cm)", a.loc[("reference", "edge", 1.0), "I"], 4.1, 0.02)
    q("reference top I at 1 V (A/cm)", a.loc[("reference", "top50", 1.0), "I"], 2.0, 0.03)
    q("reference edge dT at 1 V (K)", a.loc[("reference", "edge", 1.0), "dT"], 171, 0.01)
    q("reference top dT at 1 V (K)", a.loc[("reference", "top50", 1.0), "dT"], 34, 0.02)
    q("interlayer edge dT (K)", a.loc[("interlayer (measured)", "edge", 1.0), "dT"], 5.5, 0.02)
    q("interlayer top dT (K)", a.loc[("interlayer (measured)", "top50", 1.0), "dT"], 0.9, 0.02)
    q("unpinned edge dT (K)", a.loc[("unpinned", "edge", 1.0), "dT"], 100, 0.01)
    q("unpinned top dT (K)", a.loc[("unpinned", "top50", 1.0), "dT"], 9.4, 0.01)
    q("energy balance edge 1 V (%)", 100 * (a.loc[("reference", "edge", 1.0), "P_out"] / a.loc[("reference", "edge", 1.0), "P_el"] - 1), 1.3, 0.05)

hyb = rd("hybrid")
ima = rd("image_aniso")
if ima is not None and hyb is not None:
    head("Sec. 3.3  image-force lowering, perpendicular distance, uniaxial permittivity (image_aniso.csv)")
    r = ratio(ima, ["variant", "case"])
    i6 = r["iso_6.4"]; ih = r["eps_c_half"]; idb = r["eps_c_double"]
    q("iso interlayer", i6["interlayer (measured)"], 1.3, 0.02)
    q("iso phiB=0.6", i6["phiB=0.6"], 0.83, 0.01)
    q("iso min 1.0-1.05", min(i6["phiB=1.0"], i6["direct (measured)"]), 0.020, 0.02)
    q("iso max 1.0-1.05", max(i6["phiB=1.0"], i6["direct (measured)"]), 0.053, 0.02)
    q("eps_c half, direct: edge wins by", ih["direct (measured)"], 8.5, 0.01)
    base = ratio(hyb[(hyb.variant == "aniso") & (hyb.geom != "hybrid50")], ["case"])
    allr = pd.concat([i6, ih, idb]); bb = pd.concat([base, base, base]).values
    q("cases where image force raises top/edge (of 18)", float((allr.values > bb).sum()), 16, tol=-0.5)
    base_t = hyb[(hyb.variant == "aniso")].pivot_table(index="case", columns="geom", values="R_tot")
    pi = ima[ima.variant == "iso_6.4"].pivot_table(index="case", columns="geom", values="R_tot")
    hi = ["interlayer (measured)", "phiB=0.6", "phiB=1.0", "direct (measured)"]
    fe = base_t.loc[hi, "edge"] / pi.loc[hi, "edge"]; ft = base_t.loc[hi, "top50"] / pi.loc[hi, "top50"]
    q("edge R fall min", fe.min(), 3.6, 0.01); q("edge R fall max", fe.max(), 12, 0.04)
    q("top R fall min", ft.min(), 1.4, 0.01); q("top R fall max", ft.max(), 2.0, 0.03)
    for case, v in (("phiB=0.2", (11.8, 11.5, 22.9)), ("unpinned", (8.7, 2.7, 15.3)), ("phiB=1.0", (0.020, 0.020, 0.0115)),
                    ("direct (measured)", (0.053, 8.5, 0.0099)), ("interlayer (measured)", (1.3, 0.45, 1.5)), ("phiB=0.6", (0.83, 0.42, 0.55))):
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
    q("bottom/top min at 0.2-0.25", min(a_["phiB=0.2"], a_["unpinned"]), 12, 0.04)
    q("bottom/top max at 0.2-0.25", max(a_["phiB=0.2"], a_["unpinned"]), 14, 0.03)
    q("bottom/top interlayer", a_["interlayer (measured)"], 42, 0.01)
    q("bottom/top min at 1.0-1.05", min(a_["phiB=1.0"], a_["direct (measured)"]), 500, 0.01)
    q("bottom/top max at 1.0-1.05", max(a_["phiB=1.0"], a_["direct (measured)"]), 580, 0.01)
    q("bottom never better than top (min ratio, must be > 1)", a_.min(), 12, tol=-1e9)
    iso_ = (pb["isotropic_baseline"] / ref.loc["isotropic_baseline", "top50"]).dropna()
    q("isotropic: bottom penalty (min ratio)", iso_.min(), 108, 0.01)

mgw = rd("mass_gw")
if mgw is not None:
    head("Sec. 3.4  heavy in-plane masses (mass_gw.csv)")
    r = ratio(mgw, ["case", "m_c", "m_par"])
    e = mgw[mgw.geom == "edge"].pivot_table(index=["case", "m_c"], columns="m_par", values="R_tot")
    q("edge R keeps rising 3.0->5.35 m0: max factor", (e[5.35] / e[3.0]).max(), 14, 0.03)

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
    q("direct threshold min (m_c 0.12-0.9)", min(t1), 2.1, 0.04); q("direct threshold max", max(t1), 2.8, 0.03)
    t2 = thr("phiB=0.8", (0.12, 0.17, 0.25, 0.4, 0.6))
    q("0.8 eV threshold min (m_c<=0.6)", min(t2), 2.5, 0.03); q("0.8 eV threshold max", max(t2), 3.3, 0.03)
    t3 = thr("interlayer (measured)", (0.078, 0.12, 0.17, 0.25)); q("interlayer threshold min (m_c<=0.25)", min(t3), 4.6, 0.02); q("interlayer threshold max", max(t3), 5.3, 0.02)
    q("interlayer threshold at m_c=0.4", thr("interlayer (measured)", (0.4,))[0], 7.3, 0.02)
    t4 = thr("unpinned", (0.078, 0.12)); q("unpinned threshold min", min(t4), 23, 0.03); q("unpinned threshold max", max(t4), 30, 0.03)
    q("unpinned: no crossing for m_c>=0.17 (count)", float(len(thr("unpinned", (0.17, 0.25, 0.4, 0.6, 0.9)))), 0, tol=-0.5)
    from scipy.interpolate import RegularGridInterpolator as _RGI
    sets = {"PL": (0.73, 0.17), "ARPES": (0.95, 0.17), "calcGWc": (0.9, 0.078), "GW": (5.35, 0.078)}
    vals = {}
    for case in ("direct (measured)", "interlayer (measured)", "unpinned"):
        u = rr[case].unstack("m_par"); g = _RGI((np.log(u.index.values), np.log(u.columns.values)), np.log(u.values))
        vals[case] = {k: float(np.exp(g([[np.log(mc_), np.log(mp_)]])[0])) for k, (mp_, mc_) in sets.items()}
    dv = vals["direct (measured)"]; uv = vals["unpinned"]; iv = vals["interlayer (measured)"]
    q("mass sets: direct PL top advantage", 1 / dv["PL"], 37, 0.02)
    q("mass sets: direct, top better for every set (max ratio < 1)", max(dv.values()), 0.027, 0.05)
    q("mass sets: unpinned min edge advantage (3 sets)", min(uv["PL"], uv["ARPES"], uv["calcGWc"]), 2.1, 0.02)
    q("mass sets: unpinned max edge advantage", max(uv.values()), 9.2, 0.01)
    q("mass sets: unpinned GW top advantage", 1 / uv["GW"], 4, 0.02)
    q("mass sets: interlayer PL (edge better)", iv["PL"], 1.4, 0.03); q("mass sets: interlayer ARPES (top better)", 1 / iv["ARPES"], 1.6, 0.02)
    q("mass sets: interlayer GW (top better by)", 1 / iv["GW"], 2e3, 0.2)
    q("PL mass ratio", 0.73 / 0.17, 4.3, 0.01); q("GW mass ratio", 5.35 / 0.078, 69, 0.01)

bl = rd("bottom_lowbar")
if bl is not None:
    head("Sec. 3.4  bottom contacts near zero barrier (bottom_lowbar.csv)")
    x = bl.pivot_table(index="case", columns="geom", values="R_tot")
    q("bottom/top at 0 eV", x.loc["phiB=0.0", "bottom50"] / x.loc["phiB=0.0", "top50"], 1.4, 0.03)
    q("bottom/top at 0.1 eV", x.loc["phiB=0.1", "bottom50"] / x.loc["phiB=0.1", "top50"], 6.6, 0.01)

dcd = rd("deylgat_cond")
if dcd is not None:
    head("Sec. 3.4  Deylgat-like conditions (deylgat_cond.csv)")
    pv = dcd.pivot_table(index=["variant", "case"], columns="geom", values="R_tot")
    te_ = pv["top5"] / pv["edge"]
    q("edge stays best: min top/edge", te_.min(), 2.6, 0.02); q("edge stays best: max top/edge", te_.max(), 71, 0.02)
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
    q("best hybrid gain (%), at most 4", 100 * (1 - ratio_hb.min()), 4, 0.1)
    q("hybrid gain in Deylgat-like device (%)", 100 * (1 - ratio_hb.loc[("phiB=0.3", 0.03)]), 4, 0.1)
    q("hybrid worse than best, max in scan", ratio_hb.max(), 16, 0.02)

am2 = rd("aniso_metals")
if am2 is not None:
    head("Sec. 3.3 / Discussion  separate pinning and resistances in Ohm um")
    pt = am2[(am2.study == "metals") & (am2.metal == "Pt")]
    e = pt[pt.geom == "edge"].set_index("case").R_tot; t = pt[pt.geom == "top50"].set_index("case").R_tot
    q("direct edge vs depinned top (top better by)", e["direct (measured)"] / t["ideal MIGS (DFT)"], 7e4, 0.03)
    q("unpinned edge vs direct top (edge better by)", t["direct (measured)"] / e["unpinned"], 5e4, 0.03)
    q("unpinned edge vs interlayer top (edge better by)", t["interlayer (measured)"] / e["unpinned"], 120, 0.01)
    q("interlayer edge (MOhm um)", e["interlayer (measured)"] * 1e-2, 1.6, 0.02)
    q("interlayer top (MOhm um)", t["interlayer (measured)"] * 1e-2, 1.2, 0.02)
    q("unpinned edge (kOhm um)", e["unpinned"] * 10, 9.8, 0.01)
    q("unpinned top (kOhm um)", t["unpinned"] * 10, 76, 0.01)
    dphi = am2[(am2.study == "metals") & (am2.case == "direct (measured)") & (am2.geom == "edge")].phiBp
    q("direct pinning barrier min (eV)", dphi.min(), 1.05, 0.005); q("direct pinning barrier max (eV)", dphi.max(), 1.12, 0.005)

ho = rd("hybrid_overlap")
if ho is not None and hyb is not None:
    head("Sec. 3.4  hybrid contacts (hybrid.csv, hybrid_overlap.csv)")
    a = hyb[hyb.variant == "aniso"].pivot_table(index="case", columns="geom", values="R_tot")
    o = ho[ho.variant == "aniso"].pivot_table(index="case", columns="Lc_set", values="R_tot")
    hi = ["phiB=0.6", "phiB=1.0", "direct (measured)"]; lo = ["phiB=0.2", "unpinned", "interlayer (measured)"]
    q("hybrid50/top min (0.6-1.05)", (a.loc[hi, "hybrid50"] / a.loc[hi, "top50"]).min(), 1.03, 0.01)
    q("hybrid50/top max (0.6-1.05)", (a.loc[hi, "hybrid50"] / a.loc[hi, "top50"]).max(), 1.11, 0.01)
    q("hybrid50/edge min (0.2-0.25)", (a.loc[lo[:2], "hybrid50"] / a.loc[lo[:2], "edge"]).min(), 1.5, 0.02)
    q("hybrid50/edge max (0.2-0.25)", (a.loc[lo[:2], "hybrid50"] / a.loc[lo[:2], "edge"]).max(), 1.7, 0.03)
    q("hybrid50 best at interlayer, gain over top (%)", 100 * (1 - a.loc["interlayer (measured)", "hybrid50"] / a.loc["interlayer (measured)", "top50"]), 3, 0.1)
    q("hybrid2/edge min (0.2-0.25)", (o.loc[["phiB=0.2", "unpinned"], 2] / a.loc[["phiB=0.2", "unpinned"], "edge"]).min(), 1.19, 0.01)
    q("hybrid2/edge max (0.2-0.25)", (o.loc[["phiB=0.2", "unpinned"], 2] / a.loc[["phiB=0.2", "unpinned"], "edge"]).max(), 1.27, 0.01)
    hh = ["phiB=1.0", "direct (measured)"]
    q("hybrid2/edge min (1.0-1.05)", (o.loc[hh, 2] / a.loc[hh, "edge"]).min(), 4.0, 0.01)
    q("hybrid2/edge max (1.0-1.05)", (o.loc[hh, 2] / a.loc[hh, "edge"]).max(), 4.3, 0.01)
    q("hybrid2/top min (1.0-1.05)", (o.loc[hh, 2] / a.loc[hh, "top50"]).min(), 500, 0.01)
    q("hybrid2/top max (1.0-1.05)", (o.loc[hh, 2] / a.loc[hh, "top50"]).max(), 710, 0.01)
    best = pd.concat([a["edge"], a["top50"]], axis=1).min(axis=1)
    allh = pd.concat([o, a["hybrid50"].rename(50)], axis=1)
    worst = (allh.div(best, axis=0)).max(axis=0)
    q("best overlap: worst-case hybrid/best-geometry (must be > 1.5)", worst.min(), 1.5, tol=-1e9)
    q("best hybrid/best pure geometry (gain at most 3%)", allh.div(best, axis=0).min().min(), 0.97, 0.005)

# ---------------------------------------------------------------- GaSe (Sec. 3.4)
ga = rd("gase_phase")
if ga is not None:
    head("Sec. 3.4  GaSe phase map (gase_phase.csv)")
    q("GaSe converged runs", float(len(ga)), 84, tol=-0.5)
    rg = ratio(ga, ["case", "m_c", "m_par"])
    for case, lo, hi in (("phiB=1.05", 2.1, 2.6), ("phiB=0.8", 2.7, 3.5)):
        t_ = [crossing(rg[case][mc_].sort_index().index, rg[case][mc_].sort_index().values) / mc_ for mc_ in (0.12, 0.25, 0.6)]
        q(f"GaSe threshold min {case}", min(t_), lo, 0.03); q(f"GaSe threshold max {case}", max(t_), hi, 0.03)

# ---------------------------------------------------------------- Sec. 3.5: quantum injection
qg = rd("quantum_grid_metal_fine")
_qgd = rd("quantum_grid_metal_fine_direct")
if qg is not None:
    if _qgd is not None:  # direct pinning (1.05 eV): separate run; duplicate rows of a repeated run are identical
        qg = pd.concat([qg, _qgd.drop_duplicates()], ignore_index=True)
    head("Sec. 3.5  quantum vs WKB injection on the drift-diffusion maps (quantum_grid_metal_fine[_direct].csv)")
    q("barriers in the quantum grid", float(qg.case.nunique()), 4, tol=-0.5)
    q("mass points per barrier (min)", float(qg.groupby("case").size().min()), 56, tol=-0.5)
    q("mass points per barrier (max)", float(qg.groupby("case").size().max()), 56, tol=-0.5)
    qg = qg.assign(rq=qg.J_edge_q / qg.J_top_q, rw=qg.J_edge_w / qg.J_top_w, e=qg.J_edge_q / qg.J_edge_w, t=qg.J_top_q / qg.J_top_w)
    med_t = qg.groupby("case").t.median(); med_e = qg.groupby("case").e.median()
    q("top Q/W median min", med_t.min(), 0.09, 0.05); q("top Q/W median max", med_t.max(), 0.93, 0.02)
    tt = qg[qg.m_c >= 0.25].t
    q("top Q/W min for m_c>=0.25", tt.min(), 0.08, 0.05); q("top Q/W max for m_c>=0.25", tt.max(), 4, 0.05)
    q("edge Q/W max", qg.e.max(), 0.16, 0.04); q("edge Q/W min (1 s.f.)", qg.e.min(), 2e-6, 0.25)
    q("edge Q/W median min", med_e.min(), 3e-4, 0.06); q("edge Q/W median max", med_e.max(), 5e-3, 0.06)
    def qthr(case, col, mcs):
        out = []
        for mc_ in mcs:
            t_ = qg[(qg.case == case) & (qg.m_c == mc_)].sort_values("m_par")
            out.append(crossing(t_.m_par.values, (1 / t_[col]).values) / mc_)  # top/edge resistance-like = J_top/J_edge
        return out
    for case, mcs, lo, hi in (("unpinned", (0.25, 0.4, 0.6, 0.9), 1.4, 2.5), ("interlayer", (0.25, 0.4, 0.6, 0.9), 1.4, 1.9),
                              ("phiB0.8", (0.4, 0.6, 0.9), 1.1, 1.3), ("direct", (0.4, 0.6, 0.9), 0.83, 0.91)):
        if case not in set(qg.case):
            continue
        t_ = qthr(case, "rq", mcs)
        q(f"quantum threshold min {case}", min(t_), lo, 0.04); q(f"quantum threshold max {case}", max(t_), hi, 0.04)
    # WKB-on-maps vs drift-diffusion thresholds agree within 20 %
    _ext = pd.concat([rd(n) for n in ("mass_phase_fine", "mass_gw", "mass_heavy")], ignore_index=True)
    rext = ratio(_ext, ["case", "m_c", "m_par"])
    dev = []
    for qc_, dc_, mcs in (("interlayer", "interlayer (measured)", (0.078, 0.12, 0.17, 0.25)), ("phiB0.8", "phiB=0.8", (0.12, 0.17, 0.25)),
                          ("unpinned", "unpinned", (0.078, 0.12)), ("direct", "direct (measured)", (0.17, 0.25, 0.4, 0.6, 0.9))):
        if qc_ not in set(qg.case):
            continue
        w_ = qthr(qc_, "rw", mcs)
        d_ = [crossing(rext[dc_][mc_].sort_index().index, rext[dc_][mc_].sort_index().values) / mc_ for mc_ in mcs]
        dev += [abs(a_ / b_ - 1) for a_, b_ in zip(w_, d_)]
    q("max deviation WKB-on-maps vs drift-diffusion threshold (must be < 0.2)", max(dev), 0.18, tol=-0.02)
    from scipy.interpolate import RegularGridInterpolator as _RGI
    iso = {}
    for c in qg.case.unique():
        u = qg[qg.case == c].pivot(index="m_c", columns="m_par", values="rq")
        g = _RGI((np.log(u.index.values), np.log(u.columns.values)), np.log(u.values))
        iso[c] = [float(np.exp(g([[np.log(m_), np.log(m_)]])[0])) for m_ in (0.3, 0.4, 0.6, 0.9)]
    i3 = sum((v for k, v in iso.items() if k != "direct"), [])
    q("isotropic 0.3-0.9 at 0.25-0.8 eV: edge wins, min", min(i3), 1.6, 0.03); q("isotropic: edge wins, max", max(i3), 12, 0.05)
    if "direct" in iso:
        q("isotropic at 1.05 eV: top wins, min", 1 / max(iso["direct"]), 1.6, 0.03)
        q("isotropic at 1.05 eV: top wins, max", 1 / min(iso["direct"]), 2.7, 0.03)
    qs = pd.read_csv(os.path.join(D, "inse_mass_sets.csv"))
    qq = qs[qs.model == "quantum injection"].pivot_table(index="case", columns="set", values="top_over_edge")
    q("InSe quantum, unpinned PL: top better by", 1 / qq.loc["unpinned", "PL"], 20, 0.03)
    q("InSe quantum, unpinned GW: top better by", 1 / qq.loc["unpinned", "GW"], 1.1e3, 0.05)
    q("InSe quantum, interlayer min top advantage", 1 / qq.loc["interlayer (measured)"].max(), 100, 0.03)
    q("InSe quantum, interlayer max top advantage", 1 / qq.loc["interlayer (measured)"].min(), 3.6e5, 0.05)
    q("InSe quantum, 0.8 eV min top advantage", 1 / qq.loc["phiB=0.8"].max(), 930, 0.05)
    if "direct (measured)" in qq.index:
        q("InSe quantum, direct min top advantage", 1 / qq.loc["direct (measured)"].max(), 8e3, 0.05)
    q("InSe quantum: every set favours top (max ratio, must be < 0.05)", qq.values.max(), 0.049, 0.03)
qr = rd("quantum_robustness")
if qr is not None:
    qr = qr.drop_duplicates(["variant", "m_par", "m_c"], keep="last")
    head("Sec. 3.5  robustness of the quantum ratio (quantum_robustness.csv)")
    base_ = (qr.variant != "film-mass lead") & ~qr.variant.str.startswith("edge lead")
    a_ = qr[(qr.m_par == 0.9) & base_].edge_over_top_quantum
    b_ = qr[(qr.m_par == 0.17) & base_].edge_over_top_quantum
    cov = qr[qr.variant.str.startswith("edge lead")]
    if len(cov):
        q("partial edge coverage, aniso min", cov[cov.m_par == 0.9].edge_over_top_quantum.min(), 0.0024, 0.03)
        q("partial edge coverage, aniso max", cov[cov.m_par == 0.9].edge_over_top_quantum.max(), 0.0046, 0.03)
        q("partial edge coverage, iso min", cov[cov.m_par == 0.17].edge_over_top_quantum.min(), 1.2, 0.03)
        q("partial edge coverage, iso max", cov[cov.m_par == 0.17].edge_over_top_quantum.max(), 2.9, 0.03)
        q("film-mass lead top advantage (x)", 1 / qr[(qr.variant == "film-mass lead") & (qr.m_par == 0.9)].edge_over_top_quantum.iloc[-1], 9, 0.05)
    q("aniso min", a_.min(), 0.0038, 0.05); q("aniso max", a_.max(), 0.0064, 0.05)
    q("iso min", b_.min(), 2.8, 0.03); q("iso max", b_.max(), 3.8, 0.03)
    fm = qr[qr.variant == "film-mass lead"].set_index("m_par").edge_over_top_quantum
    if len(fm):
        q("film-mass lead, aniso", fm[0.9], 0.12, 0.05); q("film-mass lead, iso", fm[0.17], 31, 0.02)
qv = rd("quantum_validation")
if qv is not None:
    head("Sec. 2.6  QTBM against exact 1D transmission (quantum_validation.csv)")
    g = qv.groupby(["absorber", "m_lead"]).ratio
    dev = (g.max() - 1).combine((1 - g.min()), max)
    q("long absorber, equal masses: max |dev| (%)", 100 * dev[("long absorber", 0.17)], 0.3, 0.1)
    q("long absorber, mass step: max |dev| (%)", 100 * dev[("long absorber", 1.0)], 9, 0.1)
    q("device absorber: max |dev| (%)", 100 * max(dev[("device absorber", 0.17)], dev[("device absorber", 1.0)]), 20, 0.03)
    q("device absorber: min |dev| bound (%)", 100 * min(dev[("device absorber", 0.17)], dev[("device absorber", 1.0)]), 13, 0.03)
qm = os.path.join(D, "qmaps", "edge_interlayer.csv")
if os.path.exists(qm):
    head("Sec. 3.5  confinement shift of the lowest subband (qmaps/edge_interlayer.csv, x = 20 nm)")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import quantum_check as _qc
    x_, y_, Ev_, _m = _qc.load_map(qm)
    col = -Ev_[np.argmin(abs(x_ - 20.0)), :]; ok_ = np.isfinite(col)
    yy, cc = y_[ok_], col[ok_]
    for mc_, qv_ in ((0.17, 0.22), (0.078, 0.33), (0.9, 0.14)):
        yi = np.linspace(yy.min(), yy.max(), 400); Vi = np.interp(yi, yy, cc); h_ = yi[1] - yi[0]
        t_ = _qc.HB2_2M0 / (mc_ * h_ * h_)
        Hm = np.diag(Vi + 2 * t_) - np.diag(np.full(len(yi) - 1, t_), 1) - np.diag(np.full(len(yi) - 1, t_), -1)
        q(f"subband shift above classical edge, m_c={mc_} (eV)", np.linalg.eigvalsh(Hm)[0] - cc.min(), qv_, 0.03)
    yy2 = np.linspace(yy.min(), yy.max(), 2001); w_ = (np.interp(yy2, yy, cc) < 0).sum() * (yy2[1] - yy2[0])
    q("classically allowed layer thickness (nm)", w_, 1.3, 0.05)

cfp = os.path.join(D, "confinement_summary.csv")
if os.path.exists(cfp):
    head("Sec. 3.5  Boltzmann factor of the subband shift vs median edge suppression (confinement_summary.csv)")
    cf = pd.read_csv(cfp); cf["f"] = cf.median_edge_QW / cf.boltz
    fx = cf.assign(x=np.maximum(cf.f, 1 / cf.f)).groupby("case").x.max()  # "within a factor of X"
    q("within factor at 0.52 eV", fx["interlayer"], 6.1, 0.03); q("within factor at 0.8 eV", fx["phiB0.8"], 3.0, 0.03)
    if "direct" in fx:
        q("within factor at 1.05 eV", fx["direct"], 2.2, 0.03)
    else:
        print("  (1.05 eV: edge_direct map not in data_v3/qmaps yet; confinement factor not checked)")
    lo = cf[cf.case == "unpinned"].f
    q("factor at 0.25 eV, min", lo.min(), 8.7, 0.05); q("factor at 0.25 eV, max", lo.max(), 45, 0.03)
    q("shift spread across maps (meV), < 1", 1000 * cf.groupby("m_c")["shift"].agg(lambda v: v.max() - v.min()).max(), 1.0, tol=-1.0)

# ---------------------------------------------------------------- Sec. 3.6 density-gradient device check
if os.path.exists(os.path.join(D, "dg_summary.csv")):
    head("Sec. 3.6  density-gradient drift-diffusion and quantum injection on set maps (dg_summary.csv, dg_sets/retry)")
    sm = pd.read_csv(os.path.join(D, "dg_summary.csv"))
    _dd = pd.concat([pd.read_csv(os.path.join(D, n)) for n in ("dg_sets.csv", "dg_retry.csv") if os.path.exists(os.path.join(D, n))])
    _ok = _dd[_dd.failed.fillna(0) == 0].drop_duplicates(["case", "set", "variant", "geom"])
    q("density-gradient runs (dg_sets)", float(len(pd.read_csv(os.path.join(D, "dg_sets.csv")))), 80, tol=-0.5)
    q("runs not converged after the rerun", float(80 - len(_ok)), 2, tol=-0.5)
    import glob as _glob
    _raw = {os.path.basename(p_): pd.read_csv(p_).Lambda_raw_V.min() for p_ in _glob.glob(os.path.join(D, "qmaps", "dg_*_*_*.csv"))}
    q("most negative raw Lambda at a top contact (V)", -min(v for k, v in _raw.items() if "_top_" in k), 120, 0.03)
    q("raw Lambda at the top contact, interlayer PL (V)", -_raw["dg_top_interlayer_PL.csv"], 18, 0.03)
    q("most negative raw Lambda at an edge contact (V)", -min(v for k, v in _raw.items() if "_edge_" in k), 18, 0.03)
    q("Lambda for p ~ exp(-Fy/V_T), 1 MV/cm, m=0.17, r=1 (V)", (1.054571817e-34 ** 2 * 1e8 ** 2) / (8 * 1.602176634e-19 * 0.17 * 9.1093837e-31 * 0.025852 ** 2), 0.84, 0.02)
    _ms = pd.read_csv(os.path.join(D, "inse_mass_sets.csv")).replace({"set": {"calc+GWc": "calcGWc"}})
    _g = sm.merge(_ms[_ms.model == "drift-diffusion"][["case", "set", "top_over_edge"]], on=["case", "set"])
    q("classical set runs vs semiclassical InSe ratios, max deviation (< 0.02)", (_g.ratio_classical / _g.top_over_edge - 1).abs().max(), 0.017, tol=-0.003)
    fe = sm.Redge_dg / sm.Redge_classical
    q("density gradient raises edge R, min", fe.min(), 6.6, 0.02); q("density gradient raises edge R, max", fe.max(), 73, 0.02)
    u = sm[(sm.case == "unpinned") & sm.set.isin(["PL", "ARPES", "calcGWc"])]
    q("unpinned classical ratio, min (3 sets)", u.ratio_classical.min(), 2.1, 0.03); q("unpinned classical ratio, max", u.ratio_classical.max(), 9.3, 0.02)
    q("unpinned DG ratio, min", u.ratio_dg.min(), 0.19, 0.03); q("unpinned DG ratio, max", u.ratio_dg.max(), 0.59, 0.02)
    il = sm[sm.case == "interlayer (measured)"].set_index("set")
    q("interlayer PL classical", il.loc["PL", "ratio_classical"], 1.4, 0.03); q("interlayer ARPES classical", il.loc["ARPES", "ratio_classical"], 0.62, 0.02)
    q("interlayer PL DG", il.loc["PL", "ratio_dg"], 0.19, 0.03); q("interlayer ARPES DG", il.loc["ARPES", "ratio_dg"], 0.066, 0.02)
    hi = sm[sm.case.isin(["phiB=0.8", "direct (measured)"])]; rr = (hi.ratio_dg / hi.ratio_classical).dropna()
    q("top advantage shrinks at 0.8/1.05 eV, min", rr.min(), 1.5, 0.02); q("top advantage shrinks, max", rr.max(), 61, 0.02)
    cv = sm.ratio_dg.dropna()
    q("converged density-gradient cases", float(len(cv)), 14, tol=-0.5); q("max DG ratio (all favour top)", cv.max(), 0.59, 0.02)
    nc = sm[sm.ratio_dg.isna()].sort_values("ratio_classical")
    q("non-converged: classical top advantage, direct GW", 1 / nc.ratio_classical.iloc[0], 1e8, 0.3)
    q("non-converged: classical top advantage, unpinned GW", 1 / nc.ratio_classical.iloc[1], 4, 0.02)
    _gq = sm.merge(_ms[_ms.model == "quantum injection"][["case", "set", "top_over_edge"]], on=["case", "set"])
    _gq["g"] = _gq.Q_classical / _gq.top_over_edge
    ng = _gq[_gq.set != "GW"].g; gw = _gq[_gq.set == "GW"].g
    q("set maps vs reused maps, quantum ratio, min", ng.min(), 0.65, 0.02); q("set maps vs reused maps, max (non-GW)", ng.max(), 1.3, 0.03)
    q("set maps vs reused maps, GW min", gw.min(), 2.3, 0.03); q("set maps vs reused maps, GW max", gw.max(), 10, 0.04)
    qq_ = (sm.Q_classical / sm.Q_dg).dropna()
    q("DG potentials favour top more strongly, min", qq_.min(), 2.8, 0.02); q("DG potentials favour top more strongly, max", qq_.max(), 170, 0.02)
    r3 = sm.ratio_dg_r3.dropna()
    q("r=3 ratios at 0.52 eV, min", r3.min(), 4.8e-5, 0.02); q("r=3 ratios at 0.52 eV, max", r3.max(), 0.10, 0.03)
    q("vdW-gap wall: max relative change of R_top (< 1e-4)", (sm.Rtop_dg_wall / sm.Rtop_dg - 1).abs().max(), 0.0, tol=-1e-4)
    s2 = sm.dropna(subset=["Redge_dg_noclip"])
    q("PL with unclipped edge: top/edge (within 13 %)", float(s2[s2.set == "PL"].eval("Rtop_dg / Redge_dg_noclip").iloc[0]), 1.13, 0.01)
    q("limitations: set-map factor range, max", _gq.g.max(), 10, 0.04)

# ---------------------------------------------------------------- Sec. 3.6 floor on Lambda and two-band quantum injection
if os.path.exists(os.path.join(D, "dg_floor.csv")):
    head("Sec. 3.6  floor continuation on Lambda (dg_floor.csv) and two-band / refined quantum injection (quantum_nonpar.csv)")
    _fl = pd.read_csv(os.path.join(D, "dg_floor.csv"))
    _fo = _fl[_fl.failed.fillna(0) == 0].drop_duplicates(["case", "set", "geom", "floor"], keep="last").sort_values("floor")
    _mono = [np.all(np.diff(z.R_tot.values) <= 1e-3 * z.R_tot.values[:-1]) for _, z in _fo.groupby(["case", "set", "geom"])]
    q("converged floor sequences", float(len(_mono)), 15, tol=-0.5)
    q("sequences with R not monotonically falling", float(len(_mono) - sum(_mono)), 0, tol=-0.5)
    _P = _fo.pivot_table(index=["case", "set", "floor"], columns="geom", values="R_tot")
    _rt = (_P.top50 / _P.edge)

    def _r(case, sk, fv):
        return float(_rt.loc[(case, sk, fv)])
    for sk, a, b in (("PL", 0.59, 0.41), ("ARPES", 0.39, 0.26)):
        q(f"unpinned {sk}: top/edge clipped", _r("unpinned", sk, 0.0), a, 0.02)
        q(f"unpinned {sk}: top/edge unclipped (300 V)", _r("unpinned", sk, 300.0), b, 0.02)
    IL = "interlayer (measured)"
    for sk, fv, a, b in (("PL", 0.03, 0.19, 0.21), ("ARPES", 0.03, 0.066, 0.077), ("calcGWc", 0.03, 0.075, 0.093), ("GW", 0.01, 4.7e-4, 4.1e-4)):
        q(f"interlayer {sk}: top/edge clipped", _r(IL, sk, 0.0), a, 0.02)
        q(f"interlayer {sk}: top/edge at deepest top floor {fv} V", _r(IL, sk, fv), b, 0.02)
        q(f"interlayer {sk}: deepest top floor (V)", float(_P.loc[(IL, sk)].top50.dropna().index.max()), fv, tol=-1e-9)
    for sk, b in (("PL", 0.26), ("ARPES", 0.24), ("calcGWc", 0.23), ("GW", 4.1e-4)):
        q(f"interlayer {sk}: upper bound on unclipped top/edge", float(sm[(sm.case == IL) & (sm.set == sk)].ratio_bound_unclipped.iloc[0]), b, 0.02)
    _both = _rt.dropna()
    _cl = _both.groupby(level=[0, 1]).transform(lambda z: z.iloc[0])
    _fac = np.exp(np.abs(np.log(_both / _cl)))
    q("matched floors: max change of top/edge from clipped (< 1.5)", float(_fac.max()), 1.5, tol=-0.02)
    q("bars: largest unclipped bound", float(sm.ratio_bound_unclipped.max()), 0.26, 0.02)
    _il = sm[sm.case == IL].set_index("set")
    q("prediction: edge/top PL (density gradient)", 1 / float(_il.loc["PL", "ratio_dg"]), 5, 0.07)
    q("prediction: edge/top ARPES (density gradient)", 1 / float(_il.loc["ARPES", "ratio_dg"]), 15, 0.03)
    q("prediction: edge/top lowest over variants (PL, ARPES)", min(1 / float(_il.loc[k, "ratio_dg_hi"]) for k in ("PL", "ARPES")), 4, 0.05)
    q("prediction: edge/top highest over variants (PL, ARPES)", max(1 / float(_il.loc[k, "ratio_dg_lo"]) for k in ("PL", "ARPES")), 27, 0.03)
    q("prediction: semiclassical edge/top PL", 1 / float(_il.loc["PL", "ratio_classical"]), 0.7, 0.04)
    q("prediction: semiclassical edge/top ARPES", 1 / float(_il.loc["ARPES", "ratio_classical"]), 1.6, 0.03)
    for _k, _mp, _mc, _r in (("PL", 0.73, 0.17, 4.3), ("ARPES", 0.95, 0.17, 5.6), ("calc.+GWc", 0.9, 0.078, 12), ("GW", 5.35, 0.078, 69)):
        q(f"Table 2 (mass sets): {_k} m_par/m_c", _mp / _mc, _r, 0.04)
    q("film-mass lead: top advantage (factor)", 1 / 0.12, 8, 0.05)
    _tu = rd("dg_top_unclip")
    if _tu is not None:
        q("fine steps: PL top contact reaches floor (V)", float(_tu.floor_V.max()), 0.11, 0.02)
        q("fine steps: R_tot clipped (ohm cm)", float(_tu.loc[_tu.floor_V.idxmin()].R_tot), 290, 0.01)
        q("fine steps: R_tot at deepest floor (ohm cm)", float(_tu.loc[_tu.floor_V.idxmax()].R_tot), 65, 0.01)
        _ed = float(_P.loc[(IL, "PL", 300.0)].edge)
        q("fine steps: top R / unclipped edge R (a quarter)", float(_tu.loc[_tu.floor_V.idxmax()].R_tot) / _ed, 0.25, 0.06)
        q("raw Lambda min, most negative (V)", float(_tu.Lambda_raw_min_V.min()), -18, 0.02)
        q("raw Lambda min, least negative (V)", float(_tu.Lambda_raw_min_V.max()), -14, 0.02)
        q("raw Lambda min on the film surface (y = 0-0.1 nm), all floors", float((_tu.y_nm <= 0.1).mean()), 1.0, tol=-1e-9)
if os.path.exists(os.path.join(D, "quantum_nonpar.csv")):
    _qn = pd.read_csv(os.path.join(D, "quantum_nonpar.csv"))
    _q0 = pd.read_csv(os.path.join(D, "quantum_sets.csv"))
    _q0 = _q0[_q0.variant.isin(["classical", "dg"])].rename(columns={"variant": "map", "J_edge_q": "Je0", "J_top_q": "Jt0"})
    _m = _qn.merge(_q0[["map", "case", "set", "Je0", "Jt0"]], on=["map", "case", "set"], how="left")
    _m["Q"] = _m.J_edge_q / _m.J_top_q; _m["f"] = _m.Q / (_m.Je0 / _m.Jt0)
    _k = _m[_m.variant.str.startswith("kane")]
    q("two-band quantum jobs", float(len(_k)), 60, tol=-0.5)
    q("two-band: factor on edge/top ratio, min", _k.f.min(), 0.42, 0.02)
    q("two-band: factor on edge/top ratio, max", _k.f.max(), 11, 0.03)
    q("two-band: largest edge/top injection ratio", _k.Q.max(), 0.066, 0.02)
    q("two-band: top injects at least (times)", 1 / _k.Q.max(), 15, 0.03)
    _rf = _m[_m.variant == "refine"].f
    q("refined grid: factor, min", _rf.min(), 0.99, 0.01); q("refined grid: factor, max", _rf.max(), 1.7, 0.02)
    _fb = _m[_m.variant == "flat6"]
    q("flat-band quantum jobs", float(len(_fb)), 16, tol=-0.5)
    q("flat band: largest edge/top injection ratio", _fb.Q.max(), 0.052, 0.02)
    q("flat band: top injects at least (times)", 1 / _fb.Q.max(), 19, 0.03)
    q("flat band: smallest edge/top ratio", _fb.Q.min(), 3.4e-4, 0.02)
    q("flat band: factor on ratio, min", _fb.f.min(), 0.095, 0.02)
    q("flat band: factor on ratio, max", _fb.f.max(), 8e4, 0.03)
    q("flat band: edge injection raised by up to", (_fb.J_edge_q / _fb.Je0).max(), 1.3e5, 0.05)
    import quantum_check as _qc
    _A = _qc.CEF6
    _kk = np.linspace(0, 0.4, 40001); _ev = sum(a * _kk ** (2 * (i + 1)) for i, a in enumerate(_A)); _Et = _ev.max()
    q("six-layer band: sombrero depth (meV)", 1e3 * (_Et - 0.0), 1.9, 0.02)
    _imk = []
    for _e in np.linspace(-1.0, -0.05, 40):
        _u = np.roots([_A[3], _A[2], _A[1], _A[0], -(_Et - _e)]).astype(complex); _kr = np.sqrt(_u); _kr = np.concatenate([_kr, -_kr])
        _imk.append(_kr[_kr.imag > 1e-9].imag.min())
    q("six-layer band: Im k min, 0.05-1 eV (1/A)", min(_imk), 0.12, 0.03); q("six-layer band: Im k max (1/A)", max(_imk), 0.14, 0.03)
    _te, _tm = _qc.flatband_mass_table()
    q("six-layer band: tunnelling mass at 0.05 eV", float(np.interp(-0.05, _te, _tm)), 1.2, 0.04)
    q("six-layer band: tunnelling mass at 1 eV", float(np.interp(-1.0, _te, _tm)), 0.08, 0.05)
    q("six-layer band: mass at 20 meV", float(np.interp(0.02, _te, _tm)), 8, 0.02)
    q("six-layer band: mass at 80 meV", float(np.interp(0.08, _te, _tm)), 4, 0.06)

# ---------------------------------------------------------------- revision batch rev15 (printed for the text)
for name, idx in (("physics_sens", ["case", "variant"]), ("hybrid", ["case", "variant"])):
    d = rd(name)
    if d is not None:
        head(f"{name}.csv")
        print(d.pivot_table(index=idx, columns="geom", values="R_tot").to_string(float_format=lambda x: f"{x:.4g}"))

print(f"\n{N_OK} quoted numbers reproduced, {N_BAD} mismatches")
sys.exit(1 if N_BAD else 0)
