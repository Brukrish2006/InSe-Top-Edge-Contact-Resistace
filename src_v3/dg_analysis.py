"""Device-level check of the quantum result: classical vs density-gradient drift-diffusion, and quantum (QTBM)
injection on band-edge maps that are self-consistent with each published InSe hole-mass set.

Reads data_v3/dg_sets.csv and dg_retry.csv (run_revision.py dg_sets, dg_retry) and data_v3/quantum_sets.csv (quantum_sets.py).
Writes data_v3/dg_summary.csv, figures_v3/fig22_dg.{pdf,png} and paper_v3/si_tables/tab_dg.tex.
"""
import math
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get("DG_DATA", os.path.join(H, "..", "data_v3"))
F = os.path.join(H, "..", "figures_v3")
T = os.path.join(H, "..", "paper_v3", "si_tables")
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "lines.linewidth": 1.4, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
BLUE, ORANGE, INK, GREY = "#2a78d6", "#eb6834", "#3a3a38", "#9a9a96"
SETS = ["PL", "ARPES", "calcGWc", "GW"]
SETLAB = {"PL": "PL\n(0.73, 0.17)", "ARPES": "ARPES\n(0.95, 0.17)", "calcGWc": "calc.+GW$_c$\n(0.9, 0.078)", "GW": "GW\n(5.35, 0.078)"}
CASES = [("unpinned", "unpinned", "Pt, unpinned (0.25 eV)"), ("interlayer (measured)", "interlayer", "Pt, interlayer (0.52 eV)"),
         ("phiB=0.8", "phiB0.8", "0.80 eV"), ("direct (measured)", "direct", "Pt, direct (1.05 eV)")]


def fmt(v):
    if v is None or not np.isfinite(v):
        return "--"
    a = abs(v)
    if a >= 1e4 or a < 1e-3:
        e = int(math.floor(math.log10(a))); m = v / 10 ** e
        return f"${m:.1f}\\times10^{{{e}}}$"
    return f"{v:.3g}" if a < 100 else f"{float(f'{v:.3g}'):.0f}"


def summary():
    d = pd.read_csv(os.path.join(D, "dg_sets.csv"))
    rp = os.path.join(D, "dg_retry.csv")  # reruns of the non-converged runs (fallback route)
    if os.path.exists(rp):
        d = pd.concat([d, pd.read_csv(rp)], ignore_index=True)
    if "failed" in d:
        d = d[d["failed"].fillna(0) == 0]
    d = d.drop_duplicates(["case", "set", "variant", "geom"], keep="last")
    R = d.pivot_table(index=["case", "set", "variant"], columns="geom", values="R_tot")
    q = pd.read_csv(os.path.join(D, "quantum_sets.csv")) if os.path.exists(os.path.join(D, "quantum_sets.csv")) else None
    fp, qp = os.path.join(D, "dg_floor.csv"), os.path.join(D, "quantum_nonpar.csv")
    fl = pd.read_csv(fp) if os.path.exists(fp) else None
    if fl is not None:
        if "failed" in fl:
            fl = fl[fl["failed"].fillna(0) == 0]
        fl = fl.drop_duplicates(["case", "set", "geom", "floor"], keep="last")
    qn = pd.read_csv(qp) if os.path.exists(qp) else None
    tp = os.path.join(D, "dg_top_unclip.csv")
    tu = pd.read_csv(tp) if os.path.exists(tp) else None
    rows = []
    for case, key, _ in CASES:
        for sk in SETS:
            r = dict(case=case, set=sk)

            def get(var, geom):
                try:
                    return float(R.loc[(case, sk, var), geom])
                except KeyError:
                    return np.nan
            for var in ("classical", "dg", "dg_r3"):
                r[f"Rtop_{var}"] = get(var, "top50"); r[f"Redge_{var}"] = get(var, "edge")
                r[f"ratio_{var}"] = r[f"Rtop_{var}"] / r[f"Redge_{var}"]
            r["Rtop_dg_wall"] = get("dg_wall", "top50"); r["ratio_dg_wall"] = r["Rtop_dg_wall"] / r["Redge_dg"]
            r["Redge_dg_noclip"] = get("dg_noclip", "edge")  # negative Lambda also in transport (edge contacts only)
            if q is not None:
                for var in ("classical", "dg"):
                    s = q[(q.variant == var) & (q.case == key) & (q.set == sk)]
                    if len(s):
                        r[f"Q_{var}"] = float(s.J_edge_q.iloc[0] / s.J_top_q.iloc[0])  # = R_top/R_edge of the injection
                        r[f"W_{var}"] = float(s.J_edge_w.iloc[0] / s.J_top_w.iloc[0])
            # floor continuation on Lambda (dg_floor.csv): ratio at every floor where both geometries converged
            if fl is not None:
                f = fl[(fl.case == case) & (fl.set == sk)]
                if len(f):
                    P = f.pivot_table(index="floor", columns="geom", values="R_tot")
                    if {"edge", "top50"} <= set(P.columns):
                        both = P.dropna(subset=["edge", "top50"])
                        rat = both.top50 / both.edge
                        if len(rat):
                            r["floor_max_both"] = float(rat.index.max()); r["ratio_floor_deep"] = float(rat.loc[rat.index.max()])
                            r["ratio_floor_min"] = float(rat.min()); r["ratio_floor_max"] = float(rat.max())
                        e = P.edge.dropna(); t_ = P.top50.dropna()
                        if len(e):
                            r["floor_max_edge"] = float(e.index.max()); r["Redge_floor_deep"] = float(e.loc[e.index.max()])
                        if len(t_):
                            r["floor_max_top"] = float(t_.index.max()); r["Rtop_floor_deep"] = float(t_.loc[t_.index.max()])
                        if tu is not None and key == "interlayer":  # finer floor steps (top_unclip.py) reach deeper
                            z = tu[(tu.set == sk) & (tu.strategy == "bias")]
                            if len(z) and z.floor_V.max() > r.get("floor_max_top", -1):
                                zz = z.loc[z.floor_V.idxmax()]
                                r["floor_max_top"] = float(zz.floor_V); r["Rtop_floor_deep"] = float(zz.R_tot)
                                r["Rtop_fine_route"] = 1.0
                        if len(e) and len(t_) and r["floor_max_top"] < e.index.max():
                            # R falls monotonically as the floor deepens, so the deepest converged top contact bounds
                            # the unclipped one from above: an upper bound on the unclipped top/edge ratio
                            r["ratio_bound_unclipped"] = r["Rtop_floor_deep"] / r["Redge_floor_deep"]
            # non-parabolic (two-band) quantum injection and grid refinement (quantum_nonpar.csv)
            if qn is not None:
                for var in ("kane_x", "kane_xy", "refine", "flat6"):
                    for mp in ("classical", "dg"):
                        z = qn[(qn.variant == var) & (qn["map"] == mp) & (qn.case == key) & (qn.set == sk)]
                        if len(z):
                            r[f"Q_{mp}_{var}"] = float(z.J_edge_q.iloc[-1] / z.J_top_q.iloc[-1])
            rows.append(r)
    out = pd.DataFrame(rows)
    # uncertainty envelopes (model variants, not statistical errors)
    if qn is not None and "Q_classical_refine" in out:
        rr = (out.Q_classical_refine / out.Q_classical).dropna()
        fnum = float(np.exp(np.abs(np.log(rr)).max())) if len(rr) else 1.0
    else:
        fnum = 1.0
    out["f_num_quantum"] = fnum
    for mp in ("classical", "dg"):
        cols = [c for c in (f"Q_{mp}", f"Q_{mp}_kane_x", f"Q_{mp}_kane_xy", f"Q_{mp}_flat6") if c in out]
        out[f"Q_{mp}_lo"] = out[cols].min(axis=1) / fnum
        out[f"Q_{mp}_hi"] = out[cols].max(axis=1) * fnum
    cols = [c for c in ("ratio_dg", "ratio_dg_r3", "ratio_floor_min", "ratio_floor_max", "ratio_bound_unclipped") if c in out]
    out["ratio_dg_lo"] = out[cols].min(axis=1)
    out["ratio_dg_hi"] = out[cols].max(axis=1)
    out.to_csv(os.path.join(D, "dg_summary.csv"), index=False)
    return out


SHORT = {"PL": "PL", "ARPES": "ARPES", "calcGWc": "calc.\n+GW$_c$", "GW": "GW"}


def figure(sm):
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.55), sharey=True)
    x = np.arange(len(SETS))
    spec = [("ratio_classical", "o", "white", INK, "drift-diffusion, classical"),
            ("ratio_dg", "o", INK, INK, "drift-diffusion, density gradient"),
            ("Q_classical", "s", "white", BLUE, "quantum injection, classical potential"),
            ("Q_dg", "s", BLUE, BLUE, "quantum injection, density-gradient potential")]
    for ax, (case, key, title) in zip(axs, CASES):
        s = sm[sm.case == case].set_index("set").reindex(SETS)
        for k, (col, mk, fc, ec, lab) in enumerate(spec):
            if col in s:
                xx = x + (k - 1.5) * 0.14
                lo, hi = {"ratio_dg": ("ratio_dg_lo", "ratio_dg_hi"), "Q_classical": ("Q_classical_lo", "Q_classical_hi"),
                          "Q_dg": ("Q_dg_lo", "Q_dg_hi")}.get(col, (None, None))
                if lo in s and hi in s:  # range over the modelling variants (Table 2), not a statistical error
                    yv = s[col].values
                    el = np.clip(yv - s[lo].values, 0, None); eh = np.clip(s[hi].values - yv, 0, None)
                    ok = np.isfinite(yv) & np.isfinite(el) & np.isfinite(eh)
                    ax.errorbar(xx[ok], yv[ok], yerr=[el[ok], eh[ok]], fmt="none", ecolor=ec, elinewidth=0.7, capsize=1.6)
                ax.semilogy(xx, s[col], mk, mfc=fc, mec=ec, color=ec, ms=4.3, ls="none")
        for i, sk in enumerate(SETS):  # density-gradient run that did not converge
            if not np.isfinite(s.loc[sk, "ratio_dg"]) and np.isfinite(s.loc[sk, "ratio_classical"]):
                ax.text(x[i] - 0.07, s.loc[sk, "ratio_classical"] * 6, "n.c.", fontsize=5.5, ha="center", color=INK)
        ax.axhline(1, color=GREY, lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([SHORT[k] for k in SETS], fontsize=6.3)
        ax.set_xlim(-0.5, len(SETS) - 0.5)
        ax.set_title(title, fontsize=7.3, loc="left")
        ax.grid(True, axis="y", color="#e4e4e0", lw=0.6)
    axs[0].set_ylabel(r"$R^{\rm top}/R^{\rm edge}$ or $J^{\rm edge}/J^{\rm top}$", fontsize=7.5)
    axs[0].set_ylim(3e-11, 60)
    axs[2].text(3.45, 1.6, "edge better", fontsize=5.8, color=GREY, ha="right")
    axs[2].text(3.45, 0.32, "top better", fontsize=5.8, color=GREY, ha="right", va="top")
    hs = [Line2D([], [], marker=mk, mfc=fc, mec=ec, color=ec, ls="none", ms=5, label=lab) for _, mk, fc, ec, lab in spec]
    fig.legend(handles=hs, loc="lower center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.04),
               columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(F, f"fig22_dg.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("saved fig22_dg")


def table(sm):
    rows = []
    for case, key, title in CASES:
        s = sm[sm.case == case].set_index("set").reindex(SETS)
        for i, sk in enumerate(SETS):
            r = s.loc[sk]
            nm = SETLAB[sk].replace("\n", " ")
            rows.append(f"{title.replace(' eV', '~eV') if i == 0 else ''} & {nm} & {fmt(r.get('ratio_classical'))} & {fmt(r.get('ratio_dg'))} & "
                        f"{fmt(r.get('Redge_dg') / r.get('Redge_classical'))} & {fmt(r.get('Rtop_dg') / r.get('Rtop_classical'))} & "
                        f"{fmt(r.get('Q_classical'))} & {fmt(r.get('Q_dg'))} " + r"\\")
        rows.append(r"\addlinespace")
    os.makedirs(T, exist_ok=True)
    with open(os.path.join(T, "tab_dg.tex"), "w") as fh:
        fh.write("\n".join(rows[:-1]) + "\n")
    print("wrote tab_dg")


def table_floor(sm):
    """Supplementary table: top/edge ratio with the floor on Lambda raised step by step."""
    fp = os.path.join(D, "dg_floor.csv")
    if not os.path.exists(fp):
        return
    fl = pd.read_csv(fp)
    fl = fl[fl["failed"].fillna(0) == 0].drop_duplicates(["case", "set", "geom", "floor"], keep="last")
    P = fl.pivot_table(index=["case", "set", "floor"], columns="geom", values="R_tot")
    cols = (0.0, 0.01, 0.03, 0.3, 300.0)
    rows = []
    for case, key, title in CASES[:2]:
        for i, sk in enumerate(SETS):
            r = sm[(sm.case == case) & (sm.set == sk)].iloc[0]
            vals = []
            for fv in cols:
                try:
                    z = P.loc[(case, sk, fv)]
                    vals.append(fmt(z["top50"] / z["edge"]))
                except KeyError:
                    vals.append("--")
            try:
                e = P.loc[(case, sk)]["edge"].dropna()
                fe = fmt(e.iloc[-1] / e.iloc[0])
            except KeyError:
                fe = "--"
            ft = r.get("floor_max_top")
            ft = "--" if not np.isfinite(ft) else (f"{ft:g}" if ft >= 1 else f"{ft:.2g}")
            nm = SETLAB[sk].replace("\n", " ")
            rows.append(f"{title.replace(' eV', '~eV') if i == 0 else ''} & {nm} & " + " & ".join(vals) +
                        f" & {ft} & {fmt(r.get('ratio_bound_unclipped'))} & {fe} " + r"\\")
        rows.append(r"\addlinespace")
    with open(os.path.join(T, "tab_dgfloor.tex"), "w") as fh:
        fh.write("\n".join(rows[:-1]) + "\n")
    print("wrote tab_dgfloor")


def table_nonpar(sm):
    """Supplementary table: quantum edge/top injection ratio, parabolic and two-band dispersion."""
    rows = []
    for case, key, title in CASES:
        for i, sk in enumerate(SETS):
            r = sm[(sm.case == case) & (sm.set == sk)].iloc[0]
            nm = SETLAB[sk].replace("\n", " ")
            v = [fmt(r.get(c)) for c in ("Q_classical", "Q_classical_kane_x", "Q_classical_kane_xy", "Q_classical_flat6",
                                         "Q_dg", "Q_dg_kane_x", "Q_dg_kane_xy", "Q_dg_flat6")]
            rows.append(f"{title.replace(' eV', '~eV') if i == 0 else ''} & {nm} & " + " & ".join(v) + r" \\")
        rows.append(r"\addlinespace")
    with open(os.path.join(T, "tab_qnonpar.tex"), "w") as fh:
        fh.write("\n".join(rows[:-1]) + "\n")
    print("wrote tab_qnonpar")


if __name__ == "__main__":
    sm = summary()
    pd.set_option("display.width", 220)
    cols = [c for c in ("case", "set", "ratio_classical", "ratio_dg", "ratio_dg_r3", "ratio_dg_wall", "Q_classical", "Q_dg", "W_classical", "W_dg") if c in sm]
    sm = sm.assign(edge_noclip_over_classical=sm.Redge_dg_noclip / sm.Redge_classical)
    cols += ["edge_noclip_over_classical"]
    for c in ("ratio_bound_unclipped", "floor_max_both", "ratio_floor_deep", "ratio_floor_min", "ratio_floor_max", "floor_max_edge", "floor_max_top",
              "Q_classical_kane_x", "Q_classical_kane_xy", "Q_dg_kane_x", "Q_dg_kane_xy", "Q_classical_refine"):
        if c in sm:
            cols.append(c)
    print(sm[cols].to_string(float_format=lambda v: f"{v:.3g}"))
    sm2 = sm.assign(fe=sm.Redge_dg / sm.Redge_classical, ft=sm.Rtop_dg / sm.Rtop_classical)
    print("DG raises edge R by", sm2.fe.min(), "-", sm2.fe.max(), "; top R by", sm2.ft.min(), "-", sm2.ft.max())
    figure(sm)
    table(sm)
    table_floor(sm)
    table_nonpar(sm)
