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
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(D, "dg_summary.csv"), index=False)
    return out


def figure(sm):
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.7), sharey=True)
    x = np.arange(len(SETS))
    spec = [("ratio_classical", "o", "white", "drift-diffusion, classical"), ("ratio_dg", "o", INK, "drift-diffusion, density gradient"),
            ("Q_classical", "s", "white", "quantum injection, classical potential"), ("Q_dg", "s", BLUE, "quantum injection, density-gradient potential")]
    for ax, (case, key, title) in zip(axs, CASES):
        s = sm[sm.case == case].set_index("set").reindex(SETS)
        for k, (col, mk, fc, lab) in enumerate(spec):
            if col in s:
                ax.semilogy(x + (k - 1.5) * 0.12, s[col], mk, mfc=fc, mec=INK if fc != BLUE else BLUE, color=INK, ms=4.5, ls="none")
        ax.axhline(1, color=GREY, lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([SETLAB[k] for k in SETS], fontsize=5.6)
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.grid(True, axis="y", color="#e4e4e0", lw=0.6)
    axs[0].set_ylabel(r"$R^{\rm top}/R^{\rm edge}$  (injection: $J^{\rm edge}/J^{\rm top}$)", fontsize=7.5)
    axs[0].text(-0.4, 1.5, "edge better", fontsize=6.5, color=INK); axs[0].text(-0.4, 0.45, "top better", fontsize=6.5, color=INK)
    hs = [Line2D([], [], marker=mk, mfc=fc, mec=INK if fc != BLUE else BLUE, color=INK, ls="none", ms=5, label=lab) for _, mk, fc, lab in spec]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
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


if __name__ == "__main__":
    sm = summary()
    pd.set_option("display.width", 220)
    cols = [c for c in ("case", "set", "ratio_classical", "ratio_dg", "ratio_dg_r3", "ratio_dg_wall", "Q_classical", "Q_dg", "W_classical", "W_dg") if c in sm]
    sm = sm.assign(edge_noclip_over_classical=sm.Redge_dg_noclip / sm.Redge_classical)
    cols += ["edge_noclip_over_classical"]
    print(sm[cols].to_string(float_format=lambda v: f"{v:.3g}"))
    sm2 = sm.assign(fe=sm.Redge_dg / sm.Redge_classical, ft=sm.Rtop_dg / sm.Rtop_classical)
    print("DG raises edge R by", sm2.fe.min(), "-", sm2.fe.max(), "; top R by", sm2.ft.min(), "-", sm2.ft.max())
    figure(sm)
    table(sm)
