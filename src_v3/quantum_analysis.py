"""Semiclassical vs quantum geometry ranking: thresholds, InSe mass sets and Fig. 20.

Reads data_v3/{mass_phase_fine,mass_gw,mass_heavy}.csv (drift-diffusion, best straight WKB path) and
data_v3/quantum_grid_metal_fine.csv (QTBM and WKB injection on the drift-diffusion band-edge maps).
Writes data_v3/threshold_summary.csv, data_v3/inse_mass_sets.csv, data_v3/confinement_summary.csv and
figures_v3/fig20_quantum.{pdf,png}, fig21_confinement.{pdf,png}. Direct pinning (1.05 eV) is read from
data_v3/quantum_grid_metal_fine_direct.csv when present.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "data_v3")
F = os.path.join(H, "..", "figures_v3")
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "lines.linewidth": 1.6, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
BLUE, ORANGE, GREEN, YELLOW, INK, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#3a3a38", "#9a9a96"
QCASE = {"unpinned": "unpinned", "interlayer": "interlayer (measured)", "phiB0.8": "phiB=0.8", "direct": "direct (measured)"}
SETS = {"PL": (0.73, 0.17), "ARPES": (0.95, 0.17), "calc+GWc": (0.9, 0.078), "GW": (5.35, 0.078)}
MARK = {"PL": "s", "ARPES": "*", "calc+GWc": "o", "GW": "D"}
LABEL = {"PL": "experiment (acceptor PL)", "ARPES": "ARPES / calc. in-plane, bulk $m_c$",
         "calc+GWc": "calc. in-plane, GW $m_c$", "GW": "GW (bulk)"}


def crossing(x, y):
    """x where y = top/edge resistance ratio falls through 1 (log-log interpolation); nan if none."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    for i in range(len(x) - 1):
        if ly[i] > 0 >= ly[i + 1]:
            return float(np.exp(lx[i] + (lx[i + 1] - lx[i]) * ly[i] / (ly[i] - ly[i + 1])))
    return np.nan


def interp(tab, mpar, mc):
    """log-log interpolation of a (m_c x m_par) table of ratios."""
    t = tab.loc[sorted(tab.index), sorted(tab.columns)]
    f = RegularGridInterpolator((np.log(t.index.values), np.log(t.columns.values)), np.log(t.values))
    return float(np.exp(f([[np.log(mc), np.log(mpar)]])[0]))


def load():
    parts = []
    for n in ("mass_phase_fine", "mass_gw", "mass_heavy"):
        d = pd.read_csv(os.path.join(D, n + ".csv"))
        if "failed" in d:
            d = d[d["failed"].fillna(0) == 0]
        parts.append(d)
    dd = pd.concat(parts).groupby(["case", "m_c", "m_par", "geom"]).R_tot.mean().unstack()
    dd["r"] = dd["top50"] / dd["edge"]
    q = pd.read_csv(os.path.join(D, "quantum_grid_metal_fine.csv"))
    qd_ = os.path.join(D, "quantum_grid_metal_fine_direct.csv")  # direct pinning (1.05 eV), separate run
    if os.path.exists(qd_):
        q = pd.concat([q, pd.read_csv(qd_)], ignore_index=True)
    q["rq"] = q.J_edge_q / q.J_top_q   # = R_top/R_edge of the injection alone
    q["rw"] = q.J_edge_w / q.J_top_w
    return dd, q


def tables(dd, q):
    rows = []
    for case in dd.index.levels[0]:
        qc_ = {v: k for k, v in QCASE.items()}.get(case)
        for mc in sorted(dd.loc[case].index.get_level_values(0).unique()):
            s = dd.loc[case].loc[mc].r.dropna().sort_index()
            row = dict(case=case, m_c=mc, thr_dd=crossing(s.index, s.values) / mc,
                       dd_min_mpar=s.index.min(), dd_ratio_at_min=s.iloc[0], dd_ratio_at_max=s.iloc[-1])
            if qc_:
                t = q[(q.case == qc_) & (q.m_c == mc)].sort_values("m_par")
                if len(t):
                    row.update(thr_wkb=crossing(t.m_par, t.rw) / mc, thr_q=crossing(t.m_par, t.rq) / mc,
                               q_ratio_at_min=t.rq.iloc[0], q_mpar_min=t.m_par.iloc[0], w_ratio_at_min=t.rw.iloc[0])
            rows.append(row)
    thr = pd.DataFrame(rows)
    thr.to_csv(os.path.join(D, "threshold_summary.csv"), index=False)
    out = []
    for case in dd.index.levels[0]:
        t = dd.loc[case].r.unstack()
        t = t[[c for c in t.columns if not t[c].isna().any()]]
        for k, (mp, mc) in SETS.items():
            out.append(dict(case=case, set=k, m_par=mp, m_c=mc, model="drift-diffusion", top_over_edge=interp(t, mp, mc)))
    for qc_, case in QCASE.items():
        s = q[q.case == qc_]
        if s.empty:
            continue
        for col, lab in (("rw", "WKB injection"), ("rq", "quantum injection")):
            t = s.pivot(index="m_c", columns="m_par", values=col)
            for k, (mp, mc) in SETS.items():
                out.append(dict(case=case, set=k, m_par=mp, m_c=mc, model=lab, top_over_edge=interp(t, mp, mc)))
    sets = pd.DataFrame(out)
    sets.to_csv(os.path.join(D, "inse_mass_sets.csv"), index=False)
    return thr, sets


CASES4 = ("unpinned", "interlayer", "phiB0.8", "direct")
PB = {"unpinned": 0.25, "interlayer": 0.52, "phiB0.8": 0.80, "direct": 1.05}
TITLE = {"unpinned": "(a) Pt, unpinned", "interlayer": "(b) Pt, interlayer", "phiB0.8": "(c) fixed barrier",
         "direct": "(d) Pt, direct pinning"}
CCOL = {"unpinned": BLUE, "interlayer": YELLOW, "phiB0.8": GREEN, "direct": INK}
CMK = {"unpinned": "o", "interlayer": "s", "phiB0.8": "^", "direct": "D"}


def figure(dd, q, thr):
    cases = [c for c in CASES4 if (q.case == c).any()]
    norm = TwoSlopeNorm(vmin=-4, vcenter=0, vmax=4)
    fig = plt.figure(figsize=(6.9, 5.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.62)
    gt = gs[0].subgridspec(1, len(cases) + 1, width_ratios=[1] * len(cases) + [0.07], wspace=0.12)
    gb = gs[1].subgridspec(1, 2, wspace=0.42)
    for k, qc_ in enumerate(cases):
        ax = fig.add_subplot(gt[0, k])
        s = q[q.case == qc_]
        rq = np.log10(s.pivot(index="m_c", columns="m_par", values="rq"))
        rw = np.log10(s.pivot(index="m_c", columns="m_par", values="rw"))
        X, Y = np.log10(rq.columns.values), np.log10(rq.index.values)
        im = ax.pcolormesh(X, Y, np.clip(rq.values, -4, 4), cmap="RdBu", norm=norm, shading="nearest")
        if rq.values.min() < 0 < rq.values.max():
            ax.contour(X, Y, rq.values, levels=[0], colors=INK, linewidths=1.3)
        if rw.values.min() < 0 < rw.values.max():
            ax.contour(X, Y, rw.values, levels=[0], colors=INK, linewidths=1.0, linestyles="--")
        ax.plot(np.log10([0.3, 5.35]), np.log10([0.3, 5.35]), color=GREY, lw=0.8, ls=":")
        for key, (mp, mc) in SETS.items():
            ax.plot(np.log10(mp), np.log10(mc), MARK[key], color="k", mfc="white", ms=7 if key == "ARPES" else 4.5)
        ax.set_xlim(X.min() - 0.08, X.max() + 0.08); ax.set_ylim(Y.min() - 0.08, Y.max() + 0.08)
        ax.set_xticks(np.log10([0.3, 0.9, 1.9, 5.35])); ax.set_xticklabels(["0.3", "0.9", "1.9", "5.35"], fontsize=7)
        yt = [0.078, 0.17, 0.4, 0.9]
        ax.set_yticks(np.log10(yt)); ax.set_yticklabels([f"{v:g}" for v in yt] if k == 0 else [], fontsize=7)
        ax.set_title(f"{TITLE[qc_]}\n$\\phi_{{Bp}}$={PB[qc_]:.2f} eV", loc="left", fontsize=7.5)
        ax.set_xlabel(r"$m_\parallel$ ($m_0$)", fontsize=8)
        if k == 0:
            ax.set_ylabel(r"$m_c$ ($m_0$)", fontsize=8)
    cax = fig.add_subplot(gt[0, len(cases)])
    cb = fig.colorbar(im, cax=cax); cb.set_label(r"$\log_{10}(J^{\rm edge}/J^{\rm top})$", fontsize=7); cb.ax.tick_params(labelsize=7)
    # (e) quantum / WKB injection at m_c = 0.17
    ax = fig.add_subplot(gb[0, 0])
    for qc_ in cases:
        s = q[(q.case == qc_) & np.isclose(q.m_c, 0.17)].sort_values("m_par")
        ax.loglog(s.m_par, s.J_edge_q / s.J_edge_w, CMK[qc_] + "-", color=CCOL[qc_], ms=3)
        ax.loglog(s.m_par, s.J_top_q / s.J_top_w, CMK[qc_] + "--", color=CCOL[qc_], ms=3, mfc="white")
        ax.text(6.3, (s.J_edge_q / s.J_edge_w).iloc[-1], f"{PB[qc_]:.2f} eV", color=CCOL[qc_], fontsize=6, va="center")
    ax.set_xlim(0.26, 11)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_xlabel(r"$m_\parallel$ ($m_0$), $m_c=0.17~m_0$", fontsize=8); ax.set_ylabel("quantum / WKB injection", fontsize=8)
    ax.set_xticks([0.3, 0.9, 1.9, 5.35]); ax.set_xticklabels(["0.3", "0.9", "1.9", "5.35"], fontsize=7)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.text(0.32, 2.0, "top contacts (dashed)", fontsize=6.5, color=INK)
    ax.text(0.32, 1.3e-6, "edge contacts (solid)", fontsize=6.5, color=INK)
    ax.set_ylim(5e-7, 10)
    ax.set_title("(e) quantum/WKB injection", loc="left", fontsize=8)
    ax.grid(True, color="#e4e4e0", lw=0.6)
    # (f) threshold mass ratio versus barrier
    ax = fig.add_subplot(gb[0, 1])
    inv = {v: k for k, v in QCASE.items()}
    for case, t in thr.groupby("case"):
        qc_ = inv.get(case)
        if qc_ is None:
            continue
        x = PB[qc_]
        a = t.dropna(subset=["thr_dd"]); ax.semilogy(np.full(len(a), x - 0.022), a.thr_dd, "o", color=GREY, ms=3.5)
        if "thr_q" in t:
            b = t.dropna(subset=["thr_q"]); ax.semilogy(np.full(len(b), x + 0.022), b.thr_q, CMK[qc_], color=CCOL[qc_], ms=4)
    ax.axhline(1, color=GREY, lw=0.8, ls=":")
    ax.set_xlim(0.15, 1.15); ax.set_ylim(0.5, 50)
    ax.set_xticks([0.25, 0.52, 0.8, 1.05]); ax.set_xticklabels(["0.25", "0.52", "0.80", "1.05"], fontsize=7)
    ax.set_xlabel(r"hole barrier $\phi_{Bp}$ (eV)", fontsize=8); ax.set_ylabel(r"threshold $m_\parallel/m_c$", fontsize=8)
    ax.text(0.17, 0.62, "isotropic", fontsize=6.5, color=GREY)
    ax.legend(handles=[Line2D([], [], color=GREY, marker="o", ls="none", ms=3.5, label="semiclassical (drift-diffusion)"),
                       Line2D([], [], color=INK, marker="D", ls="none", ms=4, label="quantum (colours as in e)")],
              frameon=False, fontsize=6.3, loc="upper right")
    ax.set_title("(f) top wins above the threshold", loc="left", fontsize=8)
    ax.grid(True, color="#e4e4e0", lw=0.6)
    hs = [Line2D([], [], color=INK, lw=1.3, label="equal, quantum"), Line2D([], [], color=INK, lw=1.0, ls="--", label="equal, WKB")] + \
         [Line2D([], [], color="k", marker=MARK[k], mfc="white", ls="none", ms=6 if k == "ARPES" else 4.5, label=LABEL[k]) for k in SETS]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, 0.455),
               handletextpad=0.3, columnspacing=0.9)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(F, f"fig20_quantum.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("saved fig20_quantum")


def subband(case, mc, xc=20.0):
    """Lowest 1D subband across the film at x = xc (mid-channel) of an edge map: (y, V, E1, |psi|^2)."""
    import quantum_check as qc
    x, y, Ev, _ = qc.load_map(os.path.join(D, "qmaps", f"edge_{case}.csv"))
    col = -Ev[np.argmin(abs(x - xc)), :]; ok = np.isfinite(col)
    yy, cc = y[ok], col[ok]
    yi = np.linspace(yy.min(), yy.max(), 400); Vi = np.interp(yi, yy, cc); h = yi[1] - yi[0]
    t = qc.HB2_2M0 / (mc * h * h)
    Hm = np.diag(Vi + 2 * t) - np.diag(np.full(len(yi) - 1, t), 1) - np.diag(np.full(len(yi) - 1, t), -1)
    w, v = np.linalg.eigh(Hm)
    return yi, Vi, w[0], v[:, 0] ** 2 / (v[:, 0] ** 2).max()


def confinement(q):
    """Fig. 21: confinement of the gate-induced hole sheet and the suppression of edge injection."""
    import sys
    sys.path.insert(0, H)
    kT = 0.025852
    q = q.assign(e=q.J_edge_q / q.J_edge_w)
    med = q.pivot_table(index="m_c", columns="case", values="e", aggfunc="median")
    rows = []
    for c in med.columns:
        if not os.path.exists(os.path.join(D, "qmaps", f"edge_{c}.csv")):
            continue
        for mc in med.index:
            yi, Vi, E1, _ = subband(c, mc)
            rows.append(dict(case=c, m_c=mc, shift=E1 - Vi.min(), boltz=np.exp(-(E1 - Vi.min()) / kT), median_edge_QW=med.loc[mc, c]))
    cf = pd.DataFrame(rows); cf.to_csv(os.path.join(D, "confinement_summary.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.35))
    yi, Vi, _, _ = subband("interlayer", 0.17)
    ax[0].plot(yi, Vi, color=INK, lw=1.6, label="classical band edge")
    for mc, col in ((0.078, BLUE), (0.17, YELLOW), (0.9, GREEN)):
        _, _, E1, p2 = subband("interlayer", mc)
        m = p2 > 0.01
        ax[0].plot(yi[m], E1 + 0.06 * p2[m], color=col, lw=1.0)
        ax[0].hlines(E1, yi[m].min(), yi.max(), color=col, lw=1.0, ls="--")
        ax[0].text(0.15, E1 - 0.03, f"$m_c$={mc:g}", color=col, fontsize=6.5)
    ax[0].axhline(0, color=GREY, lw=0.6)
    ax[0].set_xlim(0, yi.max()); ax[0].set_ylim(-0.15, 0.45)
    ax[0].set_xlabel("$y$ (nm), oxide at right"); ax[0].set_ylabel("hole potential energy (eV)")
    ax[0].set_title("(a) mid-channel, Pt with interlayer", loc="left", fontsize=8)
    from matplotlib.lines import Line2D as _L
    ax[0].legend(handles=[_L([], [], color=INK, lw=1.6, label="classical band edge"), _L([], [], color=GREY, lw=1.0, ls="--", label="lowest subband $E_1$"),
                          _L([], [], color=GREY, lw=1.0, label=r"$|\psi_1|^2$ (scaled)")], frameon=False, fontsize=6.3, loc="upper right")
    for c in CASES4:
        t = cf[cf.case == c]
        if t.empty:
            continue
        ax[1].loglog(t.m_c, t.median_edge_QW, CMK[c], color=CCOL[c], ms=4.5, label=f"quantum/WKB, {PB[c]:.2f} eV")
    t = cf[cf.case == "interlayer"]
    ax[1].loglog(t.m_c, t.boltz, color=GREY, lw=1.3, ls="--", label=r"$\exp(-\Delta E_1/kT)$")
    ax[1].set_xlabel(r"$m_c$ ($m_0$)"); ax[1].set_ylabel("edge injection, quantum/WKB (median)")
    ax[1].set_xticks([0.078, 0.17, 0.4, 0.9]); ax[1].set_xticklabels(["0.078", "0.17", "0.4", "0.9"])
    ax[1].xaxis.set_minor_formatter(plt.NullFormatter())
    ax[1].set_title("(b) suppression of edge injection", loc="left", fontsize=8)
    ax[1].legend(frameon=False, fontsize=6.3, loc="lower right"); ax[1].grid(True, color="#e4e4e0", lw=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(F, f"fig21_confinement.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("saved fig21_confinement")
    return cf


if __name__ == "__main__":
    dd, q = load()
    thr, sets = tables(dd, q)
    pd.set_option("display.width", 200)
    print(thr.to_string(float_format=lambda v: f"{v:.3g}"))
    print(sets.pivot_table(index=["case", "set"], columns="model", values="top_over_edge").to_string(float_format=lambda v: f"{v:.3g}"))
    for qc_ in QCASE:
        s = q[q.case == qc_]
        if s.empty:
            continue
        e = s.J_edge_q / s.J_edge_w; t = s.J_top_q / s.J_top_w
        print(f"{qc_:10s} edge Q/W: min {e.min():.2g} median {e.median():.2g} max {e.max():.2g} | "
              f"top Q/W: min {t.min():.2g} median {t.median():.2g} max {t.max():.2g}")
    figure(dd, q, thr)
    cf = confinement(q)
    print(cf.to_string(float_format=lambda v: f"{v:.3g}"))
