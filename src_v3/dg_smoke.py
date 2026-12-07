"""Smoke test of the density-gradient (quantum-corrected) hole model.

  python dg_smoke.py [variants]   (from src_v3; about 25 min; variants e.g. "classical,dg")

Runs Pt with the oxide interlayer, photoluminescence masses (m_par 0.73, m_c 0.17 m0), V_G = -3 V,
V_D = 0.05 V, for edge and 50-nm top contacts, classical and density-gradient, and prints the on-state
resistance, the quantum potential and, as a check of the density-gradient coefficient, the lowest subband
of the film computed on the same run's mid-channel band profile.
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studies as s  # noqa: E402
import studies_rev as r  # noqa: E402
import tcad2d as m  # noqa: E402

HB2_2M0 = 0.0380998  # eV nm^2


def subband_shift(dv, m_c, use_lambda=False):
    """E1 - min(E_V) across the film at mid-channel (1D effective-mass equation on the run's profile)."""
    x, y = dv.nodev("x"), dv.nodev("y")
    xs = np.unique(x); xc = 0.5 * (dv.geo["x_ch0"] + dv.geo["x_ch1"])
    col = np.where(np.abs(x - xs[np.argmin(np.abs(xs - xc))]) < 1e-12)[0]
    col = col[np.argsort(y[col])]
    B = dv.nodev("Potential")[col] - dv.Cv  # hole potential energy (eV), = -E_V
    if use_lambda:
        B = B + dv.nodev("Lambda")[col]
    yy = y[col] * 1e7
    yi = np.linspace(yy[0], yy[-1], 400); Vi = np.interp(yi, yy, B); h = yi[1] - yi[0]
    t = HB2_2M0 / (m_c * h * h)
    H = np.diag(Vi + 2 * t) - np.diag(np.full(len(yi) - 1, t), 1) - np.diag(np.full(len(yi) - 1, t), -1)
    return float(np.linalg.eigvalsh(H)[0] - Vi.min()), yy, B


if __name__ == "__main__":
    pc = s.pin_cases()["interlayer (measured)"]
    P0 = dict(s.LIT, S_top=pc["S"], S_edge=pc["S"], Phi_CNL=pc["CNL"], thermal=False)
    res = {}
    VARS = (("classical", {}), ("dg", dict(dg=True, dg_r=1.0)), ("dg_wall", dict(dg=True, dg_contact_wall=True)),
            ("dg_noclip", dict(dg=True, dg_r=1.0, dg_clip=False)))
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    for var, extra in VARS:
        if only and var not in only:
            continue
        for kind in ("edge", "top"):
            if var == "dg_wall" and kind == "edge":
                continue
            P = r._tensor(dict(P0, **extra), 0.73, m_c=0.17, disp="kane", obl=True)
            t0 = time.time()
            try:
                dv = m.Device(kind, P=P, Phi_M=r.PT, Lc=50 * s.NM, gate=s.GATE)
                dv._ramp("gate_bias", "vg", -3.0, 0.1, max_step=0.2)
                if var.startswith("dg"):
                    t1 = time.time()
                    dv.enable_dg()
                    print(f"  {var} {kind}: density gradient on at V_G=-3 V ({time.time() - t1:.0f} s)", flush=True)
                dv.set_bias(0.05)
                R = dv.decompose()["R_tot"]
                I, Ip, In, It = dv.current()
                ps, _ = dv.sheet_density()
                line = f"{var:9s} {kind:4s} R_tot={R:.4g} Ohm cm  tun_share={It / I:.3f}  p_sheet={ps:.3g} cm^-2"
                if var.startswith("dg"):
                    lam = dv.lam_eff(); lraw = dv.nodev("Lambda")
                    k0 = int(np.argmin(lraw))
                    sh, yy, B = subband_shift(dv, 0.17)
                    xs = np.unique(dv.x); xc = 0.5 * (dv.geo["x_ch0"] + dv.geo["x_ch1"])
                    col = np.where(np.abs(dv.x - xs[np.argmin(np.abs(xs - xc))]) < 1e-12)[0]
                    p = dv.nodev("Holes")[col]
                    lam_p = float(np.sum(lam[col] * p) / np.sum(p))
                    line += (f"  Lambda_eff min/max={lam.min():.3f}/{lam.max():.3f} V  raw min={lraw.min():.3f} V at"
                             f" ({dv.x[k0] * 1e7:.2f},{dv.y[k0] * 1e7:.2f}) nm  <Lambda_eff>_p(mid)={lam_p:.3f} V"
                             f"  E1 shift on this profile={sh:.3f} eV"
                             f"  walls(V cm)={ {k: f'{v:.3g}' for k, v in dv.dg_walls.items()} }")
                else:
                    sh, _, _ = subband_shift(dv, 0.17)
                    line += f"  E1 shift on this profile={sh:.3f} eV"
                res[(var, kind)] = R
                print(line + f"  ({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:
                import traceback
                print(f"{var:9s} {kind:4s} FAILED: {str(e)[:300]}", flush=True)
                print(traceback.format_exc()[-1500:], flush=True)
    for var, ev in (("classical", "classical"), ("dg", "dg"), ("dg_wall", "dg"), ("dg_noclip", "dg_noclip")):
        if (ev, "edge") in res and (var, "top") in res:
            print(f"{var}: top/edge = {res[(var, 'top')] / res[(ev, 'edge')]:.4g}", flush=True)
