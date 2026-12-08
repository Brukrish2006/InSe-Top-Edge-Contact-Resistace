"""Diagnostic: unclipped density gradient at a 50-nm top contact (interlayer barrier).
Raises the floor on Lambda in small steps and logs, at each converged floor, the minimum raw and effective
Lambda, where it sits, and R_tot. strategy 'bias': at V_D = 0.05 V throughout; 'eq': at V_D = 0, bias at the end."""
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/w/repo/src_v3")
import studies_rev as sr, studies as s, tcad2d as m
ds = m.ds
sk, strat = sys.argv[1], sys.argv[2]
sp = [x for x in sr.tasks_dg_floor() if x["kind"] == "top" and x["tag"]["set"] == sk and x["tag"]["case"].startswith("interlayer")][0]
gate = sp.get("gate_dict", sr.GATE) if sp.get("gate") else None
kw = dict(Lch=sp["Lch"]) if "Lch" in sp else {}
dv = m.Device("top", P=sp["P"], Phi_M=sp["Phi"], Lc=sp["Lc"], t=sp.get("t", 5 * s.NM), gate=gate, mf=sp.get("mf", 1.0), **kw)
t0 = time.time()
dv._ramp("gate_bias", "vg", -3.0, 0.1, max_step=0.2)
dv.enable_dg()
if strat == "bias":
    dv.set_bias(0.05)
x = np.array(ds.get_node_model_values(device=dv.name, region="semi", name="x"))
y = np.array(ds.get_node_model_values(device=dv.name, region="semi", name="y"))

def log(F, tag=""):
    L = np.array(ds.get_node_model_values(device=dv.name, region="semi", name="Lambda"))
    Le = dv.lam_eff()
    i = int(np.argmin(L))
    R = s.summarize(dv)["R_tot"] if dv.bias else float("nan")
    print(f"{sk} {strat} F={F:.4g} Lraw_min={L.min():.3g} at x={x[i]*1e7:.2f} y={y[i]*1e7:.2f} nm  "
          f"Leff_min={Le.min():.3g}  n(Lraw<-F)={int((L < -F).sum())}  R={R:.4g} {tag} t={time.time()-t0:.0f}s", flush=True)

log(0.0)
F, fac = 0.0, 1.3
good = dv._snapshot()
while F < 300:
    tgt = 1e-3 if F == 0 else min(300.0, F * fac)
    ds.set_parameter(device=dv.name, name="dg_floor", value=tgt)
    try:
        dv._solve(it=150)
        dv.update_tunnel(iters=3, tol=1e-2)
        F = tgt; good = dv._snapshot(); fac = min(fac * 1.2, 3.0)
        log(F)
    except Exception as e:
        ds.set_parameter(device=dv.name, name="dg_floor", value=F)
        dv._restore(good)
        fac = fac ** 0.5
        if fac < 1.01:
            print(f"{sk} {strat} STOP at F={F:.4g}: {str(e)[:120]}", flush=True)
            break
if strat == "eq":
    try:
        dv.set_bias(0.05); dv._tunnel_final(); log(F, "biased")
    except Exception as e:
        print(f"{sk} eq bias step failed at F={F:.4g}: {str(e)[:120]}", flush=True)
print("done", round(time.time() - t0), "s", flush=True)
# Log lines are parsed into data_v3/dg_top_unclip.csv (columns set,strategy,floor_V,...,R_tot).
