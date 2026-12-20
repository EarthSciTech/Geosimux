"""Cases of the 2D cycle-averaged flow model. Usage: python flow2d_run.py OUTDIR [group ...]"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "creep_consolidation_column"))
import json, os, sys, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from column_core import Par
from flow2d_core import Geo, Model, law2, run, decompose, circulation

BASE = Par()
G2 = Geo(nx=32, nz=16, W=2.0, H=1.0)
GS = Geo(nx=24, nz=24, W=1.0, H=1.0)


def do(args) -> str:
    name, p, g, opt, outdir = args
    fn = os.path.join(outdir, name + ".json")
    if os.path.exists(fn):
        return name + " (cached)"
    t0 = time.time()
    m = Model(p, g, creep_on=opt.get("creep_on", True))
    y0, ts = None, 0.0
    if "start" in opt:
        y0 = np.load(os.path.join(outdir, opt["start"] + "_state.npy"))
        ts = opt["t0"]
        y0[4 * g.n :] = 0.0
        if opt.get("reset_r"):
            y0[3 * g.n : 4 * g.n] = 0.0
    cs = run(m, y0=y0, t0=ts)
    n = g.n
    ser = {k: [] for k in ("V_A", "V_B", "dV", "S", "storage", "T", "T_rect", "resid", "quad", "cons")}
    for c in cs:
        d = decompose(m, c, g.drains[0])
        ser["V_A"].append(d["V_A"]); ser["V_B"].append(float(c.V[1]) if len(c.V) > 1 else 0.0)
        ser["dV"].append(d["dV"]); ser["S"].append(float(d["S"])); ser["storage"].append(d["storage"])
        ser["T"].append(d["V_A"] - d["storage"]); ser["T_rect"].append(d["T"]); ser["resid"].append(d["resid"])
        ser["quad"].append(d["quad"]); ser["cons"].append(float(abs(d["dV"] - c.V.sum())))
    last = cs[-1]
    res = dict(name=name, law=opt.get("law"), geo=g.__dict__, par={k: (v if not isinstance(v, float) or np.isfinite(v) else "inf") for k, v in p.__dict__.items()},
               series=ser, circ=circulation(m, last, g.drains[0]), Vp=p.phi0 * g.W * g.H, wall_s=time.time() - t0)
    y = last.state_end
    res["end"] = dict(phi_min=float(y[:n].min()), phi_max=float(y[:n].max()), r_max=float(y[3 * n : 4 * n].max()),
                      th_min=float(y[2 * n : 3 * n].min()), th_max=float(y[2 * n : 3 * n].max()))
    if opt.get("fields"):
        kc = last.kf
        res["fields"] = dict(pbar=last.pbar.reshape(g.nz, g.nx).tolist(), phibar=last.phibar.reshape(g.nz, g.nx).tolist(),
                             theta=y[2 * n : 3 * n].reshape(g.nz, g.nx).tolist(), r=y[3 * n : 4 * n].reshape(g.nz, g.nx).tolist(),
                             Ix=last.I["x"].tolist(), Iz=last.I["z"].tolist())
    if opt.get("save"):
        np.save(os.path.join(outdir, name + "_state.npy"), y)
    json.dump(res, open(fn, "w"))
    return f"{name} {res['wall_s']:.0f}s T_last {ser['T'][-1]:.3e} dV_last {ser['dV'][-1]:.3e} S {ser['S'][-1]:.3e}"


def P(law, T=40.0, **kw):
    tau = kw.pop("tau_R", 5.0)
    return replace(law2(BASE, law, tau), T=T, **kw)


def cases(groups):
    cs = []
    if "null" in groups:
        for L in ("L0", "L3"):
            cs.append((f"null_sym_{L}", P(L, 20.0), GS, dict(law=L)))
            cs.append((f"null_mk0_{L}", P(L, 20.0, m_k=0.0), replace(G2, load="strip"), dict(law=L)))
    if "main" in groups:
        for ld in ("uniform", "strip"):
            for L in ("L0", "L1", "L2", "L3"):
                cs.append((f"main_{ld}_{L}", P(L), replace(G2, load=ld), dict(law=L, fields=True, save=True)))
        cs.append(("stage20_uniform_L2", P("L2", 20.0), G2, dict(law="L2", save=True)))
        cs.append(("het_uniform_L0", P("L0", 20.0), replace(G2, kappa_field="gradx"), dict(law="L0", fields=True)))
    if "conv" in groups:
        for nx in (24, 48):
            cs.append((f"conv{nx}_uniform_L3", P("L3", 20.0), replace(G2, nx=nx, nz=nx // 2), dict(law="L3")))
            cs.append((f"conv{nx}_strip_L0", P("L0", 20.0), replace(G2, nx=nx, nz=nx // 2, load="strip"), dict(law="L0")))
    if "sweep" in groups:
        for L in ("L0", "L3"):
            for tc in (0.3, 3.0):
                cs.append((f"tcyc{tc:g}_uniform_{L}", P(L, 30.0, t_cyc=tc), G2, dict(law=L)))
            for f in (0.1, 10.0):
                cs.append((f"kap{f:g}_uniform_{L}", P(L, 30.0, kappa0=BASE.kappa0 * f), G2, dict(law=L)))
            cs.append((f"mk10_uniform_{L}", P(L, 30.0, m_k=10.0), G2, dict(law=L)))
        cs.append(("mk10_strip_L0", P("L0", 30.0, m_k=10.0), replace(G2, load="strip"), dict(law="L0")))
        for tr in (0.5, 50.0):
            cs.append((f"tau{tr:g}_uniform_L3", P("L3", 30.0, tau_R=tr), G2, dict(law="L3")))
        cs.append(("amp_half_strip_L0", P("L0", 30.0, s_hi=0.011), replace(G2, load="strip"), dict(law="L0")))
        cs.append(("amp_half_uniform_L3", P("L3", 30.0, s_hi=0.011), G2, dict(law="L3")))
    if "trim" in groups:  # post hoc reduced set: cheap controls and strip-load probes
        S = replace(G2, load="strip")
        for nx in (24, 48):
            cs.append((f"conv{nx}_strip_L0", P("L0", 20.0), replace(S, nx=nx, nz=nx // 2), dict(law="L0")))
            cs.append((f"conv{nx}_strip_L2", P("L2", 20.0), replace(S, nx=nx, nz=nx // 2), dict(law="L2")))
        for ld, G in (("uniform", G2), ("strip", S)):
            for tc in (0.3, 3.0):
                cs.append((f"tcyc{tc:g}_{ld}_L0", P("L0", 30.0, t_cyc=tc), G, dict(law="L0")))
            for f in (0.1, 10.0):
                cs.append((f"kap{f:g}_{ld}_L0", P("L0", 30.0, kappa0=BASE.kappa0 * f), G, dict(law="L0")))
            cs.append((f"mk10_{ld}_L0", P("L0", 30.0, m_k=10.0), G, dict(law="L0")))
            cs.append((f"mk10_{ld}_L2", P("L2", 30.0, m_k=10.0), G, dict(law="L2")))
        cs.append(("amp_half_strip_L0", P("L0", 30.0, s_hi=0.011), S, dict(law="L0")))
        cs.append(("het_strip_L0", P("L0", 20.0), replace(S, kappa_field="gradx"), dict(law="L0")))
        cs.append(("replay_uniform_L2", P("L2", 50.0), G2, dict(law="L2", creep_on=False, start="main_uniform_L2", t0=40.0)))
        cs.append(("replay_strip_L2", P("L2", 50.0), S, dict(law="L2", creep_on=False, start="main_strip_L2", t0=40.0)))
    if "post" in groups:  # need states from "main"
        for L in ("L1", "L2"):
            cs.append((f"replay_uniform_{L}", P(L, 50.0), G2, dict(law=L, creep_on=False, start=f"main_uniform_{L}", t0=40.0, fields=True)))
        cs.append(("twin_uniform_L2", P("L2", 40.0), G2, dict(law="L2", start="stage20_uniform_L2", t0=20.0, reset_r=True)))
    return cs


if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    groups = sys.argv[2:]
    todo = [(n, p, g, o, outdir) for n, p, g, o in cases(groups)]
    with Pool(int(os.environ.get('NP', '2'))) as pool:
        for msg in pool.imap_unordered(do, todo, chunksize=1):
            print(msg, flush=True)
