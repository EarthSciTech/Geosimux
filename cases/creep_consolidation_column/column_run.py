"""Creep-consolidation column experiments T1-T6. Usage: python column_run.py OUTDIR [group ...]"""
from __future__ import annotations
import json, os, sys, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from column_core import Par, law, run_hm, run_E, run_P, summary_hm, cycle_series, corners, t_load

BASE = Par()
NOUT = {0.1: 100, 0.3: 100, 1.0: 200, 3.0: 400, 10.0: 1000}


def par(lawname: str, tau_R: float = 5.0, **kw) -> Par:
    p = law(BASE, lawname, tau_R)
    if "t_cyc" in kw and "n_out" not in kw:
        kw["n_out"] = NOUT[kw["t_cyc"]]
    return replace(p, **kw)


def solute_block(hm, tag: str, res: dict, P: bool = True, **kw) -> None:
    nc = hm.p.n_out
    E = run_E(hm, every=nc, **kw)
    res[f"E_{tag}"] = {k: E[k].tolist() for k in ("t", "mass", "out", "zbar", "zvar", "mbar", "mvar")}
    res[f"E_{tag}"]["mass_err"] = float(np.max(np.abs(E["mass"] + E["out"] - E["mass0"])) / E["mass0"])
    if P:
        Pr = run_P(hm, every=nc, Nm=2 * hm.p.N, **kw)
        res[f"P_{tag}"] = {k: Pr[k].tolist() for k in ("t", "mass", "out", "zbar", "zvar", "mbar", "mvar", "Dloc")}
        Pa = run_P(hm, averaged=True, Nm=2 * hm.p.N, **kw)
        res[f"Pavg_{tag}"] = {k: Pa[k].tolist() for k in ("t", "mbar", "mvar", "out")}


def run_case(args) -> str:
    name, p, outdir, extra = args
    fn = os.path.join(outdir, name + ".json")
    if os.path.exists(fn):
        return name + " (cached)"
    t0 = time.time()
    hm = run_hm(p)
    res = dict(name=name, par={k: (v if np.isfinite(v) else "inf") if isinstance(v, float) else v for k, v in p.__dict__.items()})
    res["hm"] = summary_hm(hm)
    nc = p.n_out
    res["t"] = hm.t[::nc].tolist()
    res["Q"] = hm.Q[::nc].tolist()
    res["t_load"] = t_load(p, hm.t[::nc]).tolist()
    if p.cyclic:
        k_pk = int(round((p.duty) * nc))  # end of the high plateau within a cycle
        res["t_peak"] = hm.t[k_pk::nc].tolist()
        res["Q_peak"] = hm.Q[k_pk::nc].tolist()
        res["t_load_peak"] = t_load(p, hm.t[k_pk::nc]).tolist()
    else:
        res["Q_fine_t"] = hm.t[:: max(1, nc // 20)].tolist()
        res["Q_fine"] = hm.Q[:: max(1, nc // 20)].tolist()
    N = p.N
    j = int(0.3 * N)
    res["slug_state"] = {k: hm.Y[::nc, i * N + j].tolist() for i, k in enumerate(("phi", "e", "th", "r"))}
    res["cyc"] = {k: v.tolist() for k, v in cycle_series(hm).items()}
    solute_block(hm, "z30", res)
    solute_block(hm, "z10", res, P=False, z0=0.10)
    for tag, kw in extra.get("solute", {}).items():
        hm2 = type(hm)(replace(p, **kw), hm.t, hm.Y, hm.Q, hm.qD, hm.nfev)
        solute_block(hm2, tag, res)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(fn, "w"))
    return f"{name} {res['wall_s']:.0f}s"


def cases(groups: list[str]) -> list:
    cs = []
    sol = dict(Dm_lo=dict(Dm=2e-5), Dm_hi=dict(Dm=2e-3), aL0=dict(aL=0.0), aL_hi=dict(aL=5e-3), frozenT=dict(frozen=True))
    if "base" in groups:
        for L in ("L0", "L1", "L2", "L3", "L3i"):
            cs.append((f"base_{L}_cyc", par(L), dict(solute=sol)))
            cs.append((f"base_{L}_con", par(L, cyclic=False), {}))
    if "conv" in groups:
        for N in (100, 400):
            cs.append((f"conv_L3_N{N}", par("L3", N=N), {}))
        cs.append(("conv_L3_nout400", par("L3", n_out=400), {}))
    if "tau" in groups:
        for tr in (0.5, 50.0):
            cs.append((f"tau{tr:g}_L3_cyc", par("L3", tau_R=tr), {}))
            cs.append((f"tau{tr:g}_L3_con", par("L3", tau_R=tr, cyclic=False), {}))
    if "duty" in groups:
        for d in (0.25, 0.75):
            for L in ("L0", "L2", "L3"):
                cs.append((f"duty{d:g}_{L}", par(L, duty=d), {}))
    if "kappa" in groups:
        for f in (0.1, 10.0):
            for L in ("L0", "L2", "L3"):
                cs.append((f"kap{f:g}_{L}", par(L, kappa0=BASE.kappa0 * f), {}))
    if "mk" in groups:
        for mk in (0.0, 10.0):
            for L in ("L0", "L2", "L3"):
                cs.append((f"mk{mk:g}_{L}", par(L, m_k=mk), {}))
    if "tcyc" in groups:
        for tc in (3.0, 10.0, 0.3, 0.1):
            for L in ("L0", "L2", "L3"):
                cs.append((f"tcyc{tc:g}_{L}", par(L, t_cyc=tc), {}))
    return cs


if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    groups = sys.argv[2:] or ["base", "conv", "tau", "duty", "kappa", "mk", "tcyc"]
    todo = [(n, p, outdir, e) for n, p, e in cases(groups)]
    with Pool(2) as pool:
        for msg in pool.imap_unordered(run_case, todo, chunksize=1):
            print(msg, flush=True)
