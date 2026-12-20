"""Verification V1-V6 of the creep-consolidation column."""
from __future__ import annotations
import json, sys, time
from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
from column_core import Par, law, run_hm, run_E, run_P, summary_hm, load_at

out = {}
base = Par()

# V1 Terzaghi: L0, load constant from t = 0 (undrained start), m_k = 0
def terzaghi_U(t):
    k = np.arange(0, 400)[:, None]
    a = (2 * k + 1) * np.pi / 2
    return 1.0 - np.sum(2.0 / a**2 * np.exp(-a**2 * t[None, :]), axis=0)

errs = {}
for N in (50, 100, 200):
    p = replace(law(base, "L0"), N=N, m_k=0.0, cyclic=False, ramp=1e-7, T=2.0, t_cyc=1.0, n_out=200, s_lo=0.0)
    hm = run_hm(p, rtol=1e-10, atol=1e-14)
    p0 = p.alpha * p.s_hi / (p.M * p.cs)
    pint = np.array([hm.f(i)["p"].sum() / N for i in range(len(hm.t))])
    U = 1.0 - pint / p0
    sel = hm.t >= 0.01
    errs[N] = float(np.max(np.abs(U[sel] - terzaghi_U(hm.t[sel]))))
out["V1_err"] = errs
out["V1_order"] = [float(np.log2(errs[50] / errs[100])), float(np.log2(errs[100] / errs[200]))]
print("V1", out["V1_err"], out["V1_order"], flush=True)

# V2, V3, V5 on the base L3 cyclic case; V4 constancy
t0 = time.time()
p = replace(law(base, "L3"), T=10.0)
hm = run_hm(p)
s = summary_hm(hm)
out["V2_V5_L3"] = s
print("V2/V5", s, round(time.time() - t0, 1), "s", flush=True)
E_ = run_E(hm)
out["V3_mass"] = float(np.max(np.abs(E_["mass"] + E_["out"] - E_["mass0"])) / E_["mass0"])
cu = run_E(hm, c_init=np.ones(p.N), c_res=1.0)
out["V4_const"] = float(max(cu["cmax"].max() - 1.0, 1.0 - cu["cmin"].min()))
P_ = run_P(hm)
out["E_vs_P_mvar_rel"] = float(abs(E_["mvar"][-1] - P_["mvar"][-1]) / (P_["mvar"][-1] - P_["mvar"][0]))
out["mvar_growth_P"] = float(P_["mvar"][-1] - P_["mvar"][0])
out["P_mass_rel"] = float(np.max(np.abs(P_["mass"] + P_["out"] - P_["mass"][0])) / P_["mass"][0])
print({k: out[k] for k in ("V3_mass", "V4_const", "E_vs_P_mvar_rel", "mvar_growth_P", "P_mass_rel")}, round(time.time() - t0, 1), "s", flush=True)

# V6 material point, stress control, square on/off (complete unloading), L1 and L2
def point(A, n, gstar, tau, t_on, t_off, ncyc):
    def f(t, y, s):
        g, r = y
        H = 1.0 if np.isinf(gstar) else np.exp(-r / gstar)
        gd = A * s**n * H
        return [gd, gd - (0.0 if np.isinf(tau) else r / tau)]
    y = np.zeros(2)
    for _ in range(ncyc):
        y = solve_ivp(f, (0, t_on), y, args=(1.0,), rtol=1e-12, atol=1e-15, method="LSODA").y[:, -1]
        y = solve_ivp(f, (0, t_off), y, args=(0.0,), rtol=1e-12, atol=1e-15, method="LSODA").y[:, -1]
    return y[0]

v6 = {}
for name, gs in (("L1", np.inf), ("L2", 0.003)):
    cyc = point(0.004, 2, gs, np.inf, 0.5, 0.5, 40)
    con = point(0.004, 2, gs, np.inf, 20.0, 0.0, 1)
    v6[name] = float(abs(cyc - con) / con)
out["V6_rel"] = v6
out["V6_L2_closed_form_rel"] = float(abs(point(0.004, 2, 0.003, np.inf, 20.0, 0.0, 1) - 0.003 * np.log1p(0.004 * 20 / 0.003)) / (0.003 * np.log1p(0.004 * 20 / 0.003)))
print("V6", v6, out["V6_L2_closed_form_rel"], flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "verify.json", "w"), indent=1)
