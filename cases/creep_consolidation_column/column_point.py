"""Material-point tests T7 of the creep-consolidation column."""
from __future__ import annotations
import json, sys
import numpy as np
from scipy.integrate import solve_ivp
from column_core import Par, law, corners

out = {}
A, n, gs = 0.004, 2.0, 0.003

# T7a: stress control, square on/off with complete unloading; equal load time 20
def point(gstar, tau, t_on, t_off, ncyc):
    def f(t, y, s):
        H = 1.0 if np.isinf(gstar) else np.exp(-y[1] / gstar)
        gd = A * s**n * H
        return [gd, gd - (0.0 if np.isinf(tau) else y[1] / tau)]
    y = np.zeros(2)
    inc = []
    for _ in range(ncyc):
        g0 = y[0]
        y = solve_ivp(f, (0, t_on), y, args=(1.0,), rtol=1e-11, atol=1e-14, method="LSODA").y[:, -1]
        if t_off > 0:
            y = solve_ivp(f, (0, t_off), y, args=(0.0,), rtol=1e-11, atol=1e-14, method="LSODA").y[:, -1]
        inc.append(y[0] - g0)
    return y[0], inc

rows = []
for tau in (0.05, 0.158, 0.5, 1.58, 5.0, 15.8, 50.0, 500.0, np.inf):
    cyc, inc = point(gs, tau, 0.5, 0.5, 40)
    con, _ = point(gs, tau, 20.0, 0.0, 1)
    rows.append(dict(tau_R=(tau if np.isfinite(tau) else "inf"), Pi_R=(0.5 / tau if np.isfinite(tau) else 0.0),
                     g_cyc=cyc, g_con=con, ratio=cyc / con, inc_first=inc[0], inc_last=inc[-1]))
out["T7a_recovery"] = rows
rows = []
for tcyc in (0.1, 0.3, 1.0, 3.0, 10.0):  # fixed tau_R = 5, duty 0.5, load time 20
    cyc, inc = point(gs, 5.0, 0.5 * tcyc, 0.5 * tcyc, int(round(40 / tcyc)))
    con, _ = point(gs, 5.0, 20.0, 0.0, 1)
    rows.append(dict(t_cyc=tcyc, ratio=cyc / con, inc_last_per_time=inc[-1] / tcyc))
out["T7a_period"] = rows

# T7b: drained oedometric point (p = 0) under trapezoidal cycles
def oedo(lawname, tau_R=5.0, ncyc=40):
    p = law(Par(), lawname, tau_R)
    tc, sc = corners(p)
    M, K, G = p.M, p.K, p.G
    def f(t, y):
        e, th, r = y
        sv = np.interp(t, tc, sc)
        eps = (sv + K * th + 2 * G * e) / M
        q = 2 * G * eps - 3 * G * e
        pe = K * (eps - th)
        H = 1.0 if np.isinf(p.gstar) else np.exp(-r / p.gstar)
        gd = p.A * (max(abs(q) + p.beta * pe, 0.0) / p.s_hi) ** p.n * H
        return [gd * q / np.sqrt(q * q + 1e-18), p.beta * gd, gd - (0.0 if np.isinf(p.tau_R) else r / p.tau_R)]
    y = np.zeros(3)
    rec = []
    for k in range(ncyc):
        seg = tc[4 * k : 4 * k + 5]
        y_pk = None
        for a, b in zip(seg[:-1], seg[1:]):
            y = solve_ivp(f, (a, b), y, rtol=1e-10, atol=1e-14, method="LSODA").y[:, -1]
            if abs(b - seg[2]) < 1e-12:
                y_pk = y.copy()
        eps_end = (p.s_lo + K * y[1] + 2 * G * y[0]) / M
        rec.append(dict(e_peak=y_pk[0], e_end=y[0], th_peak=y_pk[1], th_end=y[1], r_end=y[2],
                        q_end=2 * G * eps_end - 3 * G * y[0]))
    return rec

for L in ("L1", "L2", "L3", "L3i"):
    rec = oedo(L)
    out[f"T7b_{L}"] = dict(
        first=rec[0], last=rec[-1],
        reverse_e_last=rec[-1]["e_peak"] - rec[-1]["e_end"],   # deviatoric creep undone during the low-load part
        dth_cycle_last=rec[-1]["th_end"] - rec[-2]["th_end"],
        de_cycle_last=rec[-1]["e_end"] - rec[-2]["e_end"],
    )
json.dump(out, open(sys.argv[1], "w"), indent=1)
for r in out["T7a_recovery"]:
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
for r in out["T7a_period"]:
    print(r)
for L in ("L1", "L2", "L3", "L3i"):
    d = out[f"T7b_{L}"]
    print(L, {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in d.items() if k not in ("first",)})
