"""Observable memory, part 2: coupled 1D creep-consolidation column.

Standalone (NumPy/SciPy). Uniaxial-strain column of height L = 1 (z = 0 impermeable base,
z = 1 drained top, p = 0), total vertical load sigma_v(t), compression positive.
Isochoric deviatoric creep with axial creep strain e and hardening variable r:

    eps_v = (sigma_v - alpha p + 2 G e)/M                    (vertical = volumetric strain)
    q     = (2G/M)(sigma_v - alpha p) - (3KG/M) e            (deviator sigma'_v - sigma'_h)
    de/dt = a sign(q)|q|^n exp(-r/g),  dr/dt = |de/dt| - r/tau
    (S + alpha^2/M) dp/dt = kappa p_zz + (alpha/M) dsigma_v/dt + (2 G alpha/M) de/dt

Observations: top displacement u(t) = int eps_v dz and, optionally, base pore pressure p(0,t).
Method of lines (cell-centred finite volumes, Radau). A semi-analytic modal solution of the
linear case (n = 1, no hardening) is the independent reference.
Usage: python3 observable_column.py OUT_DIR [part ...]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import least_squares

BASE = {"M": 1.0, "K": 0.6, "alpha": 0.8, "S": 0.5, "kappa": 1.0,
        "a": 20.0, "n": 3.0, "g": 0.2, "tau": 2.0, "rho0": 0.5}
NAMES = ["ln alpha", "ln S", "ln kappa", "ln a", "ln n", "ln g", "ln tau", "rho0"]
KEYS = ["alpha", "S", "kappa", "a", "n", "g", "tau", "rho0"]
T_END = 6.0
HIST = {
    "constant": [(6.0, 1.0, 1.0)],
    "ramp": [(6.0, 0.3, 1.0)],
    "steps": [(2.0, 0.6, 0.6), (4.0, 0.8, 0.8), (6.0, 1.0, 1.0)],
    "unload": [(2.0, 1.0, 1.0), (4.0, 0.5, 0.5), (6.0, 1.0, 1.0)],
    "dwell": [(2.0, 1.0, 1.0), (4.0, 0.1, 0.1), (6.0, 1.0, 1.0)],
}
N_OBS = 120
REL_NOISE = 0.005


def derived(par):
    G = 0.75 * (par["M"] - par["K"])
    return G, par["S"] + par["alpha"] ** 2 / par["M"], 2 * G / par["M"], 3 * par["K"] * G / par["M"]


def column(par, hist, t_obs, N=40, e0=None, rtol=1e-10, linear=False):
    """u(t_obs), p_base(t_obs) [cell 0, extrapolated to the base], final state."""
    G, Se, c1, cs = derived(par)
    M, al, kap = par["M"], par["alpha"], par["kappa"]
    a, n, g, tau = par["a"], par["n"], par["g"], par["tau"]
    itau = 0.0 if np.isinf(tau) else 1.0 / tau
    dz = 1.0 / N
    p = np.zeros(N)
    e = np.zeros(N) if e0 is None else np.array(e0, float)
    r = np.full(N, par["rho0"] * g)
    y0 = np.concatenate([p, e, r])
    u_out, p_out = np.zeros(len(t_obs)), np.zeros(len(t_obs))
    t0, s_prev = 0.0, 0.0
    for (t1, s0, s1) in hist:
        y0[:N] += (al / M) * (s0 - s_prev) / Se            # undrained jump
        sdot = (s1 - s0) / (t1 - t0)

        def sig(t, t0=t0, s0=s0, sdot=sdot):
            return s0 + sdot * (t - t0)

        def rhs(t, y, sdot=sdot):
            p, e, r = y[:N], y[N:2 * N], y[2 * N:]
            q = c1 * (sig(t) - al * p) - cs * e
            if linear:
                ed = a * q
            else:
                ed = a * np.sign(q) * np.abs(q) ** n * np.exp(-r / g)
            flux = np.empty(N + 1)
            flux[0] = 0.0
            flux[1:N] = kap * (p[1:] - p[:-1]) / dz
            flux[N] = kap * (0.0 - p[-1]) / (0.5 * dz)
            pd = ((flux[1:] - flux[:-1]) / dz + (al / M) * sdot + 2 * G * al / M * ed) / Se
            return np.concatenate([pd, ed, np.abs(ed) - r * itau])

        m = (t_obs > t0 + 1e-13) & (t_obs <= t1 + 1e-13)
        te = np.minimum(t_obs[m], t1)
        extra = len(te) == 0 or te[-1] < t1 - 1e-12
        te = np.append(te, t1) if extra else te
        if not extra:
            te[-1] = t1
        sol = solve_ivp(rhs, (t0, t1), y0, method="Radau", rtol=rtol, atol=1e-13, t_eval=te)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        k = len(te) - 1 if extra else len(te)
        if m.any():
            Y = sol.y[:, :k]
            sv = sig(te[:k])
            u_out[m] = ((sv[None, :] - al * Y[:N] + 2 * G * Y[N:2 * N]) / M).mean(axis=0)
            p_out[m] = 1.125 * Y[0] - 0.125 * Y[1]            # second-order extrapolation to z = 0
        y0 = sol.y[:, -1].copy()
        t0, s_prev = t1, s1
    return u_out, p_out, y0


# ---------------------------------------------------------------- linear modal reference
def modal_linear(par, t_obs, nmodes=3000, sigma=1.0, L=1.0):
    """Step load sigma at t = 0+, linear creep de/dt = a q, no hardening. Exact in time.
    Homogeneous part e_h(t) (uniform), fluctuation w_k and pressure p_k per mode cos(lam_k z)."""
    G, Se, c1, cs = derived(par)
    M, al, kap, a = par["M"], par["alpha"], par["kappa"], par["a"]
    nu = a * cs
    beta = 2 * G * al / M
    k = np.arange(1, nmodes + 1)
    lam = (2 * k - 1) * np.pi / (2 * L)
    ck = 2 * np.sin(lam * L) / (lam * L)             # 1 = sum ck cos(lam z)
    sk = np.sin(lam * L) / (lam * L)                 # mean of cos(lam z)
    p0 = (al / M) * sigma / Se
    u = np.zeros(len(t_obs)); pb = np.zeros(len(t_obs))
    eh = (a * c1 * sigma / nu) * (1 - np.exp(-nu * t_obs)) if nu > 0 else np.zeros(len(t_obs))
    # per mode: y = (p_k, w_k, h) with h = a c1 sigma exp(-nu t) c_k
    for j in range(nmodes):
        A = np.array([[-(kap * lam[j] ** 2 + beta * a * c1 * al) / Se, -beta * nu / Se, beta / Se],
                      [-a * c1 * al, -nu, 0.0],
                      [0.0, 0.0, -nu]])
        y0 = np.array([p0 * ck[j], 0.0, a * c1 * sigma * ck[j]])
        w, V = np.linalg.eig(A)
        coef = np.linalg.solve(V, y0)
        Y = (V[:, :, None] * (coef[:, None] * np.exp(np.outer(w, t_obs)))[None, :, :]).sum(axis=1).real
        u += (-al * Y[0] + 2 * G * Y[1]) * sk[j] / M
        pb += Y[0]
    u = u + (sigma + 2 * G * eh) / M
    return u * L, pb


def transfer_u(par, s, L=1.0):
    """Laplace-domain displacement per unit step-transform load (correspondence principle)."""
    G, Se, c1, cs = derived(par)
    M, K, al, S, kap, a = par["M"], par["K"], par["alpha"], par["S"], par["kappa"], par["a"]
    nu = a * cs
    Ms = M * (s + nu) / (s + nu * M / K)
    B = al ** 2 / (S * Ms + al ** 2)
    w = np.sqrt(s * (S + al ** 2 / Ms) / kap) * L
    return (L / Ms) * (1 - B * (1 - np.tanh(w) / w))


# ---------------------------------------------------------------- helpers
def t_grid():
    return np.linspace(T_END / N_OBS, T_END, N_OBS)


def noise_levels(par=BASE):
    t = t_grid()
    u, pb, _ = column(par, HIST["constant"], t)
    G, Se, c1, cs = derived(par)
    return REL_NOISE * u[-1], REL_NOISE * (par["alpha"] / par["M"]) / Se


def jac(par, hist, t, N=40, h=1e-4):
    Ju, Jp = [], []
    for kname in KEYS:
        pp, pm = dict(par), dict(par)
        if kname == "rho0":
            pp[kname] += h; pm[kname] -= h
        else:
            pp[kname] *= np.exp(h); pm[kname] *= np.exp(-h)
        up, ppb, _ = column(pp, hist, t, N)
        um, pmb, _ = column(pm, hist, t, N)
        Ju.append((up - um) / (2 * h)); Jp.append((ppb - pmb) / (2 * h))
    return np.array(Ju).T, np.array(Jp).T


def svd_report(J, names):
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    return {"sv": s.tolist(), "rank_num": int((s > 1e-5 * s[0]).sum()),
            "rank_100pct": int((s >= 1.0).sum()), "rank_10pct": int((s >= 10.0).sum()),
            "weakest_dir": dict(zip(names, np.round(Vt[-1], 3).tolist())),
            "second_weakest_dir": dict(zip(names, np.round(Vt[-2], 3).tolist()))}


# ---------------------------------------------------------------- parts
def part_reference():
    """Independent references: FV against the modal solution (linear), and grid convergence."""
    par = dict(BASE, a=1.0 / (0.54 * 1.14))            # R = nu t_c = 1
    t = np.array([0.01, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0])
    um, pm = modal_linear(par, t)
    out = {"linear": {}, "nonlinear": {}}
    for N in (20, 40, 80, 160):
        u, pb, _ = column(par, HIST["constant"], t, N, linear=True)
        out["linear"][N] = {"u_max_rel": float(np.abs(u / um - 1).max()),
                            "p_max_abs_over_p0": float(np.abs(pb - pm).max() / pm[0])}
    # Laplace check of the modal solution: int_0^inf u(t) e^{-st} dt = U(s)/s at s = 1 (trapezoid on a fine grid)
    tt = np.concatenate([[0.0], np.geomspace(1e-6, 60.0, 4000)])
    ut, _ = modal_linear(par, tt[1:], nmodes=1500)
    Se = derived(par)[1]
    u0 = (1.0 - par["alpha"] * (par["alpha"] / par["M"]) / Se) / par["M"]
    ut = np.concatenate([[u0], ut])
    f = ut * np.exp(-tt)
    lap = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(tt)))
    out["laplace_check"] = {"numeric": lap, "transfer": float(transfer_u(par, 1.0) / 1.0),
                            "note": "tail beyond t = 60 neglected (e^-60)"}
    ref = None
    for N in (20, 40, 80, 160):
        u, pb, _ = column(BASE, HIST["steps"], t, N)
        out["nonlinear"][N] = {"u": u.tolist(), "p": pb.tolist()}
    uf = np.array(out["nonlinear"][160]["u"]); pf = np.array(out["nonlinear"][160]["p"])
    for N in (20, 40, 80):
        out["nonlinear"][N] = {"u_max_rel_vs_160": float(np.abs(np.array(out["nonlinear"][N]["u"]) / uf - 1).max()),
                               "p_max_abs_vs_160": float(np.abs(np.array(out["nonlinear"][N]["p"]) - pf).max())}
    out["nonlinear"].pop(160)
    return out


def part_symmetry():
    """Exact scaling class (alpha, S, kappa) -> (sqrt(c) alpha, c S, c kappa): u invariant, p scaled."""
    t = t_grid()
    out = {}
    for hname in ("constant", "unload"):
        u1, p1, _ = column(BASE, HIST[hname], t)
        c = 2.0
        par2 = dict(BASE, alpha=BASE["alpha"] * np.sqrt(c), S=BASE["S"] * c, kappa=BASE["kappa"] * c)
        u2, p2, _ = column(par2, HIST[hname], t)
        out[hname] = {"u_max_rel_diff": float(np.abs(u2 / u1 - 1).max()),
                      "p_ratio_min_max": [float((p2 / p1).min()), float((p2 / p1).max())],
                      "expected_p_ratio": float(1 / np.sqrt(c))}
    return out


def part_rank():
    t = t_grid()
    su, sp = noise_levels()
    out = {"noise_u": su, "noise_p": sp}
    vsym = np.array([0.5, 1.0, 1.0, 0, 0, 0, 0, 0])
    for tau in (2.0, np.inf):
        par = dict(BASE, tau=tau)
        keep = list(range(8)) if not np.isinf(tau) else [0, 1, 2, 3, 4, 5, 7]
        names = [NAMES[i] for i in keep]
        for hname, hist in HIST.items():
            Ju, Jp = jac(par, hist, t)
            Ju, Jp = Ju[:, keep] / su, Jp[:, keep] / sp
            v = vsym[keep]
            rep = {"u": svd_report(Ju, names), "u+p": svd_report(np.vstack([Ju, Jp]), names),
                   "sym_residual_u": float(np.linalg.norm(Ju @ v) / np.linalg.norm(Ju)),
                   "sym_norm_p": float(np.linalg.norm(Jp @ v))}
            if np.isinf(tau):
                v2 = np.zeros(len(keep)); v2[names.index("ln a")] = 1.0; v2[names.index("rho0")] = 1.0
                J2 = np.vstack([Ju, Jp])
                rep["sym_a_rho0_residual_u+p"] = float(np.linalg.norm(J2 @ v2) / np.linalg.norm(J2))
            out[f"tau={tau}|{hname}"] = rep
            print(hname, tau, flush=True)
    return out


def part_regime():
    """Linear law: scaled singular values against R = nu t_c, modal solution, step load.
    Parameters (ln alpha, ln S, ln kappa, ln a); K, M known. Noise 0.5 % of final u, 0.5 % of p0."""
    out = {}
    keys = ["alpha", "S", "kappa", "a"]
    for R in np.geomspace(1e-2, 1e2, 9):
        par = dict(BASE, a=R / (0.54 * 1.14))
        tc, tcr = 1.14, 1.14 / R
        t = np.geomspace(1e-3 * min(tc, tcr), 8 * max(tc, tcr), N_OBS)
        u, pb = modal_linear(par, t, nmodes=400)
        su, sp = REL_NOISE * u[-1], REL_NOISE * pb[0]
        Ju, Jp = [], []
        h = 1e-5
        for kname in keys:
            pp, pm = dict(par), dict(par)
            pp[kname] *= np.exp(h); pm[kname] *= np.exp(-h)
            a1, b1 = modal_linear(pp, t, nmodes=400); a2, b2 = modal_linear(pm, t, nmodes=400)
            Ju.append((a1 - a2) / (2 * h)); Jp.append((b1 - b2) / (2 * h))
        Ju, Jp = np.array(Ju).T / su, np.array(Jp).T / sp
        s_u = np.linalg.svd(Ju, compute_uv=False)
        Uu, s_up, Vt = np.linalg.svd(np.vstack([Ju, Jp]), full_matrices=False)
        # s.d. of ln a (creep) and ln(kappa/S) (diffusivity) with the (alpha,S,kappa) class removed
        # reduced coordinates for u-only: (ln alpha^2/S, ln kappa/S, ln a)
        T = np.array([[2.0, 0.0, 0.0], [-1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).T  # d(invariants)/d(ln par)
        Tp = np.linalg.pinv(T)                    # ln par = Tp @ invariants (any representative)
        Jr = Ju @ Tp
        cov = np.linalg.inv(Jr.T @ Jr)
        cov_up = np.linalg.inv(np.vstack([Ju, Jp]).T @ np.vstack([Ju, Jp]))
        out[f"{R:.3g}"] = {"sv_u": s_u.tolist(), "sv_u+p": s_up.tolist(),
                           "sd_ln_a_u": float(np.sqrt(cov[2, 2])), "sd_ln_diffusivity_u": float(np.sqrt(cov[1, 1])),
                           "corr_a_diffusivity_u": float(cov[1, 2] / np.sqrt(cov[1, 1] * cov[2, 2])),
                           "sd_ln_a_u+p": float(np.sqrt(cov_up[3, 3])),
                           "sd_ln_alpha_u+p": float(np.sqrt(cov_up[0, 0]))}
    return out


def part_class():
    """Model-class confound with displacement-only data on one drainage length (step load)."""
    out = {}
    par_pe = dict(BASE, a=0.0)
    t = np.geomspace(2e-3, 8.0, N_OBS)
    u_pe, pb_pe = modal_linear(par_pe, t, nmodes=1500)
    su = REL_NOISE * u_pe[-1]
    rng = np.random.default_rng(1)

    def prony(x, tt, nk):
        u0, b, lt = x[0], x[1:1 + nk], x[1 + nk:]
        return u0 + sum(b[i] * (1 - np.exp(-tt / np.exp(lt[i]))) for i in range(nk))

    fits = {}
    for nk in (1, 2, 3, 4):
        best = None
        for trial in range(30):
            x0 = np.concatenate([[u_pe[0]], np.full(nk, (u_pe[-1] - u_pe[0]) / nk),
                                 np.sort(rng.uniform(np.log(1e-2), np.log(3.0), nk))])
            r = least_squares(lambda x: (prony(x, t, nk) - u_pe) / su, x0, x_scale="jac", max_nfev=2000)
            if best is None or r.cost < best.cost:
                best = r
        rms = float(np.sqrt(2 * best.cost / len(t)))
        fits[nk] = {"rms_over_noise": rms, "times": np.exp(best.x[1 + nk:]).tolist()}
        if nk == 3:
            x3 = best.x
    out["poroelastic_truth_fitted_by_diffusion_free_Kelvin_chain"] = fits
    # discriminator: drainage length doubled (poroelastic times x4, same strains): compare per unit length
    u_pe2, _ = modal_linear(par_pe, t, nmodes=1500, L=2.0)
    out["size_test_rms_over_noise"] = float(np.sqrt(np.mean(((prony(x3, t, 3) - u_pe2 / 2.0) / su) ** 2)))
    # converse: creep-only truth (alpha -> 0: no coupling), hardening, fitted by a Terzaghi curve
    par_c = dict(BASE, alpha=1e-8)
    tt = np.linspace(T_END / N_OBS, T_END, N_OBS)
    u_c, _, _ = column(par_c, HIST["constant"], tt, N=4)
    su_c = REL_NOISE * u_c[-1]
    kk = np.arange(1, 400); lam2 = ((2 * kk - 1) * np.pi / 2) ** 2

    def terz(x, tq):
        return x[0] + x[1] * (1 - (2.0 / lam2[None, :] * np.exp(-lam2[None, :] * tq[:, None] / np.exp(x[2]))).sum(axis=1))

    best = None
    for l0 in np.linspace(-3, 3, 13):
        r = least_squares(lambda x: (terz(x, tt) - u_c) / su_c, [u_c[0], u_c[-1] - u_c[0], l0], x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    out["creep_truth_fitted_by_Terzaghi"] = {"rms_over_noise": float(np.sqrt(2 * best.cost / len(tt))),
                                             "t_c_fit": float(np.exp(best.x[2]))}
    # amplitude test: double the load; a linear (Terzaghi) model predicts 2x the fitted curve
    u_c2, _, _ = column(par_c, [(6.0, 2.0, 2.0)], tt, N=4)
    out["amplitude_test_rms_over_noise"] = float(np.sqrt(np.mean(((2 * terz(best.x, tt) - u_c2) / su_c) ** 2)))
    return out


def part_pressure():
    """Base pore pressure under a constant load: poroelastic (monotone) against creeping columns."""
    t = np.geomspace(1e-4, 6.0, 400)
    out = {}
    G, Se, c1, cs = derived(BASE)
    p0 = (BASE["alpha"] / BASE["M"]) / Se
    cases = {"poroelastic": dict(BASE, a=0.0), "base_nonlinear": BASE,
             "no_recovery": dict(BASE, tau=np.inf), "hardened_rho0=3": dict(BASE, rho0=3.0)}
    for name, par in cases.items():
        u, pb, _ = column(par, HIST["constant"], t, N=80)
        q0 = c1 * (1.0 - par["alpha"] * p0)
        ed0 = par["a"] * q0 ** par["n"] * np.exp(-par["rho0"])
        out[name] = {"p_base_max_over_p0": float(pb.max() / p0), "t_peak": float(t[pb.argmax()]),
                     "monotone_nonincreasing": bool(np.all(np.diff(pb) <= 1e-9)),
                     "predicted_initial_slope": float(2 * G * par["alpha"] / par["M"] * ed0 / Se),
                     "measured_initial_slope": float((pb[5] - pb[0]) / (t[5] - t[0]))}
    return out


def part_fading():
    """Sensitivity of u(t) and p_base(t) to the initial internal state fields (constant load)."""
    t = np.array([0.02, 0.1, 0.5, 1.0, 2.0, 4.0, 6.0])
    N = 40
    z = (np.arange(N) + 0.5) / N
    out = {}
    d = 1e-4
    for tau in (2.0, np.inf):
        par = dict(BASE, tau=tau)
        u0, p0, y0 = column(par, HIST["constant"], t, N)
        # uniform shift of rho0
        u1, p1, y1 = column(dict(par, rho0=par["rho0"] + d), HIST["constant"], t, N)
        rows = {"rho0_uniform": {"du": ((u1 - u0) / d).tolist(), "dp": ((p1 - p0) / d).tolist(),
                                 "dr_final_mean": float((y1[2 * N:] - y0[2 * N:]).mean() / (d * par["g"]))}}
        # pre-existing creep strain fields
        for name, e0 in (("e0_uniform", np.full(N, d)), ("e0_mode", d * np.cos(np.pi * z))):
            u2, p2, y2 = column(par, HIST["constant"], t, N, e0=e0)
            rows[name] = {"du": ((u2 - u0) / d).tolist(), "dp": ((p2 - p0) / d).tolist(),
                          "de_final_max": float(np.abs(y2[N:2 * N] - y0[N:2 * N]).max() / d)}
        out[f"tau={tau}"] = rows
    out["t"] = t.tolist()
    return out


def part_fit(seed=3, nstart=6, N=24):
    """Synthetic twin, history 'steps', all 8 parameters free: u only against u + p."""
    rng = np.random.default_rng(seed)
    t = t_grid()
    su, sp = noise_levels()
    u, pb, _ = column(BASE, HIST["steps"], t, N, rtol=1e-8)
    du = u + su * rng.standard_normal(len(t)); dp = pb + sp * rng.standard_normal(len(t))
    x_true = np.array([np.log(BASE[k]) if k != "rho0" else BASE[k] for k in KEYS])
    lo = x_true - np.array([1.2, 1.5, 1.5, 3, 0.7, 1.5, 2.5, 0.5]); hi = x_true + np.array([0.2, 1.5, 1.5, 3, 0.7, 1.5, 2.5, 2.5])

    def model(x):
        par = dict(BASE)
        for k, v in zip(KEYS, x):
            par[k] = v if k == "rho0" else float(np.exp(v))
        return column(par, HIST["steps"], t, N, rtol=1e-8)[:2]

    def res(x, use_p):
        try:
            uu, pp = model(x)
        except Exception:
            return np.full(len(t) * (2 if use_p else 1), 1e3)
        return np.concatenate([(uu - du) / su, (pp - dp) / sp]) if use_p else (uu - du) / su

    out = {}
    starts = [np.clip(x_true + rng.uniform(-0.6, 0.6, 8), lo, hi) for _ in range(nstart)]
    for use_p in (False, True):
        rows = []
        for x0 in starts:
            t0 = time.time()
            r = least_squares(res, x0, args=(use_p,), bounds=(lo, hi), x_scale="jac", diff_step=1e-5,
                              xtol=1e-10, ftol=1e-10, max_nfev=40)
            rows.append({"x": r.x.tolist(), "chi2": float(2 * r.cost), "nfev": int(r.nfev), "s": time.time() - t0})
            print("fit", use_p, rows[-1]["chi2"], rows[-1]["nfev"], round(rows[-1]["s"]), flush=True)
        X = np.array([q["x"] for q in rows]); chi = np.array([q["chi2"] for q in rows])
        ok = chi < chi.min() + 10.0
        inv = np.column_stack([2 * X[:, 0] - X[:, 1], X[:, 2] - X[:, 1]])
        out["u+p" if use_p else "u"] = {
            "chi2": chi.tolist(), "n_data": len(t) * (2 if use_p else 1), "n_ok": int(ok.sum()),
            "range_ok": {NAMES[i]: [float(X[ok, i].min() - x_true[i]), float(X[ok, i].max() - x_true[i])] for i in range(8)},
            "range_ok_invariants": {"ln alpha^2/S": [float(inv[ok, 0].min() - (2 * x_true[0] - x_true[1])),
                                                     float(inv[ok, 0].max() - (2 * x_true[0] - x_true[1]))],
                                    "ln kappa/S": [float(inv[ok, 1].min() - (x_true[2] - x_true[1])),
                                                   float(inv[ok, 1].max() - (x_true[2] - x_true[1]))]}}
    return out


PARTS = {"reference": part_reference, "symmetry": part_symmetry, "rank": part_rank, "regime": part_regime,
         "class": part_class, "pressure": part_pressure, "fading": part_fading, "fit": part_fit}

if __name__ == "__main__":
    out_dir = sys.argv[1]
    for name in (sys.argv[2:] or list(PARTS)):
        t0 = time.time()
        res = PARTS[name]()
        json.dump(res, open(f"{out_dir}/obs_column_{name}.json", "w"), indent=1)
        print(name, "done", round(time.time() - t0, 1), "s", flush=True)
