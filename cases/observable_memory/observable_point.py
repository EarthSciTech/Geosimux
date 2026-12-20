"""Observable memory, part 1: material point.

Standalone (NumPy/SciPy). Law (uniaxial/deviatoric scalar form, exponential strain hardening
with linear static recovery; the L2b-E form plus recovery):

    dgamma/dt = A sigma^n exp(-r/g),   dr/dt = dgamma/dt - r/tau,   gamma(0)=0, r(0)=rho0*g

Observation: creep strain gamma(t_j) + N(0, s_eps^2), optionally with an unknown offset b.
Sensitivities come from the exact variational equations (no finite differences).
Usage: python3 observable_point.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

S_EPS = 1.0e-3          # absolute strain noise (about 0.7 % of the final strain of the base case)
N_OBS = 60
BASE = {"A": 1.0, "n": 4.0, "g": 0.05, "rho0": 0.5}
PROGRAMMES = {          # (t_end, sigma_start, sigma_end) segments over total time 1
    "constant": [(1.0, 1.2, 1.2)],
    "ramp": [(1.0, 0.8, 1.3)],
    "steps": [(1 / 3, 0.9, 0.9), (2 / 3, 1.1, 1.1), (1.0, 1.3, 1.3)],
    "unload": [(1 / 3, 1.2, 1.2), (2 / 3, 0.7, 0.7), (1.0, 1.2, 1.2)],
    "dwell": [(1 / 3, 1.2, 1.2), (2 / 3, 0.05, 0.05), (1.0, 1.2, 1.2)],
}


def simulate(par: dict, tau: float, prog: list, t_obs: np.ndarray, sens: bool = True, scale: float = 1.0):
    """gamma(t_obs) and d gamma / d(lnA, ln n, ln g, ln tau, rho0). tau = inf: no recovery."""
    A, n, g, rho0 = par["A"], par["n"], par["g"], par["rho0"]
    npar = 5
    y0 = np.zeros(2 + 2 * npar)
    y0[1] = rho0 * g
    y0[2 + npar + 2] = rho0 * g      # dr0/dln g
    y0[2 + npar + 4] = g             # dr0/drho0
    itau = 0.0 if np.isinf(tau) else 1.0 / tau
    out = np.zeros((len(t_obs), 1 + npar))
    t0 = 0.0
    for (t1, s0, s1) in prog:
        t0s, t1s = t0 * scale, t1 * scale

        def sig(t, a=t0s, b=t1s, s0=s0, s1=s1):
            return s0 + (s1 - s0) * (t - a) / (b - a)

        def rhs(t, y):
            s = sig(t)
            f = A * s**n * np.exp(-y[1] / g)
            d = np.zeros_like(y)
            d[0] = f
            d[1] = f - y[1] * itau
            if sens:
                sg, sr = y[2:2 + npar], y[2 + npar:]
                dfdp = np.array([f, f * n * np.log(s), f * y[1] / g, 0.0, 0.0])
                dfdr = -f / g
                dg = dfdp + dfdr * sr
                d[2:2 + npar] = dg
                dr = dg - sr * itau
                dr[3] += y[1] * itau
                d[2 + npar:] = dr
            return d

        m = (t_obs > t0s + 1e-14) & (t_obs <= t1s + 1e-14)
        te = np.minimum(t_obs[m], t1s)
        if len(te) == 0 or te[-1] < t1s - 1e-13:
            te = np.append(te, t1s)
            extra = True
        else:
            te[-1] = t1s
            extra = False
        sol = solve_ivp(rhs, (t0s, t1s), y0, method="DOP853", rtol=1e-11, atol=1e-15, t_eval=te)
        k = len(te) - 1 if extra else len(te)
        if m.any():
            out[m, 0] = sol.y[0, :k]
            out[m, 1:] = sol.y[2:2 + npar, :k].T
        y0 = sol.y[:, -1]
        t0 = t1
    return out[:, 0], out[:, 1:], y0


def svd_report(J: np.ndarray, names: list) -> dict:
    """J already whitened (divided by the noise s.d.). Posterior s.d. of a unit combination = 1/s."""
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    return {"names": names, "sv": s.tolist(),
            "rank_exact": int((s > 1e-8 * s[0]).sum()),
            "rank_100pct": int((s >= 1.0).sum()), "rank_10pct": int((s >= 10.0).sum()),
            "weakest_dir": dict(zip(names, np.round(Vt[-1], 4).tolist()))}


def rank_tables() -> dict:
    t_obs = np.linspace(1 / N_OBS, 1.0, N_OBS)
    res = {}
    for tau in (np.inf, 10.0, 1.0, 0.1):
        for pname, prog in PROGRAMMES.items():
            _, S, _ = simulate(BASE, tau, prog, t_obs)
            cols = [0, 1, 2, 4] if np.isinf(tau) else [0, 1, 2, 3, 4]
            names = [["lnA", "ln n", "ln g", "ln tau", "rho0"][c] for c in cols]
            J = S[:, cols] / S_EPS
            rep = svd_report(J, names)
            # predicted exact symmetry without recovery: (lnA, rho0) -> (lnA + c, rho0 + c)
            if np.isinf(tau):
                v = np.zeros(len(cols)); v[0] = 1.0; v[-1] = 1.0
                rep["sym_A_rho0_residual"] = float(np.linalg.norm(J @ v) / np.linalg.norm(J))
            else:
                v = np.zeros(len(cols)); v[0] = 1.0; v[-1] = 1.0
                rep["broken_sym_norm"] = float(np.linalg.norm(J @ v) / np.sqrt(2.0))
            # with an unknown strain offset b as nuisance
            Jb = np.column_stack([J, np.ones(len(t_obs)) / S_EPS])
            rep["with_offset"] = svd_report(Jb, names + ["b"])
            res[f"tau={tau}|{pname}"] = rep
    return res


def near_symmetry_scaling() -> dict:
    """||J v_sym|| against T/tau for the broken (A, rho0) symmetry; programme 'steps'."""
    t_obs = np.linspace(1 / N_OBS, 1.0, N_OBS)
    out = {}
    for tau in (1e4, 1e3, 1e2, 1e1, 1.0):
        _, S, _ = simulate(BASE, tau, PROGRAMMES["steps"], t_obs)
        J = S[:, [0, 1, 2, 3, 4]] / S_EPS
        v = np.array([1.0, 0, 0, 0, 1.0])
        out[str(tau)] = {"norm_Jv": float(np.linalg.norm(J @ v)), "sv_min": float(np.linalg.svd(J, compute_uv=False)[-1])}
    return out


def fading() -> dict:
    """T3 at the material point: d r/d r0, d(rate)/d r0 and d gamma/d r0 against the closed forms."""
    out = {}
    for tau in (np.inf, 1.0):
        rows = []
        for T in (0.25, 1.0, 4.0, 16.0, 64.0):
            t_obs = np.array([T])
            prog = [(1.0, 1.2, 1.2)]
            g_, S, y = simulate(BASE, tau, prog, t_obs, scale=T)
            # y = final augmented state; indices: gamma, r, sg(5), sr(5)
            dr_drho0 = y[2 + 5 + 4]
            dgam_drho0 = y[2 + 4]
            # closed form of the decay exponent: int (v/g + 1/tau) dt = (r - r0 + int r/tau)/g + T/tau
            f = BASE["A"] * 1.2 ** BASE["n"] * np.exp(-y[1] / BASE["g"])
            rows.append({"T": T, "gamma": float(y[0]), "rate": float(f),
                         "dr/dr0": float(dr_drho0 / BASE["g"]), "dgamma/dr0": float(dgam_drho0 / BASE["g"])})
        out[f"tau={tau}"] = rows
    # closed form without recovery, constant stress: dgamma/dr0 = -(Bt/g)/(1+Bt/g), dr/dr0 = 1/(1+Bt/g)
    B = BASE["A"] * 1.2 ** BASE["n"] * np.exp(-BASE["rho0"])
    out["closed_form_tau_inf"] = [{"T": T, "dr/dr0": 1 / (1 + B * T / BASE["g"]),
                                   "dgamma/dr0": -(B * T / BASE["g"]) / (1 + B * T / BASE["g"])}
                                  for T in (0.25, 1.0, 4.0, 16.0, 64.0)]
    return out


def info_bound() -> dict:
    """Cramer-Rao s.d. of rho0 against observation length T (fixed sampling density 60 per unit
    time, noise S_EPS), with recovery (tau = 1), constant stress:
    (i) all other parameters known; (ii) known but with an unknown offset b; (iii) all unknown."""
    out = {}
    for tau in (1.0, 0.25):
        rows = []
        for T in (0.5, 1, 2, 4, 8, 16, 32):
            t_obs = np.linspace(1 / N_OBS, T, int(N_OBS * T))
            _, S, _ = simulate(BASE, tau, [(1.0, 1.2, 1.2)], t_obs, scale=T)
            J = S / S_EPS
            one = np.ones(len(t_obs)) / S_EPS
            sd_known = 1.0 / np.linalg.norm(J[:, 4])
            Jb = np.column_stack([J[:, 4], one])
            sd_off = float(np.sqrt(np.linalg.inv(Jb.T @ Jb)[0, 0]))
            # constant stress: (lnA, ln n) are collinear, keep lnA only
            Ja = np.column_stack([J[:, [0, 2, 3, 4]], one])
            cov = np.linalg.pinv(Ja.T @ Ja)
            rows.append({"T": T, "sd_known": float(sd_known), "sd_known_offset": sd_off,
                         "sd_all_unknown_offset": float(np.sqrt(cov[3, 3]))})
        out[f"tau={tau}"] = rows
    return out


def multistart(seed: int = 0) -> dict:
    """Synthetic twin, tau = inf, programme 'steps'. Raw (lnA, n, ln g, rho0) against reduced
    (ln B, n, ln g) with B = A exp(-rho0)."""
    rng = np.random.default_rng(seed)
    t_obs = np.linspace(1 / N_OBS, 1.0, N_OBS)
    prog = PROGRAMMES["steps"]
    y_true, _, _ = simulate(BASE, np.inf, prog, t_obs, sens=False)
    data = y_true + S_EPS * rng.standard_normal(len(t_obs))

    def model(lnA, n, lng, rho0):
        return simulate({"A": np.exp(lnA), "n": n, "g": np.exp(lng), "rho0": rho0}, np.inf, prog, t_obs, sens=False)[0]

    def res_raw(x):
        return (model(*x) - data) / S_EPS

    def res_red(x):
        return (model(x[0], x[1], x[2], 0.0) - data) / S_EPS

    x_true = np.array([0.0, 4.0, np.log(0.05), 0.5])
    raw, red = [], []
    for k in range(40):
        x0 = x_true + rng.uniform(-1, 1, 4) * np.array([1.0, 1.5, 1.0, 1.0])
        x0[3] = rng.uniform(0.0, 3.0)
        t = time.time()
        r = least_squares(res_raw, x0, method="trf", x_scale="jac", xtol=1e-12, ftol=1e-12, max_nfev=400)
        raw.append([*r.x, 2 * r.cost, r.nfev, time.time() - t])
        z0 = np.array([x0[0] - x0[3], x0[1], x0[2]])
        r2 = least_squares(res_red, z0, method="trf", x_scale="jac", xtol=1e-12, ftol=1e-12, max_nfev=400)
        red.append([*r2.x, 2 * r2.cost, r2.nfev])
    raw, red = np.array(raw), np.array(red)
    chi_min = min(raw[:, 4].min(), red[:, 3].min())
    ok_raw = raw[:, 4] < chi_min + 1.0
    ok_red = red[:, 3] < chi_min + 1.0
    return {
        "chi2_min": float(chi_min), "n_obs": N_OBS,
        "raw": {"converged_fraction": float(ok_raw.mean()), "median_nfev": float(np.median(raw[ok_raw, 5])),
                "lnA_range": [float(raw[ok_raw, 0].min()), float(raw[ok_raw, 0].max())],
                "rho0_range": [float(raw[ok_raw, 3].min()), float(raw[ok_raw, 3].max())],
                "invariant_lnA_minus_rho0_sd": float((raw[ok_raw, 0] - raw[ok_raw, 3]).std()),
                "n_sd": float(raw[ok_raw, 1].std()), "lng_sd": float(raw[ok_raw, 2].std())},
        "reduced": {"converged_fraction": float(ok_red.mean()), "median_nfev": float(np.median(red[ok_red, 4])),
                    "lnB_mean_sd": [float(red[ok_red, 0].mean()), float(red[ok_red, 0].std())],
                    "n_mean": float(red[ok_red, 1].mean()), "lng_mean": float(red[ok_red, 2].mean())},
        "truth": {"lnB": -0.5, "n": 4.0, "lng": float(np.log(0.05))},
    }


def other_families() -> dict:
    """Translation-closed power family h = (1 + r/R)^(-c): exact class (A, R, r0) -> (A ((R-d)/R)^(-c), R-d, r0+d)
    without recovery; Gaussian family h = exp(-(r/g)^2) is not closed: r0 identifiable."""
    t = np.linspace(0.02, 1.0, 50)

    def run(h, A, r0):
        sol = solve_ivp(lambda tt, y: [A * 1.2**4 * h(r0 + y[0])], (0, 1), [0.0], t_eval=t, rtol=1e-12, atol=1e-15)
        return sol.y[0]

    R, c, A, r0, d = 0.05, 2.0, 1.0, 0.01, 0.02
    y1 = run(lambda r: (1 + r / R) ** (-c), A, r0)
    # shift the state by d: r0' = r0 + d, R' = R - d, A' = A ((R - d)/R)^(-c)
    R2 = R - d
    y2 = run(lambda r: (1 + r / R2) ** (-c), A * (R2 / R) ** (-c), r0 + d)
    gq = 0.08
    hq = lambda r: np.exp(-(r / gq) ** 2)
    ya = run(hq, 1.0, 0.02)
    # best rescaling of A for a shifted r0 in the Gaussian family (least squares over A only)
    best = min((np.abs(run(hq, a, 0.04) - ya).max(), a) for a in np.exp(np.linspace(-1, 2, 301)))
    return {"power_family_max_diff": float(np.abs(y1 - y2).max()),
            "gaussian_family_best_max_diff": float(best[0]), "gaussian_best_A": float(best[1]),
            "gaussian_response_max": float(ya.max()), "noise": S_EPS}


if __name__ == "__main__":
    out_dir = sys.argv[1]
    res = {"noise_sd": S_EPS, "n_obs": N_OBS, "base": BASE,
           "rank": rank_tables(), "near_symmetry": near_symmetry_scaling(), "fading": fading(),
           "info_bound": info_bound(), "families": other_families(), "multistart": multistart()}
    json.dump(res, open(f"{out_dir}/observable_point.json", "w"), indent=1)
    print("done")
