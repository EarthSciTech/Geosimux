"""Porous viscoplastic cylinder: independent one-dimensional references (NumPy and SciPy only).

Neither reference uses any Geosimux code. Both are finite-volume discretisations in space,
integrated in time by SciPy's Radau method at tight tolerances (method of lines), so that they are
independent of the 3D code in space, in time and in the constitutive integration.

``radial``  V0-6: poroelastic cylinder (L0), uniform axial strain imposed by a short ramp and held,
            constant lateral normal load, p = 0 at the rim, sealed axis. Unknown p(r, t); the radial
            displacement follows from radial equilibrium, which integrates to
            M_c (1/r)(r u)' = alpha p + C(t), with C(t) from the lateral traction condition.
``column``  V0-8: uniaxial-strain column, drained at the top, sealed base, cyclic axial load, laws
            L1-L3 with the rate law and the compaction form of Geosimux written out explicitly.

Non-dimensional parameters are read from ``cylinder_model`` (constants only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import cylinder_model as c

OUT = Path("results/porous_viscoplastic_cylinder/point") / c.SUBDIR
LAM = c.K - 2.0 * c.G / 3.0
CP = (c.ALPHA - c.PHI0) / c.K_S


def harmonic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * a * b / (a + b)


# ------------------------------------------------------------------------------------ radial
def radial(n: int, eps_z_end: float, t_ramp: float, times: np.ndarray, radius: float = 1.0) -> dict:
    dr = radius / n
    rc = (np.arange(n) + 0.5) * dr
    rf = np.arange(n + 1) * dr
    w = rc * dr
    a = c.STORAGE + c.ALPHA**2 / c.M_C
    f = 1.0 - c.G / c.M_C
    b = (c.ALPHA / c.M_C) * 2.0 * c.G * c.ALPHA / (radius**2 * c.M_C * f)

    def eps_z(t):
        return eps_z_end * min(max(t / t_ramp, 0.0), 1.0)

    def big_c(p, t):
        return (2.0 * c.G * c.ALPHA * np.dot(w, p) / (radius**2 * c.M_C) - LAM * eps_z(t)) / f

    def rhs(t, y, rate):
        p = y[:n]
        e_r = (c.ALPHA * p + big_c(p, t)) / c.M_C
        phi = c.PHI0 + c.ALPHA * (eps_z(t) + e_r) + CP * p
        kap = c.KAPPA0 * (phi / c.PHI0) ** c.M_K
        flux = np.zeros(n + 1)  # outward (towards +r) Darcy flux at the faces
        flux[1:-1] = -harmonic(kap[:-1], kap[1:]) * (p[1:] - p[:-1]) / dr
        flux[-1] = kap[-1] * p[-1] / (0.5 * dr)
        div = -(rf[1:] * flux[1:] - rf[:-1] * flux[:-1]) / (rc * dr)
        r_i = div - c.ALPHA * rate + (c.ALPHA / c.M_C) * LAM * rate / f
        pdot = (r_i - b * np.dot(w, r_i) / (a + b * np.sum(w))) / a
        return np.concatenate([pdot, [radius * flux[-1]]])  # last: outflow per radian and height

    y = np.zeros(n + 1)
    out = {k: [] for k in ("t", "p_axis", "u_rim", "szz_mean", "outflow")}
    t0 = 0.0
    for t1 in times:
        knots = [t0] + ([t_ramp] if t0 < t_ramp < t1 else []) + [t1]
        for ta, tb in zip(knots[:-1], knots[1:], strict=True):
            rate = eps_z_end / t_ramp if tb <= t_ramp + 1e-15 else 0.0
            sol = solve_ivp(rhs, (ta, tb), y, method="Radau", rtol=1e-10, atol=1e-16, args=(rate,))
            y = sol.y[:, -1]
        t0 = t1
        p = y[:n]
        cc = big_c(p, t1)
        e_r = (c.ALPHA * p + cc) / c.M_C
        out["t"].append(float(t1))
        out["p_axis"].append(float(p[0] - (p[1] - p[0]) / 8.0))
        out["u_rim"].append(float(np.dot(w, e_r) / radius))
        szz = LAM * e_r + c.M_C * eps_z(t1) - c.ALPHA * p
        out["szz_mean"].append(float(2.0 * np.dot(w, szz) / radius**2))
        out["outflow"].append(float(y[n] * 2.0 * np.pi / (np.pi * radius**2)))  # per unit area*H
    return out


# ------------------------------------------------------------------------------------ column
def corners(t_end: float, cyclic: bool) -> list[float]:
    if not cyclic:
        return [0.0, c.RAMP, t_end]
    ts = [0.0]
    k = 0
    while k * c.T_CYC < t_end - 1e-12:
        for x in (c.RAMP, c.DUTY, c.DUTY + c.RAMP, c.T_CYC):
            ts.append(k * c.T_CYC + x)
        k += 1
    return [t for t in ts if t <= t_end + 1e-12]


def column(law: str, a_rate: float, n: int, n_cycles: int, height: float = 1.0) -> dict:
    """State per cell: p, e (axial deviatoric creep strain), theta (inelastic volume), r."""
    dz = height / n
    tau = c.TAU_R if law == "L3" else None

    def local(p, e, th, sa):
        ez = (-(sa - c.S_LO) + c.ALPHA * p + c.K * th + 2.0 * c.G * e) / c.M_C
        dq = 2.0 * c.G * ez - 3.0 * c.G * e - (1.0 - c.K0) * c.S_LO  # sigma'_zz - sigma'_rr
        mean = -c.S_LO * (1.0 + 2.0 * c.K0) / 3.0 + c.K * (ez - th)
        return ez, dq, -(mean + (c.ALPHA_IN - c.ALPHA) * p)

    def rhs(t, y, sdot):
        p, e, th, r = y[:n], y[n : 2 * n], y[2 * n : 3 * n], y[3 * n : 4 * n]
        sa = c.load_at(t) if sdot is not None else c.S_LO
        ez, dq, pp = local(p, e, th, sa)
        q = np.abs(dq)
        gd = np.zeros(n)
        if law != "L0":
            gd = a_rate * (q / c.S_REF) ** c.N_EXP
            if law != "L1":
                gd = gd * np.exp(-r / c.GAMMA_STAR)
        g = np.maximum(pp, 0.0) / (np.maximum(pp, 0.0) + c.SIGMA_C)
        edot = gd * np.sign(dq)
        thdot = -c.BETA_C0 * g * gd
        rdot = np.zeros(n) if law in ("L0", "L1") else gd - (0.0 if tau is None else r / tau)
        phi = c.PHI0 + c.ALPHA * (ez - th) + c.ALPHA_IN * th + CP * p
        kap = c.KAPPA0 * (phi / c.PHI0) ** c.M_K
        flux = np.zeros(n + 1)  # upward flux at faces; cell 0 at the base, top face drained
        flux[1:-1] = -harmonic(kap[:-1], kap[1:]) * (p[1:] - p[:-1]) / dz
        flux[-1] = kap[-1] * p[-1] / (0.5 * dz)
        div = -(flux[1:] - flux[:-1]) / dz
        pdot = (
            div
            - (c.ALPHA / c.M_C) * (-(sdot or 0.0) + c.K * thdot + 2.0 * c.G * edot)
            - (c.ALPHA_IN - c.ALPHA) * thdot
        ) / (c.STORAGE + c.ALPHA**2 / c.M_C)
        return np.concatenate([pdot, edot, thdot, rdot, [flux[-1]]])

    y = np.zeros(4 * n + 1)
    ts = corners(n_cycles * c.T_CYC, True)
    out = {k: [] for k in ("t", "outflow", "top_displacement", "p_base", "gamma_mean_abs_e", "r_mean")}
    for ta, tb in zip(ts[:-1], ts[1:], strict=True):
        sdot = (c.load_at(tb - 1e-12) - c.load_at(ta + 1e-12)) / (tb - ta)
        if abs(sdot) < 1e-9:
            sdot = 0.0
        sub = np.linspace(ta, tb, 5 if abs(sdot) > 0 else 17)
        sol = solve_ivp(
            rhs, (ta, tb), y, method="Radau", rtol=1e-9, atol=1e-15, args=(sdot,), t_eval=sub[1:]
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        for j, t in enumerate(sol.t):
            yy = sol.y[:, j]
            p, e, th, r = yy[:n], yy[n : 2 * n], yy[2 * n : 3 * n], yy[3 * n : 4 * n]
            ez, _dq, _pp = local(p, e, th, c.load_at(float(t)))
            out["t"].append(float(t))
            out["outflow"].append(float(yy[-1]))
            out["top_displacement"].append(float(np.sum(ez) * dz))
            out["p_base"].append(float(p[0]))
            out["gamma_mean_abs_e"].append(float(np.mean(np.abs(e))))
            out["r_mean"].append(float(np.mean(r)))
        y = sol.y[:, -1]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1]
    if what == "radial":
        times = np.concatenate([np.linspace(0.005, 0.1, 20), np.linspace(0.125, 1.5, 56)])
        res = {str(n): radial(n, -0.01, 0.02, times) for n in (100, 200, 400)}
        (OUT / "ref_radial.json").write_text(json.dumps(res))
    else:
        a = c.frozen_a()
        res = {}
        for law in ("L0", "L1", "L2", "L3"):
            res[law] = {str(n): column(law, a, n, 5) for n in (100, 200)}
        (OUT / "ref_column.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
