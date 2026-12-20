"""Comparison with laboratory creep tests: drained material point with the production laws.

Experiment-specific calibration cases only; the frozen parameters of the cylinder cases are not used here.
Units: MPa, s, strain as a fraction. Geosimux convention inside (tension positive); the
interface of this module is compression positive: q differential stress, p effective mean
stress, axial strain positive in shortening.

Control per step: ``("stress", q, p)`` imposes the axial and lateral effective stresses;
``("relax", shortening_minus_distortion, p_lat, distortion)`` imposes the arrested-piston
condition  L0 * (ea - ea_ref) + D(F(q)) - D(F_ref) = d - d_ref  with the lateral effective
stress p_lat (see ``run``).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.hardening import MultiplicativeHardening
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    CreepParameters,
    MultiplicativeHardeningParameters,
    PoroCouplingParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.thermoelastic import ThermoElastic

T_REF = 293.15
SIGMA_C = 1.0  # MPa; compaction factor g = p/(p + SIGMA_C), within 1 % of 1 above 100 MPa


def make(law: str, young: float, nu: float, sigma_ref: float, a: float = 0.0, n: float = 1.0,
         gamma_star: float = 1.0, tau_r: float | None = None, beta: float = 0.0):
    """L0-L3 with experiment-specific parameters (production classes, unchanged)."""
    k, g = young / (3 * (1 - 2 * nu)), young / (2 * (1 + nu))
    el = ThermoElasticParameters(k, g, thermal_expansion=0.0, t_ref=T_REF)
    if law == "L0":
        return ThermoElastic(el)
    cr = CreepParameters(rate_factor=a, stress_exponent=n, sigma_ref=sigma_ref)
    vol = (VolumetricCouplingParameters("compaction", beta_c0=beta, sigma_c=SIGMA_C) if beta > 0
           else VolumetricCouplingParameters())
    po = PoroCouplingParameters(alpha=1.0, alpha_in=1.0)
    if law == "L1":
        return NortonPerzyna(el, cr, volumetric=vol, poro=po)
    iso = MultiplicativeHardeningParameters(1.0, gamma_star, None if law == "L2" else tau_r, form="exponential")
    return MultiplicativeHardening(el, cr, isotropic=iso, volumetric=vol, poro=po)


def run(model, t: np.ndarray, ctrl: list[tuple], l0: float = 1.0,
        force: Callable[[float], float] | None = None, dist: Callable[[float], float] | None = None) -> dict:
    """Integrate over the nodes ``t`` (t[0] is the initial, stress-free-creep state of ctrl[0]).

    ctrl[i] applies at t[i]. For "relax" steps ``force(q)`` gives the internal force [kN] and
    ``dist(F)`` the apparatus distortion [mm]; the reference is the last node before the run of
    relax steps. Returns arrays at the nodes: q, p, ea (axial shortening), eca (axial creep
    shortening), evc (creep compaction), gamma, r.
    """
    st = {k: np.array(v, copy=True) for k, v in model.initial_state(1).items()}
    ez = er = 0.0
    out = {k: np.zeros(len(t)) for k in ("q", "p", "ea", "eca", "evc", "gamma", "r")}
    ref = None
    for i in range(len(t)):
        dt = 0.0 if i == 0 else float(t[i] - t[i - 1])
        c = ctrl[i]
        if c[0] != "relax":
            ref = None
        elif ref is None:
            ref = (-ez, dist(force(out["q"][i - 1])), c[1])  # shortening, distortion, piston position
        damp, last = 1.0, np.inf
        for it in range(400):
            eps = np.diag([er, er, ez])[None]
            o = model.update(ConstitutiveInputs(eps, np.full(1, T_REF), np.zeros(1), dt), st)
            s, tg = o.stress[0], o.tangent[0]
            szz, srr = s[2, 2], s[0, 0]
            dzz = (tg[2, 2, 2, 2], tg[2, 2, 0, 0] + tg[2, 2, 1, 1])
            drr = (tg[0, 0, 2, 2], tg[0, 0, 0, 0] + tg[0, 0, 1, 1])
            if c[0] == "stress":
                q, p = c[1], c[2]
                res = np.array([szz + (p + 2 * q / 3), srr + (p - q / 3)])
                jac = np.array([dzz, drr])
                scale = abs(p) + abs(q) + 1.0
            else:
                p_lat = c[2]
                q = -(szz - srr)
                h = 1e-4
                d0 = dist(force(q))
                dd = (dist(force(q + h)) - d0) / h  # d distortion / d q
                res = np.array([l0 * (-ez - ref[0]) + d0 - ref[1] - (c[1] - ref[2]), srr + p_lat])
                jac = np.array([[-l0 - dd * (dzz[0] - drr[0]), -dd * (dzz[1] - drr[1])], drr])
                res[0] *= 1.0  # mm
                scale = 1.0
            if np.max(np.abs(res) / np.array([scale if c[0] == "stress" else 1e-3 * l0, abs(c[2]) + 1.0])) < 1e-10:
                break
            d = np.linalg.solve(jac, -res)
            nrm = float(np.max(np.abs(res)))
            if it > 0 and nrm > 0.9 * last:  # slow or no decrease: damp the step (bisection-like)
                damp = max(damp * 0.5, 1.0 / 64.0)
            last = nrm
            ez, er = ez + damp * d[0], er + damp * d[1]
        else:
            raise RuntimeError(f"point Newton failed at node {i}: {res}")
        st = {k: np.array(v, copy=True) for k, v in o.state.items()}
        ecr = st["eps_cr"][0] if "eps_cr" in st else np.zeros((3, 3))
        out["q"][i], out["p"][i] = -(szz - srr), -(szz + 2 * srr) / 3
        out["ea"][i], out["eca"][i], out["evc"][i] = -ez, -ecr[2, 2], -np.trace(ecr)
        out["gamma"][i] = st["gamma"][0] if "gamma" in st else 0.0
        out["r"][i] = st["r"][0] if "r" in st else out["gamma"][i]
    return out


def fast_stress(law: str, t: np.ndarray, q: np.ndarray, p: np.ndarray, sigma_ref: float, a: float, n: float,
                gamma_star: float = 1.0, tau_r: float | None = None, beta: float = 0.0) -> dict:
    """Scalar backward-Euler integration of the same law under stress control (search only).

    Same update as the production classes (creep increment with the end-of-step stress and
    hardening variable; r_new = (r_n + dgamma)/(1 + dt/tau_R)). Used to make the parameter
    search cheap; every reported number is recomputed with ``run`` (production classes) and
    the difference between the two is reported.
    """
    m = len(t)
    gam, r = np.zeros(m), np.zeros(m)
    eca, evc = np.zeros(m), np.zeros(m)
    hard = law in ("L2", "L3")
    for i in range(1, m):
        dt = t[i] - t[i - 1]
        k = 1.0 + dt / tau_r if (law == "L3" and tau_r) else 1.0
        dg = creep_increment(a * (max(q[i], 0.0) / sigma_ref) ** n, dt, r[i - 1], k * gamma_star, hard)
        gam[i] = gam[i - 1] + dg
        r[i] = (r[i - 1] + dg) / k if hard else gam[i]
        g = beta * p[i] / (p[i] + SIGMA_C)
        eca[i], evc[i] = eca[i - 1] + dg * (1.0 + g / 3.0), evc[i - 1] + dg * g
    return {"eca": eca, "evc": evc, "gamma": gam, "r": r}


def creep_increment(rate0: float, dt: float, r_old: float, kgs: float, hard: bool) -> float:
    """Backward-Euler creep increment: dg = dt*rate0*exp(-(r_old + dg)/kgs) (hard) or dt*rate0."""
    if rate0 <= 0.0 or dt <= 0.0:
        return 0.0
    if not hard:
        return dt * rate0
    lo, hi = 0.0, dt * rate0
    dg = min(hi, dt * rate0 * np.exp(-r_old / kgs))
    for _ in range(80):
        e = dt * rate0 * np.exp(-(r_old + dg) / kgs)
        f = dg - e
        if f > 0:
            hi = dg
        else:
            lo = dg
        new = dg - f / (1.0 + e / kgs)
        if not lo <= new <= hi:
            new = 0.5 * (lo + hi)
        if abs(new - dg) <= 1e-14 * (abs(new) + 1e-30):
            return new
        dg = new
    return dg


def nelder_mead(f, x0: np.ndarray, step: float = 0.5, iters: int = 300, tol: float = 1e-7):
    """Plain Nelder-Mead (deterministic); returns (x, f(x), evaluations)."""
    n = len(x0)
    sim = [np.array(x0, float)] + [np.array(x0, float) + step * np.eye(n)[i] for i in range(n)]
    val = [f(x) for x in sim]
    ne = n + 1
    for _ in range(iters):
        o = np.argsort(val)
        sim, val = [sim[i] for i in o], [val[i] for i in o]
        if abs(val[-1] - val[0]) <= tol * (abs(val[0]) + tol):
            break
        c = np.mean(sim[:-1], axis=0)
        xr = c + (c - sim[-1]); fr = f(xr); ne += 1
        if fr < val[0]:
            xe = c + 2 * (c - sim[-1]); fe = f(xe); ne += 1
            sim[-1], val[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < val[-2]:
            sim[-1], val[-1] = xr, fr
        else:
            xc = c + 0.5 * (sim[-1] - c); fc = f(xc); ne += 1
            if fc < val[-1]:
                sim[-1], val[-1] = xc, fc
            else:
                sim = [sim[0]] + [sim[0] + 0.5 * (x - sim[0]) for x in sim[1:]]
                val = [val[0]] + [f(x) for x in sim[1:]]; ne += n
    o = int(np.argmin(val))
    return sim[o], val[o], ne
