"""Porous viscoplastic cylinder: material-point verification (V0-2 to V0-5, tangent checks T1 to T5).

Runs with NumPy and SciPy only. Writes and,
once, ``frozen_A.json`` (the pilot calibration of the rate factor). Thresholds were fixed before
the runs; nothing is adjusted here.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import cylinder_model as c
from geosimux.constitutive import hardening as hardening_module
from geosimux.constitutive.base import ConstitutiveInputs

OUT = Path("results/porous_viscoplastic_cylinder/point") / c.SUBDIR
EYE = np.eye(3)


def upd(model, eps, p, st, dt, temp=None):
    n = eps.shape[0]
    temp = np.full(n, c.T_REF) if temp is None else temp
    return model.update(ConstitutiveInputs(eps, temp, np.asarray(p), dt), st)


# ----------------------------------------------------------------------------- drained K point
def k_point(model, n_cycles, steps_per_cycle, cyclic=True, p_of_t=None):
    """Uniaxial strain, axial stress control, pore pressure given (zero unless ``p_of_t``)."""
    st = {k: np.array(v, copy=True) for k, v in model.initial_state(1).items()}
    ez = -c.S_LO / c.M_C
    dt = c.T_CYC / steps_per_cycle
    rec = {k: [] for k in ("t", "ez", "ecr_z", "ev_in", "gamma", "r", "pp", "g", "q", "dmin")}
    viol = 0
    for i in range(n_cycles * steps_per_cycle):
        t = (i + 1) * dt
        sa = c.load_at(t, cyclic)
        p = np.array([0.0 if p_of_t is None else p_of_t(t)])
        for _ in range(60):
            eps = np.zeros((1, 3, 3))
            eps[0, 2, 2] = ez
            out = upd(model, eps, p, st, dt)
            res = out.stress[0, 2, 2] - c.ALPHA * p[0] + sa  # total axial stress = -sa
            if abs(res) < 1e-15:
                break
            ez -= res / out.tangent[0, 2, 2, 2, 2]
        else:
            raise RuntimeError("point Newton did not converge")
        st = {k: np.array(v, copy=True) for k, v in out.state.items()}
        viol += out.admissibility_violations
        mean = np.trace(out.stress[0]) / 3.0
        pp = -(mean + (c.ALPHA_IN - c.ALPHA) * p[0])
        s = out.stress[0] - mean * EYE
        rec["t"].append(t)
        rec["ez"].append(ez)
        rec["ecr_z"].append(st["eps_cr"][0, 2, 2])
        rec["ev_in"].append(np.trace(st["eps_cr"][0]))
        rec["gamma"].append(st["gamma"][0])
        rec["r"].append(st["r"][0] if "r" in st else 0.0)
        rec["pp"].append(pp)
        rec["g"].append(max(pp, 0.0) / (max(pp, 0.0) + c.SIGMA_C))
        rec["q"].append(np.sqrt(1.5 * np.sum(s * s)))
        rec["dmin"].append(float(out.dissipation[0]))
    out_rec = {k: np.asarray(v) for k, v in rec.items()}
    out_rec["violations"] = viol
    return out_rec


def first_cycle_ratio(a, law="L1", steps=400):
    r = k_point(c.make_model(law, a), 1, steps)
    return abs(r["ecr_z"][-1]) / ((c.S_HI - c.S_LO) / c.M_C)


def calibrate():
    """Bisection on log A for the memoryless law."""
    lo, hi = 1e-6, 1e4
    assert first_cycle_ratio(lo) < c.TARGET_RATIO < first_cycle_ratio(hi)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if first_cycle_ratio(mid) < c.TARGET_RATIO:
            lo = mid
        else:
            hi = mid
        if hi / lo - 1.0 < 1e-10:
            break
    return float(np.sqrt(lo * hi))


# --------------------------------------------------------------------------------- V0-2 checks
def relaxation(model, e_dev, ev, n_steps, t_end):
    """Fixed strain: deviator diag(e, -e/2, -e/2) plus volumetric ev (compression negative)."""
    eps = (np.diag([e_dev, -0.5 * e_dev, -0.5 * e_dev]) + ev / 3.0 * EYE)[None]
    st = {k: np.array(v, copy=True) for k, v in model.initial_state(1).items()}
    dt = t_end / n_steps
    for _ in range(n_steps):
        out = upd(model, eps, np.zeros(1), st, dt)
        st = {k: np.array(v, copy=True) for k, v in out.state.items()}
    mean = np.trace(out.stress[0]) / 3.0
    s = out.stress[0] - mean * EYE
    return np.array(
        [np.sqrt(1.5 * np.sum(s * s)), st["r"][0] if "r" in st else 0.0, -mean, st["gamma"][0]]
    )


def ode_reference(law, a, q0, pp0, t_end):
    """Independent stiff integration of the continuous law at fixed strain (SciPy Radau)."""
    tau = None if law != "L3" else c.TAU_R

    def rhs(_t, y):
        q, r, pp, _gam = y
        gd = a * (max(q, 0.0) / c.S_REF) ** c.N_EXP * (1.0 if law == "L1" else np.exp(-r / c.GAMMA_STAR))
        g = max(pp, 0.0) / (max(pp, 0.0) + c.SIGMA_C)
        rdot = 0.0 if law == "L1" else gd - (0.0 if tau is None else r / tau)
        return [-3.0 * c.G * gd, rdot, -c.K * c.BETA_C0 * g * gd, gd]

    sol = solve_ivp(rhs, (0.0, t_end), [q0, 0.0, pp0, 0.0], method="Radau", rtol=1e-12, atol=1e-16)
    return sol.y[:, -1]


def v02(a):
    res = {}
    e_dev, ev, t_end = 2.0e-2, -1.5e-2, 2.0
    q0, pp0 = 3.0 * c.G * e_dev, -c.K * ev
    closed = 1.0 / (1.0 / q0 + 3.0 * c.G * a * t_end / c.S_REF**2)
    for law in ("L1", "L2", "L3"):
        model = c.make_model(law, a)
        ref = ode_reference(law, a, q0, pp0, t_end)
        y = {n: relaxation(model, e_dev, ev, n, t_end) for n in (2000, 4000, 8000)}
        rich = 2.0 * y[8000] - y[4000]
        order = np.log2(np.abs(y[2000] - y[4000]) / np.abs(y[4000] - y[8000]))
        scale = np.array([q0, c.GAMMA_STAR, pp0, c.GAMMA_STAR])
        err = np.abs(rich - ref) / scale
        if law == "L1":
            err[1] = 0.0
            order[1] = 1.0
        res[law] = {
            "extrapolated_error_q_r_pp_gamma": err.tolist(),
            "raw_error_8000_steps": (np.abs(y[8000] - ref) / scale).tolist(),
            "observed_order": order.tolist(),
            "pass": bool(np.max(err) <= 1e-6 and np.all((order > 0.9) & (order < 1.1))),
        }
        if law == "L1":
            res[law]["closed_form_error_q"] = float(abs(rich[0] - closed) / q0)
            res[law]["ode_vs_closed_form_q"] = float(abs(ref[0] - closed) / q0)
            res[law]["pass"] = bool(res[law]["pass"] and res[law]["closed_form_error_q"] <= 1e-6)
    # evaluated initial rates at r = 0 (the hardening state starts at zero; r0 is a scale)
    eps = (np.diag([1.0e-2, -0.5e-2, -0.5e-2]) - 5e-3 / 3.0 * EYE)[None]
    q_tr = 3.0 * c.G * 1.0e-2
    dt = 1e-9
    rates = {}
    for law in ("L1", "L2", "L3"):
        m = c.make_model(law, a)
        st = m.initial_state(1)
        rates[law] = float(upd(m, eps, np.zeros(1), st, dt).dgamma[0] / dt)
        if law != "L1":
            assert float(st["r"][0]) == 0.0
    analytic = a * (q_tr / c.S_REF) ** c.N_EXP
    m2 = c.make_model("L2", a)
    st = m2.initial_state(1)
    st["r"] = np.array([c.GAMMA_STAR])
    res["initial_rates"] = {
        **rates,
        "analytic_norton": analytic,
        "max_relative_spread": float(max(abs(v / analytic - 1.0) for v in rates.values())),
        "rate_if_r_were_r0_over_norton": float(upd(m2, eps, np.zeros(1), st, dt).dgamma[0] / dt / analytic),
        "exp_minus_one": float(np.exp(-1.0)),
        "initial_state_r": 0.0,
    }
    res["initial_rates"]["pass"] = bool(res["initial_rates"]["max_relative_spread"] <= 1e-6)
    res["first_cycle_ratio"] = {law: float(first_cycle_ratio(a, law)) for law in ("L1", "L2", "L3")}
    res["first_cycle_ratio_800_steps"] = {
        law: float(first_cycle_ratio(a, law, 800)) for law in ("L1", "L2", "L3")
    }
    return res


# ------------------------------------------------------------------------------ tangent checks
def sample(model, n, seed, compressive=True):
    rng = np.random.default_rng(seed)
    dev = rng.normal(scale=8e-3, size=(n, 3, 3))
    dev = 0.5 * (dev + dev.transpose(0, 2, 1))
    dev -= np.trace(dev, axis1=1, axis2=2)[:, None, None] / 3.0 * EYE
    vol = rng.uniform(1.0e-3, 3.0e-2, n) * (-1.0 if compressive else 1.0)
    eps = dev + vol[:, None, None] / 3.0 * EYE
    p = rng.uniform(0.0, 6e-3, n)
    st = {k: np.array(v, copy=True) for k, v in model.initial_state(n).items()}
    if "r" in st:
        st["r"] = rng.uniform(0.0, 3.0 * c.GAMMA_STAR, n)
    return eps, p, st


def directions(n, seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3, 3))
    return 0.5 * (d + d.transpose(0, 2, 1)) * 1e-3, rng.normal(size=n) * 1e-3


def coded(model, eps, p, st, dt, d_eps, d_p):
    out = upd(model, eps, p, st, dt)
    d_sig = np.einsum("nijkl,nkl->nij", out.tangent, d_eps) + out.dstress_dpressure * d_p[:, None, None]
    d_v = np.einsum("nij,nij->n", out.dinelastic_volumetric_dstrain, d_eps)
    d_v = d_v + out.dinelastic_volumetric_dpressure * d_p
    return out, d_sig, d_v


def cs(model, eps, p, st, dt, d_eps, d_p, h=1e-30):
    out = upd(model, eps + 1j * h * d_eps, p + 1j * h * d_p, st, dt)
    return np.imag(out.stress) / h, np.imag(out.inelastic_volumetric_increment) / h


def fd_ladder(model, eps, p, st, dt, d_eps, d_p):
    """Central differences with Richardson extrapolation over a step ladder; best plateau value."""
    rows = []
    for h in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
        def cen(hh):
            up = upd(model, eps + hh * d_eps, p + hh * d_p, st, dt)
            dn = upd(model, eps - hh * d_eps, p - hh * d_p, st, dt)
            return (
                (up.stress - dn.stress) / (2 * hh),
                (up.inelastic_volumetric_increment - dn.inelastic_volumetric_increment) / (2 * hh),
            )
        s1, v1 = cen(h)
        s2, v2 = cen(h / 2)
        rows.append((h, (4 * s2 - s1) / 3, (4 * v2 - v1) / 3))
    return rows


def rel(a, b):
    """Per-point relative difference of two (n, ...) arrays, scaled by the row maximum of b."""
    n = a.shape[0]
    da = np.abs(a - b).reshape(n, -1).max(axis=1)
    sb = np.abs(b).reshape(n, -1).max(axis=1)
    return da / np.maximum(sb, 1e-300)


def tangent_checks(a):
    res = {}
    for law in ("L1", "L2", "L3"):
        model = c.make_model(law, a)
        eps, p, st = sample(model, 200, 21)
        d_eps, d_p = directions(200, 22)
        dt = 0.02
        out, d_sig, d_v = coded(model, eps, p, st, dt, d_eps, d_p)
        cs_sig, cs_v = cs(model, eps, p, st, dt, d_eps, d_p)
        t1 = float(max(rel(d_sig, cs_sig).max(), rel(d_v[:, None], cs_v[:, None]).max()))
        ladder = fd_ladder(model, eps, p, st, dt, d_eps, d_p)
        errs = [
            float(max(rel(d_sig, s).max(), rel(d_v[:, None], v[:, None]).max()))
            for _h, s, v in ladder
        ]
        res[law] = {
            "T1_complex_step_max_rel": t1,
            "T1_pass": bool(t1 <= 1e-8),
            "T2_fd_ladder_steps": [h for h, _s, _v in ladder],
            "T2_fd_ladder_max_rel": errs,
            "T2_best": float(min(errs)),
            "T2_pass": bool(min(errs) <= 1e-6),
            "local_iterations_max": int(np.max(out.local_iterations)),
        }
        # T4: increment sweep at fixed states (complex-step and finite differences against coded)
        sweep = []
        e4, p4, s4 = sample(model, 40, 31)
        de4, dp4 = directions(40, 32)
        for dtt in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2):
            o4, ds4, dv4 = coded(model, e4, p4, s4, dtt, de4, dp4)
            c4s, _c4v = cs(model, e4, p4, s4, dtt, de4, dp4)
            lad = fd_ladder(model, e4, p4, s4, dtt, de4, dp4)
            sweep.append(
                {
                    "dt": dtt,
                    "dgamma_median": float(np.median(o4.dgamma)),
                    "cs_max_rel": float(rel(ds4, c4s).max()),
                    "fd_best_max_rel": float(min(rel(ds4, s).max() for _h, s, _v in lad)),
                    "local_iterations_max": int(np.max(o4.local_iterations)),
                }
            )
        res[law]["T4_increment_sweep"] = sweep
    # T3: one-sided derivatives at the kink p'' = 0 (L1; same closed form for L2b)
    model = c.make_model("L1", a)
    base = np.diag([4e-3, -2e-3, -2e-3])[None]
    st = model.initial_state(1)
    h = 1e-7
    o0 = upd(model, base, np.zeros(1), st, 0.02)
    oc = upd(model, base - h * EYE[None] / 3.0, np.zeros(1), st, 0.02)
    ot = upd(model, base + h * EYE[None] / 3.0, np.zeros(1), st, 0.02)
    dv_c = float((o0.inelastic_volumetric_increment - oc.inelastic_volumetric_increment)[0] / h)
    dv_t = float((ot.inelastic_volumetric_increment - o0.inelastic_volumetric_increment)[0] / h)
    coded_c = float(np.einsum("ij,ij->", oc.dinelastic_volumetric_dstrain[0], EYE) / 3.0)
    coded_t = float(np.einsum("ij,ij->", ot.dinelastic_volumetric_dstrain[0], EYE) / 3.0)
    coded_0 = float(np.einsum("ij,ij->", o0.dinelastic_volumetric_dstrain[0], EYE) / 3.0)
    km_c = float((o0.stress - oc.stress)[0].trace() / 3.0 / h)
    km_t = float((ot.stress - o0.stress)[0].trace() / 3.0 / h)
    res["T3_kink"] = {
        "value_continuous": bool(abs(oc.inelastic_volumetric_increment[0]) < 1e-6 and o0.inelastic_volumetric_increment[0] == 0.0),
        "dvin_dev_one_sided_compressive": dv_c,
        "dvin_dev_one_sided_tensile": dv_t,
        "coded_compressive_side": coded_c,
        "coded_tensile_side": coded_t,
        "coded_at_kink": coded_0,
        "bulk_tangent_one_sided_compressive": km_c,
        "bulk_tangent_one_sided_tensile": km_t,
        "coded_matches_active_side": bool(
            abs(coded_c - dv_c) <= 1e-3 * abs(dv_c) and coded_t == 0.0 and dv_t == 0.0
        ),
        "coded_at_kink_equals_tensile_side": bool(coded_0 == 0.0),
    }
    # T3b: vanishing deviator (flow direction undefined): the update must be elastic there
    iso = (-1e-2 / 3.0 * EYE)[None]
    oz = upd(model, iso, np.zeros(1), st, 0.02)
    res["T3_zero_deviator"] = {
        "dgamma": float(oz.dgamma[0]),
        "tangent_is_elastic": bool(abs(oz.tangent[0, 0, 0, 1, 1] - (c.K - 2.0 * c.G / 3.0)) < 1e-12),
    }
    # T5: force the safeguarded branch of the L2b local solve by a poor initial guess
    orig = hardening_module.solve_bracketed
    res["T5_forced_safeguard"] = {}
    for tag, factor in (("guess_at_0.999_upper", None), ("guess_1e-12_upper", 1e-12)):
        def bad(residual, upper, initial, scale, name, _f=factor):
            init = 0.999 * upper if _f is None else _f * upper
            return orig(residual, upper, init, scale, name)
        hardening_module.solve_bracketed = bad
        try:
            m3 = c.make_model("L3", a)
            e5, p5, s5 = sample(m3, 100, 41)
            d5, dp5 = directions(100, 42)
            o5, ds5, dv5 = coded(m3, e5, p5, s5, 5.0, d5, dp5)
            c5s, c5v = cs(m3, e5, p5, s5, 5.0, d5, dp5)
        finally:
            hardening_module.solve_bracketed = orig
        o_ref = upd(m3, e5, p5, s5, 5.0)
        res["T5_forced_safeguard"][tag] = {
            "local_iterations_max": int(np.max(o5.local_iterations)),
            "local_iterations_normal_max": int(np.max(o_ref.local_iterations)),
            "dgamma_vs_normal_path_max_rel": float(np.max(np.abs(o5.dgamma - o_ref.dgamma) / o_ref.dgamma)),
            "cs_max_rel": float(max(rel(ds5, c5s).max(), rel(dv5[:, None], c5v[:, None]).max())),
        }
    res["T5_pass"] = bool(all(v["cs_max_rel"] <= 1e-8 for v in res["T5_forced_safeguard"].values()))
    return res


# ------------------------------------------------------------------------- V0-4 admissibility
def admissibility(a):
    res = {}
    qs = np.linspace(1e-4, 3e-2, 60)
    pps = np.linspace(-2.5e-2, 3.0e-2, 111)
    qq, pg = np.meshgrid(qs, pps, indexing="ij")
    n = qq.size
    e_dev = qq.ravel() / (3.0 * c.G)
    eps = np.zeros((n, 3, 3))
    eps[:, 0, 0], eps[:, 1, 1], eps[:, 2, 2] = e_dev, -0.5 * e_dev, -0.5 * e_dev
    press = np.where(pg.ravel() < 0.0, 2.0e-2, 0.0)  # tensile p'' partly through pore pressure
    ev = -(pg.ravel() + (c.ALPHA_IN - c.ALPHA) * press) / c.K
    eps = eps + ev[:, None, None] / 3.0 * EYE
    for form in ("compaction", "constant"):
        res[form] = {}
        for law in ("L1", "L2", "L3"):
            worst, nviol, total = 0.0, 0, 0
            for dt in (1e-6, 1e-3, 1e-1, 10.0):
                m = c.make_model(law, a, form)
                st = {k: np.array(v, copy=True) for k, v in m.initial_state(n).items()}
                if "r" in st:
                    st["r"] = np.full(n, c.GAMMA_STAR)
                o = upd(m, eps, press, st, dt)
                worst = min(worst, float(o.dissipation.min()))
                nviol += o.admissibility_violations
                total += n
            res[form][law] = {"min_dissipation": worst, "violations": nviol, "states": total}
    res["grid"] = {"q": [float(qs[0]), float(qs[-1])], "pp": [float(pps[0]), float(pps[-1])]}
    # constant ratio: check the predicted boundary p'' = -q/|beta_c| on the trial state (dt -> 0)
    m = c.make_model("L1", a, "constant")
    o = upd(m, eps, press, m.initial_state(n), 1e-9)
    predicted = pg.ravel() < -qq.ravel() / c.BETA_C0
    actual = (o.dissipation < 0.0)
    res["constant_ratio_boundary_agreement"] = float(np.mean(predicted == actual))
    # load, unload and rest path with recovery, including imposed pore-pressure excursions
    def p_wave(t):
        return 6e-3 * (1.0 + np.sin(2.0 * np.pi * 0.37 * t))
    path = {}
    for law in ("L1", "L2", "L3"):
        for form in ("compaction", "constant"):
            r = k_point(c.make_model(law, a, form), 6, 200, p_of_t=p_wave)
            path[f"{law}_{form}"] = {
                "violations": int(r["violations"]),
                "min_dissipation": float(r["dmin"].min()),
                "min_pp": float(r["pp"].min()),
                "recovery_active": bool(law == "L3"),
                "r_max": float(r["r"].max()),
                "r_end": float(r["r"][-1]),
            }
    res["cycle_path_with_pressure_excursions"] = path
    res["pass"] = bool(
        all(v["violations"] == 0 and v["min_dissipation"] >= 0.0 for v in res["compaction"].values())
        and all(v["violations"] == 0 for k, v in path.items() if k.endswith("compaction"))
    )
    return res


# ------------------------------------------------------------------------------ V0-5 porosity
def porosity_prediction(a):
    res = {}
    for law in ("L1", "L2", "L3"):
        for cyc in (True, False):
            r = k_point(c.make_model(law, a), 20, 200, cyclic=cyc)
            ev = r["ez"] - (-c.S_LO / c.M_C)
            phi = c.PHI0 + c.ALPHA * (ev - r["ev_in"]) + c.ALPHA_IN * r["ev_in"]
            res[f"{law}_{'cyclic' if cyc else 'continuous'}"] = {
                "phi_min": float(phi.min()),
                "ev_in_end": float(r["ev_in"][-1]),
                "gamma_end": float(r["gamma"][-1]),
                "r_end": float(r["r"][-1]),
                "pp_min": float(r["pp"].min()),
                "pp_max": float(r["pp"].max()),
                "g_min": float(r["g"].min()),
                "g_max": float(r["g"].max()),
                "q_max": float(r["q"].max()),
                "violations": int(r["violations"]),
            }
    res["pass"] = bool(
        all(v["phi_min"] >= 0.10 and abs(v["ev_in_end"]) <= 0.5 * c.PHI0 for v in res.values())
    )
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    frozen = OUT / "frozen_A.json"
    if frozen.exists():
        a = float(json.loads(frozen.read_text())["A"])
        calibrated_now = False
    else:
        a = calibrate()
        frozen.write_text(
            json.dumps(
                {
                    "A": a,
                    "rule": "L1, drained K point, first cycle, axial creep strain = 0.09 x elastic "
                    "axial strain amplitude; 400 steps per cycle; compaction form active",
                    "ratio_at_400_steps": first_cycle_ratio(a),
                    "ratio_at_800_steps": first_cycle_ratio(a, steps=800),
                    "parameters": c.summary(),
                },
                indent=1,
            )
        )
        calibrated_now = True
    out = {
        "A": a,
        "calibrated_in_this_run": calibrated_now,
        "parameters": c.summary(),
        "V0-2": v02(a),
        "V0-3": tangent_checks(a),
        "V0-4": admissibility(a),
        "V0-5": porosity_prediction(a),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
    }
    out["wall_seconds"] = time.time() - t0
    (OUT / "point.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("A", "wall_seconds")}))


if __name__ == "__main__":
    main()
