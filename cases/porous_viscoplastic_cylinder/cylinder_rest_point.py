"""Hydrostatic-rest histories, stage P0: material-point screening.

A drained material point under the stress path of configuration T0: axial stress controlled by the
history waveform of ``run_cylinder.history_wave``, lateral stress K0 sigma_lo = 0.004 held constant, no
excess pressure. The production constitutive classes and the frozen (amended) parameters are used
through ``cylinder_model.make_model``; steps as in the 3D runs (80 per cycle). Nothing is fitted.

P0 verifies the recovery mechanism of the implemented law (no creep and r -> r/(1 + dt/tau_R) per
step at q = 0) and estimates the signal of the continuation. It is not a gate. The point
ignores pressure, drainage and non-uniformity: its numbers are estimates, not results.

Usage: ``CYL_AMEND=1 PYTHONPATH=src:cases/porous_viscoplastic_cylinder python3 cases/porous_viscoplastic_cylinder/cylinder_rest_point.py <out.json>``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import cylinder_model as c
import run_cylinder as fem
from geosimux.constitutive.base import ConstitutiveInputs

SPC, HOLD, REST_LEVEL, CYCLES = 80, 5.0, c.K0 * c.S_LO, 10
RESTS = {"U": 3.0, "M": 8.0, "R": 18.0}
S_LAT = c.K0 * c.S_LO
EYE = np.eye(3)


def run(law: str, base: str | None, spc: int = SPC, prep: float | None = None) -> dict:
    """History up to the stored state ``base`` and the continuation; ``base`` None: rest only."""
    model = c.make_model(law, c.frozen_a())
    st = {k: np.array(v, copy=True) for k, v in model.initial_state(1).items()}
    k_unl = round((2.0 * c.RAMP + HOLD) * spc)
    k0 = k_unl + round(RESTS[base or "R"] * spc)
    k_prep = 0 if prep is None else round((c.RAMP + prep) * spc)
    n = k0 + (k_prep + CYCLES * spc if base else 0)
    wave = fem.history_wave(k0 / spc if base else None, CYCLES, HOLD, REST_LEVEL, prep if base else None)
    dt = 1.0 / spc
    ez, er = -c.S_LO / c.M_C, 0.0
    rec = {k: [] for k in ("t", "sa", "q", "pp", "gamma", "r", "ev_in", "ez", "er", "diss")}
    viol, worst = 0, 0.0
    for i in range(n):
        t = (i + 1) * dt
        sa = float(wave.value(t)) / fem.SIG
        for _ in range(80):
            eps = np.diag([er, er, ez])[None]
            out = model.update(ConstitutiveInputs(eps, np.full(1, c.T_REF), np.zeros(1), dt), st)
            s, tg = out.stress[0], out.tangent[0]
            res = np.array([s[2, 2] + sa, s[0, 0] + S_LAT])
            if np.max(np.abs(res)) < 1e-16:
                break
            jac = np.array([[tg[2, 2, 2, 2], tg[2, 2, 0, 0] + tg[2, 2, 1, 1]],
                            [tg[0, 0, 2, 2], tg[0, 0, 0, 0] + tg[0, 0, 1, 1]]])
            d = np.linalg.solve(jac, -res)
            ez, er = ez + d[0], er + d[1]
        else:
            raise RuntimeError(f"point Newton did not converge at step {i + 1}: {res}")
        worst = max(worst, float(np.max(np.abs(res))))
        st = {k: np.array(v, copy=True) for k, v in out.state.items()}
        viol += int(out.admissibility_violations)
        mean = np.trace(s) / 3.0
        dev = s - mean * EYE
        for k, v in (("t", t), ("sa", sa), ("q", np.sqrt(1.5 * np.sum(dev * dev))), ("pp", -mean),
                     ("gamma", st["gamma"][0]), ("r", st["r"][0] if "r" in st else 0.0),
                     ("ev_in", np.trace(st["eps_cr"][0])), ("ez", ez), ("er", er),
                     ("diss", float(out.dissipation[0]))):
            rec[k].append(float(v))
    return {"rec": {k: np.array(v) for k, v in rec.items()}, "k_unl": k_unl, "k0": k0,
            "violations": viol, "residual_max": worst, "spc": spc}


def analyse(law: str, spc: int = SPC, prep: float | None = None) -> dict:
    out: dict = {"law": law, "spc": spc}
    k_h = round((c.RAMP + HOLD) * spc)
    rest = run(law, None, spc)
    a, k_unl = rest["rec"], rest["k_unl"]
    ks = {"H": k_h, "unloaded": k_unl} | {b: k_unl + round(v * spc) for b, v in RESTS.items()}
    out["steps"] = ks
    out["states"] = {b: {key: float(a[key][k - 1]) for key in ("t", "sa", "q", "pp", "gamma", "r", "ev_in", "ez", "er")}
                     for b, k in ks.items()}
    ku, kr = ks["U"], ks["R"]
    dt = 1.0 / spc
    out["rest"] = {
        "q_max_after_unloading": float(a["q"][k_unl:].max()),
        "q_max_U_to_R": float(a["q"][ku - 1:kr].max()),
        "gamma_increase_unloading_to_U": float(a["gamma"][ku - 1] - a["gamma"][k_unl - 1]),
        "gamma_increase_U_to_R": float(a["gamma"][kr - 1] - a["gamma"][ku - 1]),
        "ev_in_increase_U_to_R": float(a["ev_in"][kr - 1] - a["ev_in"][ku - 1]),
        "strain_change_U_to_R": [float(a["ez"][kr - 1] - a["ez"][ku - 1]), float(a["er"][kr - 1] - a["er"][ku - 1])],
        "violations": rest["violations"], "dissipation_min": float(a["diss"].min()),
        "stress_residual_max": rest["residual_max"],
    }
    if law == "L3":
        fac = {b: float((1.0 + dt / c.TAU_R) ** -(ks[b] - ku)) for b in ("M", "R")}
        out["recovery"] = {b: {"ratio": float(a["r"][ks[b] - 1] / a["r"][ku - 1]), "backward_euler_factor": fac[b],
                               "relative_difference": float(a["r"][ks[b] - 1] / a["r"][ku - 1] / fac[b] - 1.0),
                               "exact_exponential": float(np.exp(-(ks[b] - ku) * dt / c.TAU_R))} for b in ("M", "R")}
    out["rate_factor"] = {b: float(np.exp(-a["r"][ks[b] - 1] / c.GAMMA_STAR)) for b in ("H", "U", "M", "R")}
    cont = {}
    for b in RESTS:
        x = run(law, b, spc, prep)
        r, k0 = x["rec"], x["k0"]
        k_prep = 0 if prep is None else round((c.RAMP + prep) * spc)
        ends = k0 + k_prep + np.arange(1, CYCLES + 1) * spc - 1
        comp = -(r["ev_in"][ends] - r["ev_in"][k0 - 1])  # creep compaction since the start (alpha_in = 1)
        if prep is not None:  # preparatory ramp and dwell reported separately
            kr_, kd_ = k0 + round(c.RAMP * spc) - 1, k0 + k_prep - 1
            base_ = {key: r[key][k0 - 1] for key in ("ev_in", "gamma", "r")}
            cont_prep = {
                "Q_c_ramp": float(-(r["ev_in"][kr_] - base_["ev_in"])), "Q_c_dwell": float(-(r["ev_in"][kd_] - r["ev_in"][kr_])),
                "Q_c_prep": float(-(r["ev_in"][kd_] - base_["ev_in"])), "gamma_prep": float(r["gamma"][kd_] - base_["gamma"]),
                "r_start": float(base_["r"]), "r_end_ramp": float(r["r"][kr_]), "r_end_prep": float(r["r"][kd_]),
                "rate_factor_end_prep": float(np.exp(-r["r"][kd_] / c.GAMMA_STAR)), "q_dwell": float(r["q"][kd_]),
                "Q_c_cycles_only": (-(r["ev_in"][ends] - r["ev_in"][kd_])).tolist(),
            }
        cont[b] = {
            "state_at_start_equals_rest_run": bool(abs(r["gamma"][k0 - 1] - a["gamma"][k0 - 1]) < 1e-15
                                                   and abs(r["r"][k0 - 1] - a["r"][k0 - 1]) < 1e-15),
            "Q_c_cumulative": comp.tolist(), "Q_c_per_cycle": np.diff(np.concatenate(([0.0], comp))).tolist(),
            "gamma_cumulative": (r["gamma"][ends] - r["gamma"][k0 - 1]).tolist(),
            "r_cycle_end": r["r"][ends].tolist(),
            "first_step_creep_rate": float((r["gamma"][k0] - r["gamma"][k0 - 1]) * spc),
            "first_ramp_gamma": float(r["gamma"][k0 + round(c.RAMP * spc) - 1] - r["gamma"][k0 - 1]),
            "violations": x["violations"], "dissipation_min": float(r["diss"].min()),
            "pp_min": float(r["pp"].min()), "q_max": float(r["q"].max()),
        }
        if prep is not None:
            cont[b]["prep"] = cont_prep
    out["continuation"] = cont
    qu = np.array(cont["U"]["Q_c_cumulative"])
    fu = np.array(cont["U"]["Q_c_per_cycle"])
    out["E"] = {b: {"cumulative": (np.array(cont[b]["Q_c_cumulative"]) / qu - 1.0).tolist(),
                    "per_cycle": (np.array(cont[b]["Q_c_per_cycle"]) / fu - 1.0).tolist()} for b in ("M", "R")}
    if prep is not None:
        # "per_cycle" of cycle 1 above includes the preparatory period; the split is given here
        pu = cont["U"]["prep"]
        for b in ("M", "R"):
            pb = cont[b]["prep"]
            cyc_b = np.diff(np.concatenate(([0.0], pb["Q_c_cycles_only"])))
            cyc_u = np.diff(np.concatenate(([0.0], pu["Q_c_cycles_only"])))
            out["E"][b] |= {
                "prep_ramp": pb["Q_c_ramp"] / pu["Q_c_ramp"] - 1.0, "prep_dwell": pb["Q_c_dwell"] / pu["Q_c_dwell"] - 1.0,
                "prep": pb["Q_c_prep"] / pu["Q_c_prep"] - 1.0, "single_standard_cycle": (cyc_b / cyc_u - 1.0).tolist(),
                "cumulative_cycles_only": (np.array(pb["Q_c_cycles_only"]) / np.array(pu["Q_c_cycles_only"]) - 1.0).tolist(),
                "rate_factor_ratio_start": float(np.exp(-(pb["r_start"] - pu["r_start"]) / c.GAMMA_STAR)),
                "rate_factor_ratio_end_prep": pb["rate_factor_end_prep"] / pu["rate_factor_end_prep"],
                "r_difference_end_prep_over_start": ((pu["r_end_prep"] - pb["r_end_prep"]) / (pu["r_start"] - pb["r_start"])
                                                     if pu["r_start"] != pb["r_start"] else float("nan")),  # L2: no difference
            }
    return out


def main() -> None:
    dst = Path(sys.argv[1])
    opt = dict(kv.split("=", 1) for kv in sys.argv[2:])
    prep = float(opt["prep"]) if "prep" in opt else None  # preparatory dwell
    res = {"parameters": c.summary() | {"A": c.frozen_a(), "lateral_stress": S_LAT, "rest_level": REST_LEVEL,
                                         "hold": HOLD, "rests": RESTS, "cycles": CYCLES, "prep": prep},
           "L3": analyse("L3", SPC, prep), "L2": analyse("L2", SPC, prep), "L3_160": analyse("L3", 160, prep)}
    dst.write_text(json.dumps(res, indent=1))
    for key in ("L3", "L2", "L3_160"):
        x = res[key]
        print(key, "rest:", json.dumps(x["rest"]))
        print(key, "states:", json.dumps({b: {k: round(v, 9) for k, v in s.items() if k in ("q", "gamma", "r", "ev_in")}
                                           for b, s in x["states"].items()}))
        if "recovery" in x:
            print(key, "recovery:", json.dumps(x["recovery"]))
        print(key, "rate factor:", json.dumps(x["rate_factor"]))
        for b in ("M", "R"):
            print(key, f"E({b}) cumulative, cycles 1 2 5 10:", [round(x["E"][b]["cumulative"][k - 1], 4) for k in (1, 2, 5, 10)],
                  "per cycle:", [round(x["E"][b]["per_cycle"][k - 1], 4) for k in (1, 2, 5, 10)])
            if prep is not None:
                e = x["E"][b]
                print(key, f"E({b}) prep ramp, dwell, whole prep:", [round(e[k], 4) for k in ("prep_ramp", "prep_dwell", "prep")],
                      "single standard cycles 1 2 5 10:", [round(e["single_standard_cycle"][k - 1], 4) for k in (1, 2, 5, 10)],
                      "cycles only cumulative 1 2 5 10:", [round(e["cumulative_cycles_only"][k - 1], 4) for k in (1, 2, 5, 10)],
                      "rate-factor ratio start, end of prep:", round(e["rate_factor_ratio_start"], 4), round(e["rate_factor_ratio_end_prep"], 4),
                      "r difference kept:", round(e["r_difference_end_prep_over_start"], 4))


if __name__ == "__main__":
    main()
