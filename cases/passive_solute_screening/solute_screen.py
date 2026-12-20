"""Passive-solute screening: adequacy of the radial reduction against
the stored 3D runs, verification of the transport scheme, transport variants and the decision on
the null hypothesis H0-S. All limits were fixed before the runs.

The 3D outflows of ``hr_p3.json`` are integrals over the quarter-cylinder mesh; they are divided
by the mesh volume here, because the radial outflow is per unit bulk volume (correction made after
the first evaluation, in which this normalisation was missing; no limit changed).

Usage: ``CYL_AMEND=1 python solute_screen.py <dir with flow npz> <3D record json | -> <out json> [<3D mesh volume>]``

With ``-`` in place of the 3D record the comparison with the 3D runs is skipped; the radial
flow, the transport verification and the transport variants are still computed.
"""

from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "porous_viscoplastic_cylinder"))

import json
import sys
from pathlib import Path

import numpy as np

import cylinder_model as c
import solute_radial as R

DHAT = (1e-3, 1e-4, 1e-5)
VOL = 0.5  # per radian, unit height


def load(d: Path, name: str) -> dict:
    with np.load(d / f"{name}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def marks(fl: dict) -> dict:
    spc, kp = int(fl["spc"]), int(fl["k_prep"])
    return {"prep_ramp": round(c.RAMP * spc), "prep": kp} | {f"c{k + 1}": kp + (k + 1) * spc for k in range(R.CYCLES)}


def at_marks(fl: dict, key: str, rel: bool = True) -> dict:
    k0 = int(fl["k0"])
    base = fl[key][k0 - 1] if rel else 0.0
    return {n: float(fl[key][k0 + k - 1] - base) for n, k in marks(fl).items()}


def bessel_release(dt_hat: float, nterm: int = 400) -> float:
    z = [2.404825557695773, 5.520078110286311, 8.653727912911013, 11.791534439014281, 14.930917708487787,
         18.071063967910924, 21.21163662987926, 24.352471530749302, 27.493479132040253, 30.634606468431976]
    for n in range(11, nterm + 1):
        b = (n - 0.25) * np.pi
        z.append(b + 1 / (8 * b) - 124 / (3 * (8 * b) ** 3) + 120928 / (15 * (8 * b) ** 5))
    z = np.array(z)
    return float(1.0 - np.sum(4.0 / z**2 * np.exp(-dt_hat * z**2)))


def main() -> int:
    d, dst = Path(sys.argv[1]), Path(sys.argv[3])
    p3 = None if sys.argv[2] == "-" else json.loads(Path(sys.argv[2]).read_text())
    fl = {k: load(d, k) for k in ("L3_U", "L3_M", "L3_R", "L2_U", "L0_U", "L3_U_c", "L3_R_c")}
    out: dict = {"flow": {}, "adequacy": {}, "verification": {}, "transport": {}, "H0": {}}
    for k, f in fl.items():
        w = json.loads(str(f["worst"]))
        k0 = int(f["k0"])
        out["flow"][k] = {"nodes": int(len(f["r_nodes"])), "hw": float(f["hw"]), "steps": int(len(f["t"])), "newton_max": int(f["newton"].max()),
                          "wall_s": float(f["wall_s"]), **w, "s1_max_continuation": float(f["s1_max"][k0:].max()),
                          "p_max_continuation": float(f["p_max"][k0:].max()), "p_min": float(f["p_min"].min())}
    q1 = {k: at_marks(fl[k], "Q") for k in ("L3_U", "L3_M", "L3_R", "L2_U", "L0_U")}
    names = list(q1["L3_U"])
    cyc = [n for n in names if n.startswith("c")]
    qc1 = {k: {n: q1[k][n] - q1["L0_U"][n] for n in names} for k in ("L3_U", "L3_M", "L3_R", "L2_U")}
    e1 = {b: {n: qc1[f"L3_{b}"][n] / qc1["L3_U"][n] - 1.0 for n in names} for b in "MR"}
    out["radial"] = {"Q": q1, "Q_c": qc1, "E": e1}
    # ---- adequacy against the 3D R/12 runs (skipped when no 3D record is given: argument "-")
    if p3 is None:
        out["adequacy"] = {"skipped": "no 3D record given"}
    else:
        vol3 = float(sys.argv[4])
        out["volume_3d_mesh"] = vol3
        E3, runs3 = p3["E"]["R12"], p3["runs"]
        Q3 = {k: {n: x / vol3 for n, x in v.items()} for k, v in p3["Q"]["R12"].items()}
        Qc3 = {k: {n: x / vol3 for n, x in v.items()} for k, v in p3["Q_c"]["R12"].items() if k != "share_of_total_outflow"}
        ad: dict = {"Q": {}, "Q_c": {}, "E": {}, "state": {}, "p_max": {}}
        ok = True
        for k in q1:
            dev = {n: q1[k][n] / Q3[k][n] - 1.0 for n in names if n != "prep_ramp"}
            ad["Q"][k] = {"max_abs_rel": max(abs(v) for v in dev.values()), "at_marks": dev, "pass": max(abs(v) for v in dev.values()) <= 0.02}
            ok &= ad["Q"][k]["pass"]
        for k in qc1:
            dev = {n: qc1[k][n] / Qc3[k][n] - 1.0 for n in cyc}
            ad["Q_c"][k] = {"max_abs_rel": max(abs(v) for v in dev.values()), "c2": dev["c2"], "c10": dev["c10"], "pass": max(abs(v) for v in dev.values()) <= 0.03}
            ok &= ad["Q_c"][k]["pass"]
        for lbl, b, n in (("E_2(R)", "R", "c2"), ("E_2(M)", "M", "c2"), ("E_10(R)", "R", "c10")):
            v1, v3 = e1[b][n], E3[f"L3_{b}"]["cumulative"][n]
            ad["E"][lbl] = {"radial": v1, "3D": v3, "difference_points": 100 * (v1 - v3), "pass": abs(v1 - v3) <= 0.01}
            ok &= ad["E"][lbl]["pass"]
        for k in ("L3_U", "L3_M", "L3_R"):
            f, r3 = fl[k], runs3[f"R12_{k}"]
            k0, mk = int(f["k0"]), marks(f)
            rows = {}
            for key, k3 in (("gamma", "gamma_mean"), ("r", "r_mean")):
                rows[key] = {"start": f[key][k0 - 1] / r3["start"][k3] - 1.0,
                             "c2": f[key][k0 + mk["c2"] - 1] / r3["ends"]["c2"][k3] - 1.0,
                             "c10": f[key][k0 + mk["c10"] - 1] / r3["ends"]["c10"][k3] - 1.0}
            worst = max(abs(v) for row in rows.values() for v in row.values())
            ad["state"][k] = {"relative_deviation": rows, "max_abs_rel": float(worst), "pass": bool(worst <= 0.01)}
            ok &= ad["state"][k]["pass"]
        for k in ("L3_U", "L3_M", "L3_R", "L2_U", "L0_U"):
            v1, v3 = out["flow"][k]["p_max_continuation"], runs3[f"R12_{k}"]["pressure_extremes"]["max"]["value"]
            ad["p_max"][k] = {"radial": v1, "3D": v3, "rel": v1 / v3 - 1.0, "pass": abs(v1 / v3 - 1.0) <= 0.03}
            ok &= ad["p_max"][k]["pass"]
        ad["pass"] = bool(ok)
        out["adequacy"] = ad
    # ---- verification of the transport scheme
    ver: dict = {}
    t = R.transport(fl["L3_R"], 1e-4, "B2", 8, "full", c_in=1.0)
    ver["constant"] = {"max_abs_c_minus_1": float(max(abs(t["c_max"] - 1.0), abs(t["c_min"] - 1.0))), "release_is_outflow_only": True}
    ver["constant"]["pass"] = ver["constant"]["max_abs_c_minus_1"] <= 1e-10
    ver["fluid_nodal_balance"] = {k: v["bal"] for k, v in out["flow"].items()}
    ver["fluid_nodal_balance_pass"] = all(v <= 1e-12 for v in ver["fluid_nodal_balance"].values())
    bes = {}
    for dh, lim in ((1e-3, 0.01), (1e-4, 0.01), (1e-5, 0.03)):
        td = R.transport(fl["L3_U"], dh, "B1", 8, "diffusion")
        num, ref = float(td["release"][-1]), bessel_release(dh * 11.0)
        bes[str(dh)] = {"numerical": num, "bessel": ref, "rel": num / ref - 1.0, "limit": lim, "pass": abs(num / ref - 1.0) <= lim}
    ver["bessel"] = bes
    out["verification"] = ver
    # ---- transport variants
    M0v = None
    res: dict = {}
    defect, cmin, cmax = 0.0, 1.0, 0.0
    for dh in DHAT:
        for k in ("L3_U", "L3_M", "L3_R", "L2_U", "L0_U"):
            t = R.transport(fl[k], dh, "B1", 8)
            M0v = t["M0"] / VOL
            defect, cmin, cmax = max(defect, t["defect_over_M0"]), min(cmin, t["c_min"]), max(cmax, t["c_max"])
            res[f"B1_{dh}_{k}"] = {n: float(t["release"][kk - 1]) for n, kk in marks(fl[k]).items()} | {"wall_cv": t["wall_cv_release"]}
        td = R.transport(fl["L3_U"], dh, "B1", 8, "diffusion")
        res[f"B1_{dh}_diffusion_only"] = {n: float(td["release"][kk - 1]) for n, kk in marks(fl["L3_U"]).items()}
        for k, tag in (("L3_U_c", "coarse"), ("L3_R_c", "coarse")):
            t = R.transport(fl[k], dh, "B1", 8)
            res[f"B1_{dh}_{k}"] = {n: float(t["release"][kk - 1]) for n, kk in marks(fl[k]).items()}
        for k in ("L3_U", "L3_R"):
            t = R.transport(fl[k], dh, "B1", 4)
            res[f"B1_{dh}_{k}_sub4"] = {n: float(t["release"][kk - 1]) for n, kk in marks(fl[k]).items()}
    for k in ("L3_U", "L3_M", "L3_R", "L2_U", "L0_U", "L3_U_c", "L3_R_c"):
        t = R.transport(fl[k], 1e-4, "B2", 8)
        defect, cmin, cmax = max(defect, t["defect_over_M0"]), min(cmin, t["c_min"]), max(cmax, t["c_max"])
        res[f"B2_0.0001_{k}"] = {n: float(t["release"][kk - 1]) for n, kk in marks(fl[k]).items()}
    for k in ("L3_U", "L3_R"):
        t = R.transport(fl[k], 1e-4, "B2", 4)
        res[f"B2_0.0001_{k}_sub4"] = {n: float(t["release"][kk - 1]) for n, kk in marks(fl[k]).items()}
    out["transport"] = {"release_fraction": res, "inventory_per_bulk_volume": M0v}
    ver["mass_balance"] = {"max_defect_over_M0": defect, "pass": defect <= 1e-10}
    ver["bounds"] = {"c_min": cmin, "c_max": cmax, "pass": cmin >= -1e-12 and cmax <= 1.0 + 1e-12}
    ver["pass"] = bool(ver["constant"]["pass"] and ver["fluid_nodal_balance_pass"] and ver["mass_balance"]["pass"] and ver["bounds"]["pass"]
                       and all(v["pass"] for v in bes.values()))
    # ---- H0-S
    h0: dict = {"cases": {}}
    dq = {b: {n: q1[f"L3_{b}"][n] - q1["L3_U"][n] for n in names} for b in "MR"}
    dq_c = {n: (at_marks(fl["L3_R_c"], "Q")[n] - at_marks(fl["L3_U_c"], "Q")[n]) for n in names}
    rejects_b1 = 0
    for case in [f"B1_{dh}" for dh in DHAT] + ["B2_0.0001"]:
        row = {}
        rej = False
        for n in ("prep", "c2", "c5", "c10"):
            dm = {b: (res[f"{case}_L3_{b}"][n] - res[f"{case}_L3_U"][n]) * M0v for b in "MR"}
            dm_c = (res[f"{case}_L3_R_c"][n] - res[f"{case}_L3_U_c"][n]) * M0v
            dm_s = (res[f"{case}_L3_R_sub4"][n] - res[f"{case}_L3_U_sub4"][n]) * M0v
            u = max(abs(dm_c - dm["R"]), abs(dm_s - dm["R"]))
            row[n] = {"dM_R": dm["R"], "dM_M": dm["M"], "dQ_R": dq["R"][n], "dQ_M": dq["M"][n], "A_R": dm["R"] / dq["R"][n], "A_M": dm["M"] / dq["M"][n],
                      "u": u, "u_mesh": abs(dm_c - dm["R"]), "u_substep": abs(dm_s - dm["R"]),
                      "dM_R_over_inventory": dm["R"] / M0v, "dM_R_over_release_U": dm["R"] / (res[f"{case}_L3_U"][n] * M0v),
                      "release_U": res[f"{case}_L3_U"][n], "release_R": res[f"{case}_L3_R"][n],
                      "dM_L2_minus_L0": (res[f"{case}_L2_U"][n] - res[f"{case}_L0_U"][n]) * M0v,
                      "dM_U_minus_L0": (res[f"{case}_L3_U"][n] - res[f"{case}_L0_U"][n]) * M0v}
            if n in ("c2", "c10"):
                rej |= bool(dm["R"] > 1.1 * dq["R"][n] + 3 * u or dm["R"] < -3 * u)
        h0["cases"][case] = {"marks": row, "reject": rej}
        if case.startswith("B1"):
            rejects_b1 += int(rej)
    h0["rejected"] = bool(rejects_b1 >= 2 or h0["cases"]["B2_0.0001"]["reject"])
    h0["usable"] = bool(p3 is not None and out["adequacy"]["pass"] and ver["pass"])
    out["H0"] = h0
    dst.write_text(json.dumps(out, indent=1, default=float))
    if p3 is not None:
        print("adequacy pass", ad["pass"], {k: v["pass"] for k, v in ad["Q"].items()}, {k: v["pass"] for k, v in ad["Q_c"].items()},
              {k: (round(v["difference_points"], 3), v["pass"]) for k, v in ad["E"].items()}, {k: v["pass"] for k, v in ad["state"].items()},
              {k: v["pass"] for k, v in ad["p_max"].items()})
    print("verification pass", ver["pass"], ver["constant"], ver["mass_balance"], ver["bounds"], {k: (round(v["rel"], 4), v["pass"]) for k, v in bes.items()})
    print("H0 rejected", h0["rejected"], {k: v["reject"] for k, v in h0["cases"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
