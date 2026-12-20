"""Comparison with laboratory tests, case A: poroelastic and pore-volume response (L0).

Source: Pijnenburg et al. (2019), GFZ Data Services, doi:10.5880/fidgeo.2019.013; the archive's
processed columns ET [%], Pvol [%], S_P [MPa], S_Q [MPa] (0.5 s records) are used as published.

Linear model on increments over 30 s windows:  d(ET) = a_P d(S_P) + a_Q d(S_Q),
d(Pvol) = b_P d(S_P) + b_Q d(S_Q). Constants by least squares on the unloading windows of z24c;
no refit for the other specimens. Error = RMS(predicted - measured increment)/RMS(measured increment).

Usage: python3 cases/creep_test_comparisons/case_a.py "<01_Mechanical-data dir>" <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import openpyxl

WIN, TOL = 60, 0.05  # 60 records = 30 s; a stress measure "decreases" if it falls by more than TOL MPa
SHEETS = {"z24c": "z24c _40 MPa", "z24a": "z24a_80 MPa", "z24d": "z24d 20 MPa", "z24b": "z24b  5 MPa"}


def sheet(ws) -> dict:
    rows = ws.iter_rows(values_only=True)
    cols = None
    data = []
    for r in rows:
        if cols is None:
            if r[1] == "Time[s]":
                names = [str(x) for x in r]
                cols = [names.index(k) for k in ("Time[s]", "ET[%]", "Pvol[%]", "S_P[MPa]", "S_Q[MPa]")]
            continue
        v = [r[c] for c in cols]
        if all(isinstance(x, (int, float)) for x in v):
            data.append(v)
    a = np.array(data, float)
    return {"t": a[:, 0], "et": a[:, 1], "pv": a[:, 2], "sp": a[:, 3], "sq": a[:, 4]}


def windows(d: dict) -> dict:
    i = np.arange(0, len(d["t"]) - WIN, WIN)
    inc = {k: d[k][i + WIN] - d[k][i] for k in ("et", "pv", "sp", "sq")}
    unl = (inc["sp"] <= TOL) & (inc["sq"] <= TOL) & ((inc["sp"] < -TOL) | (inc["sq"] < -TOL))
    load = (inc["sp"] >= -TOL) & (inc["sq"] >= -TOL) & ((inc["sp"] > TOL) | (inc["sq"] > TOL))
    return {**inc, "unl": unl, "load": load}


def err(w: dict, c: dict, sel: np.ndarray) -> dict:
    """Post hoc: the archive records axial strain only in the deviatoric stages
    (ET = 0 while only S_P changes), so ET is modelled and scored on windows with a change of
    S_Q only, with the single constant a_Q; Pvol as pre-registered."""
    dev = sel & (np.abs(w["sq"]) > TOL)
    out = {"windows": int(sel.sum()), "windows_deviatoric": int(dev.sum())}
    pred = c["a"][1] * w["sq"][dev]
    out["et"] = float(np.sqrt(np.mean((pred - w["et"][dev]) ** 2)) / np.sqrt(np.mean(w["et"][dev] ** 2))) if dev.any() else None
    out["et_sum_ratio"] = float(np.abs(pred).sum() / np.abs(w["et"][dev]).sum()) if dev.any() else None
    pred = np.column_stack([w["sp"][sel], w["sq"][sel]]) @ np.array(c["b"])
    out["pv"] = float(np.sqrt(np.mean((pred - w["pv"][sel]) ** 2)) / np.sqrt(np.mean(w["pv"][sel] ** 2)))
    out["pv_sum_ratio"] = float(np.abs(pred).sum() / np.abs(w["pv"][sel]).sum())
    return out


def main(src: Path, out: Path) -> None:
    wb = openpyxl.load_workbook(src / "Triaxial_vessel/z24_21.5.xlsx", read_only=True, data_only=True)
    w = {k: windows(sheet(wb[v])) for k, v in SHEETS.items()}
    cal = w["z24c"]
    x = np.column_stack([cal["sp"][cal["unl"]], cal["sq"][cal["unl"]]])
    dv = cal["unl"] & (np.abs(cal["sq"]) > TOL)
    c = {"a": [0.0, float(np.sum(cal["sq"][dv] * cal["et"][dv]) / np.sum(cal["sq"][dv] ** 2))],
         "b": np.linalg.lstsq(x, cal["pv"][cal["unl"]], rcond=None)[0].tolist()}
    res = {"constants_percent_per_MPa": c, "specimens": {}}
    a_p, a_q = (v / 100.0 for v in c["a"])
    b_p, b_q = (v / 100.0 for v in c["b"])
    res["derived"] = {"E_unloading_MPa": 1.0 / a_q, "pore_compliance_hydrostatic_per_MPa": -b_p,
                      "pore_compliance_per_MPa_of_S_Q_at_constant_Pc": -(b_p / 3.0 + b_q),
                      "b_Q_over_b_P": b_q / b_p, "note": "Pvol is negative in compaction; an isotropic linear elastic solid has b_Q = 0"}
    for k in SHEETS:
        res["specimens"][k] = {"role": "calibration" if k == "z24c" else "held-out", "unloading": err(w[k], c, w[k]["unl"]),
                               "loading": err(w[k], c, w[k]["load"]), "all": err(w[k], c, w[k]["unl"] | w[k]["load"])}
    wr = openpyxl.load_workbook(src / "Hydrostatic_Rene_vessel/Hydrostatic experiments.xlsx", read_only=True, data_only=True)
    rows = [r for r in wr["n068_z24e_21.4"].iter_rows(min_row=12, values_only=True) if isinstance(r[0], (int, float)) and isinstance(r[6], (int, float))]
    pc, ev = np.array([r[0] for r in rows], float), -np.array([r[6] for r in rows], float) / 100.0
    dpc, dev = np.diff(pc), np.diff(ev)
    un = dpc < 0
    res["z24e_hydrostatic"] = {"points": len(pc), "pc_max": float(pc.max()), "strain_at_max": float(ev[np.argmax(pc)]),
                               "K_unloading_MPa_median": float(np.median(dpc[un] / dev[un])),
                               "K_unloading_below_45MPa": float(np.median((dpc[un] / dev[un])[pc[1:][un] < 45])),
                               "K_loading_first_to_40MPa_secant": float((40.0 - pc[0]) / (ev[np.argmax(pc >= 40)] - ev[0])),
                               "permanent_strain_fraction_at_end": float((ev[-1] - ev[0]) / (ev.max() - ev[0])), "pc_end": float(pc[-1])}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
