"""Comparison with laboratory tests, case A2: stress relaxation of Slochteren sandstone.

Source: Pijnenburg et al. (2018), GFZ Data Services, doi:10.5880/fidgeo.2018.005 (raw logger
files of the Heard vessel; originals not modified).

Usage:
  prep: python3 cases/creep_test_comparisons/fit_a2.py prep "<Mechanical data dir>" <out dir>
  fit : PYTHONPATH=src:cases/creep_test_comparisons python3 cases/creep_test_comparisons/fit_a2.py fit <out dir> <law> <out.json> [L0 mm]
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

AREA = np.pi * 25.0**2 / 4.0 / 1000.0  # kN per MPa (25 mm diameter)
SIGMA_REF, NU, NOBS = 40.0, 0.2, 200
CAL_SPEC, CAL_Q = "Sw02a", (30, 40)
SPECIMENS = ["Sw02a", "Sg05c", "Sw07a", "Sg10a", "Sw11b", "Sw09b", "Sw13a"]
STARTS = {"L1": [(-9.0, 10.0), (-8.0, 20.0), (-10.0, 5.0)],
          "L2": [(-7.0, 10.0, -4.0), (-6.0, 20.0, -4.5), (-8.0, 5.0, -3.5)],
          "L3": [(-7.0, 10.0, -4.0, 5.0), (-6.0, 20.0, -4.5, 4.5), (-8.0, 5.0, -3.5, 6.0)]}


def distortion(f: np.ndarray | float):
    """Apparatus distortion [mm] of the Heard vessel (archive data description, section 5).

    ``f`` is the differential internal force [kN], negative in compression (the
    2019 archive of the same laboratory defines the internal force as "additional to the
    confining pressure" and gives the same polynomial with zero distortion at zero force).
    """
    return (-2.45813e-12 * f**6 - 8.16548e-10 * f**5 - 1.08696e-07 * f**4 - 7.46668e-06 * f**3
            - 2.86286e-04 * f**2 - 1.26514e-02 * f + 8.30035e-03)


def read(path: Path) -> dict:
    lines = path.read_text(encoding="latin1").split("\n")
    h = next(i for i, l in enumerate(lines[:12]) if l.startswith("Row"))
    m = re.match(r"(\d+)_(\d+)_(\d+)", path.name)
    day = datetime(int(m.group(3)), int(m.group(1)), int(m.group(2)))
    t, rows, prev = [], [], None
    for l in lines[h + 1:]:
        c = l.split("\t")
        if len(c) < 10:
            continue
        try:
            ck = datetime.strptime(c[1].strip(), "%I:%M:%S.%f %p")
            v = [float(x) for x in (c[2], c[3], c[4], c[8])]
        except ValueError:
            continue
        cur = day.replace(hour=ck.hour, minute=ck.minute, second=ck.second, microsecond=ck.microsecond)
        if prev is not None and cur < prev - timedelta(hours=1):
            day += timedelta(days=1)
            cur += timedelta(days=1)
        prev = cur
        t.append(cur.timestamp())
        rows.append(v)
    a = np.array(rows)
    return {"t": np.array(t), "F": a[:, 0], "d": a[:, 1], "pc": a[:, 2], "pp": a[:, 3]}


def block(x: np.ndarray, n: int) -> np.ndarray:
    m = len(x) // n
    return np.median(x[: m * n].reshape(m, n), axis=1) if m > 1 else np.array([np.median(x)])


def prep(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    summ = {}
    for sp in SPECIMENS:
        files = sorted((src / sp).glob("*.txt"))
        recs = []
        for f in files:
            r = read(f)
            kind = "hold" if re.search(r"_(hold|creep)\.txt$", f.name) else "load"
            recs.append((r["t"][0], f.name, kind, r))
        recs.sort(key=lambda x: x[0])
        f0 = {}
        segs, t0 = [], recs[0][0]
        for _, name, kind, r in recs:
            pc = round(float(np.median(r["pc"])))
            if pc not in f0:  # internal force at zero differential stress: start of the first file at this Pc
                f0[pc] = float(np.mean(r["F"][:5]))
            dtm = float(np.median(np.diff(r["t"]))) or 1.0
            nb = max(1, int(round((60.0 if kind == "hold" else 2.0) / max(dtm, 1e-3))))
            seg = {k: block(r[k], nb) for k in ("t", "F", "d", "pc", "pp")}
            seg["q"] = (f0[pc] - seg["F"]) / AREA
            qn = re.search(r" n\d+s?(?:_S1R)?_(8|15)_(\d+)", name)
            segs.append({"name": name, "kind": kind, "q_nominal": int(qn.group(2)) if qn else None,
                         **{k: (v - t0 if k == "t" else v) for k, v in seg.items()}, "pcn": pc})
        # Young modulus (post hoc): reloading branch of every step-loading file at
        # 25 MPa confining pressure (names *_15_30 ... *_15_50): linear fit of q against corrected
        # sample shortening over the first 60 % of the stress increment; median over the files.
        slopes = []
        for s in segs:
            if s["kind"] != "load" or s["pcn"] != 25 or s["q_nominal"] in (None, 22) or "final" in s["name"] or "cycl" in s["name"]:
                continue
            q = s["q"]
            i1 = int(np.argmax(q))
            sel = (np.arange(len(q)) <= i1) & (q >= q[0] + 0.05 * (q[i1] - q[0])) & (q <= q[0] + 0.6 * (q[i1] - q[0]))
            if sel.sum() >= 5 and q[i1] - q[0] > 1.5:
                short = s["d"][sel] - distortion(-q[sel] * AREA)
                slopes.append(float(np.polyfit(short, q[sel], 1)[0]))
        slope = float(np.median(slopes))  # MPa per mm of sample shortening
        np.savez_compressed(dst / f"{sp}.npz", meta=json.dumps({"f0": f0, "slope_mpa_per_mm": float(slope),
                            "segs": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()} for s in segs]}))
        holds = [(s["name"], s["pcn"], round(float(s["q"][0]), 2), round(float(s["q"][-1] - s["q"][0]), 2),
                  round(float((s["t"][-1] - s["t"][0]) / 3600), 1), round(float(s["d"][-1] - s["d"][0]), 4)) for s in segs if s["kind"] == "hold"]
        summ[sp] = {"f0": f0, "slope_mpa_per_mm": float(slope), "modulus_slopes": slopes,
                    "n_files": len(segs), "holds": holds}
        print(sp, f0, round(slope, 1), "E(52.5 mm) %.0f MPa" % (slope * 52.5), [round(x * 52.5 / 1000, 1) for x in slopes], flush=True)
        for h in holds:
            print("   ", h, flush=True)
    (dst / "summary.json").write_text(json.dumps(summ, indent=1))


def load(d: Path, sp: str, l0: float, refine: int = 1) -> dict:
    meta = json.loads(str(np.load(d / f"{sp}.npz")["meta"]))
    young = meta["slope_mpa_per_mm"] * l0
    t, ctrl, obs = [], [], []
    for s in meta["segs"]:
        ts, q, dd, F = (np.array(s[k]) for k in ("t", "q", "d", "F"))
        plat = np.array(s["pc"]) - np.array(s["pp"])
        if s["kind"] == "hold":
            k = np.unique(np.concatenate(([0], np.round(np.logspace(0, np.log10(len(ts) - 1), 210 * refine)).astype(int))))
        else:
            k = np.unique(np.linspace(0, len(ts) - 1, 60 * refine).astype(int))
        k = k[(ts[k] > (t[-1] if t else -1.0))]
        if s["kind"] == "hold":
            i0 = len(t)
            for j in k:
                t.append(ts[j]); ctrl.append(("relax", dd[j], plat[j], max(q[j], 0.0)))
            # post hoc: holds with a stress change below 0.3 MPa (three times the stated
            # sensor noise) have no usable normalisation and are listed but not scored
            if s["pcn"] == 25 and ts[-1] - ts[0] > 3600 and len(k) > 5 and abs(q[-1] - q[k[0]]) >= 0.3:
                to = np.logspace(np.log10(60.0), np.log10(ts[-1] - ts[k[0]]), NOBS)
                obs.append({"name": s["name"], "q_nominal": s["q_nominal"], "i0": i0, "t0": ts[k[0]], "to": to,
                            "q0": float(q[k[0]]), "y": np.interp(ts[k[0]] + to, ts, q) - q[k[0]],
                            "piston_drift_mm": float(dd[-1] - dd[k[0]])})
        else:
            for j in k:
                t.append(ts[j]); ctrl.append(("stress", max(q[j], 0.0), plat[j] + max(q[j], 0.0) / 3.0))
    return {"name": sp, "t": np.array(t), "ctrl": ctrl, "obs": obs, "young": young, "f0": meta["f0"]}


def fast(par: dict, law: str, te: dict, l0: float) -> np.ndarray:
    """Scalar integration of the sequence (search only); returns q at the nodes."""
    import creep_point as P

    a, n = par["a"], par["n"]
    gs, tau = par.get("gamma_star", 1.0), par.get("tau_r")
    hard = law in ("L2", "L3")
    t, ctrl, E = te["t"], te["ctrl"], te["young"]
    f25 = te["f0"]
    qs = np.zeros(len(t))
    gam = r = eca = 0.0
    ref = None
    q = ctrl[0][1] if ctrl[0][0] == "stress" else ctrl[0][3]
    for i in range(len(t)):
        dt = 0.0 if i == 0 else t[i] - t[i - 1]
        c = ctrl[i]
        k = 1.0 + dt / tau if (law == "L3" and tau) else 1.0

        def inc(qq: float) -> float:
            return P.creep_increment(a * (max(qq, 0.0) / SIGMA_REF) ** n, dt, r, k * gs, hard)

        if c[0] == "stress":
            ref = None
            q = c[1]
            dg = inc(q)
        else:
            if ref is None:
                ref = (q, eca, c[1])

            def res(qq: float) -> float:
                return (l0 * ((qq - ref[0]) / E + eca + inc(qq) - ref[1]) + distortion(-qq * AREA)
                        - distortion(-ref[0] * AREA) - (c[1] - ref[2]))

            x0, x1 = q, q * (1 - 1e-4) - 1e-6
            r0, r1 = res(x0), res(x1)
            for _ in range(60):
                if abs(r1) < 1e-11 or r1 == r0:
                    break
                x2 = x1 - r1 * (x1 - x0) / (r1 - r0)
                x2 = min(max(x2, 0.0), 2.0 * max(ref[0], 1.0))
                x0, r0, x1, r1 = x1, r1, x2, res(x2)
            q = x1
            dg = inc(q)
        gam += dg
        r = (r + dg) / k if hard else gam
        eca += dg
        qs[i] = q
    return qs


def production(par: dict, law: str, te: dict, l0: float) -> np.ndarray:
    import creep_point as P

    m = P.make(law, te["young"], NU, SIGMA_REF, **par)
    ctrl = [c if c[0] == "stress" else ("relax", c[1], c[2]) for c in te["ctrl"]]
    return P.run(m, te["t"], ctrl, l0=l0, force=lambda q: -q * AREA, dist=distortion)["q"]


def score(qs: np.ndarray, te: dict) -> list[dict]:
    out = []
    for ob in te["obs"]:
        ym = np.interp(ob["t0"] + ob["to"], te["t"], qs) - np.interp(ob["t0"], te["t"], qs)
        out.append({"specimen": te["name"], "hold": ob["name"], "q_nominal": ob["q_nominal"], "q0": ob["q0"],
                    "nrmse": float(np.sqrt(np.mean((ym - ob["y"]) ** 2)) / abs(ob["y"][-1])), "ratio": float(ym[-1] / ob["y"][-1]),
                    "drop_data": float(ob["y"][-1]), "drop_model": float(ym[-1]), "dur_h": float(ob["to"][-1] / 3600),
                    "piston_drift_mm": ob["piston_drift_mm"],
                    "curve": {"t": ob["to"].tolist(), "data": ob["y"].tolist(), "model": ym.tolist()}})
    return out


def unpack(x: np.ndarray, law: str) -> dict | None:
    par = {"a": 10.0 ** x[0], "n": float(x[1])}
    if not 1.0 <= par["n"] <= 60.0 or not -40 < x[0] < 5:
        return None
    if law in ("L2", "L3"):
        if not -6.0 <= x[2] <= 0.0:
            return None
        par["gamma_star"] = 10.0 ** x[2]
    if law == "L3":
        if not 3.0 <= x[3] <= 9.0:
            return None
        par["tau_r"] = 10.0 ** x[3]
    return par


def fit(d: Path, law: str, out: Path, l0: float) -> None:
    import creep_point as P

    cal = load(d, CAL_SPEC, l0)

    def obj(x: np.ndarray) -> float:
        par = unpack(x, law)
        if par is None:
            return 1e6
        try:
            s = score(fast(par, law, cal, l0), cal)
        except Exception:
            return 1e6
        v = sum(z["nrmse"] ** 2 for z in s if z["q_nominal"] in CAL_Q)
        return float(v) if np.isfinite(v) else 1e6

    best, fits = None, []
    for s in STARTS[law]:
        x, f, ne = P.nelder_mead(obj, np.array(s), step=0.4, iters=250)
        fits.append({"start": list(s), "x": x.tolist(), "objective": f, "evaluations": ne})
        print(law, s, x, f, ne, flush=True)
        if best is None or f < best[1]:
            best = (x, f)
    par = unpack(best[0], law)
    res = {"law": law, "l0_mm": l0, "sigma_ref": SIGMA_REF, "parameters": par, "objective": best[1], "fits": fits, "results": [], "young": {}}
    dmax, rmax = 0.0, 0.0
    for sp in SPECIMENS:
        te = load(d, sp, l0)
        sp_prod = score(production(par, law, te, l0), te)
        sp_fast = score(fast(par, law, te, l0), te)
        te3 = load(d, sp, l0, 3)
        sp_fine = score(production(par, law, te3, l0), te3)
        dmax = max(dmax, max(abs(a["nrmse"] - b["nrmse"]) for a, b in zip(sp_prod, sp_fast)))
        rmax = max(rmax, max(abs(a["nrmse"] - b["nrmse"]) for a, b in zip(sp_prod, sp_fine)))
        for z in sp_prod:
            z["role"] = ("calibration" if (sp == CAL_SPEC and z["q_nominal"] in CAL_Q) else
                         "held-out stage" if sp == CAL_SPEC else "held-out specimen")
        res["results"] += sp_prod
        res["young"][sp] = te["young"]
        for z in sp_prod:
            print(law, sp, z["q_nominal"], "q0 %.1f drop data %.2f model %.2f nrmse %.3f ratio %.3f %s" % (z["q0"], z["drop_data"], z["drop_model"], z["nrmse"], z["ratio"], z["role"]), flush=True)
    res["search_vs_production_max_diff_nrmse"], res["refinement_max_change_nrmse"] = dmax, rmax
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print("fast-vs-production", dmax, "refinement", rmax)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        fit(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else 52.5)
