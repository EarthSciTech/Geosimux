"""Generate the component data and reference values with CoolProp.

Run in the Docker image (it needs CoolProp)::

    python3 -m pip install CoolProp   # if the image lacks it
    python3 tools/make_shale_fluid_data.py

Writes
* ``src/geosimux/fluids/data/shale_components.json``: T_c, p_c, ω, molar mass, critical volume
  (CoolProp reference values), the ideal-gas c*_p fit (cubic in T, 250–500 K, with its maximum
  relative error), the fitted volume translations and CO₂/N₂–hydrocarbon kᵢⱼ (least squares on
  ln ρ against CoolProp over 330–420 K, 5–70 MPa; residuals recorded), standard-condition
  densities of water and air (60 °F, 1 atm) and the n-decane liquid heat capacity used as the oil
  surrogate;
* ``tests/data/shale_fluid_reference.json``: CoolProp reference densities, enthalpies and
  Joule–Thomson coefficients of the test mixtures on the (p, T) grid of M-2/M-2c, and
  pure-component viscosities.

The mixture reference is CoolProp's HEOS mixture model (reference pure-fluid equations with the
GERG-2008 departure functions and reducing parameters where CoolProp has them), evaluated with
the phase imposed as gas (no flash). Points where CoolProp fails are stored as null.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

COOLPROP_NAMES = {
    "CH4": "Methane",
    "C2H6": "Ethane",
    "C3H8": "n-Propane",
    "iC4H10": "IsoButane",
    "nC4H10": "n-Butane",
    "nC5H12": "n-Pentane",
    "nC6H14": "n-Hexane",
    "N2": "Nitrogen",
    "CO2": "CarbonDioxide",
}
HYDROCARBONS = ("CH4", "C2H6", "C3H8", "iC4H10", "nC4H10", "nC5H12", "nC6H14")
T_FIT = np.arange(330.0, 421.0, 10.0)
P_FIT = np.array([5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]) * 1e6
T_REF_GRID = np.arange(290.0, 421.0, 10.0)
P_REF_GRID = P_FIT

TEST_MIXTURES: dict[str, dict[str, Any]] = {
    "CH4": {"resident": {"CH4": 1.0}, "injectant": {"CH4": 1.0}, "w": [0.0]},
    "CO2": {"resident": {"CO2": 1.0}, "injectant": {"CO2": 1.0}, "w": [0.0]},
    "CH4-CO2": {"resident": {"CH4": 1.0}, "injectant": {"CO2": 1.0}, "w": [0.25, 0.5, 0.75]},
    "lean": {
        "resident": {"CH4": 0.93, "C2H6": 0.05, "C3H8": 0.02},
        "injectant": {"CH4": 0.93, "C2H6": 0.05, "C3H8": 0.02},
        "w": [0.0],
    },
    "rich": {
        "resident": {"CH4": 0.60, "C2H6": 0.20, "C3H8": 0.12, "nC4H10": 0.08},
        "injectant": {"CH4": 0.60, "C2H6": 0.20, "C3H8": 0.12, "nC4H10": 0.08},
        "w": [0.0],
    },
    "CH4-rich": {
        "resident": {"CH4": 1.0},
        "injectant": {"CH4": 0.60, "C2H6": 0.20, "C3H8": 0.12, "nC4H10": 0.08},
        "w": [0.5],
    },
}
"""test mixtures (verification only)."""


def _cp() -> Any:
    import CoolProp

    return CoolProp


def mole_fractions(mix: dict[str, float], inj: dict[str, float], w: float, mm: dict[str, float]):
    m_r = sum(v * mm[k] for k, v in mix.items())
    m_i = sum(v * mm[k] for k, v in inj.items())
    nr, ni = (1.0 - w) / m_r, w / m_i
    names = sorted(set(mix) | set(inj))
    return {k: (nr * mix.get(k, 0.0) + ni * inj.get(k, 0.0)) / (nr + ni) for k in names}


def heos_state(x: dict[str, float]) -> Any:
    cp = _cp()
    names = list(x)
    st = cp.AbstractState("HEOS", "&".join(COOLPROP_NAMES[k] for k in names))
    if len(names) > 1:
        st.set_mole_fractions([x[k] for k in names])
    if len(names) > 1:  # pure fluids: phase determined by CoolProp (defect 2)
        st.specify_phase(cp.iphase_gas)
    return st


def reference_point(st: Any, p: float, t: float) -> dict[str, float] | None:
    cp = _cp()
    try:
        st.update(cp.PT_INPUTS, p, t)
        rho = st.rhomass()
        h = st.hmass()
        jt = st.first_partial_deriv(cp.iT, cp.iP, cp.iHmass)
    except Exception:
        return None
    if not np.isfinite([rho, h, jt]).all():
        return None
    return {"rho": rho, "h": h, "jt": jt}


def component_constants(mm_out: dict[str, float]) -> dict[str, dict[str, Any]]:
    cp = _cp()
    out: dict[str, dict[str, Any]] = {}
    tfit = np.linspace(250.0, 500.0, 51)
    for k, name in COOLPROP_NAMES.items():
        st = cp.AbstractState("HEOS", name)
        cp0 = []
        for t in tfit:
            st.update(cp.DmolarT_INPUTS, 1e-6, t)
            cp0.append(st.cp0molar())
        cp0 = np.array(cp0)
        coeffs = np.polyfit(tfit, cp0, 3)[::-1]
        fit = np.polyval(coeffs[::-1], tfit)
        out[k] = {
            "coolprop": name,
            "tc": cp.CoolProp.PropsSI("Tcrit", name),
            "pc": cp.CoolProp.PropsSI("pcrit", name),
            "omega": cp.CoolProp.PropsSI("acentric", name),
            "molar_mass": cp.CoolProp.PropsSI("molar_mass", name),
            "vc": 1.0 / cp.CoolProp.PropsSI("rhomolar_critical", name),
            "cp_coeffs": [float(c) for c in coeffs],
            "cp_fit_max_rel_err": float(np.max(np.abs(fit - cp0) / cp0)),
            "shift": 0.0,
        }
        mm_out[k] = out[k]["molar_mass"]
    return out


def _model(data_dict: dict[str, Any]):
    from geosimux.fluids.gas_mixture import (
        ComponentData,
        PengRobinsonMixture,
    )

    names = tuple(data_dict["components"])
    c = data_dict["components"]
    n = len(names)
    kij = np.zeros((n, n))
    for pair, v in data_dict["kij"].items():
        a, b = pair.split("-")
        kij[names.index(a), names.index(b)] = kij[names.index(b), names.index(a)] = v
    data = ComponentData(
        names=names,
        tc=np.array([c[k]["tc"] for k in names]),
        pc=np.array([c[k]["pc"] for k in names]),
        omega=np.array([c[k]["omega"] for k in names]),
        molar_mass=np.array([c[k]["molar_mass"] for k in names]),
        vc=np.array([c[k]["vc"] for k in names]),
        cp_coeffs=np.array([c[k]["cp_coeffs"] for k in names]),
        shift=np.array([c[k]["shift"] for k in names]),
        kij=kij,
    )
    return names, PengRobinsonMixture(data)


def _pr_ln_rho(data_dict: dict[str, Any], x: dict[str, float], p: np.ndarray, t: np.ndarray):
    names, eos = _model(data_dict)
    xv = np.zeros((len(names), p.size))
    for k, v in x.items():
        xv[names.index(k)] = v
    mmix = sum(v * data_dict["components"][k]["molar_mass"] for k, v in x.items())
    return np.log(mmix / eos.molar_volume(p, t, xv))


def _grid(x: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    st = heos_state(x)
    pp, tt, rr = [], [], []
    for t in T_FIT:
        for p in P_FIT:
            r = reference_point(st, p, t)
            if r is not None:
                pp.append(p)
                tt.append(t)
                rr.append(np.log(r["rho"]))
    return np.array(pp), np.array(tt), np.array(rr)


def fit_parameters(data_dict: dict[str, Any]) -> dict[str, Any]:
    from scipy.optimize import minimize_scalar

    report: dict[str, Any] = {"shift": {}, "kij": {}}
    for k in COOLPROP_NAMES:
        x = {k: 1.0}
        p, t, lr = _grid(x)
        vc = data_dict["components"][k]["vc"]

        def obj(c: float, k: str = k, x: dict = x, p=p, t=t, lr=lr) -> float:
            data_dict["components"][k]["shift"] = c
            return float(np.sum((_pr_ln_rho(data_dict, x, p, t) - lr) ** 2))

        res = minimize_scalar(obj, bounds=(-0.5 * vc, 0.5 * vc), method="bounded")
        data_dict["components"][k]["shift"] = float(res.x)
        r = _pr_ln_rho(data_dict, x, p, t) - lr
        report["shift"][k] = {"c": float(res.x), "max_abs_ln_err": float(np.max(np.abs(r)))}
    for light in ("CO2", "N2"):
        for hc in HYDROCARBONS:
            x = {light: 0.5, hc: 0.5}
            p, t, lr = _grid(x)
            if p.size < 10:
                report["kij"][f"{light}-{hc}"] = {"k": 0.0, "note": "too few one-phase points"}
                continue
            key = f"{light}-{hc}"

            def obj(kv: float, key: str = key, x: dict = x, p=p, t=t, lr=lr) -> float:
                data_dict["kij"][key] = kv
                return float(np.sum((_pr_ln_rho(data_dict, x, p, t) - lr) ** 2))

            res = minimize_scalar(obj, bounds=(-0.2, 0.3), method="bounded")
            data_dict["kij"][key] = float(res.x)
            r = _pr_ln_rho(data_dict, x, p, t) - lr
            report["kij"][key] = {"k": float(res.x), "max_abs_ln_err": float(np.max(np.abs(r)))}
    return report


def reference_values(mm: dict[str, float]) -> dict[str, Any]:
    cp = _cp()
    out: dict[str, Any] = {"grid": {"T": T_REF_GRID.tolist(), "p": P_REF_GRID.tolist()}}
    mixtures = {}
    for label, spec in TEST_MIXTURES.items():
        for w in spec["w"]:
            x = mole_fractions(spec["resident"], spec["injectant"], w, mm)
            st = heos_state(x)
            pts = []
            for t in T_REF_GRID:
                for p in P_REF_GRID:
                    r = reference_point(st, p, t)
                    pts.append(None if r is None else [p, t, r["rho"], r["h"], r["jt"]])
            mixtures[f"{label}@w={w}"] = {
                "resident": spec["resident"],
                "injectant": spec["injectant"],
                "w": w,
                "mole_fractions": x,
                "points": pts,
            }
    out["mixtures"] = mixtures
    visc = {}
    for k, name in COOLPROP_NAMES.items():
        pts = []
        for t in T_REF_GRID:
            for p in P_REF_GRID:
                try:
                    v = cp.CoolProp.PropsSI("V", "P", p, "T", t, name)
                    ph = cp.CoolProp.PhaseSI("P", p, "T", t, name)
                except Exception:
                    v, ph = None, "fail"
                pts.append([p, t, v, ph])
        visc[k] = pts
    out["viscosity"] = visc
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--data", type=Path, default=ROOT / "src/geosimux/fluids/data/shale_components.json"
    )
    ap.add_argument(
        "--reference", type=Path, default=ROOT / "tests/data/shale_fluid_reference.json"
    )
    a = ap.parse_args(argv)
    cp = _cp()
    mm: dict[str, float] = {}
    data: dict[str, Any] = {
        "provenance": {
            "generator": "tools/make_shale_fluid_data.py",
            "coolprop_version": cp.__version__,
            "date": _dt.datetime.now(_dt.UTC).isoformat(),
            "doc": "",
        },
        "components": component_constants(mm),
        "kij": {},
    }
    data["fit"] = fit_parameters(data)
    f60 = (60.0 - 32.0) / 1.8 + 273.15
    data["standard"] = {
        "T": f60,
        "p": 101325.0,
        "water_density": cp.CoolProp.PropsSI("Dmass", "T", f60, "P", 101325.0, "Water"),
        "air_density": cp.CoolProp.PropsSI("Dmass", "T", f60, "P", 101325.0, "Air"),
    }
    t_oil = np.arange(280.0, 431.0, 10.0)
    data["oil_surrogate"] = {
        "name": "n-Decane",
        "p": 30e6,
        "T": t_oil.tolist(),
        "cp": [cp.CoolProp.PropsSI("Cpmass", "T", t, "P", 30e6, "n-Decane") for t in t_oil],
    }
    a.data.parent.mkdir(parents=True, exist_ok=True)
    a.data.write_text(json.dumps(data, indent=1), encoding="utf-8")
    ref = reference_values(mm)
    ref["provenance"] = data["provenance"]
    a.reference.parent.mkdir(parents=True, exist_ok=True)
    a.reference.write_text(json.dumps(ref), encoding="utf-8")
    print("wrote", a.data, "and", a.reference)
    print("shift fit:", {k: round(v["max_abs_ln_err"], 4) for k, v in data["fit"]["shift"].items()})
    print(
        "kij fit:",
        {
            k: (round(v["k"], 4), round(v.get("max_abs_ln_err", -1), 4))
            for k, v in data["fit"]["kij"].items()
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
