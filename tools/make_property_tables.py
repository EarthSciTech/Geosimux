"""Generate reference fluid-property tables with CoolProp (-6).

Run in the Docker image (it needs CoolProp)::

    python3 -m pip install CoolProp
    python3 tools/make_property_tables.py --out data/fluid_tables

Writes, per fluid and quantity, ``<fluid>_<quantity>.{npz,json}`` in the format of
``geosimux.fluids.tables.PropertyTable``: values and the derivatives ∂/∂p, ∂/∂T, ∂²/∂p∂T at the
grid nodes (exact from the equation of state where CoolProp provides them, central differences
for the transport properties), a validity mask (phase boundaries, near-critical band, failed
evaluations) and provenance. Each table also records a **midpoint check**: the Hermite
interpolant is compared with direct CoolProp evaluations at the centres of a sample of cells,
and the maximum relative errors are stored in the metadata.

``--backend ideal`` replaces CoolProp by an ideal gas (testing this script without CoolProp).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geosimux.fluids.tables import PropertyTable, TabulatedProperty  # noqa: E402

QUANTITIES = {
    "density": ("Dmass", "kg/m3", True),
    "enthalpy": ("Hmass", "J/kg", True),
    "viscosity": ("viscosity", "Pa s", False),
    "conductivity": ("conductivity", "W/(m K)", False),
    "heat_capacity": ("Cpmass", "J/(kg K)", False),
    "fugacity_coefficient": ("phi", "-", False),
}
"""quantity → (CoolProp output, units, exact EOS derivatives available).

``fugacity_coefficient`` is built only for the gases that dissolve by Henry's law (CH4, air); the other fluids keep their original quantity set."""

BASE_QUANTITIES = ("density", "enthalpy", "viscosity", "conductivity", "heat_capacity")
HENRY_GASES = ("CH4", "air")


@dataclass(frozen=True)
class FluidSpec:
    name: str
    coolprop: str
    p: np.ndarray
    t: np.ndarray
    phase: str
    notes: str


def _co2_p_grid() -> np.ndarray:
    """Log grid, refined between 5 and 20 MPa (pseudo-critical region of CO₂ storage)."""
    return np.unique(
        np.concatenate(
            [
                np.geomspace(1.0e5, 5.0e6, 61),
                np.geomspace(5.0e6, 2.0e7, 161),
                np.geomspace(2.0e7, 6.0e7, 41),
            ]
        )
    )


def _co2_t_grid() -> np.ndarray:
    """1.5 K spacing, refined to 0.2 K between 300 and 330 K (pseudo-critical line)."""
    return np.unique(
        np.concatenate(
            [
                np.linspace(273.15, 300.0, 19),
                np.linspace(300.0, 330.0, 151),
                np.linspace(330.0, 423.15, 63),
            ]
        )
    )


PSEUDO_CRITICAL_BAND = {"CO2": ((5.0e6, 2.0e7), (300.0, 330.0))}
"""(p range, T range) reported separately by the midpoint check."""


def specs() -> list[FluidSpec]:
    """Grids `[CHOICE]`: the ranges with margins."""
    return [
        FluidSpec(
            "CO2",
            "CO2",
            _co2_p_grid(),
            _co2_t_grid(),
            "non-aqueous (gas, liquid or supercritical CO2-rich fluid; one phase by convention)",
            "nodes within the liquid–vapour band (T < T_c, |p − p_sat| < max(0.05 p_sat, 0.1 MPa)) "
            "and within 2 K and 1 MPa of the critical point are excluded",
        ),
        FluidSpec(
            "H2",
            "Hydrogen",
            np.geomspace(1.0e5, 6.0e7, 81),
            np.linspace(253.15, 423.15, 69),
            "gas (normal hydrogen)",
            "no phase boundary in the range",
        ),
        FluidSpec(
            "CH4",
            "Methane",
            np.geomspace(5.0e4, 6.0e7, 81),
            np.linspace(253.15, 423.15, 69),
            "gas (methane; Setzmann & Wagner 1991 reference equation, doi:10.1063/1.555898)",
            "no phase boundary in the range (T > T_c = 190.6 K)",
        ),
        FluidSpec(
            "air",
            "Air",
            np.geomspace(1.0e4, 2.0e7, 71),
            # the table starts above 265.262 K: below that temperature the CoolProp air
            # conductivity switches on a critical-enhancement term with a square-root-type onset
            # (located by a fine scan); a Hermite table has one derivative per node and cannot
            # represent the slope jump. Builds with the kink inside the range failed SC-1
            # (4.8e-4; node at the kink 4.8e-3; clustered nodes 1.8e-3 in the full-cell check),
            # all kept on record. Range: 273-373 K.
            np.linspace(268.15, 423.15, 63),
            "gas (dry air as a pseudo-pure fluid; Lemmon et al. 2000, doi:10.1063/1.1285884)",
            "no phase boundary in the range (T > T_c = 132.5 K)",
        ),
        FluidSpec(
            "H2O_liquid",
            "Water",
            np.geomspace(1.0e5, 1.0e8, 91),
            np.linspace(273.16, 423.15, 76),
            "liquid water",
            "nodes with p < 1.05 p_sat(T) (vapour side) are excluded",
        ),
        FluidSpec(
            "H2O_vapour_ig",
            "Water",
            np.array([0.5, 1.0, 2.0, 4.0]),
            np.linspace(273.16, 473.15, 81),
            "water vapour at very low pressure (≈ ideal gas): vapour enthalpy h_v(T)",
            "the table is used at its lowest pressure only; the p dependence is ≈ 0",
        ),
    ]


class _CoolPropState:
    def __init__(self, fluid: str) -> None:
        import CoolProp

        self.CP = CoolProp
        self.AS = CoolProp.AbstractState("HEOS", fluid)
        self.version = CoolProp.__version__
        self.tc = self.AS.T_critical()
        self.pc = self.AS.p_critical()

    def p_sat(self, t: float) -> float:
        """Saturation pressure at T (T below the critical temperature)."""
        if not hasattr(self, "_sat"):
            self._sat = self.CP.AbstractState("HEOS", self.AS.fluid_names()[0])
        self._sat.update(self.CP.QT_INPUTS, 0.0, t)
        return float(self._sat.p())

    def values(self, quantity: str, p: float, t: float) -> tuple[float, float, float, float]:
        """Value, ∂/∂p|T, ∂/∂T|p, ∂²/∂p∂T at (p, T)."""
        CP, AS = self.CP, self.AS
        out, _, exact = QUANTITIES[quantity]
        if exact:
            AS.update(CP.PT_INPUTS, p, t)
            key = {"Dmass": CP.iDmass, "Hmass": CP.iHmass}[out]
            v = AS.keyed_output(key)
            dp = AS.first_partial_deriv(key, CP.iP, CP.iT)
            dt = AS.first_partial_deriv(key, CP.iT, CP.iP)
            dpdt = AS.second_partial_deriv(key, CP.iP, CP.iT, CP.iT, CP.iP)
            return v, dp, dt, dpdt

        def f(pp: float, tt: float) -> float:
            AS.update(CP.PT_INPUTS, pp, tt)
            return float(
                getattr(
                    AS,
                    {
                        "viscosity": "viscosity",
                        "conductivity": "conductivity",
                        "Cpmass": "cpmass",
                        "phi": "fugacity_coefficient",
                    }[out],
                )(*((0,) if out == "phi" else ()))
            )

        hp, ht = 1e-4 * p, 1e-3
        v = f(p, t)
        dp = (f(p + hp, t) - f(p - hp, t)) / (2 * hp)
        dt = (f(p, t + ht) - f(p, t - ht)) / (2 * ht)
        dpdt = (f(p + hp, t + ht) - f(p + hp, t - ht) - f(p - hp, t + ht) + f(p - hp, t - ht)) / (
            4 * hp * ht
        )
        return v, dp, dt, dpdt


class _IdealState:
    """Ideal-gas stand-in (tests of this script only)."""

    version = "ideal-gas stand-in"
    tc, pc = 1.0, 1.0

    def __init__(self, fluid: str) -> None:
        self.M = 0.044

    def p_sat(self, t: float) -> float:
        return 0.0

    def values(self, quantity: str, p: float, t: float) -> tuple[float, float, float, float]:
        c = self.M / 8.314462618
        if quantity == "density":
            return c * p / t, c / t, -c * p / t**2, -c / t**2
        if quantity == "enthalpy":
            return 850.0 * t, 0.0, 850.0, 0.0
        return 1e-5 * (t / 300.0) ** 0.7, 0.0, 0.7e-5 * (t / 300.0) ** -0.3 / 300.0, 0.0


def exclusion_mask(spec: FluidSpec, st: Any) -> np.ndarray:
    """Nodes excluded by construction (phase boundary, near-critical band); see FluidSpec.notes."""
    P, T = np.meshgrid(spec.p, spec.t, indexing="ij")
    out = np.zeros(P.shape, dtype=bool)
    if spec.name in ("CO2", "H2O_liquid"):
        psat = np.array([st.p_sat(float(t)) if t < st.tc else np.nan for t in spec.t])[None, :]
        if spec.name == "CO2":
            band = np.maximum(0.05 * psat, 1.0e5)
            out |= (st.tc > T) & (np.abs(P - psat) < band)
            out |= (np.abs(T - st.tc) < 2.0) & (np.abs(P - st.pc) < 1.0e6)
        else:
            out |= 1.05 * psat > P
    return out


def build(
    spec: FluidSpec, quantity: str, state_cls: Callable[[str], Any], n_check: int
) -> PropertyTable:
    st = state_cls(spec.coolprop)
    shape = (spec.p.size, spec.t.size)
    arr = {k: np.zeros(shape) for k in ("value", "dp", "dT", "dpdT")}
    valid = ~exclusion_mask(spec, st)
    failures = 0
    for i, p in enumerate(spec.p):
        for j, t in enumerate(spec.t):
            if not valid[i, j]:
                continue
            try:
                v = st.values(quantity, float(p), float(t))
            except Exception:  # CoolProp raises ValueError on failed flashes
                valid[i, j] = False
                failures += 1
                continue
            if not np.all(np.isfinite(v)):
                valid[i, j] = False
                failures += 1
                continue
            for k, x in zip(("value", "dp", "dT", "dpdT"), v, strict=True):
                arr[k][i, j] = x
    out, units, exact = QUANTITIES[quantity]
    tab = PropertyTable(
        quantity=quantity,
        units=units,
        p=spec.p,
        t=spec.t,
        valid=valid,
        p_axis="log",
        metadata={
            "fluid": spec.name,
            "source": "CoolProp HEOS backend"
            if state_cls is _CoolPropState
            else "ideal-gas stand-in",
            "source_fluid": spec.coolprop,
            "source_version": st.version,
            "coolprop_output": out,
            "derivatives": "exact (EOS)"
            if exact
            else "central differences (transport/heat capacity)",
            "phase": spec.phase,
            "exclusions": spec.notes,
            "failed_nodes": failures,
            "generated_utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generator": "tools/make_property_tables.py",
        },
        **arr,
    )
    tab.metadata["midpoint_check"] = midpoint_check(tab, st, quantity, n_check)
    if spec.name in PSEUDO_CRITICAL_BAND:
        tab.metadata["midpoint_check_pseudo_critical"] = midpoint_check(
            tab, st, quantity, n_check, band=PSEUDO_CRITICAL_BAND[spec.name]
        )
    return tab


def midpoint_check(
    tab: PropertyTable, st: Any, quantity: str, n: int, band: Any = None
) -> dict[str, Any]:
    """Max relative error of the interpolant at the centres of ``n`` random valid cells.

    With ``band = ((p_lo, p_hi), (T_lo, T_hi))`` only cells inside that band are sampled.
    """
    interp = TabulatedProperty(tab)
    rng = np.random.default_rng(12345)
    cells = np.argwhere(interp._cell_valid)
    if band is not None:
        (plo, phi), (tlo, thi) = band
        sel = (
            (tab.p[cells[:, 0]] >= plo)
            & (tab.p[cells[:, 0] + 1] <= phi)
            & (tab.t[cells[:, 1]] >= tlo)
            & (tab.t[cells[:, 1] + 1] <= thi)
        )
        cells = cells[sel]
    if cells.size == 0:
        return {"cells": 0}
    pick = cells[rng.choice(len(cells), size=min(n, len(cells)), replace=False)]
    x = np.log(tab.p)
    pm = np.exp(0.5 * (x[pick[:, 0]] + x[pick[:, 0] + 1]))
    tm = 0.5 * (tab.t[pick[:, 1]] + tab.t[pick[:, 1] + 1])
    ref = np.array(
        [st.values(quantity, float(a), float(b))[0] for a, b in zip(pm, tm, strict=True)]
    )
    got = interp.evaluate(pm, tm).value
    rel = np.abs(got - ref) / np.maximum(np.abs(ref), 1e-300)
    k = int(np.argmax(rel))
    return {
        "cells": len(pick),
        "max_rel_error": float(rel[k]),
        "p95_rel_error": float(np.percentile(rel, 95)),
        "worst_state_p_Pa_T_K": [float(pm[k]), float(tm[k])],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "fluid_tables")
    ap.add_argument("--backend", choices=("coolprop", "ideal"), default="coolprop")
    ap.add_argument("--check-cells", type=int, default=400)
    ap.add_argument("--only", nargs="*", default=None, help="fluid names to build")
    args = ap.parse_args()
    state_cls = _CoolPropState if args.backend == "coolprop" else _IdealState
    summary_path = args.out / "summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    for spec in specs():
        if args.only and spec.name not in args.only:
            continue
        if spec.name == "H2O_vapour_ig":
            quantities: tuple[str, ...] = ("enthalpy",)
        elif spec.name in HENRY_GASES:
            quantities = BASE_QUANTITIES + ("fugacity_coefficient",)
        else:
            quantities = BASE_QUANTITIES
        for q in quantities:
            tab = build(spec, q, state_cls, args.check_cells)
            stem = args.out / f"{spec.name}_{q}"
            tab.save(stem)
            summary[stem.name] = {
                "valid_fraction": float(np.mean(tab.valid)),
                "failed_nodes": tab.metadata["failed_nodes"],
                **tab.metadata["midpoint_check"],
            }
            print(stem.name, json.dumps(summary[stem.name]))
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
