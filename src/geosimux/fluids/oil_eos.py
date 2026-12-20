"""Peng–Robinson oil characterisation, two-phase flash and black-oil reduction.

The Duvernay volatile oil of Hamdi et al. (2018, 2021): seven pseudo-components, tuned PR (1976)
parameters and kᵢⱼ (``data/shale/hamdi_duvernay.json``). Offline use only: the flow model sees
the pure-gas solubilities H_κ(p, T) tabulated from this module, never a flash.

Conventions: SI units (Pa, K, mol, kg); mole-fraction vectors in the order of
``ComponentData.names``; the Table 2 volume shifts read as dimensionless Péneloux shifts,
cᵢ = sᵢ bᵢ (`[CHOICE]`, checked by U-5a).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from geosimux.fluids.constants import GAS_CONSTANT
from geosimux.fluids.gas_mixture import (
    OMEGA_B,
    ComponentData,
    GasMixtureError,
    PengRobinsonMixture,
)

FloatArray = NDArray[np.float64]

DATA_FILE = Path(__file__).resolve().parents[3] / "data" / "shale" / "hamdi_duvernay.json"
ATM = 101325.0
PSI = 6894.757293168
"""Pa per psi."""
STANDARD = (14.696 * PSI, (60.0 - 32.0) / 1.8 + 273.15)
"""Stock-tank / standard conditions (14.696 psia, 60 °F)."""
WATER_DENSITY_60F = 999.016
"""Density of water at 60 °F and 1 atm [kg/m³] (API gravity reference)."""
AIR_MOLAR_MASS = 0.028964
"""Molar mass of dry air [kg/mol] (gas gravity reference)."""


def load_duvernay(path: Path | None = None) -> tuple[ComponentData, FloatArray]:
    """The tuned EOS (Hamdi et al. 2018, Tables 2–3) and the in-situ composition (Hamdi et al.
    2021, Table 1, normalised)."""
    d = json.loads((DATA_FILE if path is None else path).read_text(encoding="utf-8"))
    e = d["eos_hamdi2018"]
    t2 = e["table2"]
    names = tuple(e["components"])
    n = len(names)
    tc = np.asarray(t2["tc_K"], dtype=np.float64)
    pc = np.asarray(t2["pc_atm"], dtype=np.float64) * ATM
    b = OMEGA_B * GAS_CONSTANT * tc / pc
    data = ComponentData(
        names=names,
        tc=tc,
        pc=pc,
        omega=np.asarray(t2["omega"], dtype=np.float64),
        molar_mass=np.asarray(t2["mw"], dtype=np.float64) * 1e-3,
        vc=np.asarray(t2["vc_l_per_mol"], dtype=np.float64) * 1e-3,
        cp_coeffs=np.zeros((n, 4)),
        shift=np.asarray(t2["volume_shift"], dtype=np.float64) * b,
        kij=np.asarray(e["table3_kij"], dtype=np.float64),
        provenance={"source": e["source"]["doi"], "composition": d["source"]["doi"]},
    )
    comp = d["oil"]["composition_table1_mol_percent"]
    z = np.array([comp[k] for k in names], dtype=np.float64)
    return data, z / z.sum()


@dataclass(frozen=True)
class FlashResult:
    """Outcome of a PT flash: vapour mole fraction β, liquid x and vapour y compositions.

    For a single-phase feed β is 0 (liquid-like root) or 1 (vapour-like root) and x = y = z."""

    beta: float
    x: FloatArray
    y: FloatArray
    two_phase: bool


class OilEOS:
    """PR model with flash, bubble point, density and separator train."""

    def __init__(self, data: ComponentData) -> None:
        self.data = data
        self.pr = PengRobinsonMixture(data, extrapolate_kappa=True)

    def composition(self, parts: dict[str, float]) -> FloatArray:
        """Normalised mole-fraction vector from {pseudo-component: amount}."""
        z = np.zeros(len(self.data.names))
        for k, v in parts.items():
            z[self.data.index(k)] += v
        return z / z.sum()

    # -- single-point helpers ------------------------------------------------------------------
    def ln_phi(self, p: float, t: float, x: FloatArray, phase: str) -> FloatArray:
        out: FloatArray = self.pr.ln_phi(np.array([p]), np.array([t]), x[:, None], phase)[:, 0]
        return out

    def stable(self, p: float, t: float, z: FloatArray) -> bool:
        s, _ = self.pr.stability(p, t, z)
        return s

    def molar_volume(self, p: float, t: float, x: FloatArray, phase: str) -> float:
        return float(self.pr.molar_volume(np.array([p]), np.array([t]), x[:, None], phase)[0])

    def density(self, p: float, t: float, x: FloatArray, phase: str) -> float:
        """Mass density [kg/m³] of the translated EOS."""
        return float(self.data.molar_mass @ x) / self.molar_volume(p, t, x, phase)

    # -- flash ------------------------------------------------------------------------------------
    @staticmethod
    def rachford_rice(z: FloatArray, k: FloatArray) -> float:
        """Vapour fraction β of the Rachford–Rice equation (bisection–Newton in the bracket
        where all phase compositions stay positive)."""
        km1 = k - 1.0
        if not k.min() < 1.0 < k.max():
            raise GasMixtureError("Rachford–Rice: all K-values on one side of 1 (trivial)")
        lo = max(float(1.0 / (1.0 - k.max())), -1e3)
        hi = min(float(1.0 / (1.0 - k.min())), 1e3)

        def f(b: float) -> float:
            return float(np.sum(z * km1 / (1.0 + b * km1)))

        b = 0.5 * (max(lo, 0.0) + min(hi, 1.0)) if lo < 0.0 < hi else 0.5 * (lo + hi)
        for _ in range(200):
            fb = f(b)
            if fb > 0.0:
                lo = b
            else:
                hi = b
            df = -float(np.sum(z * km1**2 / (1.0 + b * km1) ** 2))
            bn = b - fb / df if df != 0.0 else 0.5 * (lo + hi)
            if not lo < bn < hi:
                bn = 0.5 * (lo + hi)
            if abs(bn - b) < 1e-15:
                return bn
            b = bn
        return b

    def flash(self, p: float, t: float, z: FloatArray, tol: float = 1e-11) -> FlashResult:
        """Isothermal flash by successive substitution, started from Wilson K-values after a
        stability test (Michelsen)."""
        if self.stable(p, t, z):
            vol_l = self.molar_volume(p, t, z, "liquid")
            vol_v = self.molar_volume(p, t, z, "gas")
            v = self.molar_volume(p, t, z, "stable")
            beta = 0.0 if abs(v - vol_l) <= abs(v - vol_v) else 1.0
            return FlashResult(beta, z.copy(), z.copy(), False)
        k = self.pr.wilson_k(np.array([p]), np.array([t]))[:, 0]
        beta = 0.5
        for _ in range(5000):
            if not np.all(np.isfinite(k)):
                raise GasMixtureError("flash: non-finite K-values")
            beta = self.rachford_rice(z, k)
            x = z / (1.0 + beta * (k - 1.0))
            y = k * x
            x, y = x / x.sum(), y / y.sum()
            ln_k = self.ln_phi(p, t, x, "liquid") - self.ln_phi(p, t, y, "gas")
            if np.max(np.abs(ln_k - np.log(k))) < tol:
                k = np.exp(ln_k)
                break
            k = np.exp(ln_k)
        else:
            raise GasMixtureError(f"flash did not converge at p = {p:.4g} Pa, T = {t:.4g} K")
        if not 0.0 < beta < 1.0 or np.max(np.abs(x - y)) < 1e-8:
            raise GasMixtureError(f"flash: trivial or out-of-range solution (β = {beta:.4g})")
        return FlashResult(float(beta), x, y, True)

    def bubble_point(
        self, t: float, z: FloatArray, p_lo: float = 1e5, p_hi: float = 100e6, rtol: float = 1e-9
    ) -> float | None:
        """Saturation pressure: the highest pressure where z is unstable (bisection). None if z
        is stable at p_lo or unstable at p_hi."""
        if self.stable(p_lo, t, z) or not self.stable(p_hi, t, z):
            return None
        lo, hi = p_lo, p_hi
        while hi - lo > rtol * hi:
            m = 0.5 * (lo + hi)
            if self.stable(m, t, z):
                hi = m
            else:
                lo = m
        return 0.5 * (lo + hi)

    # -- separator train --------------------------------------------------------------------------
    def separate(self, z: FloatArray, stages: list[tuple[float, float]]) -> dict[str, Any]:
        """Flash z through the stages (p, T); the liquid of each stage feeds the next.

        Returns, per mole of feed: the stock-tank liquid moles and composition, and the combined
        gas moles and composition."""
        n_liq, x = 1.0, z.copy()
        gas = np.zeros_like(z)
        for p, t in stages:
            r = self.flash(p, t, x)
            if r.two_phase:
                gas += n_liq * r.beta * r.y
                n_liq *= 1.0 - r.beta
                x = r.x
            elif r.beta == 1.0:
                raise GasMixtureError("separator stage: feed is all vapour")
        n_gas = float(gas.sum())
        return {
            "n_oil": n_liq,
            "x_oil": x,
            "n_gas": n_gas,
            "y_gas": gas / n_gas if n_gas > 0.0 else gas,
        }


def _nodal_gradient(
    f: FloatArray, valid: NDArray[np.bool_], x: FloatArray, axis: int
) -> FloatArray:
    """∂f/∂x at the nodes along ``axis``: central differences where both neighbours are valid,
    one-sided where only one is, zero at isolated nodes (invalid nodes: zero)."""
    g = np.zeros_like(f)
    fm = np.moveaxis(f, axis, 0)
    vm = np.moveaxis(valid, axis, 0)
    gm = np.moveaxis(g, axis, 0)
    n = fm.shape[0]
    for i in range(n):
        lo = vm[i - 1] if i > 0 else np.zeros_like(vm[i])
        hi = vm[i + 1] if i < n - 1 else np.zeros_like(vm[i])
        both = vm[i] & lo & hi
        only_hi = vm[i] & hi & ~lo
        only_lo = vm[i] & lo & ~hi
        if i > 0 and i < n - 1:
            gm[i] = np.where(both, (fm[i + 1] - fm[i - 1]) / (x[i + 1] - x[i - 1]), gm[i])
        if i < n - 1:
            gm[i] = np.where(only_hi, (fm[i + 1] - fm[i]) / (x[i + 1] - x[i]), gm[i])
        if i > 0:
            gm[i] = np.where(only_lo, (fm[i] - fm[i - 1]) / (x[i] - x[i - 1]), gm[i])
    return g


class ExtendedSolubility:
    """A solubility table continued linearly in p above the bubble-point branch:
    ``evaluate`` as the table; ``branch_end(T)`` the end of the branch [Pa], above which free
    gas in contact with the oil would be miscible (out of scope)."""

    def __init__(self, table: Any, t: FloatArray, p_end: FloatArray) -> None:
        self.table = table
        self._t = t
        self._p_end = p_end

    def evaluate(self, p: Any, t: Any) -> Any:
        """Table values; above the grid's highest pressure the linear continuation in p with
        the slope there (C¹; undersaturated oil above 60 MPa, e.g. by poroelastic compaction)."""
        from geosimux.fluids.properties import PropertyValue

        pa, ta = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(t, dtype=float))
        p_max = float(self.table.table.p[-1])
        above = pa > p_max
        if not np.any(above):
            return self.table.evaluate(pa, ta)
        v = self.table.evaluate(np.minimum(pa, p_max), ta)
        value = np.where(above, v.value + v.dp * (pa - p_max), v.value)
        return PropertyValue(value, v.dp, v.dT)

    def branch_end(self, t: Any) -> FloatArray:
        return np.asarray(np.interp(t, self._t, self._p_end), dtype=np.float64)


def load_oil_solubility(path: Path, extend: bool = False) -> dict[str, Any]:
    """Pure-gas solubility tables H_κ(p, T) [kg/kg] written by
    ``tools/make_oil_solubility_tables.py``, as tabulated properties with local
    bicubic Hermite interpolation in (ln p, T). Nodal derivatives are finite differences of the
    tabulated values (second order inside, first order next to invalid nodes); the interpolant
    is C¹ and its own derivatives are exact. Nodes above the bubble-point branch are invalid:
    evaluating there raises :class:`~geosimux.fluids.properties.PropertyRangeError`; with
    ``extend`` they are filled by the linear continuation of the last two branch nodes of their
    temperature column and the result is an :class:`ExtendedSolubility`."""
    from geosimux.fluids.tables import PropertyTable, TabulatedProperty

    d = json.loads(path.read_text(encoding="utf-8"))
    p = np.asarray(d["p"], dtype=np.float64)
    t = np.asarray(d["T"], dtype=np.float64)
    lp = np.log(p)
    out: dict[str, Any] = {}
    for g, e in d["gases"].items():
        h = np.asarray(e["H"], dtype=np.float64)
        valid = np.asarray(e["valid"], dtype=bool)
        h = np.where(valid, h, 0.0)
        if extend:
            for j in range(t.size):
                iv = np.flatnonzero(valid[:, j])
                if iv.size < 2:
                    raise ValueError(f"{g}: column T = {t[j]} K has < 2 valid nodes")
                i1, i0 = iv[-1], iv[-2]
                slope = (h[i1, j] - h[i0, j]) / (p[i1] - p[i0])
                above = np.arange(p.size) > i1
                h[above, j] = h[i1, j] + slope * (p[above] - p[i1])
                valid[above, j] = True
        h_x = _nodal_gradient(h, valid, lp, 0)
        h_t = _nodal_gradient(h, valid, t, 1)
        h_xt = _nodal_gradient(h_x, valid, t, 1)
        tab = PropertyTable(
            quantity="solubility",
            units="kg/kg",
            p=p,
            t=t,
            value=h,
            dp=h_x / p[:, None],
            dT=h_t,
            dpdT=h_xt / p[:, None],
            valid=valid,
            p_axis="log",
            metadata={"gas": g, "source": str(path), "doc": ""},
        )
        prop = TabulatedProperty(tab, name=f"H_{g} (Duvernay oil)")
        if extend:
            p_end = np.asarray(e["p_bubble_branch_max"], dtype=np.float64)
            out[g] = ExtendedSolubility(prop, t, p_end)
        else:
            out[g] = prop
    return out
