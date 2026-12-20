"""Black-oil properties of an oil-shale oil.

Correlations in their published field-unit forms, SI at the interface:

* bubble point and saturated gas–oil ratio: Standing (1947);
* saturated formation volume factor: Standing (1947);
* undersaturated compressibility c_o = A/p (Vasquez & Beggs 1980), integrated in that 1/p form,
  B_o = B_ob (p/p_b)^(−A);
* dead-oil and saturated viscosity: Beggs & Robinson (1975); undersaturated viscosity:
  Vasquez & Beggs (1980);
* density by mass conservation, ρ_o = (ρ_STO + r_s ρ_g,sc)/B_o;
* enthalpy h_o(T) = ∫ c_p dT with the liquid n-decane surrogate (CoolProp, 30 MPa) `[CHOICE]`;
  the pressure dependence of the oil enthalpy is neglected (listed limitation).

The dissolved-gas ratio r_s [m³ gas at standard conditions per m³ stock-tank oil] is a state
argument: how much gas is dissolved is decided by the flow model (step 4). Where p is below the
bubble point of the given r_s (a Newton iterate), the saturated forms are used, which are
continuous with the undersaturated ones at p = p_b.

All functions are complex-safe in (p, T, r_s) (derivatives by complex step,
:meth:`OilModel.evaluate`). The separator-gas gravity correction of Vasquez & Beggs is not
applied: the dissolved-gas gravity is taken as given at separator conditions (``gamma_gas``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from geosimux.fluids.gas_mixture import DATA_FILE, GasPropertyValues

FloatArray = NDArray[np.float64]

PSI = 6894.757293168361
"""Pa per psi (exact by definition of the pound and the inch)."""
SCF_PER_STB_TO_M3_PER_M3 = 0.028316846592 / 0.158987294928
"""scf/STB → m³/m³ (exact definitions of the cubic foot and the barrel)."""


def kelvin_to_fahrenheit(t: Any) -> Any:
    return t * 1.8 - 459.67


@dataclass(frozen=True)
class OilModel:
    """Black oil of one play: stock-tank gravity [°API] and dissolved-gas gravity [air = 1]."""

    api: float
    gamma_gas: float
    rho_water_sc: float
    rho_air_sc: float
    cp_t: tuple[float, ...]
    cp_values: tuple[float, ...]

    @classmethod
    def from_data(cls, api: float, gamma_gas: float, path: Path | None = None) -> OilModel:
        """Standard densities and the c_p surrogate from the data file."""
        d = json.loads((DATA_FILE if path is None else path).read_text(encoding="utf-8"))
        return cls(
            api=api,
            gamma_gas=gamma_gas,
            rho_water_sc=d["standard"]["water_density"],
            rho_air_sc=d["standard"]["air_density"],
            cp_t=tuple(d["oil_surrogate"]["T"]),
            cp_values=tuple(d["oil_surrogate"]["cp"]),
        )

    @property
    def gamma_oil(self) -> float:
        return 141.5 / (self.api + 131.5)

    @property
    def rho_sto(self) -> float:
        """Stock-tank oil density [kg/m³]."""
        return self.gamma_oil * self.rho_water_sc

    # -- correlations (field units inside) --------------------------------------------------------
    def bubble_point(self, t: Any, rs: Any) -> Any:
        """Standing p_b [Pa] for dissolved gas r_s [m³/m³] at T [K]."""
        rs_f = rs / SCF_PER_STB_TO_M3_PER_M3
        a = 0.00091 * kelvin_to_fahrenheit(t) - 0.0125 * self.api
        return 18.2 * ((rs_f / self.gamma_gas) ** 0.83 * 10.0**a - 1.4) * PSI

    def saturated_rs(self, p: Any, t: Any) -> Any:
        """Standing r_s [m³/m³] of the saturated oil at p [Pa], T [K] (exact inverse of p_b)."""
        pf = p / PSI
        e = 0.0125 * self.api - 0.00091 * kelvin_to_fahrenheit(t)
        # exponent 1/0.83 (published rounded as 1.2048): exact inverse of bubble_point
        return (
            self.gamma_gas
            * ((pf / 18.2 + 1.4) * 10.0**e) ** (1.0 / 0.83)
            * SCF_PER_STB_TO_M3_PER_M3
        )

    def _bo_sat(self, t: Any, rs_f: Any) -> Any:
        return (
            0.9759
            + 0.00012
            * (rs_f * np.sqrt(self.gamma_gas / self.gamma_oil) + 1.25 * kelvin_to_fahrenheit(t))
            ** 1.2
        )

    def _a_vb(self, t: Any, rs_f: Any) -> Any:
        return (
            -1433.0
            + 5.0 * rs_f
            + 17.2 * kelvin_to_fahrenheit(t)
            - 1180.0 * self.gamma_gas
            + 12.61 * self.api
        ) / 1e5

    def formation_volume_factor(self, p: Any, t: Any, rs: Any) -> Any:
        """B_o [m³/m³]."""
        rs_f = rs / SCF_PER_STB_TO_M3_PER_M3
        pb = self.bubble_point(t, rs)
        bob = self._bo_sat(t, rs_f)
        under = np.real(p) > np.real(pb)
        ratio = np.where(under, p / pb, 1.0 + 0.0 * p)
        return bob * ratio ** (-self._a_vb(t, rs_f))

    def compressibility(self, p: Any, t: Any, rs: Any) -> Any:
        """Undersaturated c_o [1/Pa] (Vasquez & Beggs), A/p."""
        return self._a_vb(t, rs / SCF_PER_STB_TO_M3_PER_M3) / p

    def density(self, p: Any, t: Any, rs: Any) -> Any:
        """ρ_o [kg/m³] = (ρ_STO + r_s ρ_g,sc)/B_o."""
        rho_g_sc = self.gamma_gas * self.rho_air_sc
        return (self.rho_sto + rs * rho_g_sc) / self.formation_volume_factor(p, t, rs)

    def dead_oil_viscosity(self, t: Any) -> Any:
        """Beggs–Robinson μ_od [Pa s]."""
        z = 3.0324 - 0.02023 * self.api
        x = 10.0**z * kelvin_to_fahrenheit(t) ** (-1.163)
        return (10.0**x - 1.0) * 1e-3

    def viscosity(self, p: Any, t: Any, rs: Any) -> Any:
        """μ_o [Pa s]: Beggs–Robinson saturated, Vasquez–Beggs above p_b."""
        rs_f = rs / SCF_PER_STB_TO_M3_PER_M3
        mu_od = self.dead_oil_viscosity(t) * 1e3
        a = 10.715 * (rs_f + 100.0) ** (-0.515)
        b = 5.44 * (rs_f + 150.0) ** (-0.338)
        mu_ob = a * mu_od**b
        pf = p / PSI
        pbf = self.bubble_point(t, rs) / PSI
        m = 2.6 * pf**1.187 * np.exp(-11.513 - 8.98e-5 * pf)
        under = np.real(p) > np.real(pbf * PSI)
        ratio = np.where(under, pf / pbf, 1.0 + 0.0 * p)
        return mu_ob * ratio**m * 1e-3

    def enthalpy(self, p: Any, t: Any, rs: Any) -> Any:
        """h_o [J/kg] = ∫_{T₀}^{T} c_p dT (surrogate c_p, piecewise linear), T₀ = 298.15 K."""
        tt = np.asarray(self.cp_t)
        cc = np.asarray(self.cp_values)

        def integral(x: Any) -> Any:
            j = np.clip(np.searchsorted(tt, np.real(x), side="right") - 1, 0, tt.size - 2)
            slope = (cc[j + 1] - cc[j]) / (tt[j + 1] - tt[j])
            seg = np.concatenate([[0.0], np.cumsum(0.5 * (cc[1:] + cc[:-1]) * np.diff(tt))])
            dx = x - tt[j]
            return seg[j] + cc[j] * dx + 0.5 * slope * dx**2

        return integral(t) - integral(298.15 + 0.0 * t) + 0.0 * p + 0.0 * rs

    # -- derivatives ------------------------------------------------------------------------------
    def evaluate(self, name: str, p: Any, t: Any, rs: Any) -> GasPropertyValues:
        """``density``, ``viscosity`` or ``enthalpy`` with ∂/∂p, ∂/∂T, ∂/∂r_s (complex step).

        The field ``dw`` of the result holds ∂/∂r_s.
        """
        f = getattr(self, name)
        p, t, rs = np.broadcast_arrays(
            *(np.atleast_1d(np.asarray(v, dtype=float)) for v in (p, t, rs))
        )
        hp, ht, hr = (1e-20 * np.maximum(np.abs(v), 1.0) for v in (p, t, rs))
        c = complex
        fp = f(p + 1j * hp, t.astype(c), rs.astype(c))
        ft = f(p.astype(c), t + 1j * ht, rs.astype(c))
        fr = f(p.astype(c), t.astype(c), rs + 1j * hr)
        return GasPropertyValues(np.real(fp), np.imag(fp) / hp, np.imag(ft) / ht, np.imag(fr) / hr)
