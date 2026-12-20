"""A-1: extended Langmuir adsorption and the unit conversion of Heller & Zoback (2014)."""

from __future__ import annotations

import numpy as np
import pytest

from geosimux.fluids.adsorption import (
    MOL_PER_SCF,
    PSI,
    SHORT_TON,
    Langmuir,
    extended_langmuir,
    selectivity,
)
from geosimux.fluids.constants import GAS_CONSTANT


def test_unit_conversion_exact() -> None:
    t60 = (60.0 - 32.0) / 1.8 + 273.15
    assert pytest.approx(101325.0 * 0.3048**3 / (GAS_CONSTANT * t60), rel=1e-15) == MOL_PER_SCF
    lg = Langmuir.heller_zoback("Barnett 31", "CH4")
    assert lg.q_l == pytest.approx(74.4 * MOL_PER_SCF / SHORT_TON, rel=1e-15)
    assert lg.p_l == pytest.approx(580.5 * PSI, rel=1e-15)
    assert pytest.approx(2000 * 0.45359237, rel=1e-15) == SHORT_TON


def test_single_gas_isotherm_and_selectivity() -> None:
    ch4 = Langmuir.heller_zoback("Montney", "CH4")
    co2 = Langmuir.heller_zoback("Montney", "CO2")
    f = np.array([1e6, 1e7, 3e7])
    q = extended_langmuir([f, 0.0 * f], [ch4, co2])[0]
    assert np.allclose(q, ch4.q_l * (f / ch4.p_l) / (1.0 + f / ch4.p_l), rtol=1e-14, atol=0.0)
    f_r, f_i = np.array([1e7, 2e7]), np.array([5e6, 1e7])
    sel = selectivity([f_r, f_i], [ch4, co2])
    expected = (co2.q_l * ch4.p_l * f_i) / (ch4.q_l * co2.p_l * f_r)
    assert np.allclose(sel, expected, rtol=1e-12, atol=0.0)
