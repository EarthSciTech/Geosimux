"""Solubility, brine, flash and gas-mixture models (MP-A3 … MP-A7, MP-A9)."""

from __future__ import annotations

import numpy as np
import pytest

from geosimux.fluids import brine, flash, mixture
from geosimux.fluids.constants import MOLAR_MASS
from geosimux.fluids.equilibrium import (
    ChababH2,
    SpycherPruessCO2,
    co2_saturation_pressure,
    duan_sun_ln_gamma,
    log10_k0,
)
from geosimux.verification import solubility_checks as sc


# ------------------------------------------------------------------ transcription and pieces
def test_log_k0_and_a_co2_reproduce_tables() -> None:
    assert float(log10_k0("h2o", 298.15)) == pytest.approx(-1.499, abs=2e-3)
    assert float(log10_k0("co2_g", 323.15)) == pytest.approx(1.705, abs=2e-3)
    assert float(log10_k0("co2_l", 288.15)) == pytest.approx(1.362, abs=2e-3)


def test_co2_saturation_pressure_matches_nist() -> None:
    rows = sc._rows(sc.DATA / "nist_webbook" / "CO2_saturation.csv")
    t = np.array([float(r["T_K"]) for r in rows])
    p = np.array([float(r["p_sat_MPa"]) for r in rows]) * 1e6
    assert np.max(np.abs(co2_saturation_pressure(t) / p - 1.0)) < 1e-4


def test_duan_sun_vanishes_without_salt() -> None:
    assert float(duan_sun_ln_gamma(100.0, 330.0, 0.0)) == 0.0
    assert float(duan_sun_ln_gamma(100.0, 330.0, 2.0)) > 0.0  # salting out


def test_salinity_limits_and_h2_range() -> None:
    with pytest.raises(ValueError):
        SpycherPruessCO2(6.5)
    with pytest.raises(ValueError):
        ChababH2(5.5)
    with pytest.raises(ValueError):
        brine.BrineDensity(-1.0)
    assert ChababH2(0.0).valid_range.t_min == 298.15
    assert ChababH2(1.0).valid_range.t_min == 323.15
    assert ChababH2(1.0).valid_range.p_min == 1.0e6


def test_co2_state_physical() -> None:
    st = SpycherPruessCO2(0.0).state(np.array([1e7, 3e7]), np.array([323.15, 343.15]))
    assert np.all((st.x_gas > 0.01) & (st.x_gas < 0.04))
    assert np.all((st.y_water > 1e-3) & (st.y_water < 2e-2))
    assert np.all((st.X_l_gas > 0.0) & (st.X_g_water > 0.0))


def test_mass_fraction_conversion() -> None:
    st = ChababH2(2.0).state(np.array([1e7]), np.array([350.0]))
    m = float(st.m_gas[0])
    expect = m * MOLAR_MASS["H2"] / (1.0 + 2.0 * MOLAR_MASS["NaCl"] + m * MOLAR_MASS["H2"])
    assert float(st.X_l_gas[0]) == pytest.approx(expect, rel=1e-14)


# ------------------------------------------------------------------ brine, flash, mixture
def test_brine_zero_salinity_is_water_and_salt_is_denser() -> None:
    p, t = np.array([1e7, 3e7]), np.array([300.0, 350.0])
    d0 = brine.BrineDensity(0.0)
    assert np.array_equal(d0.evaluate(p, t).value, d0.water.evaluate(p, t).value)
    assert np.all(brine.BrineDensity(3.0).evaluate(p, t).value > d0.evaluate(p, t).value + 50.0)
    assert brine.molality_to_mass_fraction(1.0) == pytest.approx(0.05844 / 1.05844, rel=1e-12)


def test_flash_threshold_and_balance() -> None:
    xl, xg, xs = np.array([0.02]), np.array([0.01]), np.array([0.05])
    rho_l, rho_g = np.array([1050.0]), np.array([400.0])
    at = flash.split(xl, xl, xg, xs, rho_l, rho_g)
    assert at.saturation_gas[0] == 0.0 and at.liquid[0] == 1.0
    sp = flash.split(np.array([0.3]), xl, xg, xs, rho_l, rho_g)
    g = 1.0 - sp.liquid
    assert sp.liquid * xl + g * (1.0 - xg) == pytest.approx(0.3, abs=1e-15)
    assert 0.0 < sp.saturation_gas[0] < 1.0
    with pytest.raises(ValueError):
        flash.split(np.array([0.995]), xl, xg, xs, rho_l, rho_g)


def test_wilke_two_component_hand_value() -> None:
    # equal molar masses: Φ_ij = (1 + √(μi/μj))² / 4
    mu1, mu2, y = 1.0e-5, 4.0e-5, 0.5
    p12, p21 = (1 + 0.5) ** 2 / 4, (1 + 2.0) ** 2 / 4
    expect = y * mu1 / (y + y * p12) + y * mu2 / (y * p21 + y)
    assert mixture.wilke((y, y), (mu1, mu2), (1.0, 1.0)) == pytest.approx(expect, rel=1e-14)


def test_water_vapour_viscosity_matches_nist() -> None:
    # NIST WebBook, IAPWS 2008, p = 1 kPa (residual density term < 4e-4)
    t = np.array([300.0, 360.0, 420.0])
    nist = np.array([9.76592e-06, 1.18491e-05, 1.41288e-05])
    assert np.max(np.abs(mixture.water_vapour_viscosity_dilute(t) / nist - 1.0)) < 5e-4


# ------------------------------------------------------------------ verification suites
def test_mp_a3_brine() -> None:
    assert sc.mp_a3()["passed"]


def test_mp_a4_co2() -> None:
    r = sc.mp_a4()
    assert r["passed"], r


def test_mp_a5_h2_recorded_values() -> None:
    r = sc.mp_a5()
    assert r["b_brine"]["passed"] and r["d_water_content"]["passed"]
    # (a) failed as defined: pin the recorded values so a change is noticed
    assert not r["a_pure_water"]["passed"]
    assert r["a_pure_water"]["mean_abs"] == pytest.approx(0.03260, abs=5e-5)
    assert r["a_pure_water"]["max_abs"] == pytest.approx(0.17620, abs=5e-5)
    assert not r["c_brine_298K"]["extend"]


def test_mp_a6_derivatives() -> None:
    assert sc.mp_a6()["passed"]


def test_mp_a7_bookkeeping() -> None:
    assert sc.mp_a7(n=2000)["passed"]


def test_mp_a9_mixing_rules() -> None:
    r = sc.mp_a9()
    assert r["mixing_rule_checks"]["passed"] and not r["neglect_accepted"]


def test_coefficients_equal_independent_transcription() -> None:
    import json

    from geosimux.fluids import equilibrium as e

    d = json.loads((sc.DATA / "transcriptions" / "stage_a_independent.json").read_text("utf-8"))
    s = d["spycher_pruess_ennisking_2003"]
    t1 = s["table1_redlich_kwong_parameters"]
    rc = s["table2"]["regression_coefficients"]
    assert e.SP2003["a_co2"] == (t1["a_CO2"]["k0"], t1["a_CO2"]["k1"])
    assert e.SP2003["b_co2"] == t1["b_CO2"]["value"]
    assert e.SP2003["b_h2o"] == t1["b_H2O"]["value"]
    assert e.SP2003["a_h2o_co2"] == t1["a_H2O_CO2"]["value"]
    for key, col in (("logk_h2o", "H2O"), ("logk_co2_g", "CO2_g"), ("logk_co2_l", "CO2_l")):
        assert e.SP2003[key] == tuple(rc[col][c] for c in "abcd")
    assert e.SP2003["v_h2o"] == s["table2"]["H2O"]["Vbar_cm3_per_mol"]
    assert e.SP2003["v_co2"] == s["table2"]["CO2_g_this_study"]["Vbar_cm3_per_mol"]
    sw = s["K0_CO2_switch_gas_to_liquid"]
    assert (e.SP2003["t_switch_c"], e.SP2003["v_switch"]) == (
        sw["T_below_degC"],
        sw["V_below_cm3_per_mol"],
    )
    lam, xi = d["spycher_pruess_2005"]["lambda"], d["spycher_pruess_2005"]["xi"]
    assert (
        tuple(
            lam[k]
            for k in (
                "c1_const",
                "c2_T",
                "c3_over_T",
                "c4_P_over_T",
                "c5_P_over_630_minus_T",
                "c6_T_lnP",
            )
        )
        == e.DUAN_SUN_LAMBDA
    )
    assert (
        tuple(xi[k] for k in ("c1_const", "c2_T", "c4_P_over_T", "c5_P_over_630_minus_T"))
        == e.DUAN_SUN_XI
    )
    t7 = d["chabab_et_al_2020"]["table7"]
    assert all(e.CHABAB2020[k] == v for k, v in t7.items())
    bw = d["batzle_wang_1992"]
    a = bw["eq27a_coefficients"]
    keys_a = ("T", "T^2", "T^3", "P", "TP", "T^2P", "T^3P", "P^2", "TP^2")
    assert brine.BW1992["rho_w"] == tuple(float(a[k]) for k in keys_a)
    b = bw["eq27b_coefficients"]
    keys_b = ("const", "S", "P", "PS", "T*(const)", "T*T", "T*S", "T*P", "T*PS")
    assert brine.BW1992["rho_b"] == tuple(float(b[k]) for k in keys_b)
    c = bw["eq32_coefficients"]
    keys_c = ("c0", "S", "A0", "A_S3", "k", "S_offset", "k0")
    assert brine.BW1992["eta"] == tuple(float(c[k]) for k in keys_c)
    assert c["S_exp"] == 0.8 and c["T_exp"] == 0.8


# ------------------------------------------------------------------ 31 °C switch
def test_co2_k0_switch_is_smooth_and_local() -> None:
    """The liquid/gas K0 switch at 31 °C is a C² blend over 31 ± 2 °C."""
    from geosimux.fluids.equilibrium import T_SWITCH_HALF_WIDTH, _liquid_weight

    tc = np.array([20.0, 31.0 - T_SWITCH_HALF_WIDTH, 31.0, 31.0 + T_SWITCH_HALF_WIDTH, 40.0])
    w = _liquid_weight(tc + 273.15)
    assert w == pytest.approx([1.0, 1.0, 0.5, 0.0, 0.0], abs=1e-15)
    # x_eq in the dense-CO₂ region (14.9 MPa, the Stage I fault state) has no jump
    eq = SpycherPruessCO2(1.0)
    t = 273.15 + np.linspace(28.0, 34.0, 6001)
    x = np.asarray(eq.state(np.full_like(t, 14.9e6), t).x_gas)
    assert np.max(np.abs(np.diff(x)) / x[:-1]) < 1e-4


def test_dissolution_enthalpy_t_derivative_across_switch() -> None:
    """The stored dT of Δh_sol agrees with a fine central difference across the window.

    Before the stencil straddled the sharp switch: dT = 4.5e6 J/(kg K) against
    −56 by FD in the stalled Stage I cell."""
    from geosimux.fluids.equilibrium import VantHoffDissolutionEnthalpy

    vh = VantHoffDissolutionEnthalpy(SpycherPruessCO2(1.0))
    # interior of the window and outside it; the window edges (29, 33 °C) are C² joins
    # where a central difference is only first order, so they are not sampled
    t = 273.15 + np.array([27.0, 29.4, 30.0, 30.6, 31.0, 31.00236, 31.5, 32.0, 32.6, 35.0])
    p = np.full_like(t, 14.9e6)
    r = vh._evaluate(p, t)
    k = 1e-3
    fd = (vh.value(p, t + k) - vh.value(p, t - k)) / (2.0 * k)
    scale = float(np.max(np.abs(fd)))
    assert np.max(np.abs(r.dT - fd)) <= 1e-4 * scale
    assert scale < 1e5  # bounded: no step-sized derivative left
