"""Fluid systems, property models and tables (MP-A6 derivative checks, table checks)."""

from __future__ import annotations

import numpy as np
import pytest

from geosimux.core.errors import ConfigurationError
from geosimux.fluids.properties import (
    ArrheniusViscosity,
    Constant,
    FunctionProperty,
    IdealGasDensity,
    LinearisedDensity,
    PropertyRangeError,
    ValidityRange,
    central_difference,
)
from geosimux.fluids.system import (
    FluidSystem,
    Phase,
    brine_gas,
    immiscible_water_gas,
    single_phase_water,
)
from geosimux.fluids.tables import PropertyTable, TabulatedProperty, table_from_function

RNG = np.random.default_rng(7)
P = RNG.uniform(1e6, 4e7, 200)
T = RNG.uniform(280.0, 400.0, 200)


# ------------------------------------------------------------------ systems
def test_predefined_systems() -> None:
    s1 = single_phase_water()
    assert (s1.n_phases, s1.n_components, s1.miscible) == (1, 1, False)
    s2 = immiscible_water_gas("H2")
    assert s2.present("H2", "g") and not s2.present("H2", "l") and not s2.miscible
    s3 = brine_gas("CO2", 1.0)
    assert s3.miscible and s3.present("brine", "g") and s3.salinity_molality == 1.0
    assert s3.component_index("CO2") == 1 and s3.phase_index("g") == 1


def test_system_validation() -> None:
    with pytest.raises(ConfigurationError):  # no equilibrium model (CH4 and air are supported)
        brine_gas("N2")
    assert brine_gas("CH4").name == "brine-CH4"
    with pytest.raises(ConfigurationError):
        FluidSystem(
            "bad",
            (Phase("l", "aqueous"), Phase("w", "aqueous")),
            single_phase_water().components,
            {"brine": ("l",)},
        )
    with pytest.raises(ConfigurationError):  # phase g holds nothing
        FluidSystem(
            "bad",
            (Phase("l", "aqueous"), Phase("g", "nonaqueous")),
            single_phase_water().components,
            {"brine": ("l",)},
        )


# ------------------------------------------------------------------ property models (MP-A6)
@pytest.mark.parametrize(
    "model",
    [
        LinearisedDensity(1000.0, 2.2e9, 3e-4, 1e7, 300.0),
        IdealGasDensity(0.044),
        ArrheniusViscosity(1e-3, 300.0, 1800.0),
        FunctionProperty(lambda p, t: 1e-3 * np.exp(1e-8 * p) * (t / 300.0) ** -1.5, "f"),
    ],
)
def test_derivatives_against_central_differences(model) -> None:  # type: ignore[no-untyped-def]
    r = model.evaluate(P, T)
    dp_fd, dT_fd = central_difference(model, P, T)
    scale_p = np.maximum(np.abs(r.dp), 1e-300)
    scale_t = np.maximum(np.abs(r.dT), 1e-300)
    assert np.all(np.abs(r.dp - dp_fd) <= 1e-6 * scale_p + 1e-12 * np.abs(r.value) / P)
    assert np.all(np.abs(r.dT - dT_fd) <= 1e-6 * scale_t + 1e-12 * np.abs(r.value) / T)


def test_complex_step_equals_analytic() -> None:
    a = IdealGasDensity(0.002)
    c = FunctionProperty(lambda p, t: p * 0.002 / (8.314462618 * t), "ideal (complex step)")
    ra, rc = a.evaluate(P, T), c.evaluate(P, T)
    np.testing.assert_allclose(rc.value, ra.value, rtol=1e-14)
    np.testing.assert_allclose(rc.dp, ra.dp, rtol=1e-10)
    np.testing.assert_allclose(rc.dT, ra.dT, rtol=1e-10)


def test_range_policy_and_clamping() -> None:
    m = FunctionProperty(lambda p, t: p * t, "pt", valid_range=ValidityRange(0.0, 1e7, 280, 350))
    with pytest.raises(PropertyRangeError):
        m.evaluate(np.array([2e7]), np.array([300.0]))
    with pytest.warns(UserWarning):
        m.evaluate(np.array([2e7]), np.array([300.0]), policy="warn")
    r = m.evaluate(np.array([2e7, 5e6]), np.array([300.0, 400.0]), clamp=True)
    assert r.n_clamped == 2
    np.testing.assert_allclose(r.value, [1e7 * 300.0, 5e6 * 350.0])
    assert r.dp[0] == 0.0 and r.dT[1] == 0.0  # clamped arguments have zero derivative
    assert Constant(2.0).evaluate(P, T).value.shape == P.shape


# ------------------------------------------------------------------ tables
def _poly(p, t):  # type: ignore[no-untyped-def]
    return (
        1
        + 2e-7 * p
        + 3e-15 * p**2
        - 1e-22 * p**3
        + 0.01 * t
        - 2e-5 * t**2
        + 3e-8 * t**3
        + 1e-12 * p * t**2
        + 5e-20 * p**2 * t**3
    )


def test_hermite_exact_for_bicubic() -> None:
    tab = table_from_function(
        _poly, np.linspace(1e6, 4e7, 9), np.linspace(280, 400, 7), "poly", "-", p_axis="linear"
    )
    r = TabulatedProperty(tab).evaluate(P, T)
    np.testing.assert_allclose(r.value, _poly(P, T), rtol=1e-11)


def test_hermite_fourth_order_and_derivatives() -> None:
    def g(p, t):  # type: ignore[no-untyped-def]
        return p * 0.044 / (8.314462618 * t) / (1 + 1e-8 * p / (t / 300.0) ** 2)

    errs = []
    for n in (11, 21, 41):
        tab = table_from_function(g, np.geomspace(1e5, 6e7, n), np.linspace(270, 410, n), "r", "")
        prop = TabulatedProperty(tab)
        r = prop.evaluate(P, T)
        errs.append(np.max(np.abs(r.value / g(P, T) - 1)))
        dp_fd, dT_fd = central_difference(prop, P, T)
        np.testing.assert_allclose(r.dp, dp_fd, rtol=1e-6)
        np.testing.assert_allclose(r.dT, dT_fd, rtol=1e-6)
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 3.5), orders


def test_invalid_cells_and_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    tab = table_from_function(
        lambda p, t: p / t, np.geomspace(1e5, 1e7, 6), np.linspace(280, 330, 6), "x", "-"
    )
    tab.valid[2, 3] = False
    tab.save(tmp_path / "x")
    back = PropertyTable.load(tmp_path / "x")
    assert back.checksum() == tab.checksum()
    prop = TabulatedProperty(back)
    # the node (2, 3) invalidates the four cells around it only
    p_bad = np.sqrt(back.p[2] * back.p[3])
    t_bad = 0.5 * (back.t[3] + back.t[4])
    with pytest.raises(PropertyRangeError):
        prop.evaluate(np.array([p_bad]), np.array([t_bad]))
    assert prop.evaluate(np.array([p_bad]), np.array([t_bad]), clamp=True).n_clamped == 1
    p_ok = np.sqrt(back.p[4] * back.p[5])
    assert prop.evaluate(np.array([p_ok]), np.array([t_bad])).value.shape == (1,)
    # tampering is detected
    npz = dict(np.load(tmp_path / "x.npz"))
    npz["value"][0, 0] += 1.0
    np.savez_compressed(tmp_path / "x.npz", **npz)
    with pytest.raises(ValueError, match="checksum"):
        PropertyTable.load(tmp_path / "x")
