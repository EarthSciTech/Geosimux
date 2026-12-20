import math

import pytest

from geosimux.core import units as u
from geosimux.core.errors import UnitError


@pytest.mark.parametrize(
    ("text", "dimension", "expected"),
    [
        ("5 MPa", u.PRESSURE, 5e6),
        ("1e-19 m^2", u.PERMEABILITY, 1e-19),
        ("1 mD", u.PERMEABILITY, 9.869233e-16),
        ("2 week", u.TIME, 14 * 86400.0),
        ("1 yr", u.TIME, 365.25 * 86400.0),
        ("20 degC", u.TEMPERATURE, 293.15),
        ("300 K", u.TEMPERATURE, 300.0),
        ("3e-5 1/K", u.THERMAL_EXPANSION, 3e-5),
        ("3e-5 1/degC", u.THERMAL_EXPANSION, 3e-5),
        ("2.0 W/(m K)", u.THERMAL_CONDUCTIVITY, 2.0),
        ("900 J/(kg*K)", u.SPECIFIC_HEAT, 900.0),
        ("1e-3 Pa s", u.DYNAMIC_VISCOSITY, 1e-3),
        ("1 cP", u.DYNAMIC_VISCOSITY, 1e-3),
        ("50 kJ/mol", u.MOLAR_ENERGY, 5e4),
        ("1000 kg/m**3", u.DENSITY, 1000.0),
        ("10 %", u.DIMENSIONLESS, 0.1),
        ("1 m^-1 kg s^-2", u.PRESSURE, 1.0),
    ],
)
def test_quantity_conversion(text, dimension, expected):
    assert u.quantity_to_si(text, dimension) == pytest.approx(expected, rel=1e-12)


def test_degc_difference_has_no_offset():
    assert u.quantity_to_si("15 degC", u.TEMPERATURE, temperature_kind="difference") == 15.0


def test_wrong_dimension_raises():
    with pytest.raises(UnitError, match="expected"):
        u.quantity_to_si("5 MPa", u.TIME)


def test_unknown_unit_raises():
    with pytest.raises(UnitError, match="unknown unit"):
        u.parse_unit("furlong")


def test_missing_unit_for_dimensional_quantity_raises():
    with pytest.raises(UnitError, match="no unit"):
        u.quantity_to_si("5", u.PRESSURE)


def test_division_is_left_associative():
    # W/m*K means (W/m)*K, which is NOT a conductivity; the parser must not silently accept it
    with pytest.raises(UnitError):
        u.quantity_to_si("2 W/m*K", u.THERMAL_CONDUCTIVITY)


def test_dimension_algebra_and_str():
    assert u.PRESSURE == u.FORCE / u.AREA
    assert str(u.DIMENSIONLESS) == "1"
    assert str(u.PRESSURE) == "m^-1 kg s^-2"


def test_non_finite_rejected():
    with pytest.raises(UnitError):
        u.to_si(math.inf, "Pa", u.PRESSURE)
