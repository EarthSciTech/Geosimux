"""Pydantic field types for dimensioned quantities.

A quantity may be written in YAML as

* a number — interpreted as SI base units (rejected for dimensional fields in strict mode);
* a string ``"<value> <unit>"`` — e.g. ``"5 MPa"``, ``"1e-19 m^2"``, ``"20 degC"``;
* a mapping ``{value: 5, unit: MPa}``.

After validation every quantity is a plain ``float`` in SI units. Strict mode is enabled by
validating with ``context={"strict_units": True}`` (see :mod:`geosimux.config.loader`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, ValidationInfo

from geosimux.core import units as u
from geosimux.core.errors import UnitError

RawQuantity = float | int | str | dict[str, Any]
"""Unconverted quantity as it appears in YAML."""


def to_si_value(
    raw: Any,
    dimension: u.Dimension,
    *,
    strict: bool = False,
    temperature_kind: Literal["absolute", "difference"] = "absolute",
) -> float:
    """Convert one raw YAML quantity to an SI float with dimension checking."""
    if isinstance(raw, bool):
        raise UnitError(f"boolean {raw!r} is not a quantity")
    if isinstance(raw, int | float):
        if strict and dimension != u.DIMENSIONLESS:
            raise UnitError(
                f"bare number {raw!r} given for a quantity of dimension [{dimension}]; "
                "strict unit mode requires an explicit unit, e.g. '5 MPa'"
            )
        value = float(raw)
    elif isinstance(raw, str):
        value = u.quantity_to_si(raw, dimension, temperature_kind=temperature_kind)
    elif isinstance(raw, Mapping):
        if set(raw) != {"value", "unit"}:
            raise UnitError(f"quantity mapping must have exactly keys 'value' and 'unit': {raw}")
        value = u.to_si(
            float(raw["value"]), str(raw["unit"]), dimension, temperature_kind=temperature_kind
        )
    else:
        raise UnitError(f"cannot interpret {raw!r} as a quantity")
    if not math.isfinite(value):
        raise UnitError(f"quantity {raw!r} is not finite")
    return value


def quantity(
    dimension: u.Dimension,
    *,
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
    le: float | None = None,
    temperature_kind: Literal["absolute", "difference"] = "absolute",
    description: str | None = None,
) -> Any:
    """Build an ``Annotated[float, ...]`` field type converting to SI and checking bounds."""

    def _convert(raw: Any, info: ValidationInfo) -> float:
        strict = bool((info.context or {}).get("strict_units", False))
        return to_si_value(raw, dimension, strict=strict, temperature_kind=temperature_kind)

    return Annotated[
        float,
        BeforeValidator(_convert),
        Field(gt=gt, ge=ge, lt=lt, le=le, description=description or f"[{dimension}] in SI"),
    ]


Pressure = quantity(u.PRESSURE)
PositivePressure = quantity(u.PRESSURE, gt=0.0)
NonNegativePressure = quantity(u.PRESSURE, ge=0.0)
AbsoluteTemperature = quantity(u.TEMPERATURE, gt=0.0)
Duration = quantity(u.TIME, gt=0.0)
NonNegativeDuration = quantity(u.TIME, ge=0.0)
Length = quantity(u.LENGTH)
PositiveLength = quantity(u.LENGTH, gt=0.0)
Permeability = quantity(u.PERMEABILITY, gt=0.0)
Viscosity = quantity(u.DYNAMIC_VISCOSITY, gt=0.0)
Density = quantity(u.DENSITY, gt=0.0)
ThermalConductivity = quantity(u.THERMAL_CONDUCTIVITY, gt=0.0)
SpecificHeat = quantity(u.SPECIFIC_HEAT, gt=0.0)
ThermalExpansion = quantity(u.THERMAL_EXPANSION)
NonNegativeThermalExpansion = quantity(u.THERMAL_EXPANSION, ge=0.0)
ActivationEnergy = quantity(u.MOLAR_ENERGY, ge=0.0)
NonNegativeRate = quantity(u.RATE, ge=0.0)
TemperatureScale = quantity(u.TEMPERATURE, temperature_kind="difference")
HeatTransferCoefficient = quantity(u.HEAT_TRANSFER_COEFFICIENT, gt=0.0)
LeakageCoefficient = quantity(u.LEAKAGE_COEFFICIENT, gt=0.0)
TemperatureGradient = quantity(u.TEMPERATURE_GRADIENT)
Fraction = quantity(u.DIMENSIONLESS, ge=0.0, le=1.0)
OpenFraction = quantity(u.DIMENSIONLESS, gt=0.0, lt=1.0)
Dimensionless = quantity(u.DIMENSIONLESS)
FractureEnergy = quantity(u.FORCE_PER_LENGTH, gt=0.0, description="[J/m^2] in SI")
