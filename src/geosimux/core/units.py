"""Physical units and dimensional analysis.

A deliberately small, dependency-free unit system. Internally every quantity is a ``float``
in SI base units; this module converts *input* quantities such as ``"5 MPa"`` or
``"1e-19 m^2"`` into SI and checks their dimension. Nothing downstream of configuration
loading handles units.

Dimensions are exponent vectors over the base units (m, kg, s, K, mol).

Unit expressions
----------------
``"MPa"``, ``"m^2"``, ``"m**2"``, ``"1/K"``, ``"W/(m*K)"``, ``"J/(kg K)"``, ``"Pa s"``,
``"kJ/mol"``, ``"mD"``. Whitespace between unit symbols means multiplication. Division is
left-associative, so write ``W/(m*K)``, not ``W/m*K``.

Temperature
-----------
A bare ``"degC"`` is an *absolute* temperature and is converted with the 273.15 K offset.
Inside a compound unit (``"1/degC"``, ``"W/(m degC)"``) it denotes a temperature *difference*
and has no offset. Pass ``temperature_kind="difference"`` to :func:`to_si` to convert a bare
temperature difference given in ``degC``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

from geosimux.core.errors import UnitError

_BASE_SYMBOLS = ("m", "kg", "s", "K", "mol")


@dataclass(frozen=True)
class Dimension:
    """Physical dimension as integer exponents of (m, kg, s, K, mol)."""

    exponents: tuple[int, int, int, int, int]

    @classmethod
    def of(cls, m: int = 0, kg: int = 0, s: int = 0, K: int = 0, mol: int = 0) -> Dimension:
        return cls((m, kg, s, K, mol))

    def __mul__(self, other: Dimension) -> Dimension:
        return Dimension(tuple(a + b for a, b in zip(self.exponents, other.exponents, strict=True)))  # type: ignore[arg-type]

    def __truediv__(self, other: Dimension) -> Dimension:
        return Dimension(tuple(a - b for a, b in zip(self.exponents, other.exponents, strict=True)))  # type: ignore[arg-type]

    def __pow__(self, power: int) -> Dimension:
        return Dimension(tuple(a * power for a in self.exponents))  # type: ignore[arg-type]

    def __str__(self) -> str:
        parts = []
        for sym, e in zip(_BASE_SYMBOLS, self.exponents, strict=True):
            if e == 1:
                parts.append(sym)
            elif e != 0:
                parts.append(f"{sym}^{e}")
        return " ".join(parts) if parts else "1"


DIMENSIONLESS = Dimension.of()
LENGTH = Dimension.of(m=1)
MASS = Dimension.of(kg=1)
TIME = Dimension.of(s=1)
TEMPERATURE = Dimension.of(K=1)
AMOUNT = Dimension.of(mol=1)
AREA = LENGTH**2
VOLUME = LENGTH**3
VELOCITY = LENGTH / TIME
FORCE = MASS * LENGTH / TIME**2
PRESSURE = FORCE / AREA
ENERGY = FORCE * LENGTH
POWER = ENERGY / TIME
DENSITY = MASS / VOLUME
DYNAMIC_VISCOSITY = PRESSURE * TIME
PERMEABILITY = AREA
COMPRESSIBILITY = DIMENSIONLESS / PRESSURE
THERMAL_CONDUCTIVITY = POWER / (LENGTH * TEMPERATURE)
SPECIFIC_HEAT = ENERGY / (MASS * TEMPERATURE)
VOLUMETRIC_HEAT_CAPACITY = ENERGY / (VOLUME * TEMPERATURE)
THERMAL_EXPANSION = DIMENSIONLESS / TEMPERATURE
MOLAR_ENERGY = ENERGY / AMOUNT
RATE = DIMENSIONLESS / TIME
HEAT_TRANSFER_COEFFICIENT = POWER / (AREA * TEMPERATURE)
HEAT_FLUX = POWER / AREA
VOLUMETRIC_HEAT_SOURCE = POWER / VOLUME
FORCE_PER_LENGTH = FORCE / LENGTH
TEMPERATURE_GRADIENT = TEMPERATURE / LENGTH
LEAKAGE_COEFFICIENT = VELOCITY / PRESSURE


@dataclass(frozen=True)
class Unit:
    """A unit: ``value_SI = factor * value + offset``."""

    factor: float
    dimension: Dimension
    offset: float = 0.0

    def __mul__(self, other: Unit) -> Unit:
        return Unit(self.factor * other.factor, self.dimension * other.dimension)

    def __truediv__(self, other: Unit) -> Unit:
        return Unit(self.factor / other.factor, self.dimension / other.dimension)

    def __pow__(self, power: int) -> Unit:
        return Unit(self.factor**power, self.dimension**power)


_DAY = 86400.0
_JULIAN_YEAR = 365.25 * _DAY
_DARCY = 9.869233e-13  # m^2

_UNITS: dict[str, Unit] = {
    # length
    "m": Unit(1.0, LENGTH),
    "cm": Unit(1e-2, LENGTH),
    "mm": Unit(1e-3, LENGTH),
    "um": Unit(1e-6, LENGTH),
    "km": Unit(1e3, LENGTH),
    # mass
    "kg": Unit(1.0, MASS),
    "g": Unit(1e-3, MASS),
    # time
    "s": Unit(1.0, TIME),
    "ms": Unit(1e-3, TIME),
    "min": Unit(60.0, TIME),
    "h": Unit(3600.0, TIME),
    "d": Unit(_DAY, TIME),
    "day": Unit(_DAY, TIME),
    "week": Unit(7 * _DAY, TIME),
    "yr": Unit(_JULIAN_YEAR, TIME),
    "year": Unit(_JULIAN_YEAR, TIME),
    # temperature (offset applies only to a bare absolute 'degC')
    "K": Unit(1.0, TEMPERATURE),
    "degC": Unit(1.0, TEMPERATURE, offset=273.15),
    # amount
    "mol": Unit(1.0, AMOUNT),
    "kmol": Unit(1e3, AMOUNT),
    # force, pressure, energy, power
    "N": Unit(1.0, FORCE),
    "kN": Unit(1e3, FORCE),
    "MN": Unit(1e6, FORCE),
    "Pa": Unit(1.0, PRESSURE),
    "mPa": Unit(1e-3, PRESSURE),
    "kPa": Unit(1e3, PRESSURE),
    "MPa": Unit(1e6, PRESSURE),
    "GPa": Unit(1e9, PRESSURE),
    "bar": Unit(1e5, PRESSURE),
    "J": Unit(1.0, ENERGY),
    "kJ": Unit(1e3, ENERGY),
    "MJ": Unit(1e6, ENERGY),
    "W": Unit(1.0, POWER),
    "kW": Unit(1e3, POWER),
    "MW": Unit(1e6, POWER),
    # permeability and viscosity conveniences
    "darcy": Unit(_DARCY, PERMEABILITY),
    "mD": Unit(_DARCY * 1e-3, PERMEABILITY),
    "nD": Unit(_DARCY * 1e-9, PERMEABILITY),
    "cP": Unit(1e-3, DYNAMIC_VISCOSITY),
    # dimensionless conveniences
    "percent": Unit(1e-2, DIMENSIONLESS),
    "%": Unit(1e-2, DIMENSIONLESS),
}

_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z%][A-Za-z0-9_]*|%)"
    r"|(?P<op>\*\*|[*/^()+-]))"
)
_QUANTITY = re.compile(r"^\s*(?P<value>[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(?P<unit>.*)$")


def known_units() -> tuple[str, ...]:
    """Return the sorted tuple of recognised unit symbols."""
    return tuple(sorted(_UNITS))


def _tokenize(expr: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(expr):
        if expr[pos:].strip() == "":
            break
        match = _TOKEN.match(expr, pos)
        if match is None or match.end() == pos:
            raise UnitError(f"cannot parse unit expression {expr!r} at position {pos}")
        tok = match.group("num") or match.group("name") or match.group("op")
        assert tok is not None
        # implicit multiplication between adjacent factors, e.g. "Pa s", "W/(m K)", "m^-1 kg"
        if tokens and _ends_factor(tokens[-1]) and _starts_factor(tok):
            tokens.append("*")
        tokens.append(tok)
        pos = match.end()
    return tokens


def _ends_factor(tok: str) -> bool:
    return tok == ")" or tok[0].isalnum() or tok == "%"


def _starts_factor(tok: str) -> bool:
    return tok == "(" or tok[0].isalpha() or tok == "%" or tok[0].isdigit()


class _Parser:
    def __init__(self, tokens: list[str], expr: str) -> None:
        self.tokens = tokens
        self.i = 0
        self.expr = expr

    def _peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def _next(self) -> str:
        if self.i >= len(self.tokens):
            raise UnitError(f"unexpected end of unit expression {self.expr!r}")
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def parse(self) -> Unit:
        unit = self._expr()
        if self._peek() is not None:
            raise UnitError(f"unexpected token {self._peek()!r} in unit expression {self.expr!r}")
        return unit

    def _expr(self) -> Unit:
        left = self._power()
        while self._peek() in ("*", "/"):
            op = self._next()
            right = self._power()
            left = left * right if op == "*" else left / right
        return left

    def _power(self) -> Unit:
        base = self._atom()
        if self._peek() in ("^", "**"):
            self._next()
            sign = 1
            if self._peek() in ("-", "+"):
                sign = -1 if self._next() == "-" else 1
            tok = self._next()
            if not tok.isdigit():
                raise UnitError(f"exponent must be an integer in {self.expr!r}, got {tok!r}")
            base = base ** (sign * int(tok))
        return base

    def _atom(self) -> Unit:
        tok = self._next()
        if tok == "(":
            inner = self._expr()
            if self._next() != ")":
                raise UnitError(f"missing ')' in unit expression {self.expr!r}")
            return inner
        if tok[0].isdigit():
            if float(tok) != 1.0:
                raise UnitError(
                    f"only the numeral 1 may appear in a unit expression ({self.expr!r})"
                )
            return Unit(1.0, DIMENSIONLESS)
        if tok not in _UNITS:
            raise UnitError(f"unknown unit {tok!r} in {self.expr!r}; known units: {known_units()}")
        unit = _UNITS[tok]
        return Unit(unit.factor, unit.dimension)  # offsets never propagate into compounds


def parse_unit(expr: str) -> Unit:
    """Parse a unit expression into a :class:`Unit`.

    A bare ``"degC"`` keeps its offset; everything else is offset-free.
    """
    text = expr.strip()
    if text in ("", "1", "-"):
        return Unit(1.0, DIMENSIONLESS)
    if text == "degC":
        return _UNITS["degC"]
    return _Parser(_tokenize(text), text).parse()


def parse_quantity(text: str) -> tuple[float, str]:
    """Split ``"5.0 MPa"`` into ``(5.0, "MPa")``."""
    match = _QUANTITY.match(text)
    if match is None:
        raise UnitError(f"cannot parse quantity {text!r}; expected '<number> <unit>'")
    return float(match.group("value")), match.group("unit").strip()


def to_si(
    value: float,
    unit: str,
    expected: Dimension,
    *,
    temperature_kind: Literal["absolute", "difference"] = "absolute",
) -> float:
    """Convert ``value`` given in ``unit`` to SI, checking the dimension.

    Raises
    ------
    UnitError
        If the unit is unknown or its dimension differs from ``expected``.
    """
    parsed = parse_unit(unit)
    if parsed.dimension != expected:
        raise UnitError(f"unit {unit!r} has dimension [{parsed.dimension}], expected [{expected}]")
    offset = parsed.offset if temperature_kind == "absolute" else 0.0
    result = value * parsed.factor + offset
    if not math.isfinite(result):
        raise UnitError(f"quantity {value} {unit} is not finite")
    return result


def quantity_to_si(
    text: str,
    expected: Dimension,
    *,
    temperature_kind: Literal["absolute", "difference"] = "absolute",
) -> float:
    """Convert a quantity string such as ``"20 degC"`` to SI with dimension checking."""
    value, unit = parse_quantity(text)
    if unit == "" and expected != DIMENSIONLESS:
        raise UnitError(f"quantity {text!r} has no unit but dimension [{expected}] is required")
    return to_si(value, unit, expected, temperature_kind=temperature_kind)
