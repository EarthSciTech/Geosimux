"""Tabulated fluid properties on a regular (p, T) grid.

Reference equations of state (Span & Wagner 1996 for CO₂, Leachman et al. 2009 for H₂, IAPWS
formulations for water) are not implemented here; their values are tabulated once with an
external library (CoolProp, Bell et al. 2014) by ``tools/make_property_tables.py`` in the Docker
image and committed with provenance. This module reads, checks and interpolates them.

Format: ``<stem>.npz`` (arrays ``p``, ``t``, ``value``, ``dp``, ``dT``, ``dpdT``, ``valid``) and
``<stem>.json`` (metadata: quantity, units, source library and version, fluid, phase, grid,
generation date, notes, and the SHA-256 of the arrays). Loading verifies the checksum.

Interpolation `[CHOICE]`: **local bicubic Hermite** in (x, T), x = ln p or p, from the nodal
value, ∂/∂p, ∂/∂T and ∂²/∂p∂T supplied by the source. It is C¹ across cells, exact for bicubic
polynomials, fourth-order accurate for smooth data, and local: a cell uses only its own four
nodes, so a phase boundary or an excluded band affects only the cells that touch it (a global
spline would ring several cells away from a density jump). A cell with an invalid node is
invalid; evaluating there is out of range.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from geosimux.fluids.properties import (
    FloatArray,
    PropertyModel,
    PropertyRangeError,
    PropertyValue,
    RangePolicy,
    ValidityRange,
)

PAxis = Literal["linear", "log"]
_ARRAYS = ("p", "t", "value", "dp", "dT", "dpdT", "valid")


@dataclass
class PropertyTable:
    """Values and derivatives of one property on a regular grid.

    Attributes
    ----------
    quantity, units
        Name and SI units of the property.
    p, t
        Strictly increasing grids of absolute pressure [Pa] and temperature [K].
    value, dp, dT, dpdT
        Property, ∂/∂p (at constant T), ∂/∂T (at constant p) and ∂²/∂p∂T; shape
        ``(len(p), len(t))``.
    valid
        False where the source failed or the node is excluded (phase boundary, near-critical
        band).
    p_axis
        Interpolate in ``p`` or in ``ln p``.
    metadata
        Provenance.
    """

    quantity: str
    units: str
    p: FloatArray
    t: FloatArray
    value: FloatArray
    dp: FloatArray
    dT: FloatArray
    dpdT: FloatArray
    valid: NDArray[np.bool_]
    p_axis: PAxis = "log"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in _ARRAYS:
            dtype = bool if name == "valid" else float
            setattr(self, name, np.asarray(getattr(self, name), dtype=dtype))
        if self.p.ndim != 1 or self.t.ndim != 1 or self.p.size < 2 or self.t.size < 2:
            raise ValueError("p and t must be 1D grids with at least 2 nodes")
        if np.any(np.diff(self.p) <= 0.0) or np.any(np.diff(self.t) <= 0.0):
            raise ValueError("grids must be strictly increasing")
        shape = (self.p.size, self.t.size)
        for name in ("value", "dp", "dT", "dpdT", "valid"):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} must have shape (len(p), len(t)) = {shape}")
        if self.p_axis == "log" and self.p[0] <= 0.0:
            raise ValueError("log pressure axis needs positive pressures")
        for name in ("value", "dp", "dT", "dpdT"):
            if not np.all(np.isfinite(getattr(self, name)[self.valid])):
                raise ValueError(f"valid nodes must have finite {name}")

    def checksum(self) -> str:
        h = hashlib.sha256()
        for name in _ARRAYS:
            h.update(np.ascontiguousarray(getattr(self, name)).tobytes())
        return h.hexdigest()

    def save(self, stem: Path) -> None:
        stem.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(stem.with_suffix(".npz"), **{n: getattr(self, n) for n in _ARRAYS})
        meta = dict(self.metadata)
        meta |= {
            "quantity": self.quantity,
            "units": self.units,
            "p_axis": self.p_axis,
            "shape": list(self.value.shape),
            "p_range_Pa": [float(self.p[0]), float(self.p[-1])],
            "t_range_K": [float(self.t[0]), float(self.t[-1])],
            "valid_fraction": float(np.mean(self.valid)),
            "sha256": self.checksum(),
        }
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, stem: Path) -> PropertyTable:
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(stem.with_suffix(".npz")) as d:
            arrays = {n: d[n] for n in _ARRAYS}
        tab = cls(
            quantity=meta["quantity"],
            units=meta["units"],
            p_axis=meta.get("p_axis", "log"),
            metadata=meta,
            **arrays,
        )
        if tab.checksum() != meta["sha256"]:
            raise ValueError(f"checksum mismatch for table {stem}")
        return tab


def _hermite(u: FloatArray) -> tuple[FloatArray, ...]:
    """Cubic Hermite basis on [0, 1] and its derivatives: (h00, h01, h10, h11, d…)."""
    u2, u3 = u * u, u * u * u
    h00 = 2 * u3 - 3 * u2 + 1  # value at 0
    h01 = -2 * u3 + 3 * u2  # value at 1
    h10 = u3 - 2 * u2 + u  # slope at 0
    h11 = u3 - u2  # slope at 1
    d00 = 6 * u2 - 6 * u
    d01 = -6 * u2 + 6 * u
    d10 = 3 * u2 - 4 * u + 1
    d11 = 3 * u2 - 2 * u
    return h00, h01, h10, h11, d00, d01, d10, d11


class TabulatedProperty(PropertyModel):
    """Local bicubic Hermite interpolation of a :class:`PropertyTable`."""

    def __init__(self, table: PropertyTable, name: str | None = None) -> None:
        self.table = table
        self.name = name or f"{table.metadata.get('fluid', '?')} {table.quantity} (table)"
        self.units = table.units
        self.valid_range = ValidityRange(
            p_min=float(table.p[0]),
            p_max=float(table.p[-1]),
            t_min=float(table.t[0]),
            t_max=float(table.t[-1]),
        )
        log = table.p_axis == "log"
        self._x = np.log(table.p) if log else table.p.copy()
        P = table.p[:, None]
        # derivatives with respect to the interpolation coordinate x
        self._fx = table.dp * P if log else table.dp
        self._fxt = table.dpdT * P if log else table.dpdT
        v = table.valid
        self._cell_valid = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]

    def _locate(self, p: FloatArray, t: FloatArray) -> tuple[Any, ...]:
        x = np.log(np.maximum(p, 1e-300)) if self.table.p_axis == "log" else p
        tg = self.table.t
        i = np.clip(np.searchsorted(self._x, x, side="right") - 1, 0, self._x.size - 2)
        j = np.clip(np.searchsorted(tg, t, side="right") - 1, 0, tg.size - 2)
        inside = (x >= self._x[0]) & (x <= self._x[-1]) & (t >= tg[0]) & (t <= tg[-1])
        return x, i, j, inside

    def cell_valid(self, p: FloatArray, t: FloatArray) -> NDArray[np.bool_]:
        """Whether (p, T) lies in a valid grid cell (False outside the grid)."""
        p, t = np.asarray(p, dtype=float), np.asarray(t, dtype=float)
        _, i, j, inside = self._locate(p, t)
        return inside & self._cell_valid[i, j]

    def evaluate(
        self,
        p: Any,
        t: Any,
        *,
        clamp: bool = False,
        policy: RangePolicy = "raise",
    ) -> PropertyValue:
        res = super().evaluate(p, t, clamp=clamp, policy=policy)
        pa, ta = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(t, dtype=float))
        if clamp:
            pa, ta = self.valid_range.clamp(pa, ta)
        bad = ~self.cell_valid(pa, ta)
        n_bad = int(np.count_nonzero(bad))
        if n_bad:
            if clamp:
                return PropertyValue(res.value, res.dp, res.dT, res.n_clamped + n_bad)
            if policy == "raise":
                raise PropertyRangeError(
                    f"{self.name}: {n_bad} point(s) in excluded table cells "
                    "(phase boundary, near-critical band or failed source evaluation)"
                )
        return res

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        tab = self.table
        x, i, j, _ = self._locate(p, t)
        hx = self._x[i + 1] - self._x[i]
        ht = tab.t[j + 1] - tab.t[j]
        u = (x - self._x[i]) / hx
        w = (t - tab.t[j]) / ht
        a00, a01, a10, a11, da00, da01, da10, da11 = _hermite(u)
        b00, b01, b10, b11, db00, db01, db10, db11 = _hermite(w)
        F, Fx, Ft, Fxt = tab.value, self._fx, tab.dT, self._fxt
        val = np.zeros_like(x)
        dvx = np.zeros_like(x)
        dvt = np.zeros_like(x)
        for ki, (A, dA, AS, dAS) in enumerate(((a00, da00, a10, da10), (a01, da01, a11, da11))):
            for kj, (B, dB, BS, dBS) in enumerate(((b00, db00, b10, db10), (b01, db01, b11, db11))):
                ii, jj = i + ki, j + kj
                f, fx, ft, fxt = F[ii, jj], Fx[ii, jj], Ft[ii, jj], Fxt[ii, jj]
                val += A * B * f + AS * hx * B * fx + A * BS * ht * ft + AS * BS * hx * ht * fxt
                dvx += (
                    dA * B * f + dAS * hx * B * fx + dA * BS * ht * ft + dAS * BS * hx * ht * fxt
                ) / hx
                dvt += (
                    A * dB * f + AS * hx * dB * fx + A * dBS * ht * ft + AS * dBS * hx * ht * fxt
                ) / ht
        dvp = dvx / p if tab.p_axis == "log" else dvx
        return PropertyValue(val, dvp, dvt)


class LowPressureExtension(PropertyModel):
    """C¹ linear continuation of a tabulated property below its lowest table pressure p₀
    (liquid water under large suction, where p_l = p_g − p_c falls far below 0):

        f(p, T) = f(p₀, T) + ∂f/∂p(p₀, T) (p − p₀),   p < p₀,

    so value and ∂/∂p are continuous at p₀; ∂f/∂T below p₀ adds ∂²f/∂p∂T(p₀, T)(p − p₀), the
    mixed derivative taken by a central difference of the table's ∂f/∂p in T (step ``ht``,
    one-sided at the temperature bounds). A stated model, not a measured property `[CHOICE]`:
    for the density it is the compressibility at p₀; at −160 MPa it differs from an exponential
    continuation by well under 1 %. Above p₀ the table is used unchanged."""

    def __init__(self, base: TabulatedProperty, ht: float = 1e-3) -> None:
        self.base = base
        r = base.valid_range
        self.p0 = float(r.p_min)
        self.ht = float(ht)
        self.name = f"{base.name}, extended below {self.p0:g} Pa"
        self.units = base.units
        self.valid_range = ValidityRange(p_min=None, p_max=r.p_max, t_min=r.t_min, t_max=r.t_max)

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        pa, ta = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(t, dtype=float))
        res = self.base.evaluate(np.maximum(pa, self.p0), ta)
        below = pa < self.p0
        if not np.any(below):
            return res
        v, dp, dt = (np.array(np.broadcast_to(a, pa.shape), dtype=float) for a in (res.value, res.dp, res.dT))
        tb = ta[below]
        r = self.base.valid_range
        tp = np.minimum(tb + self.ht, r.t_max)
        tm = np.maximum(tb - self.ht, r.t_min)
        p0 = np.full(tb.shape, self.p0)
        dpt = (self.base.evaluate(p0, tp).dp - self.base.evaluate(p0, tm).dp) / (tp - tm)
        dl = pa[below] - self.p0
        v[below] += dp[below] * dl
        dt[below] += dpt * dl
        return PropertyValue(v, dp, dt)


def load_property(directory: Path, stem: str) -> TabulatedProperty:
    """Load ``directory/stem.{npz,json}`` as a :class:`TabulatedProperty`."""
    return TabulatedProperty(PropertyTable.load(directory / stem))


def table_from_function(
    f: Any,
    p: FloatArray,
    t: FloatArray,
    quantity: str,
    units: str,
    p_axis: PAxis = "log",
    metadata: dict[str, Any] | None = None,
) -> PropertyTable:
    """Tabulate a complex-safe function f(p, T) with exact derivatives (tests, ideal gases).

    ∂/∂p and ∂/∂T by complex step; the cross derivative by a complex step in T of the
    complex-step ∂/∂p evaluated with a real central difference (accurate to ~1e-8 relative).
    """
    from geosimux.fluids.properties import complex_step

    P, T = np.meshgrid(np.asarray(p, float), np.asarray(t, float), indexing="ij")
    r = complex_step(f, P, T)
    ht = 1e-5 * np.maximum(T, 1.0)
    dp_plus = complex_step(f, P, T + ht).dp
    dp_minus = complex_step(f, P, T - ht).dp
    return PropertyTable(
        quantity=quantity,
        units=units,
        p=np.asarray(p, float),
        t=np.asarray(t, float),
        value=r.value,
        dp=r.dp,
        dT=r.dT,
        dpdT=(dp_plus - dp_minus) / (2 * ht),
        valid=np.ones(P.shape, dtype=bool),
        p_axis=p_axis,
        metadata=metadata or {},
    )
