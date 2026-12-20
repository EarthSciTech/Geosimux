"""Triaxial creep-test forward models for calibration studies.

Under stress control in triaxial compression the radial-return direction is fixed, and the
creep levels reduce to scalar ODEs in the creep strain γ (Θ = 1, R₀ = 0):

    L1:  γ̇ = A (q/σ_ref)ⁿ
    L2a: γ̇ = A ⟨(q − R)/σ_ref⟩ⁿ,                Ṙ = h_R (1 − R/ΔR) γ̇ − R/τ_R
    L2b: γ̇ = A (q/σ_ref)ⁿ ((r₀ + r)/r₀)^(−c),   ṙ = γ̇ − r/τ_R

They are integrated stage by stage with DOP853 (rtol 1e-10; the systems are not stiff on the
stage time scales). MP-K0 checks them against the
material-point driver.

Parameter vectors (transformed; ``ln`` = natural log):
- L1 ``(ln A, n)``;
- L2a ``(ln A, n, ln ΔR, ln h_R, ln τ_R)``;
- L2b ``(ln A, n, c, ln r₀, ln τ_R)``.

``fixed`` entries remove components from the vector (e.g. ``{"n": 5.0}``, or τ_R = ∞ via
``{"ln_tau": inf}``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
DAY = 86400.0
SIGMA_REF = 1e6

NAMES: dict[str, tuple[str, ...]] = {
    "L1": ("ln_A", "n"),
    "L2a": ("ln_A", "n", "ln_dR", "ln_h", "ln_tau"),
    "L2b": ("ln_A", "n", "c", "ln_r0", "ln_tau"),
}


@dataclass(frozen=True)
class Protocol:
    """Piecewise-constant deviatoric stress: ``stages`` = ((duration [s], q [Pa]), ...)."""

    stages: tuple[tuple[float, float], ...]
    sample_dt: float = 6 * 3600.0

    @property
    def duration(self) -> float:
        return float(sum(d for d, _ in self.stages))

    def times(self) -> FloatArray:
        n = round(self.duration / self.sample_dt)
        return np.asarray(np.arange(1, n + 1) * self.sample_dt, dtype=np.float64)

    def stress(self, t: float) -> float:
        acc = 0.0
        for d, q in self.stages:
            acc += d
            if t < acc:
                return q
        return self.stages[-1][1]


def protocol_a() -> Protocol:
    """P-A: monotonic multi-stage, q = 6, 9, 12, 15 MPa, 30 d each."""
    return Protocol(tuple((30 * DAY, q * 1e6) for q in (6.0, 9.0, 12.0, 15.0)))


def protocol_b() -> Protocol:
    """P-B: 12 MPa for 10 d / 2 MPa for 10 d, six times."""
    return Protocol(tuple(st for _ in range(6) for st in ((10 * DAY, 12e6), (10 * DAY, 2e6))))


def protocol_c() -> Protocol:
    """P-C: 6 and 9 MPa for 30 d each, then three P-B cycles."""
    head = ((30 * DAY, 6e6), (30 * DAY, 9e6))
    tail = tuple(st for _ in range(3) for st in ((10 * DAY, 12e6), (10 * DAY, 2e6)))
    return Protocol(head + tail)


def single_stage(q: float = 12e6, days: float = 120.0) -> Protocol:
    return Protocol(((days * DAY, q),))


def unpack(
    level: str, theta: Sequence[float] | FloatArray, fixed: Mapping[str, float] | None = None
) -> dict:
    """Named natural parameters from the transformed vector (with fixed entries)."""
    names = [n for n in NAMES[level] if not fixed or n not in fixed]
    vals = dict(zip(names, (float(v) for v in theta), strict=True))
    if fixed:
        vals |= {k: float(v) for k, v in fixed.items()}
    out = {"A": math.exp(vals["ln_A"]), "n": vals["n"]}
    if level == "L2a":
        out |= {"dR": math.exp(vals["ln_dR"]), "h": math.exp(vals["ln_h"])}
    if level == "L2b":
        out |= {"c": vals["c"], "r0": math.exp(vals["ln_r0"])}
    if level in ("L2a", "L2b"):
        out["tau"] = math.exp(vals["ln_tau"]) if math.isfinite(vals["ln_tau"]) else math.inf
    return out


def free_names(level: str, fixed: Mapping[str, float] | None = None) -> tuple[str, ...]:
    return tuple(n for n in NAMES[level] if not fixed or n not in fixed)


def _rhs(level: str, p: dict, q: float):  # type: ignore[no-untyped-def]
    a, n = p["A"], p["n"]
    if level == "L1":
        rate = a * (q / SIGMA_REF) ** n

        def f1(_t: float, y: FloatArray) -> FloatArray:
            return np.array([rate])

        return f1
    if level == "L2a":
        dr, h, tau = p["dR"], p["h"], p["tau"]
        inv_tau = 0.0 if math.isinf(tau) else 1.0 / tau

        def f2(_t: float, y: FloatArray) -> FloatArray:
            over = max(q - y[1], 0.0) / SIGMA_REF
            g = a * over**n
            return np.array([g, h * (1.0 - y[1] / dr) * g - y[1] * inv_tau])

        return f2
    c, r0, tau = p["c"], p["r0"], p["tau"]
    inv_tau = 0.0 if math.isinf(tau) else 1.0 / tau
    base = a * (q / SIGMA_REF) ** n

    def f3(_t: float, y: FloatArray) -> FloatArray:
        g = base * ((r0 + max(y[1], 0.0)) / r0) ** (-c)
        return np.array([g, g - y[1] * inv_tau])

    return f3


def simulate(
    level: str,
    theta: Sequence[float] | FloatArray,
    protocol: Protocol,
    fixed: Mapping[str, float] | None = None,
    t_eval: FloatArray | None = None,
    rtol: float = 1e-10,
) -> FloatArray:
    """Creep strain γ at ``t_eval`` (default: the protocol sample times)."""
    from scipy.integrate import solve_ivp

    p = unpack(level, theta, fixed)
    te = protocol.times() if t_eval is None else np.asarray(t_eval, dtype=float)
    y = np.zeros(1 if level == "L1" else 2)
    out = np.zeros(te.size)
    t0 = 0.0
    gscale = 1e-6
    for d, q in protocol.stages:
        t1 = t0 + d
        sel = (te > t0) & (te <= t1 + 1e-9)
        if level == "L1":
            rate = p["A"] * (q / SIGMA_REF) ** p["n"]
            out[sel] = y[0] + rate * (te[sel] - t0)
            y = np.array([y[0] + rate * d])
        else:
            pts = np.unique(np.concatenate([te[sel], [t1]]))
            sol = solve_ivp(
                _rhs(level, p, q),
                (t0, t1),
                y,
                method="DOP853",
                t_eval=pts,
                rtol=rtol,
                atol=np.array([gscale * rtol, (1e3 if level == "L2a" else gscale) * rtol]),
            )
            if not sol.success:
                raise RuntimeError(f"forward model failed: {sol.message}")
            vals = np.interp(te[sel], sol.t, sol.y[0])
            out[sel] = vals
            y = sol.y[:, -1].copy()
        t0 = t1
    return out


def truth(level: str, match: Mapping[str, object]) -> FloatArray:
    """The truth vectors from a Stage J ``matching.json`` dictionary."""
    a = float(match["A"])  # type: ignore[arg-type]
    if level == "L1":
        return np.array([math.log(a), 5.0])
    if level == "L2a":
        m = match["L2a_tau30"]
        assert isinstance(m, Mapping)
        return np.array(
            [math.log(m["A"]), 5.0, math.log(m["R_sat"]), math.log(m["h_R"]), math.log(m["tau_R"])]
        )
    m = match["L2b_tau30"]
    assert isinstance(m, Mapping)
    return np.array([math.log(m["A"]), 5.0, m["c"], math.log(m["r0"]), math.log(m["tau_R"])])


def bounds(level: str, fixed: Mapping[str, float] | None = None) -> tuple[FloatArray, FloatArray]:
    """Admissible bounds: n ≥ 1, c ≥ 0, positive scales (log space, wide)."""
    table = {
        "ln_A": (math.log(1e-25), math.log(1e-5)),
        "n": (1.0, 10.0),
        "ln_dR": (math.log(1e3), math.log(5e7)),
        "ln_h": (math.log(1e6), math.log(1e14)),
        "ln_tau": (math.log(3600.0), math.log(1e11)),
        "c": (0.0, 10.0),
        "ln_r0": (math.log(1e-10), math.log(1e-1)),
    }
    names = free_names(level, fixed)
    return np.array([table[k][0] for k in names]), np.array([table[k][1] for k in names])


def check_bounds(level: str, lower: FloatArray, upper: FloatArray) -> None:
    """Refuse bounds outside the admissibility conditions (n ≥ 1, c ≥ 0; spec 01 §F.5)."""
    names = NAMES[level][: len(lower)] if len(lower) == len(NAMES[level]) else None
    if names is None:
        raise ValueError("bounds do not match the parameter vector")
    for i, name in enumerate(names):
        if name == "n" and lower[i] < 1.0:
            raise ValueError("inadmissible bound: n < 1")
        if name == "c" and lower[i] < 0.0:
            raise ValueError("inadmissible bound: c < 0")
