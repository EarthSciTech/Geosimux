"""Lumped gas cavern coupled two-way to the salt THM problem.

The cavern gas has a uniform pressure p and temperature T_c, mass m and internal energy
U = m u(p, T_c). n is the unit normal of the salt domain on the wall, pointing into the
cavern. Over a step [t_n, t_n+1], backward Euler gives

    F₁ = ρ(p, T_c) V − m_n+1                                                   = 0
    F₂ = m_n+1 u(p, T_c) − U_n − Δm⁺ h(p, T_in) + Δm⁻ h(p, T_c)
         + p (V − V_n) − Δt Q_w                                                = 0

with:
- V = V₀ − 2π ∫_wall r u·n ds;
- Q_w = 2π ∫_wall r h_w (T − T_c) ds, the heat into the gas.

The salt sees the wall load −p n and the Robin condition −λ∇T·n = h_w (T − T_c), with the
same p and T_c.

**Interface iteration.** y = (p, T_c), and z(y) = (V, Q_w) is the salt response, from a full
monolithic THM solve with y frozen. Each iteration:
1. solves the gas equations exactly (Newton with table derivatives) for a linear model
   z ≈ z^k + S (y − y^k);
2. evaluates the salt at the new y (warm-started Newton);
3. updates the sensitivity S by Broyden's rank-one secant formula (in scaled variables);
4. stops when the true residual F(y^k, z(y^k)) is below tolerance.

The plain lagged variant keeps S fixed at its initial estimate (MP-J4). S is carried from
step to step. The cavern state is committed only with the salt, so a rejected step leaves
both at t_n.

Units SI. Gas mass m [kg], energy U [J], volume V [m³]. 2π factors make V and Q_w totals
over the full revolution.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from geosimux.fluids.properties import PropertyRangeError
from geosimux.solvers.time_control import (
    IntegrationReport,
    StepMetrics,
    StepOutcome,
    TimeController,
    TimeStepPolicy,
    integrate,
)

TWO_PI = 2.0 * math.pi
GAS_CONSTANT = 8.314462618


# ============================================================================ gas models
@dataclass(frozen=True)
class GasState:
    """ρ, h and their partial derivatives at (p, T); u = h − p/ρ."""

    p: float
    t: float
    rho: float
    rho_p: float
    rho_t: float
    h: float
    h_p: float
    h_t: float

    @property
    def u(self) -> float:
        return self.h - self.p / self.rho

    @property
    def u_p(self) -> float:
        return self.h_p - 1.0 / self.rho + self.p * self.rho_p / self.rho**2

    @property
    def u_t(self) -> float:
        return self.h_t + self.p * self.rho_t / self.rho**2


class GasModel(Protocol):
    """Equation of state of the cavern gas."""

    def state(self, p: float, t: float) -> GasState: ...


@dataclass(frozen=True)
class IdealGas:
    """Calorically perfect ideal gas: ρ = pM/(RT), h = c_p T (verification, MP-J0/J1)."""

    molar_mass: float
    cp: float

    @property
    def cv(self) -> float:
        return self.cp - GAS_CONSTANT / self.molar_mass

    @property
    def gamma(self) -> float:
        return self.cp / self.cv

    def state(self, p: float, t: float) -> GasState:
        rho = p * self.molar_mass / (GAS_CONSTANT * t)
        return GasState(p, t, rho, rho / p, -rho / t, self.cp * t, 0.0, self.cp)


class TabulatedGas:
    """Pure gas from the reference tables: ``"H2"`` or ``"CO2"``."""

    def __init__(self, gas: str = "H2") -> None:
        from geosimux.fluids.catalogue import gas_phase

        phase = gas_phase(gas)
        self.gas = gas
        self._rho = phase.density
        self._h = phase.enthalpy

    def state(self, p: float, t: float) -> GasState:
        pa, ta = np.array([p]), np.array([t])
        r = self._rho.evaluate(pa, ta)
        h = self._h.evaluate(pa, ta)
        return GasState(
            p,
            t,
            float(r.value[0]),
            float(r.dp[0]),
            float(r.dT[0]),
            float(h.value[0]),
            float(h.dp[0]),
            float(h.dT[0]),
        )


# ============================================================================ schedule
@dataclass(frozen=True)
class RateSegment:
    """Constant mass rate ṁ [kg/s] on [t0, t1] (> 0 injection)."""

    t0: float
    t1: float
    rate: float


@dataclass
class RateSchedule:
    """Piecewise-constant mass-rate schedule; zero outside the segments."""

    segments: list[RateSegment] = field(default_factory=list)

    def increments(self, ta: float, tb: float) -> tuple[float, float]:
        """(Δm⁺, Δm⁻) over [ta, tb]: injected and withdrawn mass, both ≥ 0."""
        dm_in = dm_out = 0.0
        for s in self.segments:
            overlap = min(tb, s.t1) - max(ta, s.t0)
            if overlap > 0.0:
                if s.rate > 0.0:
                    dm_in += s.rate * overlap
                else:
                    dm_out -= s.rate * overlap
        return dm_in, dm_out

    def rate(self, t: float) -> float:
        """ṁ at t; at a segment end the later segment wins."""
        out = 0.0
        for s in self.segments:
            if s.t0 <= t < s.t1:
                out = s.rate
        return out

    def breakpoints(self, t_start: float = -math.inf, t_end: float = math.inf) -> list[float]:
        pts = {s.t0 for s in self.segments} | {s.t1 for s in self.segments}
        return sorted(t for t in pts if t_start < t < t_end)

    @classmethod
    def cyclic(
        cls, period: float, n_cycles: int, working_mass: float, start: float = 0.0
    ) -> RateSchedule:
        """W(P/8) – shut-in(P/4) – I(P/4) – shut-in(P/4) – W(P/8).

        The withdrawal phases remove Δm/2 each and the injection adds Δm, so every cycle ends
        at the initial mass.
        """
        rate = 4.0 * working_mass / period
        segs: list[RateSegment] = []
        for k in range(n_cycles):
            t = start + k * period
            fr = [0.0, 0.125, 0.375, 0.625, 0.875, 1.0]
            rates = [-rate, 0.0, rate, 0.0, -rate]
            for i, r in enumerate(rates):
                if r != 0.0:
                    segs.append(RateSegment(t + fr[i] * period, t + fr[i + 1] * period, r))
        return cls(segs)


# ============================================================================ wall integrals
def wall_weight(prob: Any, symmetry: float = 1.0) -> tuple[Any, float]:
    """(integrand weight, scalar factor) that turn model integrals into cavern totals.

    - Axisymmetric (r = x[0]): (2π r, 2π); the salt balances are per radian.
    - 3D: (m_s, m_s), with m_s the number of mirror copies of the model (4 for a quarter
      model whose mirror planes contain the cavern axis).
    """
    import ufl

    if prob.settings.hypothesis == "axisymmetric":
        x = ufl.SpatialCoordinate(prob.msh)
        return TWO_PI * x[0], TWO_PI
    if prob.msh.geometry.dim == 3:
        return float(symmetry), float(symmetry)
    raise ValueError("the cavern coupling needs an axisymmetric or a 3D salt problem")


def wall_volume(prob: Any, wall: str, symmetry: float = 1.0) -> float:
    """Volume enclosed by the wall at u = 0: V₀ = −(1/3) ∫_wall w x·n ds (mesh geometry), with
    the weight w of :func:`wall_weight`. In 3D the mirror planes must contain the cavern axis,
    so that x·n = 0 on the cut faces of the cavity."""
    import ufl

    w, _ = wall_weight(prob, symmetry)
    x = ufl.SpatialCoordinate(prob.msh)
    n = ufl.FacetNormal(prob.msh)
    return _assemble(prob, -w / 3.0 * ufl.dot(x, n) * prob.ds(wall))


def volume_change_form(prob: Any, wall: str, symmetry: float = 1.0) -> Any:
    """Compiled form of ΔV = −∫_wall w u·n ds (linearised; after the problem is built)."""
    import ufl
    from dolfinx import fem

    w, _ = wall_weight(prob, symmetry)
    n = ufl.FacetNormal(prob.msh)
    return fem.form(-w * ufl.dot(prob.u_, n) * prob.ds(wall))


def assemble_global(prob: Any, form: Any) -> float:
    """Sum of a compiled scalar form over all ranks."""
    from dolfinx import fem
    from mpi4py import MPI

    return float(prob.msh.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM))


def wall_cell_stresses(prob: Any, wall_facets: np.ndarray) -> dict[str, np.ndarray]:
    """Cell-mean stresses of the cells on the wall facets, with the wall geometry (2D axisym.).

    Returns, per owned wall facet:
    - ``r``, ``z`` (facet midpoint), ``w`` = 2π r × facet length (area weight);
    - ``t`` (unit in-plane tangent);
    - ``sig`` (3 × 3 total stress of the adjacent cell, θθ in the zz slot as in
      :mod:`.kinematics`; Biot α is taken as zero, so this is the effective stress);
    - ``gamma`` (cell-mean accumulated creep strain, 0 if the model has none).

    These are O(h) cell values, for diagnostics only.
    """
    from geosimux.core.tensors import from_mandel

    msh = prob.msh
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    msh.topology.create_connectivity(tdim - 1, 0)
    f2c = msh.topology.connectivity(tdim - 1, tdim)
    f2v = msh.topology.connectivity(tdim - 1, 0)
    n_owned_f = msh.topology.index_map(tdim - 1).size_local
    n_owned_c = msh.topology.index_map(tdim).size_local
    xv = msh.geometry.x
    # vertex → geometry node (P1 geometry: identical numbering through the dofmap of cells)
    c2v = msh.topology.connectivity(tdim, 0)
    gdm = msh.geometry.dofmaps[0]
    v2g = np.zeros(
        msh.topology.index_map(0).size_local + msh.topology.index_map(0).num_ghosts, dtype=np.int64
    )
    for c in range(gdm.shape[0]):
        v2g[c2v.links(c)] = gdm[c][: len(c2v.links(c))]
    cell_region: dict[int, tuple[int, int]] = {}
    for k, rd in enumerate(prob.bridge.regions):
        for i, c in enumerate(rd.cells.tolist()):
            cell_region[c] = (k, i)
    sig_all = prob.bridge.gather_array("sig")
    gam_all: dict[str, np.ndarray] = {}
    for rd in prob.bridge.regions:
        try:
            gam_all[rd.region.name] = np.asarray(rd.store.committed_view()["gamma"])
        except KeyError:
            gam_all[rd.region.name] = np.zeros(rd.cells.size * prob.bridge.n_qp)
    nq = prob.bridge.n_qp
    out: dict[str, list[Any]] = {k: [] for k in ("r", "z", "w", "t", "sig", "gamma")}
    for f in np.asarray(wall_facets, dtype=np.int64):
        if f >= n_owned_f:
            continue
        cells = f2c.links(f)
        c = int(cells[0])
        if c >= n_owned_c or c not in cell_region:
            continue
        k, i = cell_region[c]
        rd = prob.bridge.regions[k]
        sig_m = sig_all[rd.region.name][i * nq : (i + 1) * nq].mean(axis=0)
        gam = float(np.mean(gam_all[rd.region.name][i * nq : (i + 1) * nq]))
        v = v2g[f2v.links(f)]
        x0, x1 = xv[v[0], :2], xv[v[1], :2]
        d = x1 - x0
        length = float(np.hypot(*d))
        mid = 0.5 * (x0 + x1)
        out["r"].append(mid[0])
        out["z"].append(mid[1])
        out["w"].append(TWO_PI * mid[0] * length)
        out["t"].append(d / length)
        out["sig"].append(from_mandel(sig_m[None, :], 2)[0])
        out["gamma"].append(gam)
    return {
        "r": np.asarray(out["r"]),
        "z": np.asarray(out["z"]),
        "w": np.asarray(out["w"]),
        "t": np.asarray(out["t"]).reshape(-1, 2),
        "sig": np.asarray(out["sig"]).reshape(-1, 3, 3),
        "gamma": np.asarray(out["gamma"]),
    }


def _assemble(prob: Any, integrand: Any) -> float:
    from dolfinx import fem
    from mpi4py import MPI

    val = fem.assemble_scalar(fem.form(integrand))
    return float(prob.msh.comm.allreduce(val, op=MPI.SUM))


# ============================================================================ coupling
@dataclass
class CavernState:
    """Committed cavern state at the end of a step."""

    t: float
    p: float
    t_c: float
    m: float
    u_tot: float
    v: float
    q_w: float
    t_b: float = math.nan
    """Brine-sump temperature [K]; NaN without a sump."""


@dataclass(frozen=True)
class BrineSump:
    """Brine sump at the cavern bottom: constant volume, lumped thermal body.

    Attributes
    ----------
    volume_fraction
        V_b/V at the end of the excavation.
    h_i
        Gas–brine heat-transfer coefficient [W/(m²·K)].
    area
        Free-surface area A_i [m²] (the full-revolution value).
    salinity
        NaCl molality [mol/kg] for the brine density (Batzle & Wang 1992).
    """

    volume_fraction: float
    h_i: float
    area: float
    salinity: float = 6.0


class CavernCoupling:
    """Step driver for a THM salt problem with a lumped gas cavern (module docstring).

    Parameters
    ----------
    prob
        The salt problem, before its first solve. Fields M (and T unless ``isothermal``).
    wall
        Name of the registered wall boundary.
    gas
        Equation of state.
    schedule
        Mass-rate schedule (absolute times).
    h_w
        Wall heat-transfer coefficient [W/(m²·K)].
    t_inj
        Injection temperature [K]; the gas-side enthalpy of injected mass is h(p, T_inj).
    isothermal
        T_c fixed at its initial value, with no energy balance (the salt T field must then be
        absent).
    method
        ``"broyden"`` (secant sensitivity updates) or ``"lagged"`` (fixed initial sensitivity).
    compliance
        Initial estimate of ∂V/∂p [m³/Pa]; default 3V₀/(4G) with G the first region's shear
        modulus.
    """

    def __init__(
        self,
        prob: Any,
        wall: str,
        gas: GasModel,
        schedule: RateSchedule,
        *,
        h_w: float = 0.0,
        t_inj: float | None = None,
        isothermal: bool = False,
        tol: float = 1e-10,
        max_iterations: int = 12,
        method: Literal["broyden", "lagged"] = "broyden",
        compliance: float | None = None,
        sump: BrineSump | None = None,
        symmetry: float = 1.0,
    ) -> None:
        from dolfinx import default_real_type, fem

        self.prob = prob
        self.wall = wall
        self.gas = gas
        self.schedule = schedule
        self.h_w = float(h_w)
        self.t_inj = t_inj
        self.isothermal = isothermal
        self.symmetry = float(symmetry)
        """3D only: number of mirror copies of the salt model."""
        self.tol = tol
        self.max_iterations = max_iterations
        self.method = method
        if isothermal and "T" in prob.fields:
            raise ValueError("an isothermal cavern needs a salt problem without the T field")
        if not isothermal and "T" not in prob.fields:
            raise ValueError("a thermal cavern needs the salt T field (or isothermal=True)")
        # typed Any: the petsc4py/numpy stubs of the image type Constant.value as an array
        self.p_c: Any = fem.Constant(prob.msh, default_real_type(0.0))
        self.T_c: Any = fem.Constant(prob.msh, default_real_type(0.0))
        prob.add_normal_load(wall, self.p_c)
        if not isothermal:
            prob.add_convective(wall, self.h_w, self.T_c)
        self._compliance_guess = compliance
        self._forms: dict[str, Any] | None = None
        self.state: CavernState | None = None
        self.v0 = math.nan
        self.area = math.nan
        self.S: np.ndarray | None = None
        self._drift = np.zeros(2)
        self.history: list[dict[str, Any]] = []
        self.on_commit: list[Callable[[CavernCoupling], dict[str, Any]]] = []
        self.timings = {"salt": 0.0, "gas": 0.0}
        if sump is not None and isothermal:
            raise ValueError("a brine sump needs the energy balance (not isothermal)")
        self.sump = sump
        self.sump_volume = 0.0
        """V_b [m³], set at the excavation."""
        self.sump_heat_capacity = 0.0
        """m_w c_p,w [J/K], set at the excavation."""
        self.t = 0.0
        self._trial: dict[str, Any] = {}
        self.controller: TimeController | None = None

    # ------------------------------------------------------------------ set-up
    def _build_forms(self) -> dict[str, Any]:
        import ufl
        from dolfinx import fem

        prob = self.prob
        if prob._problem is None:
            prob._build()
        w, _ = wall_weight(prob, self.symmetry)
        n = ufl.FacetNormal(prob.msh)
        ds = prob.ds(self.wall)
        forms = {"dv": fem.form(-w * ufl.dot(prob.u_, n) * ds)}
        if not self.isothermal:
            forms["q"] = fem.form(w * self.h_w * (prob.T_ - self.T_c) * ds)
            forms["t_mean"] = fem.form(w * prob.T_ * ds)
        self.v0 = wall_volume(prob, self.wall, self.symmetry)
        self.area = _assemble(prob, w * ds)
        return forms

    def _scalar(self, name: str) -> float:
        from dolfinx import fem
        from mpi4py import MPI

        assert self._forms is not None
        return float(
            self.prob.msh.comm.allreduce(fem.assemble_scalar(self._forms[name]), op=MPI.SUM)
        )

    def response(self) -> tuple[float, float]:
        """(V, Q_w) of the current salt iterate."""
        v = self.v0 + self._scalar("dv")
        q = 0.0 if self.isothermal else self._scalar("q")
        return v, q

    def excavate(self, p0: float, t_c0: float, duration: float = 1.0) -> None:
        """Instantaneous excavation.

        The wall load is set to −p₀ n and the salt is solved over ``duration`` [s] with p held
        at p₀. The gas mass m₀ = ρ(p₀, T_c0) V is then fixed. The salt problem must be at
        t = 0 with its initial state set.
        """
        self._forms = self._build_forms()
        self.p_c.value = p0
        self.T_c.value = t_c0
        out = self.prob.try_step(0.0, duration)
        if not out.converged:
            raise RuntimeError(f"excavation step failed: {out.failure_reason}")
        self.prob.commit(duration)
        v, q = self.response()
        gs = self.gas.state(p0, t_c0)
        t_b0 = math.nan
        if self.sump is not None:
            self._init_sump(p0, t_c0, v)
            t_b0 = t_c0
        m0 = gs.rho * (v - self.sump_volume)
        self.state = CavernState(duration, p0, t_c0, m0, m0 * gs.u, v, q, t_b0)
        self.t = duration
        g = float(self.prob.regions[0].properties.shear_modulus)
        c_v = self._compliance_guess if self._compliance_guess else 3.0 * v / (4.0 * g)
        self.S = np.array([[c_v * 1e6, 0.0], [0.0, -self.h_w * self.area]])
        self._record(duration, q_gas=q, iterations=0, residuals=(0.0, 0.0), dm=(0.0, 0.0))

    def _init_sump(self, p0: float, t0: float, v: float) -> None:
        """V_b and the brine heat capacity from the initial state."""
        from geosimux.fluids.brine import BrineDensity
        from geosimux.fluids.catalogue import table_directory
        from geosimux.fluids.constants import MOLAR_MASS
        from geosimux.fluids.tables import load_property

        sp = self.sump
        assert sp is not None
        pa, ta = np.array([p0]), np.array([t0])
        rho_b = float(BrineDensity(sp.salinity).evaluate(pa, ta).value[0])
        cp_w = float(
            load_property(table_directory(), "H2O_liquid_heat_capacity").evaluate(pa, ta).value[0]
        )
        self.sump_volume = sp.volume_fraction * v
        m_bs = rho_b * self.sump_volume
        m_w = m_bs / (1.0 + sp.salinity * MOLAR_MASS["NaCl"])  # brine per kg water: 1 + m M
        self.sump_heat_capacity = m_w * cp_w

    def _brine_temperature(self, t_c: float, dt: float) -> float:
        """Backward-Euler T_b at the gas temperature t_c."""
        st = self.state
        assert st is not None and self.sump is not None
        c, ha = self.sump_heat_capacity, self.sump.h_i * self.sump.area
        return (c * st.t_b + dt * ha * t_c) / (c + dt * ha)

    # ------------------------------------------------------------------ gas solve
    def _residuals(
        self, y: np.ndarray, z: np.ndarray, m1: float, dm: tuple[float, float], dt: float
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Scaled residuals (F₁/m, F₂/E) and the Jacobian ∂F/∂y at frozen z (S applied outside)."""
        st = self.state
        assert st is not None
        p, tc = float(y[0]) * 1e6, float(y[1])
        v, q = float(z[0]), float(z[1])
        g = self.gas.state(p, tc)
        vg = v - self.sump_volume
        f1 = g.rho * vg - m1
        if self.isothermal:
            jac = np.array([[g.rho_p * vg * 1e6, 0.0], [0.0, 1.0]])
            return np.array([f1, 0.0]), jac, 1.0
        dm_in, dm_out = dm
        h_in_p = 0.0
        h_in = 0.0
        if dm_in > 0.0:
            gi = self.gas.state(p, float(self.t_inj if self.t_inj is not None else tc))
            h_in, h_in_p = gi.h, gi.h_p
        f2 = m1 * g.u - st.u_tot - dm_in * h_in + dm_out * g.h + p * (v - st.v) - dt * q
        e_scale = abs(m1 * g.u) + abs(dm_in * h_in) + abs(dm_out * g.h) + 1.0
        f2_t = 0.0
        if self.sump is not None:
            # heat into the brine through its free surface
            # heat Δt h_i A_i (T_c − T_b) with T_b eliminated in closed form, written without the
            # cancellation of T_c − T_b, which is round-off times Δt h_i A_i for large h_i A_i
            c, ha = self.sump_heat_capacity, self.sump.h_i * self.sump.area
            f2_t = dt * ha * c / (c + dt * ha)
            f2 += f2_t * (tc - st.t_b)
        jac = np.array(
            [
                [g.rho_p * vg * 1e6, g.rho_t * vg],
                [
                    (m1 * g.u_p - dm_in * h_in_p + dm_out * g.h_p + (v - st.v)) * 1e6,
                    m1 * g.u_t + dm_out * g.h_t + f2_t,
                ],
            ]
        )
        return np.array([f1, f2]), jac, e_scale

    def _gas_solve(
        self,
        y_k: np.ndarray,
        z_k: np.ndarray,
        m1: float,
        dm: tuple[float, float],
        dt: float,
    ) -> np.ndarray:
        """Solve F(y, z^k + S(y − y^k)) = 0 for y (Newton, damped)."""
        assert self.S is not None and self.state is not None
        S = self.S
        y = y_k.copy()
        for _ in range(60):
            z = z_k + S @ (y - y_k)
            f, jac, e = self._residuals(y, z, m1, dm, dt)
            rho = self.gas.state(float(y[0]) * 1e6, float(y[1])).rho
            dfdz = np.array([[rho, 0.0], [float(y[0]) * 1e6, -dt]])
            full = jac + dfdz @ S
            if self.isothermal:
                full = np.array([[full[0, 0], 0.0], [0.0, 1.0]])
                f = np.array([f[0], 0.0])
            if np.all(np.abs(f) / np.array([max(m1, 1.0), e]) < 1e-14):
                return y
            dy = -np.linalg.solve(full, f)
            # damping: T_c moves at most 50 K and p at most half its value per Newton step
            lam = 1.0
            if abs(dy[1]) > 50.0:
                lam = min(lam, 50.0 / abs(dy[1]))
            if abs(dy[0]) > 0.5 * abs(y[0]):
                lam = min(lam, 0.5 * abs(y[0]) / abs(dy[0]))
            y = y + lam * dy
            if np.all(np.abs(lam * dy) <= 1e-15 * np.array([max(abs(y[0]), 1e-6), abs(y[1])])):
                return y
        return y

    # ------------------------------------------------------------------ step driver
    def try_step(self, t_n: float, t_np1: float) -> StepOutcome:
        st = self.state
        if st is None or self.S is None:
            raise RuntimeError("call excavate() first")
        prob = self.prob
        dt = t_np1 - t_n
        dm = self.schedule.increments(t_n, t_np1)
        m1 = st.m + dm[0] - dm[1]
        y_prev = np.array([st.p * 1e-6, st.t_c])
        # predictor: the salt response drifts in time at frozen y (creep, wall heating); the
        # drift rate of the last step, net of the S-explained part, is extrapolated
        z_prev = np.array([st.v, st.q_w]) + self._drift * dt
        start = time.perf_counter()
        try:
            y = self._gas_solve(y_prev, z_prev, m1, dm, dt)
        except PropertyRangeError as exc:
            return StepOutcome(False, None, f"gas property range: {exc}")
        self.timings["gas"] += time.perf_counter() - start
        max_its = 0
        metrics: StepMetrics | None = None
        prob.warm_start = False
        y_old = z_old = None
        f_scaled = np.array([math.inf, math.inf])
        for k in range(self.max_iterations + 1):
            self.p_c.value = y[0] * 1e6
            self.T_c.value = y[1]
            start = time.perf_counter()
            out = prob.try_step(t_n, t_np1)
            self.timings["salt"] += time.perf_counter() - start
            prob.warm_start = False
            if not out.converged or out.metrics is None:
                return StepOutcome(
                    False, None, f"salt solve (interface it {k}): {out.failure_reason}"
                )
            max_its = max(max_its, out.metrics.newton_iterations)
            metrics = out.metrics
            z = np.array(self.response())
            try:
                f, _, e = self._residuals(y, z, m1, dm, dt)
            except PropertyRangeError as exc:
                return StepOutcome(False, None, f"gas property range: {exc}")
            f_scaled = np.abs(f) / np.array([max(m1, 1.0), e])
            if np.all(f_scaled <= self.tol):
                self._trial = {
                    "y": y.copy(),
                    "z": z.copy(),
                    "m1": m1,
                    "dm": dm,
                    "its": k + 1,
                    "res": tuple(float(v) for v in f_scaled),
                }
                assert metrics is not None
                return StepOutcome(
                    True,
                    StepMetrics(
                        newton_iterations=max_its,
                        max_dgamma=metrics.max_dgamma,
                        max_recovery_increment=metrics.max_recovery_increment,
                        admissibility_violations=metrics.admissibility_violations,
                    ),
                )
            # Broyden update of the response sensitivity (scaled y)
            if self.method == "broyden" and y_old is not None and z_old is not None:
                dy = y - y_old
                dz = z - z_old
                nrm = float(dy @ dy)
                if nrm > 0.0:
                    self.S = self.S + np.outer(dz - self.S @ dy, dy) / nrm
                    if self.isothermal:
                        self.S[:, 1] = 0.0
                        self.S[1, :] = 0.0
            y_old, z_old = y.copy(), z.copy()
            start = time.perf_counter()
            try:
                y = self._gas_solve(y, z, m1, dm, dt)
            except PropertyRangeError as exc:
                return StepOutcome(False, None, f"gas property range: {exc}")
            self.timings["gas"] += time.perf_counter() - start
            prob.warm_start = True
        return StepOutcome(
            False,
            None,
            f"interface iteration did not converge in {self.max_iterations} iterations "
            f"(scaled residuals {f_scaled[0]:.2e}, {f_scaled[1]:.2e})",
        )

    def commit(self, t_np1: float) -> None:
        tr = self._trial
        y, z = tr["y"], tr["z"]
        self.prob.commit(t_np1)
        p, tc = float(y[0]) * 1e6, float(y[1])
        g = self.gas.state(p, tc)
        m1 = tr["m1"]
        old = self.state
        assert old is not None and self.S is not None
        dt = t_np1 - old.t
        dy = np.array([p * 1e-6 - old.p * 1e-6, tc - old.t_c])
        dz = np.array([float(z[0]) - old.v, float(z[1]) - old.q_w])
        self._drift = (dz - self.S @ dy) / dt if dt > 0 else np.zeros(2)
        t_b = self._brine_temperature(tc, dt) if self.sump is not None else math.nan
        if self.sump is not None:  # cancellation-free h_i A_i (T_c − T_b), as in _residuals
            c, ha = self.sump_heat_capacity, self.sump.h_i * self.sump.area
            self._q_i = ha * c / (c + dt * ha) * (tc - old.t_b) if dt > 0 else 0.0
        self.state = CavernState(t_np1, p, tc, m1, m1 * g.u, float(z[0]), float(z[1]), t_b)
        self.t = t_np1
        self._record(
            t_np1, q_gas=float(z[1]), iterations=tr["its"], residuals=tr["res"], dm=tr["dm"]
        )

    def rollback(self) -> None:
        self.prob.warm_start = False
        self.prob.rollback()

    def _record(
        self,
        t: float,
        q_gas: float,
        iterations: int,
        residuals: tuple[float, float],
        dm: tuple[float, float],
    ) -> None:
        st = self.state
        assert st is not None
        rec: dict[str, Any] = {
            "t": t,
            "p": st.p,
            "T_c": st.t_c,
            "m": st.m,
            "U": st.u_tot,
            "V": st.v,
            "Q_w": q_gas,
            "dm_in": dm[0],
            "dm_out": dm[1],
            "interface_iterations": iterations,
            "interface_residuals": list(residuals),
        }
        if self.sump is not None:
            rec["T_b"] = st.t_b
            rec["Q_i"] = getattr(self, "_q_i", 0.0)
        ph = self.prob.history[-1] if self.prob.history else {}
        rec["newton_iterations"] = ph.get("newton_iterations")
        bal = ph.get("balance", {}).get("energy")
        if bal is not None:
            _, fac = wall_weight(self.prob, self.symmetry)
            rec["salt_robin_out"] = fac * bal["neumann_out"]
            rec["salt_closure"] = fac * (bal["closure"] - bal["imbalance"])
            rec["salt_storage"] = fac * bal["storage"]
            rec["salt_dirichlet_out"] = fac * bal["dirichlet_out"]
        if not self.isothermal and self._forms is not None:
            rec["T_wall_mean"] = self._scalar("t_mean") / self.area
        for hook in self.on_commit:
            rec.update(hook(self))
        self.history.append(rec)

    # ------------------------------------------------------------------ run
    def breakpoints(self, t_start: float, t_end: float) -> list[float]:
        pts = set(self.schedule.breakpoints(t_start, t_end))
        pts |= set(self.prob.breakpoints(t_start, t_end))
        return sorted(pts)

    def run(
        self,
        t_end: float,
        policy: TimeStepPolicy,
        on_accept: Callable[[float, StepMetrics], None] | None = None,
        extra_breakpoints: Sequence[float] = (),
        dt_first: float | None = None,
    ) -> IntegrationReport:
        """Adaptive step loop from the current time to ``t_end``.

        ``dt_first`` replaces the policy's initial step: the next step size of an earlier
        :meth:`run`, so that a continuation (in process or after a restart) proposes the same
        steps as an uninterrupted controller.
        """
        bps = sorted(set(self.breakpoints(self.t, t_end)) | set(extra_breakpoints))
        self.controller = TimeController(policy, self.t, t_end, bps)
        if dt_first is not None:
            self.controller.dt = min(float(dt_first), t_end - self.t)
        return integrate(self, self.controller, on_accept)

    # ------------------------------------------------------------------ restart
    def next_dt(self) -> float | None:
        """Step size the last controller would propose next (``None`` before any run)."""
        return None if self.controller is None else float(self.controller.dt)

    def save_checkpoint(self, path: str | Path, meta: dict[str, Any] | None = None) -> int:
        """Write the committed state of the cavern and its salt problem (serial).

        Uses :func:`geosimux.coupling.checkpoint.save_checkpoint` on this object: the salt
        solution, the committed constitutive states, the cavern state, the Broyden sensitivity
        S, the drift predictor and the controller. The step history is not part of the
        checkpoint; its length is stored in the metadata. Call it between accepted steps.
        """
        from geosimux.coupling.checkpoint import save_checkpoint

        if self.state is None or self.S is None:
            raise RuntimeError("nothing to checkpoint before excavate()")
        info = {"t": self.t, "dt_next": self.next_dt(), "history_length": len(self.history)}
        info.update(meta or {})
        return save_checkpoint(self, path, info)

    def restore_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Restore a checkpoint into a freshly built cavern (same build, ``excavate`` not called).

        Returns the stored metadata (with ``dt_next`` for :meth:`run`). The history of this
        object restarts with the restored state as its first record.
        """
        from geosimux.coupling.checkpoint import load_checkpoint

        if self.state is not None:
            raise RuntimeError("restore into a fresh cavern, before excavate()")
        self._forms = self._build_forms()
        # placeholders with the shapes of the stored entries, overwritten by the load
        self.state = CavernState(*(0.0,) * 7)
        self.S = np.zeros((2, 2))
        self.history = []
        meta = load_checkpoint(self, path)
        st = self.state
        self.t = st.t
        self.history.append(
            {
                "t": st.t,
                "p": st.p,
                "T_c": st.t_c,
                "m": st.m,
                "U": st.u_tot,
                "V": st.v,
                "Q_w": st.q_w,
                "restored_from": str(path),
            }
        )
        return meta
