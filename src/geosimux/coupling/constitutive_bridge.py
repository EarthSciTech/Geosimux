"""Integration-point constitutive update inside the FEM residual.

The bridge owns, per material region, the constitutive model and its :class:`StateStore`
(points = owned cells of the region × quadrature points, in that order), and a set of
quadrature-space functions shared by all regions:

========  =====================  =========================================================
name      shape                  content
========  =====================  =========================================================
``sig``   (n_m,)                 effective stress σ' (Mandel), incl. the initial σ'₀
``C``     (n_m, n_m)             algorithmic tangent dσ'/dε
``dsdp``  (n_m,)                 dσ'/dp
``dsdT``  (n_m,)                 dσ'/dT
``eps``   (n_m,)                 strain ε(u) at the update (without ε₀)
``p``     ()                     pore pressure at the update
``T``     ()                     temperature at the update
``dvin``  ()                     Δε_v^in over the step
``dvde``  (n_m,)                 dΔε_v^in/dε (Mandel, i.e. ∂/∂ε_ij scaled by √2 off-diagonal)
``dvdp``  ()                     dΔε_v^in/dp
``dvdT``  ()                     dΔε_v^in/dT
``dint``  ()                     intrinsic dissipation D_int [W/m³]
``eps0`` (n_m) initial elastic strain ε₀
========  =====================  =========================================================

With nonlocal channels k (``eq``, ``zeta``, ``alpha``) the bridge also
carries, per channel:
- ``nl_k`` (s̄_k at the update), ``src_k`` (local source), ``dsrc_de_k`` (n_m,),
  ``dsrc_dp_k`` and ``dsrc_dT_k``;
- ``dsrc_k_d<j>`` (the source's dependence on channel j), ``dsdg_k`` (n_m,) = dσ'/ds̄_k and
  ``dvdg_k`` = dΔε_v^in/ds̄_k.

See :meth:`linearised_source`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.state import StateStore
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import from_mandel, sym, tangent_to_mandel, to_mandel
from geosimux.coupling.kinematics import Kinematics
from geosimux.coupling.materials import Region, owned_cells


@dataclass
class UpdateMetrics:
    """Local (this rank) maxima of the last update, for step control (spec 01 §G.6)."""

    max_dgamma: float = 0.0
    max_recovery_increment: float = 0.0
    admissibility_violations: int = 0
    max_local_iterations: int = 0
    min_dissipation: float = 0.0


@dataclass
class _RegionData:
    region: Region
    cells: np.ndarray
    store: StateStore
    blocks: np.ndarray  # (n_cells, n_qp) quadrature block indices
    eps_ref: np.ndarray | None = None  # committed frozen-state reference strain
    last_temperature: np.ndarray | None = None  # temperature of the last update
    last_rate_multiplier: np.ndarray | None = None  # creep-rate factor of the last update
    jacobian: np.ndarray | None = None  # cell Jacobian at the points, (n, 3, 3)


class ConstitutiveBridge:
    """Per-region constitutive updates mirrored into quadrature functions."""

    VECTOR_FIELDS = ("sig", "dsdp", "dsdT", "eps", "dvde", "eps0")
    SCALAR_FIELDS = ("p", "T", "dvin", "dvdp", "dvdT", "dint")

    def __init__(
        self,
        kin: Kinematics,
        regions: Sequence[Region],
        quadrature_degree: int,
        displacement: Any,
        pressure: Any,
        temperature: Any,
        nonlocal_fields: dict[str, Any] | None = None,
    ) -> None:
        import basix
        import ufl
        from dolfinx import fem

        from geosimux.fem.spaces import create_quadrature_space

        self.kin = kin
        msh = kin.msh
        self.msh = msh
        self.degree = quadrature_degree
        nm = kin.n_mandel
        self.n_mandel = nm
        points, _weights = basix.make_quadrature(msh.basix_cell(), quadrature_degree)
        self.points = np.asarray(points)
        self.n_qp = self.points.shape[0]
        self.space_v = create_quadrature_space(msh, (nm,), quadrature_degree)
        self.space_m = create_quadrature_space(msh, (nm, nm), quadrature_degree)
        self.space_s = create_quadrature_space(msh, (), quadrature_degree)
        self.q: dict[str, Any] = {}
        for name in self.VECTOR_FIELDS:
            self.q[name] = fem.Function(self.space_v, name=name)
        for name in self.SCALAR_FIELDS:
            self.q[name] = fem.Function(self.space_s, name=name)
        self.q["C"] = fem.Function(self.space_m, name="C")
        # input expressions at the quadrature points
        self._expr_eps = fem.Expression(kin.strain_mandel(displacement), self.points)
        self._expr_p = fem.Expression(pressure, self.points) if _is_field(pressure) else None
        self._expr_T = fem.Expression(temperature, self.points) if _is_field(temperature) else None
        # inactive p or T may be time-dependent Constants: read their value at every update
        self._p_obj = None if _is_field(pressure) else pressure
        self._T_obj = None if _is_field(temperature) else temperature
        self.regions: list[_RegionData] = []
        dof_list = np.asarray(self.space_s.dofmap.list)
        seen: set[int] = set()
        for region in regions:
            cells = owned_cells(msh, region.cells)
            if seen.intersection(cells.tolist()):
                raise ValueError(f"region {region.name} overlaps another region")
            seen.update(cells.tolist())
            store = StateStore(region.model.state_spec, len(cells) * self.n_qp)
            self.regions.append(_RegionData(region, cells, store, dof_list[cells]))
        n_owned = msh.topology.index_map(msh.topology.dim).size_local
        if len(seen) != n_owned:
            raise ValueError(f"regions cover {len(seen)} of {n_owned} owned cells")
        self.metrics = UpdateMetrics()
        self.last_results: dict[str, Any] = {}
        self.reference_enabled = False
        self._last_dt = 0.0
        # chemical creep-rate factor per local cell; None = 1 everywhere
        self._rate_mult_cells: np.ndarray | None = None
        # damage: cell geometry for the crack band, permeability factor field
        self.cell_kind = str(msh.topology.cell_name())
        if any(getattr(r.model, "needs_cell_geometry", False) for r in regions):
            jac_expr = fem.Expression(ufl.Jacobian(msh), self.points)
            gdim = msh.geometry.dim
            tdim = msh.topology.dim
            for rd in self.regions:
                jac = self._eval(jac_expr, rd.cells, gdim * tdim).reshape(-1, gdim, tdim)
                j3 = np.zeros((jac.shape[0], 3, 3))
                j3[:, :gdim, :tdim] = jac
                if tdim == 2:
                    j3[:, 2, 2] = 1.0
                rd.jacobian = j3
        self.has_permeability_factor = any(
            getattr(r.model, "provides_permeability_factor", False) for r in regions
        )
        if self.has_permeability_factor:
            self.q["kfac"] = fem.Function(self.space_s, name="kfac")
            self.q["kfac"].x.array[:] = 1.0
        # nonlocal channels: values at the points and the source data
        self.nonlocal_fields: dict[str, Any] = dict(nonlocal_fields or {})
        self._expr_nl: dict[str, Any] = {}
        chans = list(self.nonlocal_fields)
        for ch in chans:
            for name in (f"nl_{ch}", f"src_{ch}", f"dsrc_dp_{ch}", f"dsrc_dT_{ch}", f"dvdg_{ch}"):
                self.q[name] = fem.Function(self.space_s, name=name)
            for c2 in chans:
                self.q[f"dsrc_{ch}_d{c2}"] = fem.Function(self.space_s, name=f"dsrc_{ch}_d{c2}")
            for name in (f"dsrc_de_{ch}", f"dsdg_{ch}"):
                self.q[name] = fem.Function(self.space_v, name=name)
            self._expr_nl[ch] = fem.Expression(self.nonlocal_fields[ch], self.points)
        if "eq" in chans:
            for rd in self.regions:
                model = rd.region.model
                el = getattr(model, "elastic", None)
                if "eq" not in model.nonlocal_lengths() and not (
                    hasattr(el, "bulk_modulus") and hasattr(el, "shear_modulus")
                ):
                    raise ValueError(
                        f"region '{rd.region.name}': gradient damage needs isotropic elasticity "
                        "in every region for the ε_eq source"
                    )

    # ------------------------------------------------------------------ helpers
    def set_rate_multiplier(self, cell_values: np.ndarray | None) -> None:
        """Set the creep-rate factor per local cell (indexed like the cells of the mesh), or
        ``None`` to remove it. The value applies to every quadrature point of the cell and is
        held until set again; the driver sets it from the committed state before a step."""
        if cell_values is None:
            self._rate_mult_cells = None
            return
        v = np.array(cell_values, dtype=float)
        if v.ndim != 1 or not (np.all(np.isfinite(v)) and np.all(v > 0.0)):
            raise ValueError("rate multiplier must be a finite, positive array per cell")
        self._rate_mult_cells = v

    def _put(self, name: str, blocks: np.ndarray, values: np.ndarray) -> None:
        func = self.q[name]
        bs = func.function_space.dofmap.bs
        flat = np.asarray(values, dtype=float).reshape(blocks.size, bs)
        idx = (blocks.reshape(-1)[:, None] * bs + np.arange(bs)[None, :]).reshape(-1)
        func.x.array[idx] = flat.reshape(-1)

    def _get(self, name: str, blocks: np.ndarray) -> np.ndarray:
        func = self.q[name]
        bs = func.function_space.dofmap.bs
        idx = (blocks.reshape(-1)[:, None] * bs + np.arange(bs)[None, :]).reshape(-1)
        return np.asarray(func.x.array[idx]).reshape(blocks.size, bs)

    def _eval(self, expr: Any, cells: np.ndarray, size: int) -> np.ndarray:
        if cells.size == 0:
            return np.zeros((0, size))
        return np.asarray(expr.eval(self.msh, cells)).reshape(cells.size * self.n_qp, size)

    def scatter(self) -> None:
        for func in self.q.values():
            func.x.scatter_forward()

    # ------------------------------------------------------------------ initial strain
    def set_initial_strain(self, eps0_of: Any) -> None:
        """Set ε₀ (Mandel) per region from ``eps0_of(region, x_points) -> (n, n_m)``."""
        from dolfinx import fem

        x_expr = fem.Expression(_spatial(self.msh), self.points)
        gdim = self.msh.geometry.dim
        for rd in self.regions:
            x = self._eval(x_expr, rd.cells, gdim)
            x3 = np.zeros((x.shape[0], 3))
            x3[:, :gdim] = x
            self._put("eps0", rd.blocks, eps0_of(rd.region, x3))
        self.q["eps0"].x.scatter_forward()

    def quadrature_coordinates(self, rd: _RegionData) -> np.ndarray:
        from dolfinx import fem

        x_expr = fem.Expression(_spatial(self.msh), self.points)
        gdim = self.msh.geometry.dim
        x = self._eval(x_expr, rd.cells, gdim)
        x3 = np.zeros((x.shape[0], 3))
        x3[:, :gdim] = x
        return x3

    # ------------------------------------------------------------------ update
    def update(self, dt: float) -> UpdateMetrics:
        """Constitutive update at the current fields; writes trial state and quadrature data.

        Raises :class:`geosimux.core.errors.LocalSolveFailure` on every rank if any local solve
        fails on any rank, including a numerical failure inside a model's own local solve
        (``LinAlgError``, ``FloatingPointError``), so that the step is rejected and cut instead
        of ending the run, and no rank waits in the collective scatter.
        """
        from mpi4py import MPI

        err: Exception | None = None
        metrics: UpdateMetrics | None = None
        try:
            metrics = self._update_local(dt)
        except (LocalSolveFailure, np.linalg.LinAlgError, FloatingPointError) as exc:
            err = exc
        n_bad = self.msh.comm.allreduce(int(err is not None), op=MPI.SUM)
        if n_bad:
            msg = f"{type(err).__name__}: {err}" if err is not None else "on another rank"
            raise LocalSolveFailure(f"constitutive update failed ({msg})")
        assert metrics is not None
        self.scatter()
        self.metrics = metrics
        self._last_dt = float(dt)
        return metrics

    def _update_local(self, dt: float) -> UpdateMetrics:
        """The update on this rank's points, without the scatter (see :meth:`update`)."""
        nm = self.n_mandel
        dim = self.kin.dim if self.kin.dim == 3 else 2
        metrics = UpdateMetrics()
        for rd in self.regions:
            n = rd.cells.size * self.n_qp
            eps_m = self._eval(self._expr_eps, rd.cells, nm)
            p = (
                self._eval(self._expr_p, rd.cells, 1)[:, 0]
                if self._expr_p is not None
                else np.full(n, _constant_value(self._p_obj))
            )
            temp = (
                self._eval(self._expr_T, rd.cells, 1)[:, 0]
                if self._expr_T is not None
                else np.full(n, _constant_value(self._T_obj))
            )
            eps0 = self._get("eps0", rd.blocks)
            strain = from_mandel(eps_m + eps0, 3 if dim == 3 else 2)
            if not (
                np.all(np.isfinite(strain)) and np.all(np.isfinite(p)) and np.all(np.isfinite(temp))
            ):
                # a diverging Newton iterate: reject the step instead of storing NaN
                raise LocalSolveFailure(f"non-finite iterate in region '{rd.region.name}'")
            rd.last_temperature = np.array(temp, dtype=float)
            mult = (
                None
                if self._rate_mult_cells is None
                else np.repeat(self._rate_mult_cells[rd.cells], self.n_qp)
            )
            rd.last_rate_multiplier = mult
            nl_vals = {ch: self._eval(e, rd.cells, 1)[:, 0] for ch, e in self._expr_nl.items()}
            if not all(np.all(np.isfinite(v)) for v in nl_vals.values()):
                raise LocalSolveFailure(f"non-finite nonlocal field in region '{rd.region.name}'")
            inputs = ConstitutiveInputs(
                strain=strain,
                temperature=temp,
                pore_pressure=p,
                dt=dt,
                cell_jacobian=rd.jacobian,
                cell_kind=self.cell_kind if rd.jacobian is not None else "none",
                points_per_cell=self.n_qp,
                nonlocal_values=nl_vals or None,
                rate_multiplier=mult,
            )
            res = rd.region.model.update(inputs, rd.store.committed_view())
            bad = [k for k, v in res.state.items() if not np.all(np.isfinite(v))]
            if bad or not np.all(np.isfinite(res.stress)):
                raise LocalSolveFailure(
                    f"non-finite constitutive output {bad or ['stress']} "
                    f"in region '{rd.region.name}'"
                )
            rd.store.write_trial(res.state)
            d = 3 if dim == 3 else 2
            self._put("sig", rd.blocks, to_mandel(res.stress, d))
            self._put("C", rd.blocks, tangent_to_mandel(res.tangent, d))
            self._put("dsdp", rd.blocks, to_mandel(res.dstress_dpressure, d))
            self._put("dsdT", rd.blocks, to_mandel(res.dstress_dtemperature, d))
            self._put("eps", rd.blocks, eps_m)
            self._put("p", rd.blocks, p)
            self._put("T", rd.blocks, temp)
            self._put("dvin", rd.blocks, res.inelastic_volumetric_increment)
            self._put("dvde", rd.blocks, to_mandel(sym(res.dinelastic_volumetric_dstrain), d))
            self._put("dvdp", rd.blocks, res.dinelastic_volumetric_dpressure)
            self._put("dvdT", rd.blocks, res.dinelastic_volumetric_dtemperature)
            self._put("dint", rd.blocks, res.dissipation)
            if nl_vals:
                self._put_nonlocal(rd, res, nl_vals, d)
            if n:
                metrics.max_dgamma = max(metrics.max_dgamma, float(np.max(res.dgamma)))
                metrics.max_recovery_increment = max(
                    metrics.max_recovery_increment, float(np.max(res.recovery_increment))
                )
                metrics.min_dissipation = min(
                    metrics.min_dissipation, float(np.min(res.dissipation))
                )
                if res.local_iterations.size:
                    metrics.max_local_iterations = max(
                        metrics.max_local_iterations, int(np.max(res.local_iterations))
                    )
            metrics.admissibility_violations += int(res.admissibility_violations)
            self.last_results[rd.region.name] = res
        return metrics

    def _put_nonlocal(
        self, rd: _RegionData, res: Any, values: dict[str, np.ndarray], d: int
    ) -> None:
        """Nonlocal-channel data of one region."""
        from geosimux.constitutive.base import NonlocalSource

        n = next(iter(values.values())).size
        chans = list(values)
        for ch in chans:
            src = res.nonlocal_sources.get(ch)
            if src is None and ch == "eq":
                # regions without gradient damage: ε_eq from their isotropic elasticity
                from geosimux.constitutive.damage import compliance, mazars

                el = rd.region.model.elastic  # type: ignore[attr-defined]
                k_el, g_el = el.bulk_modulus, el.shear_modulus
                eq, g = mazars(compliance(res.stress, k_el, g_el), k_el, g_el)
                src = NonlocalSource(
                    eq,
                    np.einsum("nij,nijkl->nkl", g, res.tangent),
                    np.einsum("nij,nij->n", g, res.dstress_dtemperature),
                    np.einsum("nij,nij->n", g, res.dstress_dpressure),
                    {c: np.einsum("nij,nij->n", g, v) for c, v in res.dstress_dnonlocal.items()},
                )
            if src is None:  # channel not driven here: zero source
                src = NonlocalSource(np.zeros(n), np.zeros((n, 3, 3)), np.zeros(n), np.zeros(n))
            dsdg = res.dstress_dnonlocal.get(ch)
            if dsdg is None:
                dsdg = np.zeros((n, 3, 3))
            self._put(f"nl_{ch}", rd.blocks, values[ch])
            self._put(f"src_{ch}", rd.blocks, src.value)
            self._put(f"dsrc_de_{ch}", rd.blocks, to_mandel(sym(src.d_strain), d))
            self._put(f"dsrc_dT_{ch}", rd.blocks, src.d_temperature)
            self._put(f"dsrc_dp_{ch}", rd.blocks, src.d_pressure)
            for c2 in chans:
                self._put(f"dsrc_{ch}_d{c2}", rd.blocks, src.d_nonlocal.get(c2, np.zeros(n)))
            self._put(f"dsdg_{ch}", rd.blocks, to_mandel(dsdg, d))
            self._put(
                f"dvdg_{ch}", rd.blocks, res.dinelastic_volumetric_dnonlocal.get(ch, np.zeros(n))
            )

    # ------------------------------------------------------------------ reference
    def enable_reference(self) -> None:
        """Integrate the frozen-state reference strain ε^ref at every commit.

        ``ε^ref_{n+1} = ε^ref_n + Δt ε̇^ref(σ'_{n+1}, T_{n+1})`` with the committed stress and
        temperature of the step: the backward-Euler rule of L1, applied after commit and never
        in the residual. Not part of :meth:`committed_state` (not checkpointed).
        """
        self.reference_enabled = True
        for rd in self.regions:
            if rd.eps_ref is None:
                rd.eps_ref = np.zeros((rd.cells.size * self.n_qp, 3, 3))

    def committed_fields(self, rd: _RegionData) -> dict[str, np.ndarray]:
        """Committed state of a region, plus ``eps_ref`` when the reference is enabled."""
        view = dict(rd.store.committed_view())
        if rd.eps_ref is not None:
            view["eps_ref"] = rd.eps_ref
        return view

    def _advance_reference(self) -> None:
        dt = self._last_dt
        for rd in self.regions:
            res = self.last_results.get(rd.region.name)
            if rd.eps_ref is None or res is None or dt <= 0.0 or rd.last_temperature is None:
                continue
            if rd.eps_ref.shape[0] == 0:
                continue
            rate = rd.region.model.reference_creep_rate(
                np.real(res.stress), np.real(rd.last_temperature)
            )
            if rd.last_rate_multiplier is not None:
                rate = rate * rd.last_rate_multiplier[:, None, None]
            rd.eps_ref = rd.eps_ref + dt * rate

    def commit(self) -> None:
        if self.reference_enabled:
            self._advance_reference()
        if self.has_permeability_factor:
            # damage permeability factor of the committed state, used from the next step on
            for rd in self.regions:
                res = self.last_results.get(rd.region.name)
                if res is not None and res.permeability_factor is not None:
                    self._put("kfac", rd.blocks, res.permeability_factor)
            self.q["kfac"].x.scatter_forward()
        for rd in self.regions:
            rd.store.commit()

    def rollback(self) -> None:
        for rd in self.regions:
            if rd.store.has_trial:
                rd.store.rollback()

    def checksum(self) -> str:
        import hashlib

        h = hashlib.sha256()
        for rd in self.regions:
            h.update(rd.store.checksum().encode())
        return h.hexdigest()

    # ------------------------------------------------------------------ UFL
    def linearised_stress(self, u: Any, p: Any, temp: Any) -> Any:
        """σ̂' (Mandel) = σ'_q + C:(ε(u) − ε_q) + dσ'/dp (p − p_q) + dσ'/dT (T − T_q)."""
        import ufl

        q = self.q
        out = q["sig"] + ufl.dot(q["C"], self.kin.strain_mandel(u) - q["eps"])
        if _is_field(p):
            out = out + q["dsdp"] * (p - q["p"])
        if _is_field(temp):
            out = out + q["dsdT"] * (temp - q["T"])
        for ch, g in self.nonlocal_fields.items():
            out = out + q[f"dsdg_{ch}"] * (g - q[f"nl_{ch}"])
        return out

    def linearised_source(self, ch: str, u: Any, p: Any, temp: Any) -> Any:
        """ŝ_k = s_k,q + ds/dε:(ε(u) − ε_q) + ds/dp (p − p_q) + ds/dT (T − T_q)
        + Σ_j ds/ds̄_j (s̄_j − s̄_j,q)."""
        import ufl

        q = self.q
        out = q[f"src_{ch}"] + ufl.dot(q[f"dsrc_de_{ch}"], self.kin.strain_mandel(u) - q["eps"])
        if _is_field(p):
            out = out + q[f"dsrc_dp_{ch}"] * (p - q["p"])
        if _is_field(temp):
            out = out + q[f"dsrc_dT_{ch}"] * (temp - q["T"])
        for c2, g in self.nonlocal_fields.items():
            out = out + q[f"dsrc_{ch}_d{c2}"] * (g - q[f"nl_{c2}"])
        return out

    def linearised_dvin(self, u: Any, p: Any, temp: Any) -> Any:
        """Δε̂_v^in with its three sensitivities (Taylor-linearised)."""
        import ufl

        q = self.q
        out = q["dvin"] + ufl.dot(q["dvde"], self.kin.strain_mandel(u) - q["eps"])
        if _is_field(p):
            out = out + q["dvdp"] * (p - q["p"])
        if _is_field(temp):
            out = out + q["dvdT"] * (temp - q["T"])
        for ch, g in self.nonlocal_fields.items():
            out = out + q[f"dvdg_{ch}"] * (g - q[f"nl_{ch}"])
        return out

    # ------------------------------------------------------------------ outputs
    def region_points(self) -> list[tuple[Region, np.ndarray]]:
        return [(rd.region, rd.cells) for rd in self.regions]

    def gather_array(self, name: str) -> dict[str, np.ndarray]:
        """Current values of a quadrature function per region, (n_points, bs)."""
        return {rd.region.name: self._get(name, rd.blocks) for rd in self.regions}

    def committed_state(self) -> dict[str, dict[str, np.ndarray]]:
        return {
            rd.region.name: {k: np.asarray(v) for k, v in rd.store.committed_view().items()}
            for rd in self.regions
        }


def _spatial(msh: Any) -> Any:
    import ufl

    return ufl.SpatialCoordinate(msh)


def _is_field(obj: Any) -> bool:
    """True for UFL expressions of the unknowns; False for numbers and dolfinx Constants."""
    from dolfinx import fem

    return not isinstance(obj, int | float | fem.Constant)


def _constant_value(obj: Any) -> float:
    from dolfinx import fem

    if isinstance(obj, fem.Constant):
        return float(np.asarray(obj.value))
    return float(obj)
