"""Configuration-driven runs of the coupled THM-creep solver.

``geosimux-thm CASE.yaml --out DIR`` builds a :class:`~geosimux.coupling.thm_problem.THMProblem`
from a small YAML case file (SI units, documented in ``configs/fem3d/README.md``) and runs it
with adaptive time stepping, writing fields (ParaView), histories (CSV) and a manifest.

Supported (as used by the five 3D example cases): structured ``box`` and ``well_sector``
geometries; layered regions by elevation; geostatic or uniform initial stress (with a
horizontal-stress azimuth), hydrostatic or uniform pore pressure, geothermal or uniform
temperature; rollers, normal loads (constant, waveform, or the initial geostatic stress),
Dirichlet p and T (waveform or initial), fluid and heat fluxes, convective exchange, well rates
and fluid-pressure walls; box-shaped heat sources; point and boundary-mean probes.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from geosimux.loading.waveforms import (
    Constant,
    PiecewiseLinear,
    Sinusoidal,
    TrapezoidalCycle,
    Waveform,
)

GRAVITY = 9.81


# ============================================================================ helpers
def waveform(spec: Any) -> Waveform | float:
    """A number, or {type: constant|piecewise|trapezoid|sinusoid, ...} in SI units."""
    if isinstance(spec, int | float | str):
        return float(spec)  # PyYAML (YAML 1.1) reads "10.0e6" as a string
    kind = spec["type"]
    if kind == "constant":
        return Constant(float(spec["value"]))
    if kind == "piecewise":
        return PiecewiseLinear(tuple(map(float, spec["times"])), tuple(map(float, spec["values"])))
    if kind == "trapezoid":
        return TrapezoidalCycle(
            low=float(spec["low"]),
            high=float(spec["high"]),
            t_ramp_up=float(spec["t_ramp_up"]),
            t_hold=float(spec["t_hold"]),
            t_ramp_down=float(spec["t_ramp_down"]),
            t_dwell=float(spec["t_dwell"]),
            n_cycles=int(spec["n_cycles"]),
            t_start=float(spec.get("t_start", 0.0)),
        )
    if kind == "sinusoid":
        return Sinusoidal(
            low=float(spec["low"]),
            high=float(spec["high"]),
            period=float(spec["period"]),
            n_cycles=int(spec["n_cycles"]),
            t_start=float(spec.get("t_start", 0.0)),
        )
    raise ValueError(f"unknown waveform type {kind!r}")


class InitialState:
    """Geostatic (layered densities) or uniform initial σ₀, p₀, T₀ as numpy and UFL functions."""

    def __init__(
        self, spec: Mapping[str, Any], layers: Sequence[tuple[float, float, float]]
    ) -> None:
        # layers: (z_bottom, z_top, rho_bulk), any order
        self.spec = dict(spec)
        self.layers = sorted(layers, key=lambda lay: lay[1], reverse=True)
        st = self.spec.get("stress", {"type": "uniform"})
        self.stress_type = st["type"]
        self.z_surface = float(st.get("z_surface", max(lay[1] for lay in self.layers)))
        self.q_top = float(st.get("overburden_load", 0.0))
        self.K0 = (
            float(st.get("K0_x", st.get("K0", 1.0))),
            float(st.get("K0_y", st.get("K0", 1.0))),
        )
        self.azimuth = math.radians(float(st.get("azimuth_deg", 0.0)))
        self.uniform = np.asarray(st.get("tensor", np.zeros((3, 3))), dtype=float)
        ps = self.spec.get("pressure", {"type": "uniform", "value": 0.0})
        self.p_type = ps["type"]
        self.p_surface = float(ps.get("p_surface", ps.get("value", 0.0)))
        self.rho_f = float(ps.get("rho_f", 1000.0))
        ts = self.spec.get("temperature", {"type": "uniform", "value": 293.15})
        self.t_type = ts["type"]
        self.t_surface = float(ts.get("T_surface", ts.get("value", 293.15)))
        self.gradient = float(ts.get("gradient", 0.0))

    # ---- vertical total stress σ_v(z) (compression negative), depth-integrated densities
    def sigma_v(self, z: Any, m: Any = np) -> Any:
        if self.stress_type != "geostatic":
            return 0.0 * z
        out = -self.q_top
        for zb, zt, rho in self.layers:
            top = min(zt, self.z_surface)
            if m is np:
                thick = np.clip(top - np.maximum(z, zb), 0.0, None)
            else:
                import ufl

                thick = ufl.max_value(top - ufl.max_value(z, zb), 0.0)
            out = out - rho * GRAVITY * thick
        return out

    def stress_numpy(self, x3: np.ndarray) -> np.ndarray:
        n = x3.shape[0]
        if self.stress_type != "geostatic":
            return np.broadcast_to(self.uniform, (n, 3, 3)).copy()
        sv = self.sigma_v(x3[:, 2])
        c, s = math.cos(self.azimuth), math.sin(self.azimuth)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        out = np.zeros((n, 3, 3))
        out[:, 0, 0] = self.K0[0] * sv
        out[:, 1, 1] = self.K0[1] * sv
        out[:, 2, 2] = sv
        return np.einsum("ij,njk,lk->nil", rot, out, rot)

    def stress_ufl(self, x: Any) -> Any:
        import ufl

        if self.stress_type != "geostatic":
            return ufl.as_matrix(self.uniform.tolist())
        sv = self.sigma_v(x[2], ufl)
        c, s = math.cos(self.azimuth), math.sin(self.azimuth)
        rot = ufl.as_matrix([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        d = ufl.as_matrix([[self.K0[0] * sv, 0, 0], [0, self.K0[1] * sv, 0], [0, 0, sv]])
        return rot * d * rot.T

    def pressure(self, x: Any) -> Any:
        if self.p_type == "hydrostatic":
            return self.p_surface + self.rho_f * GRAVITY * (self.z_surface - x[2])
        return self.p_surface + 0.0 * x[0]

    def temperature(self, x: Any) -> Any:
        if self.t_type == "gradient":
            return self.t_surface + self.gradient * (self.z_surface - x[2])
        return self.t_surface + 0.0 * x[0]


def _where(spec: Mapping[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    """Facet predicate from {plane: [axis, value]} or {cylinder: radius}, optional z range."""
    tol = float(spec.get("tol", 1e-6))
    if "plane" in spec:
        axis, value = int(spec["plane"][0]), float(spec["plane"][1])

        def base(x: np.ndarray) -> np.ndarray:
            return np.abs(x[axis] - value) < tol
    elif "cylinder" in spec:
        radius = float(spec["cylinder"])

        def base(x: np.ndarray) -> np.ndarray:
            return np.abs(np.hypot(x[0], x[1]) - radius) < tol
    else:
        raise ValueError(f"boundary needs 'plane' or 'cylinder': {spec}")
    if "z_range" in spec:
        z0, z1 = map(float, spec["z_range"])
        return lambda x: base(x) & (x[2] >= z0 - tol) & (x[2] <= z1 + tol)
    return base


# ============================================================================ builder
def build_problem(
    config: Mapping[str, Any], base_dir: Path
) -> tuple[Any, InitialState, dict[str, Any]]:
    """Problem, initial state and run settings from a case dictionary."""
    import ufl
    from dolfinx import default_real_type, fem
    from mpi4py import MPI

    from geosimux.config.loader import load_material
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import Region, cells_where, properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry import structured as st

    comm = MPI.COMM_WORLD
    geo = config["geometry"]
    if geo["type"] == "box":
        msh = st.box(comm, geo["lengths"], geo["cells"], cell=geo.get("cell", "hexahedron"))
    elif geo["type"] == "well_sector":
        msh = st.well_sector(
            comm,
            float(geo["r_well"]),
            float(geo["r_outer"]),
            [float(z) for z in geo["layer_tops"]],
            int(geo["n_r"]),
            int(geo["n_theta"]),
            [int(n) for n in geo["n_z"]],
            z_bottom=float(geo.get("z_bottom", 0.0)),
        )
    elif geo["type"] == "faulted_section":
        # section with faults dipping through grid lines x = fault.x at z = fault.z_ref
        # (several:); shared-facet ghosts for parallel interface integrals
        fps = geo.get("fault_planes") or [geo["fault_plane"]]
        xs = st.axis_nodes(
            [float(v) for v in geo["x_breaks"]],
            [int(n) for n in geo["x_cells"]],
            geo.get("x_grading"),
        )
        ys = st.axis_nodes([0.0, float(geo["width"])], [int(geo.get("y_cells", 1))])
        zs = st.axis_nodes(
            [float(v) for v in geo["z_breaks"]],
            [int(n) for n in geo["z_cells"]],
            geo.get("z_grading"),
        )
        for fp in fps:
            if not np.any(np.isclose(xs, float(fp["x"]))):
                raise ValueError("every fault plane x must be one of x_breaks")
        planes = [(float(fp["x"]), float(fp["z_ref"]), float(fp["dip"])) for fp in fps]
        # one plane: the original map (bit-identical meshes for the recorded cases)
        fmap = (
            st.dipping_plane_map(*planes[0], float(xs[0]), float(xs[-1]))
            if len(planes) == 1
            else st.dipping_planes_map(planes, float(xs[0]), float(xs[-1]))
        )
        msh = st.grid_box(comm, xs, ys, zs, mapping=fmap, ghost_mode="shared_facet")
        quality = st.hex_jacobian_check(msh)
        if quality["min_jacobian"] <= 0.0:
            raise ValueError(f"fault map inverts cells: {quality}")
    elif geo["type"] == "gmsh_faulted_section":
        # the same section class meshed by Gmsh: transfinite quadrilaterals extruded
        # to hexahedra, conforming across the fault; needs the gmsh module
        msh = _gmsh_faulted_section(comm, geo)
        quality = st.hex_jacobian_check(msh)
        if quality["min_jacobian"] <= 0.0:
            raise ValueError(f"Gmsh faulted section has inverted cells: {quality}")
    else:
        raise ValueError(f"unknown geometry {geo['type']!r}")
    regions = []
    layer_rho = []
    for k, lay in enumerate(config["layers"]):
        mat = load_material(base_dir / lay["material"])
        z0, z1 = float(lay.get("z_min", -math.inf)), float(lay.get("z_max", math.inf))
        cells = cells_where(msh, lambda x, z0=z0, z1=z1: (x[2] >= z0) & (x[2] < z1))
        overrides = {
            k2: (tuple(v) if isinstance(v, list) else v)
            for k2, v in lay.get("overrides", {}).items()
        }
        props = properties_from_material(mat, **overrides)
        regions.append(Region(lay["name"], cells, build_model(mat), props, tag=k + 1))
        layer_rho.append((max(z0, -1e30), min(z1, 1e30), props.rho_bulk))
    s = config.get("settings", {})
    settings = THMSettings(
        "three_dimensional",
        fields=tuple(s.get("fields", ("M", "H", "T"))),
        gravity=tuple(s["gravity"]) if s.get("gravity") else None,
        supg=bool(s.get("supg", False)),
        reversible_coupling=bool(s.get("reversible_coupling", False)),
        dissipation_heating=bool(s.get("dissipation_heating", False)),
        lag_permeability=bool(s.get("lag_permeability", False)),
        linear_solver=s.get("linear_solver", "lu"),
        max_newton=int(s.get("max_newton", 15)),
        line_search=s.get("line_search", "basic"),
        inactive_temperature=s.get("inactive_temperature"),
    )
    prob = THMProblem(msh, regions, settings, interfaces_from(config, msh))
    extra_breakpoints: list[float] = []
    initial_spec = dict(config.get("initial", {}))
    if "T" not in settings.fields:
        # isothermal case: the initial temperature must equal the (inactive) problem temperature,
        # otherwise the first step applies a spurious uniform thermal load (found in Example 5:
        # a 30 K mismatch moved the section by 4.5 cm)
        t_problem = (
            float(settings.inactive_temperature)
            if settings.inactive_temperature is not None
            else float(regions[0].properties.t_ref)
        )
        if "temperature" not in initial_spec:
            initial_spec["temperature"] = {"type": "uniform", "value": t_problem}
        else:
            ts = initial_spec["temperature"]
            if ts.get("type", "uniform") != "uniform" or not math.isclose(
                float(ts.get("value", ts.get("T_surface", math.nan))),
                t_problem,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "isothermal case (no field T): initial.temperature must be uniform and "
                    f"equal to settings.inactive_temperature ({t_problem} K); a mismatch is a "
                    "thermal load"
                )
    init = InitialState(initial_spec, layer_rho)
    x = ufl.SpatialCoordinate(msh)
    n = ufl.FacetNormal(msh)
    for name, spec in config["boundaries"].items():
        from geosimux.geometry.structured import boundary_facets

        prob.boundary(name, boundary_facets(msh, _where(spec)))
    for bc in config.get("conditions", []):
        b, kind = bc["boundary"], bc["type"]
        value = bc.get("value")
        if kind == "roller":
            prob.add_dirichlet("M", b, 0.0, component="xyz".index(bc["component"]))
        elif kind == "displacement":
            # prescribed displacement component (number or waveform) on a boundary
            disp = waveform(value)
            if isinstance(disp, Waveform):
                extra_breakpoints.extend(disp.breakpoints())
            prob.add_dirichlet("M", b, disp, component="xyz".index(bc["component"]))
        elif kind == "normal_load":
            if value == "initial":
                prob.add_traction(b, ufl.dot(init.stress_ufl(x), n))
            else:
                prob.add_normal_load(b, waveform(value))
        elif kind == "initial_traction_plus":
            extra = waveform(value)
            const = prob._scalar_value(extra)
            prob.add_traction(b, ufl.dot(init.stress_ufl(x), n) - const * n)
        elif kind in ("pressure", "temperature"):
            field: Literal["H", "T"] = "H" if kind == "pressure" else "T"
            if value == "initial":
                f = init.pressure if field == "H" else init.temperature
                inc = waveform(bc["increment"]) if "increment" in bc else 0.0
                if isinstance(inc, Waveform):
                    # initial field plus a uniform change Δ(t); its corners are step ends
                    extra_breakpoints.extend(inc.breakpoints())
                    prob.add_dirichlet(field, b, lambda xx, t, f=f, w=inc: f(xx) + w.value(t))
                else:
                    prob.add_dirichlet(field, b, lambda xx, t, f=f, d=float(inc): f(xx) + d)
            else:
                prob.add_dirichlet(field, b, waveform(value))
        elif kind == "fluid_flux":
            prob.add_fluid_flux(b, waveform(value))
        elif kind == "well_rate":
            # Q > 0 injection [m³/s] for the full well, spread uniformly over the open interval
            area = 2.0 * math.pi * float(bc["r_well"]) * float(bc["open_length"])
            wave = waveform(value)
            # outward-normal flux convention: injection is an inflow, q_n = -Q / area
            prob.add_fluid_flux(
                b,
                _ScaledWave(wave, -1.0 / area)
                if isinstance(wave, Waveform)
                else -float(wave) / area,
            )
        elif kind == "heat_flux":
            prob.add_heat_flux(b, waveform(value))
        elif kind == "convective":
            prob.add_convective(b, float(bc["h"]), waveform(bc["ambient"]))
        elif kind == "pressure_wall":
            prob.add_pressure_wall(b, waveform(value), wall=bc.get("wall", "permeable"))
        else:
            raise ValueError(f"unknown condition type {kind!r}")
    for src in config.get("sources", []):
        if src["type"] != "heat_source":
            raise ValueError(f"unknown source {src['type']!r}")
        (x0, x1), (y0, y1), (z0, z1) = src["box"]
        import basix.ufl

        v0 = fem.functionspace(
            msh, basix.ufl.element("DG", msh.basix_cell(), 0, dtype=default_real_type)
        )
        ind = fem.Function(v0)
        ind.interpolate(
            lambda xx, x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1: (
                (xx[0] >= x0)
                & (xx[0] <= x1)
                & (xx[1] >= y0)
                & (xx[1] <= y1)
                & (xx[2] >= z0)
                & (xx[2] <= z1)
            ).astype(float)
        )
        power = prob._scalar_value(waveform(src["power_density"]))
        prob.add_source("T", ind * power)
    prob.set_initial_state(
        stress=init.stress_numpy, pressure=init.pressure, temperature=init.temperature
    )
    tconf = dict(config.get("time", {}))
    tconf["extra_breakpoints"] = sorted(set(extra_breakpoints))
    return prob, init, tconf


def _gmsh_faulted_section(comm: Any, geo: Mapping[str, Any]) -> Any:
    """Mesh a ``gmsh_faulted_section`` on rank 0 and distribute it."""
    from dolfinx import graph
    from dolfinx import mesh as dmesh
    from dolfinx.io import gmsh as gmshio

    from geosimux.geometry.gmsh_models import faulted_section_model, gmsh_session

    fp = geo["fault_plane"]
    with gmsh_session() as gmsh:
        if comm.rank == 0:
            faulted_section_model(
                float(geo["length_x"]),
                float(geo["width"]),
                [float(v) for v in geo["z_breaks"]],
                [int(n) for n in geo["z_cells"]],
                (float(fp["x"]), float(fp["z_ref"]), float(fp["dip"])),
                int(geo["nx_left"]),
                int(geo["nx_right"]),
                int(geo.get("y_cells", 1)),
            )
        partitioner = dmesh.create_cell_partitioner(
            graph.partitioner(), dmesh.GhostMode.shared_facet, 2
        )
        data = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=3, partitioner=partitioner)
    return data.mesh


def interfaces_from(config: Mapping[str, Any], msh: Any) -> list[Any]:
    """Interfaces of the ``faults`` block.

    Each entry: ``name``, ``plane: {x, z_ref, dip}`` (a plane dipping towards +x through
    (x, z_ref); it must be the grid plane of a ``faulted_section``), ``law`` (keyword arguments
    of :class:`~geosimux.fractures.interface.InterfaceLaw`) and optional ``hydraulics``
    (:class:`~geosimux.fractures.interface.InterfaceHydraulics`). The fault crosses the
    whole section (no tip lines).
    """
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface, InterfaceHydraulics, InterfaceLaw

    out = []
    for spec in config.get("faults", []):
        pl = spec["plane"]
        x0, z0, dip = float(pl["x"]), float(pl["z_ref"]), math.radians(float(pl["dip"]))
        sd, cd = math.sin(dip), math.cos(dip)
        normal = np.array([sd, 0.0, cd])  # towards +x and up: the hanging wall is the + side

        def level_set(
            x: np.ndarray, x0: float = x0, z0: float = z0, sd: float = sd, cd: float = cd
        ) -> np.ndarray:
            return (x[0] - x0) * sd + (x[2] - z0) * cd

        def normal_of(x: np.ndarray, n: np.ndarray = normal) -> np.ndarray:
            return np.tile(n[:, None], (1, x.shape[1]))

        tol = float(spec.get("tolerance", 1e-6))
        geo = build_interface(msh, InterfaceSpec(spec["name"], level_set, normal_of, tol=tol))
        law = InterfaceLaw(**{k: float(v) for k, v in spec["law"].items()})
        hyd = None
        if "hydraulics" in spec:
            h = dict(spec["hydraulics"])
            hyd = InterfaceHydraulics(
                a0=float(h["a0"]),
                a_res=float(h["a_res"]),
                hydraulic_law=h.get("hydraulic_law", "identity"),
                ratio=float(h.get("ratio", 1.0)),
                include_heat=bool(h.get("include_heat", True)),
            )
        out.append(Interface(geo, law, hyd))
    return out


class _ScaledWave(Waveform):
    """``factor * wave(t)``, keeping the breakpoints of ``wave``."""

    def __init__(self, wave: Waveform, factor: float) -> None:
        self.wave = wave
        self.factor = float(factor)

    def value(self, t: float) -> float:
        return self.factor * self.wave.value(t)

    def breakpoints(self) -> tuple[float, ...]:
        return self.wave.breakpoints()


def probes_from(config: Mapping[str, Any]) -> dict[str, Any]:
    from geosimux.io.thm_output import boundary_mean, fault_point_value, point_value

    out: dict[str, Any] = {}
    for spec in config.get("probes", []):
        comp = spec.get("component")
        comp_i = "xyz".index(comp) if isinstance(comp, str) else comp
        if spec["type"] == "point":
            out[spec["name"]] = point_value(spec["field"], tuple(spec["point"]), comp_i)
        elif spec["type"] == "boundary_mean":
            out[spec["name"]] = boundary_mean(spec["field"], spec["boundary"], comp_i)
        elif spec["type"] == "fault_point":
            out[spec["name"]] = fault_point_value(
                spec["fault"], spec["field"], tuple(spec["point"])
            )
        elif spec["type"] == "state_mean":
            # signed mean of one component of a state variable over a layer
            out[spec["name"]] = _mean_state_component(
                spec["state"], tuple(spec.get("index", ())), spec.get("layer")
            )
        elif spec["type"] == "state_vm_mean":
            # mean von Mises norm √(3/2 A:A) of a tensor state variable over a layer
            out[spec["name"]] = _mean_state_norm(spec["state"], spec.get("layer"))
    out["T_min_K"] = _field_extreme("T", min)
    out["T_max_K"] = _field_extreme("T", max)
    out["p_min_Pa"] = _field_extreme("H", min)
    out["p_max_Pa"] = _field_extreme("H", max)
    out["max_equivalent_creep_strain"] = _max_state("gamma")
    out["max_R_st_Pa"] = _max_state("R_st")
    # the same per layer, so that layers with different laws can be compared
    for lay in config.get("layers", []):
        name = lay["name"]
        out[f"max_equivalent_creep_strain_{name}"] = _max_state("gamma", name)
        out[f"max_R_st_Pa_{name}"] = _max_state("R_st", name)
        # mean over the layer's integration points (not volume-weighted): a per-cycle increment
        # of the max is not a per-point measure when the location of the max changes
        out[f"mean_equivalent_creep_strain_{name}"] = _mean_state("gamma", name)
        out[f"mean_R_st_Pa_{name}"] = _mean_state("R_st", name)
    return out


def _field_extreme(field: str, which: Callable[..., Any]) -> Callable[[Any], float]:
    """Global minimum or maximum of a nodal field (owned dofs); NaN if the field is inactive."""

    def probe(problem: Any) -> float:
        from mpi4py import MPI

        if field not in problem.fields:
            return float("nan")
        fun = problem.collapsed(field)
        n = fun.function_space.dofmap.index_map.size_local
        vals = fun.x.array[:n]
        local = float(which(vals)) if vals.size else (np.inf if which is min else -np.inf)
        return float(problem.msh.comm.allreduce(local, op=MPI.MIN if which is min else MPI.MAX))

    return probe


def _mean_state(name: str, region: str | None = None) -> Callable[[Any], float]:
    """Mean |state variable| over all (or one) region's integration points; 0 if absent."""

    def probe(problem: Any) -> float:
        from mpi4py import MPI

        total, count = 0.0, 0
        for rd in problem.bridge.regions:
            if region is not None and rd.region.name != region:
                continue
            view = rd.store.committed_view()
            if name in view:
                arr = np.abs(np.asarray(view[name])).reshape(-1)
                total += float(np.sum(arr))
                count += int(arr.size)
        comm = problem.msh.comm
        total = comm.allreduce(total, op=MPI.SUM)
        count = comm.allreduce(count, op=MPI.SUM)
        return total / count if count else 0.0

    return probe


def _layer_mean(
    name: str, region: str | None, reduce: Callable[[np.ndarray], np.ndarray]
) -> Callable[[Any], float]:
    """Mean of ``reduce(state)`` (one value per integration point) over a region; 0 if absent."""

    def probe(problem: Any) -> float:
        from mpi4py import MPI

        total, count = 0.0, 0
        for rd in problem.bridge.regions:
            if region is not None and rd.region.name != region:
                continue
            view = problem.bridge.committed_fields(rd)
            if name in view:
                vals = reduce(np.asarray(view[name]))
                total += float(np.sum(vals))
                count += int(vals.size)
        comm = problem.msh.comm
        total = comm.allreduce(total, op=MPI.SUM)
        count = comm.allreduce(count, op=MPI.SUM)
        return total / count if count else 0.0

    return probe


def _mean_state_component(
    name: str, index: tuple[int, ...], region: str | None = None
) -> Callable[[Any], float]:
    """Signed mean of ``state[:, *index]`` over a region's integration points."""
    key: tuple[Any, ...] = (slice(None), *index)
    return _layer_mean(name, region, lambda a: np.asarray(a[key]))


def _mean_state_norm(name: str, region: str | None = None) -> Callable[[Any], float]:
    """Mean von Mises norm √(3/2 A:A) of a (n, 3, 3) state over a region's integration points."""
    return _layer_mean(name, region, lambda a: np.sqrt(1.5 * np.einsum("pij,pij->p", a, a)))


def _max_state(name: str, region: str | None = None) -> Callable[[Any], float]:
    """Maximum |state variable| over all (or one) region's integration points; 0 if absent."""

    def probe(problem: Any) -> float:
        from mpi4py import MPI

        local = 0.0
        for rd in problem.bridge.regions:
            if region is not None and rd.region.name != region:
                continue
            view = rd.store.committed_view()
            if name in view and np.asarray(view[name]).size:
                local = max(local, float(np.max(np.abs(view[name]))))
        return float(problem.msh.comm.allreduce(local, op=MPI.MAX))

    return probe


def run_case(
    path: str | Path,
    out_dir: str | Path,
    overrides: Mapping[str, Any] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Build and run one case; returns the manifest."""
    from geosimux.config.loader import read_yaml
    from geosimux.io.thm_output import THMOutput
    from geosimux.solvers.time_control import TimeStepPolicy

    path = Path(path)
    config = read_yaml(path)
    for key, value in (overrides or {}).items():
        config[key] = value
    prob, _, tconf = build_problem(config, path.parent)
    if any(spec.get("state") == "eps_ref" for spec in config.get("probes", [])):
        prob.bridge.enable_reference()  # frozen-state reference strain
    out = THMOutput(
        prob,
        out_dir,
        fields=bool(config.get("output", {}).get("fields", True)),
        probes=probes_from(config),
        config=config,
    )
    every = int(config.get("output", {}).get("every", 5))
    # elastic (Δt = 0) initial step at t = 0 with the loads at t = 0
    outcome = prob.try_step(0.0, 0.0)
    if not outcome.converged:
        raise RuntimeError(f"initial step failed: {outcome.failure_reason}")
    prob.commit(0.0)
    out.record(0.0)
    out.write(0.0)

    def make_policy(tc: Mapping[str, Any]) -> TimeStepPolicy:
        return TimeStepPolicy(
            dt_initial=float(tc.get("dt_initial", 3600.0)),
            dt_min=float(tc.get("dt_min", 1.0)),
            dt_max=float(tc.get("dt_max", 86400.0)),
            max_dgamma=float(tc.get("max_dgamma", 1e-3)),
            dt_after_breakpoint=tc.get("dt_after_breakpoint"),
            max_dslip=None if tc.get("max_dslip") is None else float(tc["max_dslip"]),
            growth=float(tc.get("growth", 1.5)),
            max_dp=None if tc.get("max_dp") is None else float(tc["max_dp"]),
            max_dT=None if tc.get("max_dT") is None else float(tc["max_dT"]),
        )

    # time segments: each segment overrides the time keys up to its own t_end,
    # e.g. a common adaptive dwell followed by uniform steps; without segments, one run
    base_t = {k: v for k, v in tconf.items() if k != "segments"}
    segments = [dict(base_t, **seg) for seg in tconf.get("segments", [])] or [base_t]
    count = [0]
    worst_dslip = [0.0]
    worst_dp = [0.0, 0.0]

    def on_accept(t: float, m: Any) -> None:
        out.record(t)
        count[0] += 1
        worst_dslip[0] = max(worst_dslip[0], float(m.max_dslip))
        worst_dp[0] = max(worst_dp[0], float(m.max_dp))
        worst_dp[1] = max(worst_dp[1], float(m.max_dT))
        if prob.msh.comm.rank == 0 and verbose:
            row = out.rows[-1] if out.rows else {}
            print(
                f"step {count[0]:5d}  t = {t:.6e} s  Newton {m.newton_iterations}  "
                f"max dγ {m.max_dgamma:.2e}  max Δslip {m.max_dslip:.2e} m  "
                f"T [{row.get('T_min_K', np.nan):.2f}, "
                f"{row.get('T_max_K', np.nan):.2f}] K",
                flush=True,
            )
        if count[0] % every == 0:
            out.write(t)

    n_acc, n_rej, reasons = 0, 0, []
    for seg in segments:
        rep = prob.run(
            float(seg["t_end"]),
            make_policy(seg),
            on_accept,
            extra_breakpoints=seg.get("extra_breakpoints", ()),
        )
        n_acc, n_rej = n_acc + rep.n_accepted, n_rej + rep.n_rejected
        reasons += rep.rejection_reasons
    if count[0] % every != 0:  # the last accepted step was not written yet
        out.write(prob.t)
    return out.close(
        {
            "case": str(path),
            "accepted_steps": n_acc,
            "rejected_steps": n_rej,
            "rejection_reasons": reasons[:20],
            "max_accepted_dslip_m": worst_dslip[0],
            "max_accepted_dp_Pa": worst_dp[0],
            "max_accepted_dT_K": worst_dp[1],
        }
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geosimux-thm", description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quiet", action="store_true", help="no per-step progress lines")
    args = parser.parse_args(argv)
    manifest = run_case(args.case, args.out, verbose=not args.quiet)
    extra = manifest.get("extra", {})
    print(
        f"done: {extra.get('accepted_steps')} accepted, {extra.get('rejected_steps')} rejected "
        f"steps; outputs in {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
