"""Outputs of a :class:`geosimux.coupling.thm_problem.THMProblem` run.

* Nodal fields (ParaView): displacement, pore pressure, temperature (VTX/ADIOS2 when available,
  else XDMF on P1).
* Cell fields (DG0, XDMF): weighted means over each cell's integration points of the effective
  and total stress, principal total stresses (eigenvalues, ascending), elastic and creep strain,
  equivalent creep strain γ, hardening variables, porosity, dissipation; and, evaluated at cell
  midpoints, the permeability tensor, Darcy velocity and conductive heat flux.
* Histories (CSV; HDF5 too when ``h5py`` is importable): time, Δt, Newton iterations, solver
  diagnostics, cumulative fluid-mass and energy balances, and user probes.
* ``manifest.json``: provenance, configuration, coupling report, timings, peak memory.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import resource
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.core.tensors import I2, contract42, from_mandel
from geosimux.io.fem_writer import FieldWriter
from geosimux.io.manifest import build_manifest, write_manifest

Probe = Callable[[Any], float]


class THMOutput:
    """Fields, histories and manifest of one THM run."""

    def __init__(
        self,
        problem: Any,
        directory: str | Path,
        *,
        fields: bool = True,
        probes: Mapping[str, Probe] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        import basix
        import basix.ufl
        import ufl
        from dolfinx import default_real_type, fem

        self.problem = problem
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = dict(config or {})
        self.probes = dict(probes or {})
        self.rows: list[dict[str, float]] = []
        self._started = time.perf_counter()
        msh = problem.msh
        self.dim = problem.kin.dim
        _, weights = basix.make_quadrature(msh.basix_cell(), problem.qdeg)
        w = np.asarray(weights, dtype=float)
        self._weights = w / float(np.sum(w))
        cell = msh.basix_cell()
        dg0 = {
            shape: fem.functionspace(
                msh, basix.ufl.element("DG", cell, 0, shape=shape, dtype=default_real_type)
            )
            for shape in [(), (3,), (3, 3)]
        }
        self._dg0_dofs = np.asarray(dg0[()].dofmap.list)[:, 0]
        self.cell_functions: dict[str, Any] = {}
        names = {
            "effective_stress": (3, 3),
            "total_stress": (3, 3),
            "principal_total_stress": (3,),
            "elastic_strain": (3, 3),
            "porosity": (),
            "dissipation": (),
        }
        state_names: set[str] = set()
        for rd in problem.bridge.regions:
            state_names.update(rd.store.spec.names)
        for v in ("eps_cr", "gamma", "R_st", "r"):
            if v in state_names:
                names[{"eps_cr": "creep_strain", "gamma": "equivalent_creep_strain"}.get(v, v)] = (
                    (3, 3) if v == "eps_cr" else ()
                )
        for name, shape in names.items():
            self.cell_functions[name] = fem.Function(dg0[shape], name=name)
        # quantities evaluated at cell midpoints from the fields and the DG0 porosity
        phi_dg = self.cell_functions["porosity"]
        c = problem.coeff
        expressions: dict[str, Any] = {}
        if "H" in problem.fields:
            mob = c.mobility_tensor(phi_dg, problem.T_)
            expressions["permeability"] = mob * c.viscosity(problem.T_)
            expressions["darcy_velocity"] = -ufl.dot(
                mob, ufl.grad(problem.p_) - c["rho_f0"] * problem._gravity()
            )
        if "T" in problem.fields:
            expressions["conductive_heat_flux"] = -ufl.dot(
                c.conductivity_tensor(phi_dg), ufl.grad(problem.T_)
            )
        self._nodal_sources = {"displacement": "M"}
        if "H" in problem.fields:
            self._nodal_sources["pore_pressure"] = "H"
        if "T" in problem.fields:
            self._nodal_sources["temperature"] = "T"
        self._nodal = {n: problem.collapsed(f) for n, f in self._nodal_sources.items()}
        # discontinuities: "displacement" is the continuous part u_c; the total
        # displacement u_c + Σ H u_J is written in a cell-wise (DG) space, so ParaView shows the
        # jump, together with the interface fields of every fault (zero off Γ, mode −1)
        interface_nodal: dict[str, Any] = {}
        self._u_total: Any = None
        if problem.interfaces:
            Vdv = problem.interfaces[0].data["Vdv"]
            self._u_total = fem.Function(Vdv, name="displacement_total")
            self._u_total_expr = fem.Expression(problem.u_, Vdv.element.interpolation_points)
            interface_nodal["displacement_total"] = self._u_total
            for k, iface in enumerate(problem.interfaces):
                for name, func in problem.interface_fields(k).items():
                    interface_nodal[f"{iface.name}_{name}"] = func
        self.writer = (
            FieldWriter(
                self.directory,
                msh,
                {**self._nodal, **interface_nodal},
                {**self.cell_functions, **expressions},
            )
            if fields
            else None
        )
        self.n_writes = 0

    # ------------------------------------------------------------------ cell means
    def _cell_mean(self, values: np.ndarray, n_cells: int) -> np.ndarray:
        n_qp = self._weights.size
        v = values.reshape(n_cells, n_qp, -1)
        return np.einsum("q,cqk->ck", self._weights, v)

    def update_cell_fields(self) -> None:
        """Recompute the DG0 cell means from the committed integration-point data."""
        prob = self.problem
        d = 3 if self.dim == 3 else 2
        bridge = prob.bridge
        sig_all = bridge.gather_array("sig")
        state = bridge.committed_state()
        alpha_p = None
        for rd in bridge.regions:
            name = rd.region.name
            cells = rd.cells
            if cells.size == 0:
                continue
            dofs = self._dg0_dofs[cells]
            sig = from_mandel(sig_all[name], d)
            p = bridge._get("p", rd.blocks)[:, 0]
            alpha_p = rd.region.properties.alpha * p
            total = sig - alpha_p[:, None, None] * I2
            eps_e = contract42(rd.region.properties.compliance(), sig)
            phi = prob.phi_n.x.array[rd.blocks.reshape(-1)]
            dint = bridge._get("dint", rd.blocks)[:, 0]
            means = {
                "effective_stress": self._cell_mean(sig.reshape(-1, 9), cells.size),
                "total_stress": self._cell_mean(total.reshape(-1, 9), cells.size),
                "elastic_strain": self._cell_mean(eps_e.reshape(-1, 9), cells.size),
                "porosity": self._cell_mean(phi, cells.size),
                "dissipation": self._cell_mean(dint, cells.size),
            }
            st = state[name]
            if "eps_cr" in st:
                means["creep_strain"] = self._cell_mean(st["eps_cr"].reshape(-1, 9), cells.size)
            if "gamma" in st:
                means["equivalent_creep_strain"] = self._cell_mean(st["gamma"], cells.size)
            for v in ("R_st", "r"):
                if v in st:
                    means[v] = self._cell_mean(st[v], cells.size)
            tot_mean = means["total_stress"].reshape(-1, 3, 3)
            means["principal_total_stress"] = np.linalg.eigvalsh(
                0.5 * (tot_mean + tot_mean.transpose(0, 2, 1))
            )
            for key, arr in means.items():
                func = self.cell_functions.get(key)
                if func is None:
                    continue
                bs = func.function_space.dofmap.index_map_bs
                idx = (dofs[:, None] * bs + np.arange(bs)[None, :]).reshape(-1)
                func.x.array[idx] = arr.reshape(-1)
        for func in self.cell_functions.values():
            func.x.scatter_forward()

    # ------------------------------------------------------------------ fault indicators
    def total_stress_cell_means(self) -> tuple[np.ndarray, np.ndarray]:
        """(local cell indices, cell-mean total stress (n, 3, 3)) of every region's cells."""
        bridge = self.problem.bridge
        d = 3 if self.dim == 3 else 2
        sig_all = bridge.gather_array("sig")
        cells_out, means = [], []
        for rd in bridge.regions:
            if rd.cells.size == 0:
                continue
            sig = from_mandel(sig_all[rd.region.name], d)
            p = bridge._get("p", rd.blocks)[:, 0]
            total = sig - (rd.region.properties.alpha * p)[:, None, None] * I2
            cells_out.append(rd.cells)
            means.append(self._cell_mean(total.reshape(-1, 9), rd.cells.size).reshape(-1, 3, 3))
        if not cells_out:
            return np.zeros(0, dtype=np.int32), np.zeros((0, 3, 3))
        return np.concatenate(cells_out), np.concatenate(means)

    def fault_indicators(self, k: int) -> dict[str, float]:
        """Dilation tendency and conductive connectivity of interface k.

        Computed by :meth:`THMProblem.fault_indicators` from the cell-mean total stress.
        """
        cells, stress = self.total_stress_cell_means()
        return dict(self.problem.fault_indicators(k, cells, stress))

    # ------------------------------------------------------------------ write / record
    def write(self, t: float) -> None:
        """Write all fields at time ``t`` (call after a commit)."""
        if self.writer is None:
            return
        self.update_cell_fields()
        for name, src in self._nodal_sources.items():
            values = self.problem.field_values(src)
            target = self._nodal[name]
            n = len(values)
            target.x.array[:n] = values
            target.x.scatter_forward()
        if self._u_total is not None:
            self._u_total.interpolate(self._u_total_expr)
            for k in range(len(self.problem.interfaces)):
                self.problem.interface_fields(k)  # refreshes the functions the writer holds
        self.writer.write(t)
        self.n_writes += 1

    def record(self, t: float) -> dict[str, float]:
        """Append one history row (call after each accepted step)."""
        prob = self.problem
        h = prob.history[-1] if prob.history else {}
        row: dict[str, float] = {
            "t[s]": t,
            "dt[s]": float(h.get("dt", 0.0)),
            "newton_iterations": float(h.get("newton_iterations", 0)),
            "porosity_min": float(h.get("phi_min", float("nan"))),
            "porosity_max": float(h.get("phi_max", float("nan"))),
        }
        for kind, cum in prob.cumulative.items():
            for key, value in cum.items():
                row[f"{kind}_{key}_cumulative"] = float(value)
        for k, iface in enumerate(prob.interfaces):
            for key, value in fault_summary(prob, k).items():
                row[f"{iface.name}_{key}"] = value
            for key, value in self.fault_indicators(k).items():
                row[f"{iface.name}_{key}"] = value
        for name, probe in self.probes.items():
            row[name] = float(probe(prob))
        self.rows.append(row)
        return row

    def close(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Write the histories and the manifest; close the field files."""
        comm = self.problem.msh.comm
        if self.writer is not None:
            self.writer.close()
        if comm.rank == 0 and self.rows:
            keys = list(self.rows[0])
            for r in self.rows:
                for k in r:
                    if k not in keys:
                        keys.append(k)
            with open(self.directory / "history.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(self.rows)
            if importlib.util.find_spec("h5py") is not None:
                import h5py

                with h5py.File(self.directory / "history.h5", "w") as f:
                    for k in keys:
                        f.create_dataset(k, data=np.array([r.get(k, np.nan) for r in self.rows]))
        prob = self.problem
        if comm.rank == 0:
            # per accepted step: Δt, Newton and Krylov iterations, per-block residual history,
            # porosity range and the step balances
            ctrl = getattr(prob, "controller", None)
            diagnostics = {
                "steps": prob.history,
                "rejections": list(getattr(ctrl, "rejection_reasons", [])),
            }
            (self.directory / "solver_diagnostics.json").write_text(
                json.dumps(diagnostics, indent=1, default=_jsonable), encoding="utf-8"
            )
        peak = comm.allreduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, op=_mpi_sum())
        info = {
            "coupling": prob.coupling_report(),
            "hypothesis": prob.settings.hypothesis,
            "fields": list(prob.fields),
            "cell": prob.msh.topology.cell_name(),
            "n_cells_global": prob.msh.topology.index_map(prob.msh.topology.dim).size_global,
            "n_dofs_global": prob.W.dofmap.index_map.size_global * prob.W.dofmap.index_map_bs,
            "mpi_ranks": comm.size,
            "timings_s_rank0": dict(prob.timings),
            "residual_evaluations": prob.n_residual_evals,
            "jacobian_evaluations": prob.n_jacobian_evals,
            "stagnation_exits": prob.stagnation_exits,
            "accepted_steps": len(prob.history),
            "peak_rss_MB_sum_over_ranks": peak / 1024.0,
            "wall_s": time.perf_counter() - self._started,
            "field_writes": self.n_writes,
            **dict(extra or {}),
        }
        manifest = build_manifest(
            case_path=None, config=self.config, include_fenicsx=True, extra=info
        )
        if comm.rank == 0:
            write_manifest(self.directory / "manifest.json", manifest)
        return manifest


def _mpi_sum() -> Any:
    from mpi4py import MPI

    return MPI.SUM


# ============================================================================ probes
def fault_summary(problem: Any, k: int) -> dict[str, float]:
    """Global summary of interface k at the committed state.

    Maxima over the nodes of Γ of the cumulative slip κ, the normal opening g_N, the slip
    tendency and (conductive faults) the transmissivity; minimum σ′_N; the fraction of nodal
    samples that slipped, opened or stuck in the last accepted step.
    """
    from mpi4py import MPI

    comm = problem.msh.comm
    f = problem.interfaces[k].data
    fields = problem.interface_fields(k)
    mask = f["mask_s"]
    Vs = f["Vs"]
    n_owned = Vs.dofmap.index_map.size_local
    own = np.zeros(len(mask), dtype=bool)
    own[:n_owned] = True
    sel = mask & own

    def gmax(a: np.ndarray) -> float:
        return float(comm.allreduce(float(np.max(a[sel], initial=-np.inf)), op=MPI.MAX))

    def gmin(a: np.ndarray) -> float:
        return float(comm.allreduce(float(np.min(a[sel], initial=np.inf)), op=MPI.MIN))

    gdim = problem.msh.geometry.dim
    jump = fields["jump"].x.array.reshape(-1, gdim)
    normal_vals = np.asarray(f["geometry_normal_dg"]) if "geometry_normal_dg" in f else None
    if normal_vals is None:
        x = f["Vdv"].tabulate_dof_coordinates()
        normal_vals = np.asarray(problem.interfaces[k].geometry.spec.normal(x.T), dtype=float)[
            :gdim
        ].T
        f["geometry_normal_dg"] = normal_vals
    g_n = np.einsum("ni,ni->n", jump, normal_vals)
    mode = fields["mode"].x.array
    n_tot = comm.allreduce(int(np.sum(sel)), op=MPI.SUM)
    out = {
        "max_slip_m": gmax(fields["slip"].x.array),
        "max_opening_m": gmax(g_n),
        "min_sigma_n_eff_Pa": gmin(fields["sigma_n_eff"].x.array),
        "max_slip_tendency": gmax(fields["slip_tendency"].x.array),
    }
    for label, m in (("slip", 2.0), ("open", 0.0), ("stick", 1.0)):
        cnt = comm.allreduce(int(np.sum(sel & (mode == m))), op=MPI.SUM)
        out[f"fraction_{label}"] = cnt / n_tot if n_tot else float("nan")
    if "transmissivity" in fields:
        out["max_transmissivity_m3"] = gmax(fields["transmissivity"].x.array)
    return out


def fault_point_value(fault: str, field: str, point: tuple[float, ...]) -> Probe:
    """Probe of an interface output field (``slip``, ``dilation``, ``sigma_n_eff``,
    ``slip_tendency``, ``mode``…) at the node of the named fault nearest to ``point``.

    The node is chosen once, globally (smallest distance over all ranks; ties to the lowest
    rank), so the history follows one material point of Γ. On a junction line the
    node is two-valued and the first sample found is used.
    """
    cache: dict[str, Any] = {}

    def probe(problem: Any) -> float:
        from mpi4py import MPI

        comm = problem.msh.comm
        k = next(i for i, f in enumerate(problem.interfaces) if f.name == fault)
        d = problem.interfaces[k].data
        fields = problem.interface_fields(k)
        f = fields[field]
        V = f.function_space
        bs = V.dofmap.index_map_bs
        if "node" not in cache:
            n_owned = V.dofmap.index_map.size_local
            mask = d["mask_s"][:n_owned]
            x = V.tabulate_dof_coordinates()[:n_owned]
            target = np.zeros(3)
            target[: len(point)] = point
            dist = np.where(mask, np.linalg.norm(x - target, axis=1), np.inf)
            i = int(np.argmin(dist)) if len(dist) else -1
            local = float(dist[i]) if i >= 0 else np.inf
            best = comm.allreduce(local, op=MPI.MIN)
            owner = comm.allreduce(comm.rank if local == best else comm.size, op=MPI.MIN)
            cache["node"] = i if comm.rank == owner else -1
            cache["owner"] = owner
        i = cache["node"]
        value = float(f.x.array.reshape(-1, bs)[i, 0]) if i >= 0 else 0.0
        return float(comm.bcast(value, root=cache["owner"]))

    return probe


def point_value(field: str, point: tuple[float, ...], component: int | None = None) -> Probe:
    """Probe of a field value at a point (parallel-safe; NaN if the point is outside)."""

    def probe(problem: Any) -> float:
        from dolfinx import geometry

        msh = problem.msh
        f = problem.collapsed(field)
        x = np.zeros((1, 3))
        x[0, : len(point)] = point
        tree = geometry.bb_tree(msh, msh.topology.dim)
        cands = geometry.compute_collisions_points(tree, x)
        cells = geometry.compute_colliding_cells(msh, cands, x)
        value = np.nan
        links = cells.links(0)
        n_owned = msh.topology.index_map(msh.topology.dim).size_local
        links = links[links < n_owned]
        if len(links):
            v = f.eval(x, links[:1])
            value = float(v[component if component is not None else 0])
        values = msh.comm.allgather(value)
        finite = [v for v in values if np.isfinite(v)]
        return float(finite[0]) if finite else float("nan")

    return probe


def boundary_mean(field: str, boundary: str, component: int | None = None) -> Probe:
    """Probe of the mean of a field (or one component) over a named boundary."""

    def probe(problem: Any) -> float:
        import ufl
        from dolfinx import fem
        from mpi4py import MPI

        var = {"M": problem.u_, "H": problem.p_, "T": problem.T_}[field]
        if component is not None:
            var = var[component]
        ds = problem.ds(boundary)
        w = problem.kin.weight
        num = fem.assemble_scalar(fem.form(var * w * ds))
        den = fem.assemble_scalar(fem.form(1.0 * w * ds))
        comm = problem.msh.comm
        _ = ufl
        return float(comm.allreduce(num, op=MPI.SUM) / comm.allreduce(den, op=MPI.SUM))

    return probe


def save_history_json(path: str | Path, rows: list[dict[str, float]]) -> None:
    Path(path).write_text(json.dumps(rows, indent=1), encoding="utf-8")


def _jsonable(obj: Any) -> Any:
    """numpy scalars and arrays in the diagnostics → plain JSON."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
