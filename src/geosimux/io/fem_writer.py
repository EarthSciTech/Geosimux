"""FEM field output (docs/02 §6, io/outputs.py catalogue).

* **Nodal fields** — one file per field. VTX (ADIOS2 BP) keeps the native space (P2
  displacement); without ADIOS2 the field is interpolated to P1 and written with XDMF, because
  XDMF stores only functions of the mesh's coordinate degree.
* **Cell fields** — UFL expressions (stress components, Darcy flux, …) interpolated to DG0
  at cell midpoints and written with XDMF; one file per field.
* **State** — the raw dof vectors of the committed and current solution, per MPI rank, in
  ``state/step_NNNNNN_rank_R.npz`` with the owned global range, so a run can be restarted
  bit-identically on the same partition.

DOLFINx is imported lazily; verified against DOLFINx 0.11.0 (XDMF path) in a source build.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def vtx_available() -> bool:
    """True if this DOLFINx build has ADIOS2 (``dolfinx.io.VTXWriter``)."""
    from dolfinx import common, io

    return bool(getattr(common, "has_adios2", False)) and hasattr(io, "VTXWriter")


def _interpolation_points(space: Any) -> Any:
    points = space.element.interpolation_points
    return points() if callable(points) else points


class FieldWriter:
    """Time series of nodal and cell (DG0) fields, one file per field.

    Parameters
    ----------
    directory
        Output directory (created).
    msh
        The mesh.
    nodal
        ``name → dolfinx.fem.Function`` written at every :meth:`write` (any Lagrange space).
    cells
        ``name → UFL expression`` interpolated to DG0 (scalar, vector or tensor) at every write,
        or ``name → DG0 Function`` written as it is (values maintained by the caller).
    prefer_vtx
        Use VTX for nodal fields when available (default); otherwise XDMF.
    """

    def __init__(
        self,
        directory: str | Path,
        msh: Any,
        nodal: dict[str, Any],
        cells: dict[str, Any] | None = None,
        *,
        prefer_vtx: bool = True,
    ) -> None:
        import basix.ufl
        import ufl
        from dolfinx import default_real_type, fem, io

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.msh = msh
        self.use_vtx = prefer_vtx and vtx_available()
        self._nodal: list[tuple[Any, Any, Any]] = []  # (writer, source, target or None)
        cell_name = msh.basix_cell()
        for name, function in nodal.items():
            if self.use_vtx:
                writer = io.VTXWriter(msh.comm, self.directory / f"{name}.bp", [function])
                self._nodal.append((writer, function, None))
                continue
            shape = function.ufl_shape
            p1 = fem.functionspace(
                msh,
                basix.ufl.element(
                    "Lagrange",
                    cell_name,
                    1,
                    shape=shape if shape else None,
                    dtype=default_real_type,
                ),
            )
            target = fem.Function(p1, name=name)
            writer = io.XDMFFile(msh.comm, self.directory / f"{name}.xdmf", "w")
            writer.write_mesh(msh)
            self._nodal.append((writer, function, target))
        self._cells: list[tuple[Any, Any, Any]] = []  # (writer, expression or None, target)
        for name, expression in (cells or {}).items():
            if isinstance(expression, fem.Function):
                # a DG0 function whose values the caller updates (e.g. integration-point means)
                writer = io.XDMFFile(msh.comm, self.directory / f"{name}_dg0.xdmf", "w")
                writer.write_mesh(msh)
                self._cells.append((writer, None, expression))
                continue
            shape = ufl.shape(expression)
            dg0 = fem.functionspace(
                msh,
                basix.ufl.element(
                    "DG", cell_name, 0, shape=shape if shape else None, dtype=default_real_type
                ),
            )
            target = fem.Function(dg0, name=name)
            compiled = fem.Expression(expression, _interpolation_points(dg0))
            writer = io.XDMFFile(msh.comm, self.directory / f"{name}_dg0.xdmf", "w")
            writer.write_mesh(msh)
            self._cells.append((writer, compiled, target))

    def write(self, t: float) -> None:
        """Write every field at time ``t``."""
        for writer, source, target in self._nodal:
            if target is None:
                writer.write(t)
            else:
                target.interpolate(source)
                writer.write_function(target, t)
        for writer, compiled, target in self._cells:
            if compiled is not None:
                target.interpolate(compiled)
            writer.write_function(target, t)

    def close(self) -> None:
        for writer, _, _ in (*self._nodal, *self._cells):
            writer.close()

    @property
    def files(self) -> list[str]:
        """Names of the files written (relative to the directory)."""
        return sorted(p.name for p in self.directory.iterdir() if p.is_file() or p.is_dir())


def save_state(directory: str | Path, step: int, function_pairs: dict[str, Any], t: float) -> Path:
    """Write the owned dofs of each function to ``state/step_NNNNNN_rank_R.npz``.

    ``function_pairs`` maps names (for example ``"w"`` and ``"w_n"``) to functions on one space.
    """
    first = next(iter(function_pairs.values()))
    space = first.function_space
    index_map, bs = space.dofmap.index_map, space.dofmap.index_map_bs
    n_owned = index_map.size_local * bs
    comm = space.mesh.comm
    folder = Path(directory) / "state"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"step_{step:06d}_rank_{comm.rank}.npz"
    arrays = {name: f.x.array[:n_owned].copy() for name, f in function_pairs.items()}
    np.savez(
        path,
        time=np.array(t),
        step=np.array(step),
        owned_range=np.asarray(index_map.local_range),
        block_size=np.array(bs),
        n_ranks=np.array(comm.size),
        **arrays,
    )
    return path


def load_state(directory: str | Path, step: int, function_pairs: dict[str, Any]) -> float:
    """Restore functions written by :func:`save_state` on the same partition; returns the time."""
    first = next(iter(function_pairs.values()))
    space = first.function_space
    index_map, bs = space.dofmap.index_map, space.dofmap.index_map_bs
    comm = space.mesh.comm
    path = Path(directory) / "state" / f"step_{step:06d}_rank_{comm.rank}.npz"
    with np.load(path) as data:
        if (
            int(data["n_ranks"]) != comm.size
            or not np.array_equal(data["owned_range"], np.asarray(index_map.local_range))
            or int(data["block_size"]) != bs
        ):
            raise ValueError(f"{path} was written on a different partition")
        n_owned = index_map.size_local * bs
        for name, f in function_pairs.items():
            f.x.array[:n_owned] = data[name]
            f.x.scatter_forward()
        return float(data["time"])
