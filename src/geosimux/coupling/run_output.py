"""Outputs of one FEM run: fields, per-step diagnostics, state files and the manifest.

Writers, state files and the manifest (diagnostics and a manifest recording the
coupling terms actually assembled). Layout of ``directory``::

    manifest.json        provenance, versions, coupling report, run-specific extras
    diagnostics.jsonl    one record per solve: t, dt, SNES/KSP reasons, residual ∞-norms, wall time
    <field>.bp | .xdmf   nodal fields (VTX if ADIOS2 is available, else XDMF on P1)
    <field>_dg0.xdmf     cell fields (DG0)
    state/step_NNNNNN_rank_R.npz   committed and current dof vectors per rank (restart)
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from geosimux.coupling.field_problem import FieldProblem, SolveInfo
from geosimux.io.diagnostics import DiagnosticsWriter
from geosimux.io.fem_writer import FieldWriter, save_state
from geosimux.io.manifest import build_manifest, write_manifest
from geosimux.physics.base import FieldName


class RunOutput:
    """Collects the outputs of one :class:`FieldProblem` run.

    Parameters
    ----------
    directory
        Output directory (created).
    problem
        The problem being run; its blocks must all have been added.
    nodal
        Fields to write: ``name → field`` with field one of ``problem.fields``.
    cells
        DG0 cell fields: ``name → UFL expression`` (may use ``problem.ctx.trial``).
    config
        Run configuration recorded (and hashed) in the manifest.
    """

    def __init__(
        self,
        directory: str | Path,
        problem: FieldProblem,
        *,
        nodal: Mapping[str, FieldName],
        cells: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.problem = problem
        self.config = dict(config or {})
        self._nodal_functions = {name: problem.field(f) for name, f in nodal.items()}
        self._nodal_sources = dict(nodal)
        self.writer = FieldWriter(
            self.directory, problem.msh, self._nodal_functions, dict(cells or {})
        )
        self.diagnostics = DiagnosticsWriter(self.directory / "diagnostics.jsonl")
        self.n_solves = 0
        self.n_writes = 0
        self._started = time.perf_counter()

    def record_solve(
        self, t: float, dt: float, info: SolveInfo, wall_s: float, **extra: Any
    ) -> None:
        """Append one diagnostics record."""
        self.n_solves += 1
        self.diagnostics.write(
            t=t,
            dt=dt,
            converged=info.converged,
            snes_reason=info.snes_reason,
            ksp_reason=info.ksp_reason,
            residual_inf=info.residual_inf,
            wall_s=wall_s,
            **extra,
        )

    def write_fields(self, t: float) -> None:
        """Refresh the collapsed copies from the current solution and write all fields."""
        for name, source in self._nodal_sources.items():
            values = self.problem.values(source)
            self._nodal_functions[name].x.array[: len(values)] = values
            self._nodal_functions[name].x.scatter_forward()
        self.writer.write(t)
        self.n_writes += 1

    def save_state(self, step: int, t: float) -> Path:
        return save_state(self.directory, step, {"w": self.problem.w, "w_n": self.problem.w_n}, t)

    def close(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Close the files and write ``manifest.json``; returns the manifest."""
        self.writer.close()
        self.diagnostics.close()
        manifest = build_manifest(
            case_path=None,
            config=self.config,
            include_fenicsx=True,
            extra={
                "case_id": self.problem.case_id,
                "coupling": self.problem.coupling_report(),
                "field_output": "VTX (ADIOS2)" if self.writer.use_vtx else "XDMF on P1 (no ADIOS2)",
                "n_solves": self.n_solves,
                "n_field_writes": self.n_writes,
                "wall_s": time.perf_counter() - self._started,
                **dict(extra or {}),
            },
        )
        write_manifest(self.directory / "manifest.json", manifest)
        return manifest
