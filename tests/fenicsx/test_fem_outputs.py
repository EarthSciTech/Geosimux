"""FEM run outputs: fields, diagnostics, state files and manifest."""

import json

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.verification.fem_benchmarks import b05_lame

pytestmark = pytest.mark.fenicsx


def test_lame_run_writes_fields_state_and_manifest(tmp_path):
    result = b05_lame(levels=2, output_dir=tmp_path)
    assert result.details["relative_l2_errors"][-1] < 2e-3
    names = {p.name for p in tmp_path.iterdir()}
    assert "manifest.json" in names and "diagnostics.jsonl" in names
    assert any(n.startswith("displacement.") for n in names)
    assert any(n.startswith("total_stress_dg0.") for n in names)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["extra"]["coupling"]["fields"] == ["M"]
    assert manifest["extra"]["n_solves"] == 1
    assert manifest["versions"]["dolfinx"].startswith("0.11.")
    record = json.loads((tmp_path / "diagnostics.jsonl").read_text().splitlines()[0])
    assert record["converged"] is True


def test_state_files_restore_the_solution_bit_identically(tmp_path):
    from mpi4py import MPI

    from geosimux.coupling.field_problem import FieldProblem
    from geosimux.geometry.structured import boundary_facets, rectangle
    from geosimux.io.fem_writer import load_state, save_state
    from geosimux.physics.hydraulics import DarcyMassBalance
    from geosimux.physics.mechanics import ElasticMechanics

    msh = rectangle(MPI.COMM_WORLD, 1.0, 1.0, 4, 4)
    prob = FieldProblem(msh, ("M", "H"), "state_roundtrip")
    prob.add_block(ElasticMechanics(10e9, 6e9, biot_alpha=0.75))
    prob.add_block(DarcyMassBalance(1e10, 0.75, 1e-16))
    prob.add_dirichlet("M", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0)), component=0)
    prob.add_dirichlet("M", boundary_facets(msh, lambda x: np.isclose(x[1], 0.0)), component=1)
    top = prob.add_dirichlet(
        "M", boundary_facets(msh, lambda x: np.isclose(x[1], 1.0)), component=1
    )
    top.set(-1e-4)
    prob.add_dirichlet("H", boundary_facets(msh, lambda x: np.isclose(x[0], 1.0)))
    assert prob.solve(0.0).converged
    prob.commit()
    assert prob.solve(100.0).converged
    w, w_n = prob.w.x.array.copy(), prob.w_n.x.array.copy()
    save_state(tmp_path, 7, {"w": prob.w, "w_n": prob.w_n}, 100.0)
    prob.w.x.array[:] = 0.0
    prob.w_n.x.array[:] = 0.0
    assert load_state(tmp_path, 7, {"w": prob.w, "w_n": prob.w_n}) == 100.0
    assert np.array_equal(prob.w.x.array, w) and np.array_equal(prob.w_n.x.array, w_n)
    report = prob.coupling_report()
    assert [t["id"] for t in report["assembled"]] == ["C1", "C2"]
