"""G-1 … G-3: the Gmsh route for faulted hexahedral sections (needs the gmsh module)."""

import copy
import csv
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("dolfinx")
pytest.importorskip("gmsh")

from geosimux.config.loader import read_yaml
from geosimux.driver.fem3d import build_problem, run_case
from geosimux.io.thm_output import THMOutput, fault_summary

pytestmark = [pytest.mark.fenicsx]

CASES = Path(__file__).resolve().parents[2] / "configs" / "fem3d"
BASE = CASES / "faulted_caprock_L1.yaml"


def _gmsh_config() -> dict:
    cfg = read_yaml(BASE)
    g = cfg["geometry"]
    cfg["geometry"] = {
        "type": "gmsh_faulted_section",
        "length_x": 400.0,
        "width": g["width"],
        "z_breaks": g["z_breaks"],
        "z_cells": g["z_cells"],
        "fault_plane": g["fault_plane"],
        "nx_left": 8,
        "nx_right": 8,
        "y_cells": 1,
    }
    return cfg


def test_g1_g2_gmsh_section_interface_and_initial_state(tmp_path):
    """G-1 (mesh and interface checks) and G-2 (initial equilibrium) on the Gmsh mesh."""
    prob, _, _ = build_problem(_gmsh_config(), CASES)
    msh = prob.msh
    comm = msh.comm
    assert msh.topology.cell_name() == "hexahedron"
    n_vert = comm.allreduce(msh.topology.index_map(0).size_local)
    assert n_vert == (8 + 8 + 1) * (1 + 1) * (4 + 6 + 1)  # one conforming node set
    checks = prob.interfaces[0].geometry.checks
    area = 20.0 * 100.0 / math.sin(math.radians(60.0))
    assert abs(checks["area"] - area) <= 1e-10 * area
    assert checks["min_normal_alignment"] >= 1.0 - 1e-12
    assert checks["n_tip_entities"] == 0
    assert checks["n_facets"] == 1 * (4 + 6)
    out = THMOutput(prob, tmp_path, fields=False)
    assert prob.try_step(0.0, 0.0).converged
    prob.commit(0.0)
    assert float(np.max(np.abs(prob.collapsed("M").x.array))) < 1e-9
    assert float(np.max(np.abs(prob.collapsed("J1").x.array))) < 1e-9
    assert fault_summary(prob, 0)["fraction_stick"] == 1.0
    assert out.fault_indicators(0)["max_dilation_tendency"] == pytest.approx(0.75, abs=1e-9)
    prob.close()


def _run(cfg: dict, tmp: Path) -> dict[str, str]:
    cfg = copy.deepcopy(cfg)
    for layer in cfg["layers"]:
        layer["material"] = str((CASES / layer["material"]).resolve())
    cfg["time"]["t_end"] = 3.0 * 86400.0
    cfg["output"] = {"fields": False, "every": 1000}
    tmp.mkdir()
    path = tmp / "case.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_case(path, tmp / "out", verbose=False)
    with open(tmp / "out" / "history.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))[-1]


def test_g3_gmsh_equals_structured(tmp_path):
    """G-3: with uniform x spacing both routes have the same nodes; the runs agree."""
    structured = read_yaml(BASE)
    structured["geometry"]["x_grading"] = [1.0, 1.0]
    a = _run(structured, tmp_path / "structured")
    b = _run(_gmsh_config(), tmp_path / "gmsh")
    for key in ("top_uz_m", "p_fault_reservoir_Pa"):
        va, vb = float(a[key]), float(b[key])
        assert abs(va - vb) <= 1e-6 * abs(va), (key, va, vb)
