import json
import math

import numpy as np
import pytest

from geosimux.bcs.definitions import PrimitiveBC, check_conflicts, expand_fluid_wall
from geosimux.calibration.model_selection import FitSummary, rank_models
from geosimux.calibration.splits import split_by_group
from geosimux.core.errors import ConfigurationError
from geosimux.coupling.terms import COUPLING_TERMS, active_terms
from geosimux.fractures.apertures import hydraulic_aperture, mechanical_aperture, transmissivity
from geosimux.io.diagnostics import DiagnosticsWriter, read_diagnostics
from geosimux.io.manifest import build_manifest
from geosimux.io.outputs import FIELD_CATALOGUE, field
from geosimux.loading.waveforms import Constant
from geosimux.materials.fluid import LinearisedFluid
from geosimux.materials.permeability import PermeabilityLaw
from geosimux.materials.thermal_activation import arrhenius_factor, dlog_arrhenius_dT
from geosimux.postprocessing.dimensionless import (
    DimensionlessGroups,
    consolidation_coefficient,
    creep_relaxation_time,
    hydraulic_time,
)
from geosimux.solvers.convergence import BlockNorms, BlockTolerance, all_blocks_converged
from geosimux.solvers.petsc_options import (
    LU_PREFERENCE,
    default_lu_package,
    direct_newton_options,
    linear_snes_options,
    prefix_for,
)
from geosimux.validation.datasets import DatasetRecord, DatasetRegistry


@pytest.mark.parametrize("law", ["constant", "power", "kozeny_carman", "exponential"])
def test_permeability_laws_reference_and_derivative(law):
    k = PermeabilityLaw(law, phi0=0.1, m_k=3.0, c_k=20.0)
    assert k.multiplier(0.1) == pytest.approx(1.0)
    h = 1e-7
    fd = (k.multiplier(0.12 + h) - k.multiplier(0.12 - h)) / (2 * h)
    assert k.dmultiplier_dphi(0.12) == pytest.approx(fd, rel=1e-6, abs=1e-9)
    with pytest.raises(ValueError):
        k.multiplier(0.0)


def test_kozeny_carman_sensitivity_quoted_in_spec():
    k = PermeabilityLaw("kozeny_carman", phi0=0.1)
    # spec 01 §B.3: a 10 % porosity loss gives a ~29 % permeability loss (exact 28.7 %)
    assert k.multiplier(0.09) == pytest.approx(0.9**3 * (0.9 / 0.91) ** 2, rel=1e-12)
    assert k.multiplier(0.09) == pytest.approx(0.7131, abs=1e-3)


def test_arrhenius_normalisation_and_derivative():
    assert arrhenius_factor(293.15, 50e3, 293.15) == pytest.approx(1.0)
    assert arrhenius_factor(333.15, 50e3, 293.15) > 1.0
    h = 1e-4
    fd = (
        np.log(arrhenius_factor(320 + h, 50e3, 293.15))
        - np.log(arrhenius_factor(320 - h, 50e3, 293.15))
    ) / (2 * h)
    assert dlog_arrhenius_dT(320.0, 50e3) == pytest.approx(fd, rel=1e-6)


def test_fluid_reference_state():
    fl = LinearisedFluid(2.2e9, 1000.0, 1e-3, 2e-4, 0.0, 293.15, viscosity_b=1800.0)
    assert fl.density(0.0, 293.15) == pytest.approx(1000.0)
    assert fl.viscosity(353.15) < 1e-3


def test_apertures_and_cubic_law():
    a_m = mechanical_aperture(
        [-2e-4, 0.0, 1e-4], [0.0, 1e-3, 0.0], a0=1e-4, a_res=1e-6, tan_dilation=0.1
    )
    assert a_m[0] == 1e-6 and a_m[1] == pytest.approx(2e-4) and a_m[2] == pytest.approx(2e-4)
    assert transmissivity(hydraulic_aperture(a_m, law="constant_ratio", ratio=0.5))[
        1
    ] == pytest.approx(1e-12 / 12)
    with pytest.raises(ValueError):
        mechanical_aperture([0.0], [0.0], a0=1e-4, a_res=0.0)


def test_fluid_wall_expansion_is_consistent():
    pw = Constant(5e6)
    bcs = expand_fluid_wall("wall", pw, "permeable", wall_temperature=Constant(330.0), h_T=50.0)
    kinds = {(b.field, b.kind) for b in bcs}
    assert kinds == {("M", "normal_traction"), ("H", "dirichlet_p"), ("T", "robin_T")}
    assert all(b.waveform is pw for b in bcs if b.field in "MH")
    assert {b.kind for b in expand_fluid_wall("w", pw, "impermeable")} == {"normal_traction"}
    with pytest.raises(ValueError, match="leakage"):
        expand_fluid_wall("w", pw, "leaky")


def test_duplicate_dirichlet_is_rejected():
    bc = PrimitiveBC("top", "H", "dirichlet_p", Constant(0.0))
    with pytest.raises(ValueError, match="duplicate"):
        check_conflicts([bc, bc])


def test_coupling_register():
    assert [t.term_id for t in COUPLING_TERMS] == [f"C{i}" for i in range(1, 15)]
    thm = {t.term_id for t in active_terms({"M", "H", "T"}, {})}
    assert "C13" not in thm and {"C3", "C11", "C12"} <= thm
    assert "C13" in {
        t.term_id for t in active_terms({"M", "H", "T"}, {"reversible_thermal_coupling": True})
    }
    assert {t.term_id for t in active_terms({"M"}, {})} == set()  # every term couples two fields
    assert {t.term_id for t in active_terms({"M", "T"}, {})} == {"C6", "C9", "C10", "C12", "C14"}


def test_block_convergence_is_per_block():
    tol = {"u": BlockTolerance(1e-8, 0.0, 1e-8), "T": BlockTolerance(1e-8, 0.0, 1e-8)}
    norms = {"u": BlockNorms(1e-3, 1e6, 0.0, 1.0), "T": BlockNorms(1e-1, 1.0, 0.0, 1.0)}
    ok, verdicts = all_blocks_converged(norms, tol)
    assert not ok and verdicts == {"u": True, "T": False}


def test_petsc_options():
    opts = direct_newton_options()
    # MUMPS when PETSc has it (or without petsc4py); SuperLU_dist otherwise
    assert LU_PREFERENCE[0] == "mumps"
    assert opts["pc_factor_mat_solver_type"] == default_lu_package()
    assert default_lu_package() in (*LU_PREFERENCE, "petsc")
    assert opts["snes_rtol"] == 0.0
    assert direct_newton_options(custom_convergence=False)["snes_rtol"] > 0.0
    assert linear_snes_options()["snes_type"] == "ksponly"
    assert prefix_for("fem mandel-1") == "geosimux_fem_mandel_1_"


def test_lu_package_is_mumps_without_petsc4py(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_petsc(name, *args, **kwargs):
        if name.startswith("petsc4py"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_petsc)
    assert default_lu_package() == "mumps"


def test_dimensionless_groups():
    c_v = consolidation_coefficient(1e-16, 10e9, 0.75, 18e9)
    assert c_v == pytest.approx(1e-16 / (1e-10 + 0.5625 / 18e9))
    assert hydraulic_time(10.0, c_v) == pytest.approx(100.0 / c_v)
    assert creep_relaxation_time(1e6, 8e9, 1e-9, 1.0) == pytest.approx(1e6 / (3 * 8e9 * 1e-9))
    g = DimensionlessGroups.from_timescales(
        t_h=10.0, t_cr=None, t_T=4.0, t_p=2.0, t_d=1.0, tau_R=100.0
    )
    assert (g.pi_h, g.pi_c, g.pi_t, g.pi_r, g.pi_x) == (5.0, None, 2.0, 100.0, None)


def test_model_selection_prefers_parsimony_at_equal_fit():
    fits = {"L1": FitSummary("L1", 1.0, 100, 2), "L2": FitSummary("L2", 1.0, 100, 4)}
    ranking = rank_models(fits, "aicc")
    assert ranking[0][0] == "L1" and ranking[1][2] > 0
    assert fits["L1"].log_likelihood == pytest.approx(-50 * (math.log(2 * math.pi * 0.01) + 1))


def test_whole_cycle_split():
    split = split_by_group([0, 0, 1, 1, 2, 2], validation_groups=[2])
    assert split.validation.tolist() == [False, False, False, False, True, True]
    with pytest.raises(ValueError):
        split_by_group([0, 1], [5])


def test_dataset_registry_blocks_sample_reuse():
    reg = DatasetRegistry()
    reg.add(
        DatasetRecord("cal", "shale", "calibration", ("HV35",), "compression_positive", "paper")
    )
    with pytest.raises(ConfigurationError, match="calibration"):
        reg.add(
            DatasetRecord("val", "shale", "validation", ("HV35",), "compression_positive", "paper")
        )
    with pytest.raises(ConfigurationError, match="demonstration"):
        DatasetRecord(
            "field",
            "clay",
            "validation",
            ("s",),
            "tension_positive",
            "x",
            field_case=True,
            has_boundary_history=False,
        )


def test_output_catalogue_is_complete():
    names = {f.name for f in FIELD_CATALOGUE}
    assert {
        "displacement",
        "pore_pressure",
        "temperature",
        "creep_strain",
        "back_stress",
        "isotropic_hardening",
        "mechanical_aperture",
        "hydraulic_aperture",
    } <= names
    assert field("effective_stress").units == "Pa"


def test_manifest_and_diagnostics(tmp_path, configs_dir):
    case = configs_dir / "cases" / "mp_norton_creep.yaml"
    m = build_manifest(
        case_path=case,
        config={"a": 1},
        material_paths={"point": configs_dir / "materials" / "synthetic_verification.yaml"},
    )
    assert len(m["config_sha256"]) == 64 and m["versions"]["numpy"]
    json.dumps(m, default=str)
    with DiagnosticsWriter(tmp_path / "d.jsonl") as d:
        d.write(t=1.0, accepted=True)
        d.write(t=2.0, accepted=False, reason="x")
    assert [r["accepted"] for r in read_diagnostics(tmp_path / "d.jsonl")] == [True, False]
