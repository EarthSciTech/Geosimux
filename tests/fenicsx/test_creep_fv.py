"""Stage F: constitutive models in the two-phase model."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_elastic_model_equals_linear_skeleton() -> None:
    from geosimux.verification.creep_benchmarks import _f0_thermal_case

    r = _f0_thermal_case()
    assert max(r.values()) <= 1e-10, r


def test_homogeneous_cube_matches_material_point() -> None:
    from geosimux.verification.creep_benchmarks import _f1_compare
    from geosimux.verification.thm_benchmarks import creep_models

    base = np.diag([-30e6, -15e6, -10e6])
    times = [0.0] + [float(t) for t in np.linspace(100.0, 1000.0, 10)]
    rel = _f1_compare(creep_models()["L2a"], lambda t: base, times, 313.15)
    assert max(rel.values()) <= 1e-8, rel


def test_rejected_step_restores_state() -> None:
    from geosimux.verification.creep_benchmarks import mp_f4

    r = mp_f4()
    assert r["passed"], r


def test_taylor_with_hardening() -> None:
    from geosimux.verification.creep_benchmarks import _l2a_pair
    from geosimux.verification.thermal_benchmarks import _d6_case_with, _taylor_thermal

    fv = _d6_case_with({"flux_scheme": "tpfa"}, True, _l2a_pair())
    r = _taylor_thermal(fv, True, deviatoric=True)
    assert min(min(o) for o in r["orders"].values()) >= 1.9


def test_mixed_models_rejected() -> None:
    from geosimux.verification.creep_benchmarks import elastic_model
    from geosimux.verification.multiphase_benchmarks import _small_case

    with pytest.raises(ValueError, match="every PoroRegion"):
        _small_case(3, mech=True, poro_models=[elastic_model(2e9, 1e9), None])


def test_thermal_expansion_must_match_model() -> None:
    from geosimux.verification.creep_benchmarks import elastic_model
    from geosimux.verification.thermal_benchmarks import _d6_case_with

    with pytest.raises(ValueError, match="thermal_expansion"):
        _d6_case_with(
            {"flux_scheme": "tpfa"}, True, [elastic_model(2e9, 1e9, 0.0), elastic_model(5e8, 3e8)]
        )
