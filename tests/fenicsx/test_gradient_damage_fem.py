"""Gradient-enhanced damage in the FEM: field G, homogeneous patch, short bar."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

pytestmark = [pytest.mark.fenicsx]


def test_homogeneous_patch_ebar_equals_local_equivalent_strain():
    from geosimux.verification.damage_fem import f_d4

    res = f_d4(n=16)
    assert res.passed, (res.value, res.details)


def test_short_bar_localises_in_the_weak_zone():
    from geosimux.verification.damage_fem import gradient_bar
    from geosimux.verification.gradient_reference import GradientBar

    bar = GradientBar()
    r = gradient_bar(16, steps=50, u_end=1.5e-4)  # just past the peak
    assert r["converged"], r
    f = np.asarray(r["force"])
    assert np.argmax(f) < len(f) - 1 and f[-1] < 0.9 * np.max(f)  # softening reached
    assert 0.0 < r["zone_width_m"] < bar.bar_length  # damage zone does not span the bar
    assert r["peak_Pa"] < bar.f_t


def test_gradient_damage_requires_lu():
    from mpi4py import MPI

    from geosimux.config.loader import load_material
    from geosimux.constitutive.damage import IsotropicDamage
    from geosimux.constitutive.thermoelastic import ThermoElastic
    from geosimux.coupling.materials import Region, cells_where, properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry import structured as st
    from geosimux.verification.damage_benchmarks import gradient_params
    from geosimux.verification.damage_fem import BASE_MATERIAL
    from geosimux.verification.plasticity_benchmarks import ELASTIC

    msh = st.box(MPI.COMM_WORLD, [1.0, 1.0, 1.0], [1, 1, 2], cell="hexahedron")
    props = properties_from_material(load_material(BASE_MATERIAL))
    model = IsotropicDamage(ThermoElastic(ELASTIC), gradient_params())
    region = Region("all", cells_where(msh, lambda x: x[2] > -1.0), model, props, tag=1)
    settings = THMSettings("three_dimensional", fields=("M",), linear_solver="fieldsplit")
    with pytest.raises(ValueError, match="needs linear_solver 'lu'"):
        THMProblem(msh, [region], settings, [])
    prob = THMProblem(msh, [region], THMSettings("three_dimensional", fields=("M",)), [])
    assert prob.fields == ("M", "G") and prob.nonlocal_lengths == {"eq": pytest.approx(0.01)}
