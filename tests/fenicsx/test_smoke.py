"""FEniCSx smoke tests: the same checks as ``geosimux-check-env``, under pytest.

Skipped automatically unless DOLFINx 0.11 is importable (run inside the container or conda env).
The Gmsh smoke test is skipped separately when Gmsh is missing, so the other smoke tests still
run; ``test_pinned_versions`` then fails, because the pinned environment is incomplete.
"""

import importlib.util

import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.environment import SMOKE_TESTS, check_versions

pytestmark = pytest.mark.fenicsx

HAS_GMSH = importlib.util.find_spec("gmsh") is not None


def test_pinned_versions():
    fatal = [p for p in check_versions(strict=False) if p.startswith("ERROR")]
    assert not fatal, fatal


@pytest.mark.parametrize("name", sorted(SMOKE_TESTS))
def test_smoke(name):
    if name == "gmsh_mesh" and not HAS_GMSH:
        pytest.skip("gmsh is not importable")
    SMOKE_TESTS[name]()
