"""MPFA-O transmissibilities: reduction to TPFA, linear exactness, convergence."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def _setup(msh, k):  # type: ignore[no-untyped-def]
    from dolfinx import fem

    from geosimux.coupling.flow_models import mpfa

    gdim = msh.geometry.dim
    vc = fem.functionspace(msh, ("DG", 0, (gdim,)))
    xcf = fem.Function(vc)
    xcf.interpolate(lambda x: x[:gdim])
    dof = fem.functionspace(msh, ("DG", 0)).dofmap.list.reshape(-1)
    xc = xcf.x.array.reshape(-1, gdim)[dof]
    geo = mpfa.mesh_geometry(msh)
    bnd = np.array([len(geo["f2c"].links(f)) == 1 for f in range(geo["n_f"])])
    return xc, np.tile(k, (xc.shape[0], 1, 1)), geo, bnd


def _cube(n: int):  # type: ignore[no-untyped-def]
    from dolfinx import mesh
    from mpi4py import MPI

    return mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, mesh.CellType.hexahedron)


def _rot3(angle_y: float, d: list[float]) -> np.ndarray:
    c, s = np.cos(np.radians(angle_y)), np.sin(np.radians(angle_y))
    r = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return r @ np.diag(d) @ r.T


@pytest.mark.parametrize("dim", [2, 3])
def test_reduces_to_tpfa_on_k_orthogonal_meshes(dim: int) -> None:
    from geosimux.coupling.flow_models import mpfa
    from geosimux.verification.tpfa_consistency import _quad_square

    if dim == 2:
        msh = _quad_square(6)
        k = np.diag([2.0, 0.3])
    else:
        msh = _cube(3)
        k = np.diag([2.0, 0.5, 0.1])
    x = msh.geometry.x
    x[:, 0] = x[:, 0] ** 1.7  # graded, still orthogonal
    x[:, 1] = 0.3 * x[:, 1] + 0.7 * x[:, 1] ** 2
    xc, kk, geo, bnd = _setup(msh, k)
    a = mpfa.mpfa_transmissibility(msh, xc, kk, bnd, geo)
    b = mpfa.tpfa_transmissibility(msh, xc, kk, bnd, geo)
    assert abs(a.T - b.T).max() <= 1e-12 * abs(b.T).max()
    assert abs(a.Tb - b.Tb).max() <= 1e-12 * abs(b.Tb).max()


@pytest.mark.parametrize("case", ["example2d", "constant2d", "dipping3d", "distorted3d"])
def test_linear_potential_exact(case: str) -> None:
    import scipy.sparse.linalg as spla

    from geosimux.coupling.flow_models import mpfa
    from geosimux.geometry.structured import dipping_plane_map
    from geosimux.verification import tpfa_consistency as tc

    if case == "example2d":
        msh, k = tc.example_shear_square(5), tc.rotated_tensor(30.0, 10.0)
    elif case == "constant2d":
        msh, k = tc.constant_shear_square(5), tc.rotated_tensor(30.0, 2.0)
    else:
        msh, k = _cube(3), _rot3(30.0, [1.0, 0.3, 0.1])
        if case == "dipping3d":
            msh.geometry.x[:] = dipping_plane_map(0.5, 0.5, 60.0, 0.0, 1.0)(msh.geometry.x.copy())
        else:
            x = msh.geometry.x
            inner = np.all((x > 1e-9) & (x < 1 - 1e-9), axis=1)
            x[inner] += np.random.default_rng(3).uniform(-0.08, 0.08, (int(inner.sum()), 3))
    xc, kk, geo, bnd = _setup(msh, k)
    op = mpfa.mpfa_transmissibility(msh, xc, kk, bnd, geo)
    grad = np.array([0.7, -1.3, 0.4])[: k.shape[0]]
    phi = 0.2 + xc @ grad
    phib = 0.2 + op.centre[op.dirichlet_facets] @ grad
    flux = op.T @ phi + op.Tb @ phib
    div = mpfa.divergence(op, xc.shape[0])
    assert np.abs(div @ flux).max() <= 1e-12 * np.abs(flux).max()
    if case != "distorted3d":  # planar facets: the facet flux itself is exact
        exact = -(op.normal @ (k @ grad)) * op.area
        assert np.abs(flux - exact).max() <= 1e-12 * np.abs(exact).max()
    sol = spla.spsolve((div @ op.T).tocsc(), -(div @ (op.Tb @ phib)))
    assert np.abs(sol - phi).max() <= 1e-10


def test_mpfa_converges_where_tpfa_does_not() -> None:
    from geosimux.verification import tpfa_consistency as tc

    k = tc.rotated_tensor(30.0, 10.0)
    e = [tc.scheme_errors(tc.example_shear_square(n), k, "mpfa")["E_q"] for n in (8, 16)]
    t = tc.scheme_errors(tc.example_shear_square(16), k, "tpfa")["E_q"]
    assert e[1] < 0.3 * e[0] and e[1] < 0.02 and t > 0.2


def test_two_phase_jacobian_on_sheared_rotated_case() -> None:
    from geosimux.verification import multiphase_benchmarks as mb

    original = mb._small_case

    def sheared(n: int = 3, mech: bool = False, **kw: object):  # type: ignore[no-untyped-def]
        return original(n, mech=mech, shear=True, rotated=True, flux_scheme="mpfa")

    mb._small_case = sheared  # type: ignore[assignment]
    try:
        r = mb.mp_b10(3, mech=True)
    finally:
        mb._small_case = original  # type: ignore[assignment]
    assert min(min(o) for o in r["orders"].values()) >= 1.9


def test_two_phase_conservation_and_mirror(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from geosimux.verification.mpfa_checks import r5_conservation, r6_dump

    r = r5_conservation(n=4, steps=4)
    assert r["MP-B7_worst"] <= 1e-10 and r["gas_mass_kg"] > 0.0
    r6_dump(tmp_path / "a.npz", n=4, steps=2)
    r6_dump(tmp_path / "b.npz", mirror=True, n=4, steps=2)
    a, b = np.load(tmp_path / "a.npz"), np.load(tmp_path / "b.npz")
    assert np.allclose(a["x"], b["x"], atol=1e-12)
    assert np.max(np.abs(a["p"] - b["p"])) <= 1e-10 * np.max(np.abs(a["p"]))
    assert np.max(np.abs(a["s"] - b["s"])) <= 1e-10


def test_full_tensor_needs_mpfa() -> None:
    from geosimux.verification.multiphase_benchmarks import _small_case

    with pytest.raises(ValueError, match="mpfa"):
        _small_case(2, rotated=True, flux_scheme="tpfa")


def test_tpfa_zero_permeability_cell_is_disconnected() -> None:
    """a cell with k = 0 (intact rock salt) has no two-point connection; the other
    connections are the k > 0 expression, unchanged."""
    from geosimux.coupling.flow_models import mpfa

    msh = _cube(2)
    xc, kk, geo, bnd = _setup(msh, np.eye(3))
    ref = mpfa.tpfa_transmissibility(msh, xc, kk, bnd, geo)
    kk0 = kk.copy()
    kk0[0] = 0.0
    zero = mpfa.tpfa_transmissibility(msh, xc, kk0, bnd, geo)
    assert np.all(np.isfinite(zero.T.data))
    rows_of_0 = np.unique(zero.T.tocoo().row[zero.T.tocoo().col == 0])
    assert np.all(zero.T.tocsr()[rows_of_0].toarray() == 0.0)
    keep = np.setdiff1d(np.arange(zero.T.shape[0]), rows_of_0)
    assert np.array_equal(zero.T.tocsr()[keep].toarray(), ref.T.tocsr()[keep].toarray())
