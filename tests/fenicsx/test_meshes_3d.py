"""3D structured meshes and the dimension-aware quadrature mirror.

Meshes: volume and boundary area converge to the exact values at O(h²) (faceted curved
surfaces), every exterior facet lies on a true boundary surface (no internal gaps, i.e. the
blocks are conforming), and every tetrahedron of the 24-split has a vertex off the boundary
(the Taylor–Hood mesh condition).
"""

import importlib.util
import math

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from geosimux.constitutive.base import StateSpec, StateVariable
from geosimux.constitutive.state import StateStore
from geosimux.fem.quadrature import QuadratureMirror
from geosimux.fem.spaces import quadrature_points_per_cell
from geosimux.geometry import structured as st

pytestmark = pytest.mark.fenicsx
COMM = MPI.COMM_WORLD
CELLS = ("hexahedron", "tetrahedron")


def _volume_area(msh):
    v = fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain=msh)))
    a = fem.assemble_scalar(fem.form(1.0 * ufl.ds(domain=msh)))
    return COMM.allreduce(v, op=MPI.SUM), COMM.allreduce(a, op=MPI.SUM)


def _exterior_midpoints(msh):
    msh.topology.create_connectivity(2, 3)
    ext = mesh.exterior_facet_indices(msh.topology)
    return mesh.compute_midpoints(msh, 2, ext)


@pytest.mark.parametrize("cell", CELLS)
def test_box_is_exact(cell):
    msh = st.box(COMM, (1.0, 2.0, 3.0), (2, 3, 4), cell=cell, grading=(1.0, 1.5, 1.0))
    v, a = _volume_area(msh)
    assert v == pytest.approx(6.0, rel=1e-12)
    assert a == pytest.approx(22.0, rel=1e-12)
    per_hex = 1 if cell == "hexahedron" else 24
    assert msh.topology.index_map(3).size_global == 24 * per_hex


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("geometry", ("shell", "sphere"))
def test_octant_meshes_conform_and_converge(cell, geometry):
    a, b = 1.0, 2.0
    if geometry == "shell":
        exact_v = (b**3 - a**3) * math.pi / 6.0
        exact_a = 4 * math.pi * (a**2 + b**2) / 8 + 3 * math.pi * (b**2 - a**2) / 4

        def build(n):
            return st.spherical_shell_octant(COMM, a, b, n, n, cell=cell)
    else:
        exact_v = math.pi / 6.0
        exact_a = math.pi / 2.0 + 3.0 * math.pi / 4.0

        def build(n):
            return st.sphere_octant(COMM, a, n, n, cell=cell)

    errors = []
    for n in (2, 4, 8):
        msh = build(n)
        v, area = _volume_area(msh)
        errors.append((abs(v / exact_v - 1), abs(area / exact_a - 1)))
        mid = _exterior_midpoints(msh)
        r = np.linalg.norm(mid, axis=1)
        sag = 1.0 - math.cos(math.pi / (4 * n))  # chordal sag of one 45°/n facet
        on_plane = np.min(np.abs(mid), axis=1) < 1e-12
        on_sphere = np.zeros(len(r), dtype=bool)
        for radius in (a, b) if geometry == "shell" else (a,):
            on_sphere |= np.abs(r - radius) <= 2.0 * sag * radius
        assert np.all(on_plane | on_sphere), "an exterior facet is not on the boundary"
    for k in range(2):
        for j in range(2):
            assert math.log2(errors[k][j] / errors[k + 1][j]) > 1.8


def test_every_tetrahedron_has_an_interior_vertex():
    msh = st.sphere_octant(COMM, 1.0, 2, 2, cell="tetrahedron")
    msh.topology.create_connectivity(2, 3)
    ext = mesh.exterior_facet_indices(msh.topology)
    msh.topology.create_connectivity(2, 0)
    boundary_vertices = np.unique(msh.topology.connectivity(2, 0).array.reshape(-1, 3)[ext])
    msh.topology.create_connectivity(3, 0)
    cells = msh.topology.connectivity(3, 0).array.reshape(-1, 4)
    n_local = msh.topology.index_map(3).size_local
    all_on_boundary = np.all(np.isin(cells[:n_local], boundary_vertices), axis=1)
    assert not np.any(all_on_boundary)


# ----------------------------------------------------------------------------- mirror
def _tensor_field(x):
    """A symmetric tensor field with all six components nonzero (or the 2D-admissible four)."""
    xx, yy, zz = 1 + x[0], 2 + x[1] ** 2, 3 + x[0] * x[1]
    yz, xz, xy = 0.5 * x[1], 0.25 + x[0], -x[0] * x[1]
    return xx, yy, zz, yz, xz, xy


@pytest.mark.parametrize(
    "kind", ("triangle", "tetrahedron", "hexahedron"), ids=("2D-tri", "3D-tet", "3D-hex")
)
def test_quadrature_mirror_round_trip(kind):
    """Values pushed from the store are what forms see, in 2D (4 components) and 3D (6)."""
    degree = 2
    if kind == "triangle":
        msh = st.rectangle(COMM, 1.0, 1.0, 3, 3)
    else:
        msh = st.box(COMM, (1.0, 1.0, 1.0), (2, 2, 2), cell=kind)
    dim = msh.geometry.dim
    n_cells = msh.topology.index_map(msh.topology.dim).size_local
    n_qp = quadrature_points_per_cell(msh, degree)
    spec = StateSpec(
        (
            StateVariable("eps_cr", (3, 3), "-", "test tensor"),
            StateVariable("kappa", (), "Pa", "test scalar"),
        )
    )
    store = StateStore(spec, n_cells * n_qp)
    # physical coordinates of the quadrature points, in store order (owned cell, point)
    import basix

    points, _ = basix.make_quadrature(msh.basix_cell(), degree)
    expr = fem.Expression(ufl.SpatialCoordinate(msh), points)
    xq = expr.eval(msh, np.arange(n_cells, dtype=np.int32)).reshape(-1, dim)
    xq3 = np.zeros((len(xq), 3))
    xq3[:, :dim] = xq
    comps = _tensor_field(xq3.T)
    tensors = np.zeros((len(xq), 3, 3))
    for (i, j), value in zip(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)), comps, strict=True):
        tensors[:, i, j] = tensors[:, j, i] = value
    if dim == 2:
        tensors[:, 0, 2] = tensors[:, 2, 0] = tensors[:, 1, 2] = tensors[:, 2, 1] = 0.0
    store.write_trial({"eps_cr": tensors, "kappa": 7.0 + xq3[:, 0]})
    mirror = QuadratureMirror(store, msh, degree)
    mirror.push("trial")
    assert mirror.functions["eps_cr"].function_space.dofmap.bs == (4 if dim == 2 else 6)

    x = ufl.SpatialCoordinate(msh)
    x3 = [x[0], x[1], x[2] if dim == 3 else 0.0]
    exact = _tensor_field(x3)
    xx, yy, zz, yz, xz, xy = exact
    if dim == 2:
        yz = xz = 0.0
    ref = ufl.as_matrix([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    dxq = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": degree})
    diff = mirror.tensor("eps_cr") - ref
    err = COMM.allreduce(fem.assemble_scalar(fem.form(ufl.inner(diff, diff) * dxq)), op=MPI.SUM)
    scale = COMM.allreduce(fem.assemble_scalar(fem.form(ufl.inner(ref, ref) * dxq)), op=MPI.SUM)
    assert err <= 1e-24 * scale
    ds_err = mirror.functions["kappa"] - (7.0 + x[0])
    err_s = COMM.allreduce(fem.assemble_scalar(fem.form(ds_err**2 * dxq)), op=MPI.SUM)
    assert err_s <= 1e-24
    assert mirror.in_plane("eps_cr").ufl_shape == (dim, dim)
    with pytest.raises(KeyError):
        mirror.tensor("kappa")


# ----------------------------------------------------------------------------- build_mesh 3D
def _boundary_areas(bundle):
    ds = ufl.Measure("ds", domain=bundle.mesh, subdomain_data=bundle.facet_tags)
    return {
        name: COMM.allreduce(fem.assemble_scalar(fem.form(1.0 * ds(tag))), op=MPI.SUM)
        for name, tag in bundle.boundaries.items()
    }


def _sphere_areas(radius, r_inner=None):
    plane = math.pi * (radius**2 - (r_inner or 0.0) ** 2) / 4.0
    areas = {"outer": math.pi * radius**2 / 2.0}
    areas |= {f"symmetry_{a}": plane for a in "xyz"}
    if r_inner is not None:
        areas["inner"] = math.pi * r_inner**2 / 2.0
    return areas


@pytest.mark.parametrize("cell", CELLS)
def test_structured_build_mesh_tags_every_named_boundary(cell):
    from geosimux.config.schema import BoxGeometry, SphereOctantGeometry
    from geosimux.geometry.meshes import build_mesh

    box_geo = BoxGeometry(
        generator="box", length_x=1.0, length_y=2.0, length_z=0.5, mesh_size=0.25, cell_type=cell
    )
    areas = _boundary_areas(build_mesh(box_geo, COMM))
    expected = {"x_min": 1.0, "x_max": 1.0, "y_min": 0.5, "y_max": 0.5, "z_min": 2.0, "z_max": 2.0}
    assert areas == pytest.approx(expected, rel=1e-12)
    for r_inner in (None, 0.5):
        geo = SphereOctantGeometry(
            generator="sphere_octant", radius=1.0, r_inner=r_inner, mesh_size=0.1, cell_type=cell
        )
        bundle = build_mesh(geo, COMM)
        assert set(bundle.boundaries) == geo.boundary_names()
        assert _boundary_areas(bundle) == pytest.approx(_sphere_areas(1.0, r_inner), rel=1e-2)


@pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="gmsh is not importable")
def test_gmsh_3d_generators():
    from geosimux.config.schema import BoxGeometry, SphereOctantGeometry
    from geosimux.geometry.meshes import build_mesh

    box_geo = BoxGeometry(
        generator="box", length_x=1.0, length_y=2.0, length_z=0.5, mesh_size=0.3, mesher="gmsh"
    )
    bundle = build_mesh(box_geo, COMM)
    assert bundle.mesh.topology.cell_name() == "tetrahedron"
    expected = {"x_min": 1.0, "x_max": 1.0, "y_min": 0.5, "y_max": 0.5, "z_min": 2.0, "z_max": 2.0}
    assert _boundary_areas(bundle) == pytest.approx(expected, rel=1e-10)
    for r_inner in (None, 0.5):
        geo = SphereOctantGeometry(
            generator="sphere_octant", radius=1.0, r_inner=r_inner, mesh_size=0.15, mesher="gmsh"
        )
        bundle = build_mesh(geo, COMM)
        assert set(bundle.boundaries) == geo.boundary_names()
        assert _boundary_areas(bundle) == pytest.approx(_sphere_areas(1.0, r_inner), rel=3e-2)
