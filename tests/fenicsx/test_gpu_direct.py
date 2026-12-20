"""GPU sparse direct solve with double-precision refinement (geosimux.solvers.gpu_direct).

Skipped without nvmath-python or a CUDA device (run in the geosimux:gpu image)."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")
pytest.importorskip("nvmath")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)


def _petsc_csr(a):  # serial PETSc AIJ from a SciPy CSR matrix
    from petsc4py import PETSc

    a = a.tocsr()
    return PETSc.Mat().createAIJ(size=a.shape, csr=(a.indptr.astype(np.int32),
                                                    a.indices.astype(np.int32), a.data))  # fmt: skip


@pytest.mark.parametrize("precision", ["single", "double"])
def test_cudss_lu_solves_to_refinement_tolerance(precision: str) -> None:
    import scipy.sparse as sp
    from mpi4py import MPI

    from geosimux.solvers.gpu_direct import CudssLU

    rng = np.random.default_rng(7)
    n = 3000
    a = sp.csr_array(sp.random(n, n, density=2e-3, random_state=rng, format="csr"))
    rowsum = np.asarray(abs(a).sum(axis=1)).ravel()
    a = sp.csr_array(a + sp.diags_array(rowsum + 1.0))  # nonsymmetric, diagonally dominant
    x0 = rng.standard_normal(n)
    b0 = a @ x0
    m = _petsc_csr(a)
    b, x = m.createVecLeft(), m.createVecRight()
    b.setArray(b0)
    lu = CudssLU(MPI.COMM_WORLD, precision=precision, ir_tol=1e-13)
    lu.factor(m)
    lu.solve(b, x)
    xs = x.getArray().copy()  # getArray() is a view of x, which the next solve overwrites
    assert np.linalg.norm(b0 - a @ xs) <= 1e-13 * np.linalg.norm(b0)
    assert np.linalg.norm(xs - x0) <= 1e-10 * np.linalg.norm(x0)
    assert lu.stats.fallbacks == 0
    # new values, same pattern: the analysis is reused
    m.scale(2.0)
    lu.factor(m)
    lu.solve(b, x)
    assert np.linalg.norm(2.0 * x.getArray() - xs) <= 1e-10 * np.linalg.norm(xs)
    assert lu.stats.analyses == 1


def test_newton_with_cudss_matches_lu() -> None:
    from geosimux.coupling.flow_models.compositional_fv import Dissolution
    from geosimux.verification import compositional_benchmarks as cb
    from geosimux.verification.multiphase_benchmarks import _small_case

    out = []
    for kind in ("lu", "cudss"):
        dis = Dissolution(cb.henry(3e-9), cb.linear_y(1e-3, 2e-11), diffusivity=1e-9, x_ref=0.03)
        fv = _small_case(3, dissolution=dis, flux_scheme="tpfa")
        fv.newton.linear_solver = kind
        fv.set_initial(lambda x: 1e7 - 9.81e3 * (x[1] - 0.5), 0.1)
        for _ in range(3):
            assert fv.step(2e4).converged
        out.append(fv.cell_values())
    a, b = out
    assert np.abs(a["p_l"] - b["p_l"]).max() <= 1e-9 * np.abs(a["p_l"]).max()
    assert np.abs(a["s_g"] - b["s_g"]).max() <= 1e-9


def test_cudss_equilibration_handles_badly_scaled_rows() -> None:
    """rows scaled over 25 orders of magnitude (as mechanics rows with contact stiffness
    next to mass-balance rows): the equilibrated GPU solve recovers the known solution."""
    import scipy.sparse as sp
    from mpi4py import MPI

    from geosimux.solvers.gpu_direct import CudssLU

    rng = np.random.default_rng(11)
    n = 2000
    a = sp.csr_array(sp.random(n, n, density=3e-3, random_state=rng, format="csr"))
    rowsum = np.asarray(abs(a).sum(axis=1)).ravel()
    a = sp.csr_array(a + sp.diags_array(rowsum + 1.0))
    a = sp.csr_array(sp.diags_array(np.logspace(-12, 13, n)) @ a)  # badly scaled rows
    x0 = rng.standard_normal(n)
    b0 = a @ x0
    m = _petsc_csr(a)
    b, x = m.createVecLeft(), m.createVecRight()
    b.setArray(b0)
    lu = CudssLU(MPI.COMM_WORLD)
    lu.factor(m)
    lu.solve(b, x)
    assert lu.stats.fallbacks == 0
    assert np.linalg.norm(x.getArray() - x0) <= 1e-8 * np.linalg.norm(x0)
