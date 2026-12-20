"""GPU sparse direct solve for the Newton systems (evaluated option, off by default).

The distributed PETSc Jacobian is gathered on rank 0, **equilibrated** (Ruiz row and column
scaling, computed on the GPU), factorised on the GPU with NVIDIA cuDSS through nvmath-python
(double precision by default, no pivoting, pivot perturbation ``pivot_eps`` on the equilibrated
matrix), and every solve is refined in double precision on the equilibrated system
(r = D_r (b − A x), solve with the factors, x ← x + D_c d) until ‖r‖/‖D_r b‖ ≤ ``ir_tol``. If the
refinement stalls or gives non-finite values, the system is solved again with MUMPS on all ranks
(counted fallback). The sparsity pattern is gathered once and the cuDSS analysis is reused while
the pattern is unchanged.

Why the equilibration (decision log): the Jacobian rows differ in scale by many orders
(mechanics rows with contact stiffness against mass-balance rows). Without it the cuDSS solution
had a small norm-wise residual but errors of 0.35 to 3e4 against a known solution, because the
default pivot perturbation (about 1e-5, absolute) altered the small rows; with it the error was
2.2e-6 (intact) and 8.6e-7 (split) against 1.7e-6 and 1.4e-6 for MUMPS, at 2.8 s and 3.4 s per
factorisation against 77.5 s and 285 s for MUMPS on four ranks.

Requires nvmath-python with cuDSS, PyTorch with CUDA (the equilibration) and a CUDA device on
rank 0 (image geosimux:gpu). Used only where an end-to-end verification against MUMPS has passed.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

LOG_ENV = "GEOSIMUX_GPU_LOG"
"""Environment variable: path of a JSON-lines diagnostic log written by rank 0 (one line per
factorisation and per solve: timings, refinement history, memory); unset: no log."""


def _rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def _gpu_used_mb() -> float:
    try:
        import torch

        free, total = torch.cuda.mem_get_info()
        return (total - free) / 2**20
    except Exception:  # noqa: BLE001
        return float("nan")


@dataclass
class GpuSolveStats:
    factorizations: int = 0
    analyses: int = 0
    solves: int = 0
    refinement_steps: int = 0
    fallbacks: int = 0
    last_residual: float = float("nan")
    residuals: list[float] = field(default_factory=list)


class CudssLU:
    """Gathered, equilibrated GPU factorisation with refinement and a MUMPS fallback.

    Parameters
    ----------
    comm
        MPI communicator of the matrix.
    precision
        ``"double"`` (default) or ``"single"`` for the GPU factorisation.
    ir_tol
        Target relative residual of the refined solution on the equilibrated system (1e-10:
        on the base sandstone Jacobians the refinement levels off at 1e-13 to 3e-13).
    ir_max
        Most refinement steps per solve.
    equilibrate
        Ruiz row and column equilibration before the factorisation (default on).
    ruiz_sweeps
        Number of Ruiz sweeps.
    pivot_type
        Name of the cuDSS plan-time pivoting member (default ``"PIVOT_NONE"``); None keeps the
        library default.
    pivot_eps
        cuDSS pivot perturbation on the equilibrated matrix; None keeps the library default.
    """

    def __init__(self, comm: Any, precision: str = "double", ir_tol: float = 1e-10,
                 ir_max: int = 20, equilibrate: bool = True, ruiz_sweeps: int = 20,
                 pivot_type: str | None = "PIVOT_NONE",
                 pivot_eps: float | None = 1e-14) -> None:  # fmt: skip
        if precision not in ("single", "double"):
            raise ValueError(f"precision must be 'single' or 'double', not {precision!r}")
        self.comm = comm
        self.precision = precision
        self.ir_tol = ir_tol
        self.ir_max = ir_max
        self.equilibrate = equilibrate
        self.ruiz_sweeps = ruiz_sweeps
        self.pivot_type = pivot_type
        self.pivot_eps = pivot_eps
        self.stats = GpuSolveStats()
        self._pattern: tuple[np.ndarray, np.ndarray] | None = None  # (indptr, indices) on rank 0
        self._nnz_local: np.ndarray | None = None  # nonzeros per rank
        self._rows_local: np.ndarray | None = None  # owned rows per rank
        self._m64: Any = None  # equilibrated double-precision CSR on rank 0
        self._dr: np.ndarray | None = None  # row scaling (rank 0)
        self._dc: np.ndarray | None = None  # column scaling (rank 0)
        self._idx_gpu: Any = None  # (row, column) index tensors of the pattern on the GPU
        self._solver: Any = None  # nvmath DirectSolver on rank 0
        self._a_petsc: Any = None  # for the MUMPS fallback
        self._gpu_ok = False
        self._log_path = os.environ.get(LOG_ENV) if comm.rank == 0 else None
        self._hist: list[float] = []

    def _log(self, rec: dict) -> None:
        if not self._log_path:
            return
        rec["rss_mb"] = _rss_mb()
        rec["gpu_used_mb"] = _gpu_used_mb()
        with open(self._log_path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")

    # ------------------------------------------------------------------ gather and factorise
    def factor(self, a: Any) -> None:
        """Gather ``a`` (PETSc AIJ) on rank 0, equilibrate it and factorise it on the GPU."""
        import scipy.sparse as sp

        comm = self.comm
        t0 = time.perf_counter()
        indptr, indices, data = a.getValuesCSR()
        nnz_all = np.array(comm.allgather(int(len(data))), dtype=np.int64)
        rows_all = np.array(comm.allgather(int(len(indptr) - 1)), dtype=np.int64)
        same = (
            self._pattern is not None
            and self._nnz_local is not None
            and np.array_equal(nnz_all, self._nnz_local)
            and np.array_equal(rows_all, self._rows_local)
        )
        if not same:  # new pattern (compared by the sizes on every rank): gather it again
            self.destroy_solver()
            self._idx_gpu = None
            parts = comm.gather((indptr.astype(np.int64), indices.astype(np.int64)), root=0)
            if comm.rank == 0:
                ptr = [np.zeros(1, dtype=np.int64)]
                off = 0
                for p_, _ in parts:
                    ptr.append(p_[1:] + off)
                    off += int(p_[-1])
                self._pattern = (np.concatenate(ptr).astype(np.int32),
                                 np.concatenate([i for _, i in parts]).astype(np.int32))  # fmt: skip
            else:
                self._pattern = (np.zeros(0, np.int32), np.zeros(0, np.int32))
            self._nnz_local, self._rows_local = nnz_all, rows_all
        vals = np.empty(int(nnz_all.sum()), dtype=np.float64) if comm.rank == 0 else None
        comm.Gatherv(np.ascontiguousarray(data, dtype=np.float64),
                     _spec(vals, nnz_all) if comm.rank == 0 else None, root=0)  # fmt: skip
        self._a_petsc = a
        ok = 1
        if comm.rank == 0:
            n = int(rows_all.sum())
            assert self._pattern is not None
            ip, ix = self._pattern
            t1 = time.perf_counter()
            err = ""
            try:
                svals = self._equilibrate(vals, ip, ix, n)
                t2 = time.perf_counter()
                self._m64 = sp.csr_array((svals, ix, ip), shape=(n, n))
                dtype = np.float32 if self.precision == "single" else np.float64
                a_f = sp.csr_array((svals.astype(dtype), ix, ip), shape=(n, n))
                self._factor_rank0(a_f, n, dtype)
            except Exception as exc:  # noqa: BLE001 - any GPU failure: MUMPS for this matrix
                self.destroy_solver()
                ok = 0
                t2 = time.perf_counter()
                err = repr(exc)
            self._log({"ev": "factor", "n": n, "gather_s": t1 - t0, "equilibrate_s": t2 - t1,
                       "factor_s": time.perf_counter() - t2, "ok": ok, "error": err,
                       "dr_range": [float(np.min(self._dr)), float(np.max(self._dr))]
                       if self._dr is not None else None})  # fmt: skip
        ok = comm.bcast(ok, root=0)
        self._gpu_ok = bool(ok)
        self.stats.factorizations += 1

    def _equilibrate(self, vals: np.ndarray, ip: np.ndarray, ix: np.ndarray, n: int) -> np.ndarray:
        """Ruiz scaling vectors (stored) and the equilibrated values D_r A D_c, on the GPU."""
        if not self.equilibrate:
            self._dr = np.ones(n)
            self._dc = np.ones(n)
            return vals
        import torch

        dev = torch.device("cuda")
        if self._idx_gpu is None:
            ptr = torch.as_tensor(ip.astype(np.int64), device=dev)
            rows = torch.repeat_interleave(torch.arange(n, device=dev), ptr[1:] - ptr[:-1])
            cols = torch.as_tensor(ix.astype(np.int64), device=dev)
            self._idx_gpu = (rows, cols)
        rows, cols = self._idx_gpu
        v = torch.as_tensor(vals, device=dev, dtype=torch.float64)
        av = v.abs()
        r = torch.ones(n, device=dev, dtype=torch.float64)
        c = torch.ones(n, device=dev, dtype=torch.float64)
        for _ in range(self.ruiz_sweeps):
            m = av * r[rows] * c[cols]
            rmax = torch.zeros(n, device=dev, dtype=torch.float64).scatter_reduce_(
                0, rows, m, reduce="amax", include_self=False)  # fmt: skip
            cmax = torch.zeros(n, device=dev, dtype=torch.float64).scatter_reduce_(
                0, cols, m, reduce="amax", include_self=False)  # fmt: skip
            rmax = torch.where(rmax > 0, rmax, torch.ones_like(rmax))
            cmax = torch.where(cmax > 0, cmax, torch.ones_like(cmax))
            r = r / torch.sqrt(rmax)
            c = c / torch.sqrt(cmax)
        sv = (v * r[rows] * c[cols]).cpu().numpy()
        self._dr = r.cpu().numpy()
        self._dc = c.cpu().numpy()
        return sv

    def _factor_rank0(self, a_f: Any, n: int, dtype: Any) -> None:
        import nvmath

        rhs = np.zeros(n, dtype=dtype)
        if self._solver is not None:
            try:  # same pattern: new values, the analysis is kept
                self._solver.reset_operands(a=a_f, b=rhs)
                self._solver.factorize()
                return
            except Exception:  # noqa: BLE001 - analyse again below
                self.destroy_solver()
        s = nvmath.sparse.advanced.DirectSolver(a_f, rhs)
        if self.pivot_type is not None:
            pc = s.plan_config
            pc.pivot_type = getattr(type(pc.pivot_type), self.pivot_type)
        if self.pivot_eps is not None:
            s.factorization_config.pivot_eps = self.pivot_eps
        self._solver = s
        s.plan()
        self.stats.analyses += 1
        s.factorize()

    # ------------------------------------------------------------------------------ solve
    def solve(self, b: Any, x: Any) -> None:
        """Solve A x = b (PETSc vectors with the matrix's layout)."""
        comm = self.comm
        rows_all = self._rows_local
        assert rows_all is not None
        b_loc = np.ascontiguousarray(b.getArray(readonly=True), dtype=np.float64)
        b_all = np.empty(int(rows_all.sum()), dtype=np.float64) if comm.rank == 0 else None
        comm.Gatherv(b_loc, _spec(b_all, rows_all) if comm.rank == 0 else None, root=0)
        status = 0
        x_all = None
        if comm.rank == 0 and self._gpu_ok:
            t0 = time.perf_counter()
            err = ""
            try:
                x_all, rel, its = self._refine(b_all)
            except Exception as exc:  # noqa: BLE001 - fall back to MUMPS
                x_all, rel, its = None, float("inf"), 0
                err = repr(exc)
            self.stats.refinement_steps += its
            self.stats.last_residual = rel
            self.stats.residuals.append(rel)
            status = 1 if (np.isfinite(rel) and rel <= self.ir_tol) else 0
            self._log({"ev": "solve", "refine_s": time.perf_counter() - t0, "its": its,
                       "history": list(self._hist), "status": status, "error": err,
                       "b_norm": float(np.linalg.norm(b_all))})  # fmt: skip
        status = comm.bcast(status, root=0)
        self.stats.solves += 1
        if status:
            x_loc = np.empty(int(rows_all[comm.rank]), dtype=np.float64)
            comm.Scatterv(_spec(x_all, rows_all) if comm.rank == 0 else None, x_loc, root=0)
            x.setArray(x_loc)
            return
        # fallback: MUMPS on all ranks (the previous default)
        self.stats.fallbacks += 1
        from petsc4py import PETSc

        ksp = PETSc.KSP().create(comm)
        ksp.setOperators(self._a_petsc)
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")
        ksp.solve(b, x)
        ksp.destroy()

    def _refine(self, b_all: np.ndarray) -> tuple[np.ndarray, float, int]:
        """Refinement on the equilibrated system D_r A D_c y = D_r b; returns x = D_c y."""
        assert self._dr is not None and self._dc is not None
        dtype = np.float32 if self.precision == "single" else np.float64
        bs = self._dr * b_all
        nb = float(np.linalg.norm(bs))
        y = np.zeros_like(b_all)
        if not np.isfinite(nb):  # non-finite right-hand side: fail at once (zero-viscosity note)
            return y, float("inf"), 0
        if nb == 0.0:
            return y, 0.0, 0
        r = bs.copy()
        rel = 1.0
        hist: list[float] = []
        self._hist = hist
        its = 0
        for its in range(1, self.ir_max + 1):
            nr = float(np.linalg.norm(r))
            self._solver.reset_operands(b=(r / nr).astype(dtype))  # scaled: no underflow
            d = nr * np.asarray(self._solver.solve(), dtype=np.float64)
            if not np.all(np.isfinite(d)):
                hist.append(float("inf"))
                return self._dc * y, float("inf"), its
            y += d
            r = bs - self._m64 @ y
            rel = float(np.linalg.norm(r)) / nb
            hist.append(rel)
            if rel <= self.ir_tol:
                break
            if len(hist) >= 3 and rel > 0.5 * hist[-3]:  # stalled
                break
        return self._dc * y, rel, its

    def destroy_solver(self) -> None:
        """Release the GPU solver object (rank 0)."""
        if self._solver is not None:
            try:
                self._solver.free()
            except Exception:  # noqa: BLE001
                pass
        self._solver = None

    def destroy(self) -> None:
        """Release the GPU solver and the gathered pattern (the next factorisation repeats
        the gather of the pattern and the analysis)."""
        self.destroy_solver()
        self._pattern = None
        self._nnz_local = None
        self._rows_local = None
        self._idx_gpu = None


class CudssKsp:
    """The part of the PETSc KSP interface used by the Newton loop: ``solve`` and ``destroy``.

    ``destroy`` keeps the factorisation (it belongs to the :class:`CudssLU` of the solver)."""

    def __init__(self, lu: CudssLU) -> None:
        self.lu = lu

    def solve(self, b: Any, x: Any) -> None:
        self.lu.solve(b, x)

    def destroy(self) -> None:
        return None


def _spec(buf: Any, counts: np.ndarray) -> list[Any]:
    """mpi4py buffer specification [buffer, (counts, displacements), MPI.DOUBLE]."""
    from mpi4py import MPI

    c = [int(v) for v in counts]
    d = [0] + list(np.cumsum(c)[:-1].astype(int))
    return [buf, (c, [int(v) for v in d]), MPI.DOUBLE]
