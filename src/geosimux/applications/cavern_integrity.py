"""Cavern integrity monitor: Hou/Lux-MDS damage, dilatancy and permeability.

One-way post-processing `[CHOICE]`: at every committed step the MDS state (D, e) of each salt
cell is advanced by backward Euler at the committed cell-mean stress, without feeding back into
the mechanics. Valid while D ≪ 1; the record carries D_max and flags D_max > 0.05.

Outputs per committed step (keys of the cavern history record):

- ``mds_D_wall_max``, ``mds_e_wall_mean``, ``mds_e_wall_max``, ``mds_K_wall_max``: the wall cells
  (area-weighted mean over the wall facets);
- ``mds_D_max``, ``mds_e_max``: all cells;
- ``mds_damage_depth``, ``mds_dilatancy_depth`` [m]: the largest distance from the wall of a cell
  with D > 1e-4 or e > 1e-4 in the mid-height band (|z − z_mid| ≤ 0.1 H of the wall);
- ``mds_skin_conductance`` [m³]: Σ_f A_f K_f/h_f over the wall facets, with h_f twice the distance
  from the facet midpoint to the cell centroid; ``mds_skin_ratio`` divides it by the same sum with
  K = K₀ (intact salt). Leakage beyond the skin is bounded by the intact salt, not modelled;
- ``mds_flag_large_damage``: D_max > 0.05 (the one-way coupling is then not valid);
- ``mds_sigma3_wall_min`` [MPa]: the smallest minimum principal stress of the wall cells at the
  step (compression positive; < 0 is tension, which acts through F^dz).

Stresses enter compression positive in MPa (Hou 2003 convention); Biot α = 0 in the cavern salt,
so the cell stress is the effective stress (as for the indicators).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from geosimux.constitutive.salt_damage import K_INTACT, HouLuxMDS, peach_permeability

FloatArray = NDArray[np.float64]
DAY = 86400.0
THRESHOLD = 1e-4
LARGE_DAMAGE = 0.05
BAND = 0.1


class IntegrityCore:
    """Array part of the monitor (no FEM objects), so it can be tested on its own.

    Parameters
    ----------
    centroids : (n, 2) cell centroids (r, z) [m].
    wall_cell : (m,) index into the cells of the cell next to each wall facet.
    wall_mid : (m, 2) wall facet midpoints [m].
    wall_area : (m,) facet area weights (2π r × length) [m²].
    """

    def __init__(
        self,
        centroids: FloatArray,
        wall_cell: NDArray[np.int64],
        wall_mid: FloatArray,
        wall_area: FloatArray,
        model: HouLuxMDS | None = None,
    ) -> None:
        self.model = model or HouLuxMDS()
        self.c = np.asarray(centroids, dtype=float)
        self.wc = np.asarray(wall_cell, dtype=np.int64)
        self.wm = np.asarray(wall_mid, dtype=float)
        self.wa = np.asarray(wall_area, dtype=float)
        n = self.c.shape[0]
        self.d = np.zeros(n)
        self.e = np.zeros(n)
        # distance of each cell centroid to the nearest wall facet midpoint
        dist = np.full(n, np.inf)
        for k in range(0, self.wm.shape[0], 256):
            blk = self.wm[k : k + 256]
            dd = np.min(np.linalg.norm(self.c[:, None, :] - blk[None, :, :], axis=2), axis=1)
            dist = np.minimum(dist, dd)
        self.dist = dist
        z = self.wm[:, 1]
        z_mid, height = 0.5 * (z.min() + z.max()), float(z.max() - z.min())
        self.band = np.abs(self.c[:, 1] - z_mid) <= BAND * height
        self.h_wall = 2.0 * np.linalg.norm(self.wm - self.c[self.wc], axis=1)
        self.s3_wall_min = float("nan")

    def update(self, sig_c_mpa: FloatArray, dt_days: float) -> dict[str, Any]:
        """Advance (D, e) over ``dt_days`` at the committed stresses (n, 3, 3), compression
        positive [MPa]; return the record entries."""
        if dt_days > 0.0:
            self.d, self.e, info = self.model.update(sig_c_mpa, self.d, self.e, dt_days)
            self.s3_wall_min = float(np.min(info["sigma3"][self.wc]))
        return self.record()

    def record(self) -> dict[str, Any]:
        dw, ew = self.d[self.wc], self.e[self.wc]
        kw = np.asarray(peach_permeability(ew), dtype=float)
        w = self.wa / np.sum(self.wa)
        g = float(np.sum(self.wa * kw / self.h_wall))
        g0 = float(np.sum(self.wa * K_INTACT / self.h_wall))
        dmg = self.band & (self.d > THRESHOLD)
        dil = self.band & (self.e > THRESHOLD)
        return {
            "mds_D_wall_max": float(np.max(dw)),
            "mds_e_wall_mean": float(np.sum(w * ew)),
            "mds_e_wall_max": float(np.max(ew)),
            "mds_K_wall_max": float(np.max(kw)),
            "mds_D_max": float(np.max(self.d)),
            "mds_e_max": float(np.max(self.e)),
            "mds_damage_depth": float(np.max(self.dist[dmg])) if np.any(dmg) else 0.0,
            "mds_dilatancy_depth": float(np.max(self.dist[dil])) if np.any(dil) else 0.0,
            "mds_skin_conductance": g,
            "mds_skin_ratio": g / g0,
            "mds_flag_large_damage": bool(np.max(self.d) > LARGE_DAMAGE),
            "mds_sigma3_wall_min": self.s3_wall_min,
        }


class IntegrityMonitor:
    """Hook for :class:`geosimux.coupling.cavern.CavernCoupling.on_commit` (2D axisymmetric,
    serial: the cells of all regions of the problem)."""

    def __init__(self, prob: Any, wall_facets: NDArray[np.int64]) -> None:
        from dolfinx.mesh import compute_midpoints

        self.prob = prob
        msh = prob.msh
        tdim = msh.topology.dim
        msh.topology.create_connectivity(tdim - 1, tdim)
        msh.topology.create_connectivity(tdim - 1, 0)
        f2c = msh.topology.connectivity(tdim - 1, tdim)
        self.rows: list[tuple[str, NDArray[np.int32]]] = []
        index: dict[int, int] = {}
        cells_all: list[NDArray[np.int32]] = []
        for rd in prob.bridge.regions:
            cells = np.asarray(rd.cells, dtype=np.int32)
            self.rows.append((rd.region.name, cells))
            for c in cells.tolist():
                index[c] = len(index)
            cells_all.append(cells)
        cells_cat = np.concatenate(cells_all)
        cent = compute_midpoints(msh, tdim, cells_cat)[:, :2]
        wall_cell, wall_mid, wall_area = [], [], []
        fmid = compute_midpoints(msh, tdim - 1, np.asarray(wall_facets, dtype=np.int32))[:, :2]
        x = msh.geometry.x
        from dolfinx.mesh import entities_to_geometry

        geo = entities_to_geometry(msh, tdim - 1, np.asarray(wall_facets, dtype=np.int32))
        for j, f in enumerate(np.asarray(wall_facets, dtype=np.int64)):
            c = int(f2c.links(int(f))[0])
            if c not in index:
                continue
            p0, p1 = x[geo[j][0], :2], x[geo[j][-1], :2]
            wall_cell.append(index[c])
            wall_mid.append(fmid[j])
            wall_area.append(2.0 * np.pi * fmid[j][0] * float(np.hypot(*(p1 - p0))))
        self.core = IntegrityCore(
            cent,
            np.asarray(wall_cell, dtype=np.int64),
            np.asarray(wall_mid),
            np.asarray(wall_area),
        )
        self.t_last: float | None = None

    def stresses(self) -> FloatArray:
        """Committed cell-mean stresses, compression positive [MPa], (n, 3, 3)."""
        from geosimux.core.tensors import from_mandel

        sig_all = self.prob.bridge.gather_array("sig")
        nq = self.prob.bridge.n_qp
        out = []
        for name, cells in self.rows:
            s = np.asarray(sig_all[name]).reshape(cells.size, nq, -1).mean(axis=1)
            out.append(from_mandel(s, 2))
        return -np.concatenate(out) * 1e-6

    def __call__(self, cav: Any) -> dict[str, Any]:
        t = float(cav.t)
        dt_days = 0.0 if self.t_last is None else (t - self.t_last) / DAY
        self.t_last = t
        return self.core.update(self.stresses(), dt_days)


__all__ = ["IntegrityCore", "IntegrityMonitor"]
