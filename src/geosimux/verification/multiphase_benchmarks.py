"""Stage B benchmarks of the DG0 two-phase flow model (MP-B…).

Each function runs one benchmark and returns a JSON-serialisable dictionary with the measured
quantities, the acceptance criteria (fixed before the first run) and a pass flag.
Run all with::

    python -m geosimux.verification.multiphase_benchmarks [--out DIR] [--quick]

``--quick`` uses coarse meshes (for the test suite); the recorded results use the full set.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from geosimux.fluids.properties import Constant, IdealGasDensity, LinearisedDensity
from geosimux.multiphase import BrooksCorey, VanGenuchten
from geosimux.multiphase.references import BuckleyLeverett, McWhorterSunada


def _fit_order(h: list[float], e: list[float]) -> float:
    return float(np.polyfit(np.log(h), np.log(e), 1)[0])


def _column(n: int, length: float, width: float, axis: int, ghost: bool = True) -> Any:
    """Quadrilateral strip with n cells along ``axis`` (0: x, 1: y) and one across."""
    from dolfinx import mesh
    from mpi4py import MPI

    ext = [[0.0, 0.0], [length, width] if axis == 0 else [width, length]]
    cells = [n, 1] if axis == 0 else [1, n]
    gm = mesh.GhostMode.shared_facet if ghost else mesh.GhostMode.none
    return mesh.create_rectangle(
        MPI.COMM_WORLD, ext, cells, mesh.CellType.quadrilateral, ghost_mode=gm
    )


def _facet_tags(msh: Any, markers: dict[int, Any]) -> Any:
    from dolfinx import mesh

    fd = msh.topology.dim - 1
    idx, val = [], []
    for tag, where in markers.items():
        f = mesh.locate_entities_boundary(msh, fd, where)
        idx.append(f)
        val.append(np.full(f.size, tag, dtype=np.int32))
    i, v = np.concatenate(idx), np.concatenate(val)
    o = np.argsort(i)
    return mesh.meshtags(msh, fd, i[o], v[o])


def _gather_sorted(fv: Any, key: str, axis: int) -> tuple[np.ndarray, np.ndarray]:
    cv = fv.cell_values()
    comm = fv.msh.comm
    x = np.concatenate(comm.allgather(cv["x"][:, axis]))
    v = np.concatenate(comm.allgather(cv[key]))
    o = np.argsort(x)
    return x[o], v[o]


class _Balance:
    """MP-B7: |Δm − Δt (inflow − outflow)| per accepted step, relative to max(m, injected)."""

    def __init__(self, fv: Any) -> None:
        self.prev = fv.masses()
        self.t = fv.t
        self.injected = {k: 0.0 for k in self.prev}
        self.worst = 0.0

    def __call__(self, fv: Any, _r: Any) -> None:
        m = fv.masses()
        out = fv.boundary_outflow()
        dt = fv.t - self.t
        for k in m:
            o = out.get(k, 0.0)
            self.injected[k] += max(-o, 0.0) * dt
            err = abs(m[k] - self.prev[k] + dt * o)
            ref = max(abs(m[k]), self.injected[k], 1e-300)
            self.worst = max(self.worst, err / ref)
        self.prev, self.t = m, fv.t


# =============================================================================== MP-B1
def mp_b1(ns: tuple[int, ...] = (100, 200, 400, 800), cfl: float = 0.5) -> dict[str, Any]:
    """Buckley–Leverett: gas injected at a fixed rate into brine, horizontal, no p_c.

    CFL number 0.5 (based on the maximum characteristic speed q max f′/φ), fixed before the first
    run; evaluated when the analytical shock is at mid-length."""
    from geosimux.coupling.flow_models.compositional_fv import (
        FluxBoundary,
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )

    length, width, q, phi = 1.0, 0.01, 1e-5, 0.2
    mu_l, mu_g, rho_l, rho_g = 1e-3, 5e-5, 1000.0, 100.0
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    s_inj = 1.0 - law.s_lr

    def f(sg: np.ndarray) -> np.ndarray:
        sl = 1 - np.asarray(sg)
        lg, ll = law.relperm_gas(sl)[0] / mu_g, law.relperm_liquid(sl)[0] / mu_l
        return lg / (lg + ll)

    def df(sg: np.ndarray) -> np.ndarray:
        sl = 1 - np.asarray(sg)
        kg, dkg = law.relperm_gas(sl)
        kl, dkl = law.relperm_liquid(sl)
        lg, ll = kg / mu_g, kl / mu_l
        return (-dkg / mu_g * ll + lg * dkl / mu_l) / (lg + ll) ** 2

    bl = BuckleyLeverett(f, 0.0, s_inj, q, phi, derivative=df)
    fmax = float(np.max(df(np.linspace(bl.s_shock, s_inj, 4001))))
    fmax = max(fmax, float(f(np.array([bl.s_shock]))[0]) / bl.s_shock)
    t_end = 0.5 * length * phi / (q * float(df(np.array([bl.s_shock]))[0]))
    rows = []
    worst_balance = 0.0
    for n in ns:
        msh = _column(n, length, width, 0)
        ft = _facet_tags(
            msh, {1: lambda x: np.isclose(x[0], 0.0), 2: lambda x: np.isclose(x[0], length)}
        )
        fv = TwoPhaseFV(
            msh,
            [FVRegion((1e-12, 1e-12), phi, law, capillarity=False)],
            PhaseFluid(Constant(rho_l), Constant(mu_l)),
            PhaseFluid(Constant(rho_g), Constant(mu_g)),
            facet_tags=ft,
            boundaries=[FluxBoundary(1, "g", q * rho_g), StateBoundary(2, 1e7, 0.0)],
        )
        fv.set_initial(1e7, 0.0)
        bal = _Balance(fv)
        h = length / n
        t0 = time.perf_counter()
        res = fv.run(t_end, cfl * phi * h / (q * fmax), callback=bal)
        x, s = _gather_sorted(fv, "s_g", 0)
        ref = bl.saturation(x, t_end)
        l1 = float(np.sum(np.abs(s - ref)) * h / length)
        mid = 0.5 * bl.s_shock
        i = int(np.argmax(s < mid))
        xf = x[i - 1] + (x[i] - x[i - 1]) * (s[i - 1] - mid) / (s[i - 1] - s[i])
        rows.append(
            {
                "n": n,
                "L1": l1,
                "front_offset_cells": float((xf - bl.shock_position(t_end)) / h),
                "steps": len(res),
                "max_newton": max(r.iterations for r in res),
                "seconds": time.perf_counter() - t0,
            }
        )
        worst_balance = max(worst_balance, bal.worst)
    order = _fit_order([length / r["n"] for r in rows], [r["L1"] for r in rows])
    fine = rows[-1]
    out = {
        "cfl": cfl,
        "shock_saturation": bl.s_shock,
        "rows": rows,
        "order": order,
        "criteria": "L1 ≤ 2e-2 at N = 800; order ≥ 0.5; front within 2 cells",
        "L1_pass": fine["L1"] <= 2e-2 and fine["n"] >= 800,
        "order_pass": order >= 0.5,
        "front_pass": abs(fine["front_offset_cells"]) <= 2.0,
        "MP-B7_worst": worst_balance,
    }
    out["passed"] = bool(out["L1_pass"] and out["order_pass"] and out["front_pass"])
    return out


# =============================================================================== MP-B2
def mp_b2(ns: tuple[int, ...] = (100, 200, 400, 800)) -> dict[str, Any]:
    """McWhorter–Sunada countercurrent imbibition: S_l = 0.9 and p_l prescribed at
    x = 0 through the weak boundary term, closed at x = L, from S_l = 0.05; compared when the
    leading edge of the reference is at L/2; Δt = t_end/N."""
    from geosimux.coupling.flow_models.compositional_fv import (
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )

    length, width, phi, k = 1.0, 0.01, 0.3, 1e-12
    mu_l, mu_g, rho_l, rho_g = 1e-3, 5e-5, 1000.0, 100.0
    law = VanGenuchten(1e-4, 2.0)
    s_i, s_0 = 0.05, 0.9
    ms = McWhorterSunada(law, mu_l, mu_g, s_i, s_0, k, phi, False, n=8000)
    t_end = float((0.5 * length / ms.position(1.0).max()) ** 2)
    pc0 = float(law.capillary_pressure(np.array([s_0]))[0][0])
    pci = float(law.capillary_pressure(np.array([s_i]))[0][0])
    rows = []
    worst_balance = 0.0
    for n in ns:
        msh = _column(n, length, width, 0)
        ft = _facet_tags(msh, {1: lambda x: np.isclose(x[0], 0.0)})
        fv = TwoPhaseFV(
            msh,
            [FVRegion((k, k), phi, law)],
            PhaseFluid(Constant(rho_l), Constant(mu_l)),
            PhaseFluid(Constant(rho_g), Constant(mu_g)),
            facet_tags=ft,
            boundaries=[StateBoundary(1, 1e6, 1.0 - s_0)],
        )
        fv.set_initial(1e6 + pc0 - pci, 1.0 - s_i)
        bal = _Balance(fv)
        t0 = time.perf_counter()
        res = fv.run(t_end, t_end / n, callback=bal)
        x, sg = _gather_sorted(fv, "s_g", 0)
        h = length / n
        l1 = float(np.sum(np.abs((1.0 - sg) - ms.saturation(x, t_end))) * h / length)
        rows.append(
            {
                "n": n,
                "L1": l1,
                "steps": len(res),
                "max_newton": max(r.iterations for r in res),
                "seconds": time.perf_counter() - t0,
            }
        )
        worst_balance = max(worst_balance, bal.worst)
    order = _fit_order([length / r["n"] for r in rows], [r["L1"] for r in rows])
    out = {
        "t_end": t_end,
        "A": ms.A,
        "rows": rows,
        "order": order,
        "criteria": "L1(S) ≤ 2e-2 at N = 800; order ≥ 0.5",
        "MP-B7_worst": worst_balance,
    }
    out["passed"] = bool(rows[-1]["n"] >= 800 and rows[-1]["L1"] <= 2e-2 and order >= 0.5)
    return out


# =============================================================================== MP-B3
def mp_b3(
    n: int = 100,
    mech_scale: float | None = None,
    shear_deg: float = 0.0,
    flux_scheme: str | None = None,
) -> dict[str, Any]:
    """Capillary–gravity equilibrium in a vertical column of two layers (Brooks–Corey λ = 0.5,
    p_e = 50 kPa below z = 5 m, 20 kPa above), closed for gas, connected to a brine reservoir at
    the bottom.

    Start: the hydrostatic equilibrium at the cell centres for a free-water level z_fwl = −2 m,
    perturbed by ±0.03 in S_g (zero mean, gas volume unchanged) above z = 6 m; run with growing
    steps to 1e5 segregation times. The reference is the analytical profile at the cell centres
    whose discrete gas volume equals the column's. Criteria: every phase flux
    ≤ 1e-12 of ρ_l k Δρ g/μ_l; |S_g − S_ref| ≤ 1e-3 except the two cells at the interface;
    interface: equal gas potentials where gas is on both sides (else p_g,K ≤ p_l,L + p_e,L).

    ``mech_scale``: run the same column with an oedometric linear poroelastic skeleton whose
    moduli (K, G, N) are the reference values times ``mech_scale`` (MP-B8).

    ``shear_deg``: the column sheared by x ↦ x + tan(shear)·z (parallelogram cells; needs
    ``flux_scheme="mpfa"`` R-7 (b))."""
    from dolfinx import mesh
    from scipy.optimize import brentq

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TwoPhaseFV,
    )

    height, width, z_int, k, phi, g = 10.0, 0.1, 5.0, 1e-13, 0.25, 9.81
    rho_l, rho_g, mu_l, mu_g = 1000.0, 150.0, 1e-3, 2e-5
    # λ = 0.5 and entry pressures of tens of kPa keep S_e = (p_c/p_e)^(−λ) ≥ 0.45 in the gas
    # zone, so the brine relative permeability is not degenerate there and the equilibrium is
    # approached exponentially (with p_e of a few kPa the top of the column is at residual brine
    # and drains algebraically slowly)
    laws = [BrooksCorey(5e4, 0.5, 0.1, 0.0), BrooksCorey(2e4, 0.5, 0.1, 0.0)]
    z_fwl0 = -2.0
    dr = (rho_l - rho_g) * g
    p_b = 2e6
    msh = _column(n, height, width, 1)
    tdim = msh.topology.dim
    nc = msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts
    cells = np.arange(nc, dtype=np.int32)
    mid = mesh.compute_midpoints(msh, tdim, cells)
    ct = mesh.meshtags(msh, tdim, cells, np.where(mid[:, 1] < z_int, 1, 2).astype(np.int32))
    ft = _facet_tags(
        msh,
        {
            1: lambda x: np.isclose(x[1], 0.0),
            2: lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], width),
        },
    )
    if shear_deg:
        msh.geometry.x[:, 0] += np.tan(np.radians(shear_deg)) * msh.geometry.x[:, 1]
    mech = None
    if mech_scale is not None:
        sk = PoroRegion(1e9 * mech_scale, 6e8 * mech_scale, 0.8, 1e10 * mech_scale)
        mech = Poromechanics([sk, sk], [DisplacementBC(1, 1), DisplacementBC(2, 0)])
    fv = TwoPhaseFV(
        msh,
        [FVRegion((k, k), phi, laws[0], tag=1), FVRegion((k, k), phi, laws[1], tag=2)],
        PhaseFluid(Constant(rho_l), Constant(mu_l)),
        PhaseFluid(Constant(rho_g), Constant(mu_g)),
        cell_tags=ct,
        facet_tags=ft,
        gravity=(0.0, -g),
        boundaries=[StateBoundary(1, p_b, 0.0, phases=("l",))],
        mechanics=mech,
        flux_scheme=flux_scheme,  # type: ignore[arg-type]
    )

    def s_eq(z: np.ndarray, zf: float) -> np.ndarray:
        out = np.zeros_like(z)
        for j, law in enumerate(laws):
            sel = (z < z_int) if j == 0 else (z >= z_int)
            pc = np.maximum(dr * (z[sel] - zf), 0.0)
            se = np.where(pc <= law.p_e, 1.0, (np.maximum(pc, law.p_e) / law.p_e) ** (-law.lam))
            out[sel] = 1.0 - (law.s_lr + (1.0 - law.s_lr) * se)
        return out

    def sg0(x: np.ndarray) -> np.ndarray:
        s = s_eq(x[1], z_fwl0)
        # perturb only well inside the gas zone (z ≥ 6 m, S_g ≥ 0.3), where k_rg is not
        # degenerate; one sine period, so the mean is nearly zero and is removed exactly below
        pert = np.where(x[1] >= 6.0, 0.03 * np.sin(2 * np.pi * (x[1] - 6.0) / 4.0), 0.0)
        return s + pert

    fv.set_initial(lambda x: p_b - rho_l * g * x[1], sg0)
    # remove the mean of the perturbation exactly (equal cell volumes)
    n0 = fv.V0.dofmap.index_map.size_local
    z_c = fv.xc.x.array.reshape(-1, 2)[:, 1]
    pert = fv.s.x.array - s_eq(z_c, z_fwl0)
    on = pert != 0.0
    fv.s.x.array[on] -= fv.msh.comm.allreduce(
        float(np.sum(pert[:n0])), op=__import__("mpi4py").MPI.SUM
    ) / max(
        1, fv.msh.comm.allreduce(int(np.count_nonzero(on[:n0])), op=__import__("mpi4py").MPI.SUM)
    )
    fv.s.x.scatter_forward()
    fv.update_properties()
    fv.commit()
    tchar = phi * mu_l * height / (k * dr)
    t0 = time.perf_counter()
    res = fv.run(1e5 * tchar, 1e-2 * tchar, growth=1.5, dt_max=1e4 * tchar)
    z, sg = _gather_sorted(fv, "s_g", 1)
    _, pl = _gather_sorted(fv, "p_l", 1)
    h = height / n
    vg = float(np.sum(sg) * h)
    zf = brentq(lambda zz: float(np.sum(s_eq(z, zz)) * h) - vg, -height, height)
    ref = s_eq(z, zf)
    near = np.argsort(np.abs(z - z_int))[:2]
    mask = np.ones(z.size, dtype=bool)
    mask[near] = False
    lw = [laws[0] if zz < z_int else laws[1] for zz in z]
    pc = np.array(
        [L.capillary_pressure(np.array([1.0 - s]))[0][0] for L, s in zip(lw, sg, strict=True)]
    )
    krl = np.array(
        [L.relperm_liquid(np.array([1.0 - s]))[0][0] for L, s in zip(lw, sg, strict=True)]
    )
    krg = np.array([L.relperm_gas(np.array([1.0 - s]))[0][0] for L, s in zip(lw, sg, strict=True)])
    pg = pl + pc
    dz = np.diff(z)
    dpl = pl[:-1] - pl[1:] - rho_l * g * dz
    dpg = pg[:-1] - pg[1:] - rho_g * g * dz
    tr = k / h
    fl = np.where(dpl > 0, krl[:-1], krl[1:]) * rho_l / mu_l * tr * dpl
    fg = np.where(dpg > 0, krg[:-1], krg[1:]) * rho_g / mu_g * tr * dpg
    f_ref = rho_l * k * dr / mu_l
    j = int(np.flatnonzero(z < z_int)[-1])  # face j: between cells j and j + 1 (the interface)
    both = sg[j] > 0.0 and sg[j + 1] > 0.0
    out = {
        "n": n,
        "steps": len(res),
        "seconds": time.perf_counter() - t0,
        "final_Sg": sg.tolist(),
        "z_fwl": zf,
        "max_flux_rel": {
            "l": float(np.max(np.abs(fl)) / f_ref),
            "g": float(np.max(np.abs(fg)) / f_ref),
        },
        "max_dS_excluding_interface_cells": float(np.max(np.abs(sg - ref)[mask])),
        "dS_interface_cells": [float(v) for v in np.abs(sg - ref)[near]],
        "gas_on_both_sides": bool(both),
        "interface_gas_potential_difference_Pa": float(dpg[j]),
        "criteria": (
            "fluxes ≤ 1e-12 f_ref; |ΔS| ≤ 1e-3 except two interface cells; interface condition"
        ),
    }
    iface_ok = abs(dpg[j]) <= 1e-6 * p_b if both else (pg[j] <= pl[j + 1] + laws[1].p_e)
    out["passed"] = bool(
        max(out["max_flux_rel"].values()) <= 1e-12
        and out["max_dS_excluding_interface_cells"] <= 1e-3
        and iface_ok
    )
    return out


# =============================================================================== MP-B8
def mp_b8(n: int = 50) -> dict[str, Any]:
    """Rigid limit: the MP-B3 column with skeleton moduli (K, G, N) × 1 and × 10 against the
    rigid run; the difference in the final S_g must scale as 1/K (ratio in [8, 12])."""
    rigid = np.asarray(mp_b3(n)["final_Sg"])
    diffs = {}
    for scale in (1.0, 10.0):
        sg = np.asarray(mp_b3(n, mech_scale=scale)["final_Sg"])
        diffs[scale] = float(np.max(np.abs(sg - rigid)))
    ratio = diffs[1.0] / diffs[10.0]
    return {"n": n, "max_dSg": {str(k): v for k, v in diffs.items()}, "ratio": ratio,
            "criterion": "ratio in [8, 12]", "passed": bool(8.0 <= ratio <= 12.0)}  # fmt: skip


# =============================================================================== MP-B4
def mp_b4(n: int = 100) -> dict[str, Any]:
    """Entry-pressure barrier: gas injected slowly at the bottom of a brine column accumulates
    below a layer with a larger entry pressure (Brooks–Corey p_e = 2 kPa below, 8 kPa above);
    the displaced brine leaves through the bottom (prescribed brine pressure), the top is closed.

    Criteria: S_g ≤ 1e-10 in the barrier layer while the capillary pressure below
    the interface is below the barrier's entry pressure; breakthrough when the gas column height
    (gas–water contact to interface) reaches (p_e,2 − p_e,1)/(Δρ g), within one cell."""
    from dolfinx import mesh

    from geosimux.coupling.flow_models.compositional_fv import (
        FluxBoundary,
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )

    height, width, z_int, k, phi, g = 10.0, 0.1, 5.0, 1e-12, 0.25, 9.81
    rho_l, rho_g, mu_l, mu_g = 1000.0, 150.0, 1e-3, 2e-5
    laws = [BrooksCorey(2e3, 2.0, 0.1, 0.0), BrooksCorey(8e3, 2.0, 0.1, 0.0)]
    dr = (rho_l - rho_g) * g
    h_crit = (laws[1].p_e - laws[0].p_e) / dr
    msh = _column(n, height, width, 1)
    tdim = msh.topology.dim
    nc = msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts
    cells = np.arange(nc, dtype=np.int32)
    mid = mesh.compute_midpoints(msh, tdim, cells)
    ct = mesh.meshtags(msh, tdim, cells, np.where(mid[:, 1] < z_int, 1, 2).astype(np.int32))
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[1], 0.0)})
    q = 1e-8  # volumetric gas flux [m/s]: viscous gradient μ_l q/k = 10 Pa/m ≪ Δρ g
    fv = TwoPhaseFV(
        msh,
        [FVRegion((k, k), phi, laws[0], tag=1), FVRegion((k, k), phi, laws[1], tag=2)],
        PhaseFluid(Constant(rho_l), Constant(mu_l)),
        PhaseFluid(Constant(rho_g), Constant(mu_g)),
        cell_tags=ct,
        facet_tags=ft,
        gravity=(0.0, -g),
        # gas enters and the displaced brine leaves through the bottom, so no brine has to flow
        # through the gas column or the barrier (quasi-static accumulation); top closed
        boundaries=[FluxBoundary(1, "g", q * rho_g), StateBoundary(1, 1e6, 0.0, phases=("l",))],
    )
    fv.set_initial(lambda x: 1e6 - rho_l * g * x[1], 0.0)
    hcell = height / n
    t_fill = 2.0 * h_crit * phi / q  # beyond the expected breakthrough
    dt = t_fill / 400
    max_sg_before, breakthrough = 0.0, None
    while fv.t < t_fill:
        r = fv.step(dt)
        if not r.converged:
            raise RuntimeError(f"MP-B4 step failed: {r.reason}")
        z, sg = _gather_sorted(fv, "s_g", 1)
        below = int(np.flatnonzero(z < z_int)[-1])
        barrier = z >= z_int
        pc_below = float(laws[0].capillary_pressure(np.array([1.0 - sg[below]]))[0][0])
        if float(np.max(sg[barrier])) > 1e-8:
            # column height at breakthrough from the hydrostatic p_c just below the interface
            col = (z_int - z[below]) + (pc_below - laws[0].p_e) / dr
            jb = int(np.argmax(np.where(barrier, sg, -1.0)))
            breakthrough = {
                "t": fv.t,
                "column_height": col,
                "cell_below_pc": pc_below,
                "first_gas_cell_z": float(z[jb]),
                "first_gas_cell_Sg": float(sg[jb]),
            }
            break
        max_sg_before = max(max_sg_before, float(np.max(sg[barrier])))
    out = {
        "n": n,
        "cell_size": hcell,
        "predicted_column_height": h_crit,
        "max_Sg_in_barrier_before_breakthrough": max_sg_before,
        "breakthrough": breakthrough,
        "criteria": "S_g ≤ 1e-10 in the barrier before breakthrough; column height within one cell",
    }
    ok_height = breakthrough is not None and abs(breakthrough["column_height"] - h_crit) <= hcell
    out["passed"] = bool(max_sg_before <= 1e-10 and ok_height)
    return out


# =============================================================================== MP-B10
def _small_case(
    n: int = 6,
    ghost: bool = True,
    mirror: bool = False,
    mech: bool = False,
    shear: bool = False,
    rotated: bool = False,
    flux_scheme: str | None = None,
    dissolution: Any = None,
    x_boundary: float = 0.0,
    thermal: Any = None,
    thermal_expansion: float = 0.0,
    properties: dict[str, Any] | None = None,
    poro_models: Sequence[Any] | None = None,
) -> Any:
    """2D box with two regions (Brooks–Corey and van Genuchten), gravity, compressible phases
    and a weak state boundary: exercises every term of the residual.

    ``shear``: cells sheared by the Example 5–7 dipping-plane map (60°, through (1, 0.5));
    ``rotated``: full permeability tensors (rotated anisotropy); both need MPFA.
    ``thermal``/``thermal_expansion``: thermal mode; ``properties``: replaces the
    phase fluids (keys "liquid", "gas" → PhaseFluid)."""
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.fluids.properties import ArrheniusViscosity

    gm = mesh.GhostMode.shared_facet if ghost else mesh.GhostMode.none
    kw: dict[str, Any] = {"ghost_mode": gm}
    if ghost and (shear or rotated or flux_scheme == "mpfa"):
        from geosimux.coupling.flow_models.mpfa import vertex_ghost_partitioner

        kw = {"partitioner": vertex_ghost_partitioner()}  # MPFA stencil
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD, [[0.0, 0.0], [2.0, 1.0]], [2 * n, n], mesh.CellType.quadrilateral, **kw
    )
    if shear:
        cot = 1.0 / np.tan(np.radians(60.0))
        gx = msh.geometry.x
        w = np.where(gx[:, 0] <= 1.0, gx[:, 0], 2.0 - gx[:, 0])
        sign = 1.0 if mirror else -1.0  # the mirror image of the sheared mesh
        gx[:, 0] = gx[:, 0] + sign * (gx[:, 1] - 0.5) * cot * w
    tdim = msh.topology.dim
    nc = msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts
    cells = np.arange(nc, dtype=np.int32)
    mid = mesh.compute_midpoints(msh, tdim, cells)
    left = (mid[:, 0] > 1.0) if mirror else (mid[:, 0] < 1.0)
    ct = mesh.meshtags(msh, tdim, cells, np.where(left, 1, 2).astype(np.int32))
    x_in = 2.0 if mirror else 0.0
    x_out = 0.0 if mirror else 2.0
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[0], x_in),
        2: lambda x: np.isclose(x[1], 1.0),
        3: lambda x: np.isclose(x[1], 0.0),
        4: lambda x: np.isclose(x[0], x_out),
    })  # fmt: skip
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        Poromechanics,
        PoroRegion,
        TractionBC,
    )

    poro = None
    pm = list(poro_models) if poro_models is not None else [None, None]
    if mech:
        poro = Poromechanics(
            [
                PoroRegion(2e9, 1e9, 0.8, 1e10, thermal_expansion=thermal_expansion, model=pm[0]),
                PoroRegion(
                    5e8, 3e8, 0.9, 5e9, thermal_expansion=1.5 * thermal_expansion, model=pm[1]
                ),
            ],
            [DisplacementBC(3, 1), DisplacementBC(4, 0)],
            [TractionBC(2, (0.0, -2e5))],
        )
    k1: Any = (2e-13, 1e-13)
    k2: Any = (5e-13, 3e-13)
    if rotated:
        sgn = -1.0 if mirror else 1.0  # mirrored tensors for the mirror image
        k1 = _rotated(sgn * 30.0, 2e-13, 2e-14)
        k2 = _rotated(sgn * -20.0, 5e-13, 1e-13)
    regions = [
        FVRegion(k1, 0.2, BrooksCorey(5e3, 2.0, 0.1, 0.05), tag=1),
        FVRegion(k2, 0.3, VanGenuchten(1e-4, 2.5, 0.05, 0.02), tag=2),
    ]
    props = properties or {
        "liquid": PhaseFluid(LinearisedDensity(1000.0, 2e9, 3e-4, 1e7, 293.15), Constant(1e-3)),
        "gas": PhaseFluid(IdealGasDensity(0.044), ArrheniusViscosity(2e-5, 293.15, 0.0)),
    }
    fv = TwoPhaseFV(
        msh,
        regions,
        props["liquid"],
        props["gas"],
        cell_tags=ct,
        facet_tags=ft,
        gravity=(0.0, -9.81),
        boundaries=[
            StateBoundary(1, 1.05e7, 0.3, x_l=x_boundary),
            StateBoundary(2, 9.9e6, 0.0, phases=("l",), x_l=x_boundary),
        ],
        mechanics=poro,
        flux_scheme=flux_scheme,  # type: ignore[arg-type]
        dissolution=dissolution,
        thermal=thermal,
    )
    return fv


def _rotated(angle_deg: float, k_major: float, k_minor: float) -> list[list[float]]:
    """2D tensor R diag(k_major, k_minor) Rᵀ."""
    a = np.radians(angle_deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (r @ np.diag([k_major, k_minor]) @ r.T).tolist()


def mp_b10(n: int = 6, mech: bool = False) -> dict[str, Any]:
    """Taylor test of the assembled residual: ‖R(u + εδ) − R(u) − ε J δ‖ = O(ε²), per block
    (flow blocks, and the momentum block with ``mech``: P2 displacement, Coussy π, porosity)."""

    fv = _small_case(n, mech=mech)
    rng = np.random.default_rng(5)
    fv.set_initial(
        lambda x: 1e7 + 2e5 * np.sin(2 * x[0]) * np.cos(3 * x[1]) - 1e4 * x[1],
        lambda x: 0.35 + 0.25 * np.sin(1.7 * x[0] + 0.5) * np.cos(2.3 * x[1]),
    )
    fv.dt.value = 1e5
    fv._boundary_state(1e5)
    fv._mechanics_state(1e5)
    n0 = fv.V0.dofmap.index_map.size_local
    sizes = [n0, n0]
    if mech:
        sizes.append(fv.Vu.dofmap.index_map.size_local * fv.Vu.dofmap.bs)
        fv.u.interpolate(lambda x: np.vstack([1e-5 * np.sin(x[0]) * x[1], -2e-5 * x[1] ** 2]))
        fv.u.x.scatter_forward()
    base = [f.x.array.copy() for f in fv.unknowns]

    def residual(delta: list[np.ndarray]) -> np.ndarray:
        for f, b0, d in zip(fv.unknowns, base, delta, strict=True):
            f.x.array[: d.size] = b0[: d.size] + d
            f.x.scatter_forward()
        fv.update_properties(clamp=False)
        b: Any = fv.assemble_residual()  # includes the MPFA flux terms
        out = b.getArray(readonly=True).copy()
        b.destroy()
        return out

    r0 = residual([np.zeros(m) for m in sizes])
    A = fv.assemble_jacobian(with_bcs=False)
    scales = [1e5, 0.05, 1e-5][: len(sizes)]
    dirs = [rng.uniform(-1, 1, m) * sc for m, sc in zip(sizes, scales, strict=True)]
    v = A.createVecRight()
    v.setArray(np.concatenate(dirs))
    jv = A.createVecLeft()
    A.mult(v, jv)
    jd = jv.getArray(readonly=True).copy()
    eps = [1e-2 / 2**i for i in range(6)]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    names = ["liquid", "gas", "momentum"][: len(sizes)]
    rem: dict[str, list[float]] = {k: [] for k in names}
    for e in eps:
        diff = residual([e * d for d in dirs]) - r0 - e * jd
        for i, k in enumerate(names):
            rem[k].append(float(np.linalg.norm(diff[offs[i] : offs[i + 1]])))
    orders = {
        k: [float(np.log2(r[i] / r[i + 1])) for i in range(len(r) - 1)] for k, r in rem.items()
    }
    out: dict[str, Any] = {"eps": eps, "remainder": rem, "orders": orders}
    out["criterion"] = "order ≥ 1.9 for every block"
    out["passed"] = bool(min(min(o) for o in orders.values()) >= 1.9)
    return out


# =============================================================================== MP-B11
def _b11_state(fv: Any, mirror: bool) -> None:
    def xm(x: np.ndarray) -> np.ndarray:
        return 2.0 - x[0] if mirror else x[0]

    fv.set_initial(
        lambda x: 1e7 + 2e5 * np.sin(2 * xm(x)) * np.cos(3 * x[1]) - 1e4 * x[1],
        lambda x: 0.35 + 0.25 * np.sin(1.7 * xm(x) + 0.5) * np.cos(2.3 * x[1]),
    )


def b11_dump(path: Path, mirror: bool = False, steps: int = 10, dt: float = 1e4) -> None:
    """Run the small case for a few steps and write the sorted cell values (rank 0)."""
    fv = _small_case(6, mirror=mirror)
    _b11_state(fv, mirror)
    for _ in range(steps):
        r = fv.step(dt)
        if not r.converged:
            raise RuntimeError(f"MP-B11 case did not converge: {r.reason}")
    cv = fv.cell_values()
    comm = fv.msh.comm
    x = np.concatenate(comm.allgather(cv["x"]))
    p = np.concatenate(comm.allgather(cv["p_l"]))
    s = np.concatenate(comm.allgather(cv["s_g"]))
    if mirror:
        x[:, 0] = 2.0 - x[:, 0]
    o = np.lexsort((np.round(x[:, 1], 9), np.round(x[:, 0], 9)))
    if comm.rank == 0:
        np.savez(path, x=x[o], p=p[o], s=s[o])


def mp_b11(workdir: Path) -> dict[str, Any]:
    """Mirror image (facet orientation reversed relative to the flow) and 1 vs 2 MPI ranks."""
    import shutil
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"b11_{k}.npz" for k in ("serial", "mirror", "mpi2")}
    b11_dump(files["serial"])
    b11_dump(files["mirror"], mirror=True)
    mpiexec = shutil.which("mpiexec")
    out: dict[str, Any] = {"criterion": "relative differences ≤ 1e-10"}
    ref = np.load(files["serial"])
    scale_p = float(np.max(np.abs(ref["p"])))

    def diff(other: Any) -> float:
        assert np.allclose(other["x"], ref["x"], atol=1e-12)
        return max(
            float(np.max(np.abs(other["p"] - ref["p"]))) / scale_p,
            float(np.max(np.abs(other["s"] - ref["s"]))),
        )

    out["mirror"] = diff(np.load(files["mirror"]))
    if mpiexec is None:
        out["mpi2"] = None
    else:
        module = "geosimux.verification.multiphase_benchmarks"
        cmd = [mpiexec, "-n", "2", sys.executable, "-m", module, "b11-dump", str(files["mpi2"])]
        subprocess.run(cmd, check=True, timeout=1800)
        out["mpi2"] = diff(np.load(files["mpi2"]))
    out["passed"] = bool(
        out["mirror"] <= 1e-10 and out["mpi2"] is not None and out["mpi2"] <= 1e-10
    )
    return out


# =============================================================================== MP-B12
def _restrict(fine: np.ndarray, n_fine: int) -> np.ndarray:
    """Average 2 × 2 blocks of an n × n cell field ordered by (y, x) rows."""
    a = fine.reshape(n_fine, n_fine)
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]).reshape(-1)


def mp_b12(ns: tuple[int, ...] = (8, 16, 32, 64), newton_limit: int = 25) -> dict[str, Any]:
    """Buoyant segregation in a closed box: gas (S_g = 0.6) below brine, counter-current flow.

    Compressible phases (no pressure null space), van Genuchten capillarity; Δt ∝ h; final time
    one gravity-segregation time φ μ_l H/(k Δρ g). Criteria: MP-B7 conservation;
    no Newton failure (iteration limit never reached); self-convergence of the final S_g over the
    meshes, order ≥ 0.5 (cell averages restricted to the coarser mesh)."""
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        FVRegion,
        NewtonSettings,
        PhaseFluid,
        TwoPhaseFV,
    )

    size, k, phi, mu_l, g = 1.0, 1e-12, 0.2, 1e-3, 9.81
    liquid = PhaseFluid(LinearisedDensity(1000.0, 2e9, 0.0, 1e7, 293.15), Constant(mu_l))
    gas = PhaseFluid(IdealGasDensity(0.044), Constant(2e-5))
    rho_g0 = 1e7 * 0.044 / (8.314462618 * 293.15)
    t_end = phi * mu_l * size / (k * (1000.0 - rho_g0) * g)
    finals, rows = [], []
    worst_balance, failures = 0.0, 0
    for n in ns:
        msh = mesh.create_rectangle(
            MPI.COMM_WORLD,
            [[0.0, 0.0], [size, size]],
            [n, n],
            mesh.CellType.quadrilateral,
            ghost_mode=mesh.GhostMode.shared_facet,
        )
        fv = TwoPhaseFV(
            msh,
            [FVRegion((k, k), phi, VanGenuchten(2e-4, 2.0, 0.1, 0.0))],
            liquid,
            gas,
            gravity=(0.0, -g),
            newton=NewtonSettings(max_iterations=newton_limit),
        )
        fv.set_initial(lambda x: 1e7 - 1000.0 * g * x[1], lambda x: np.where(x[1] < 0.5, 0.6, 0.0))
        bal = _Balance(fv)
        steps = 4 * n
        t0 = time.perf_counter()
        res = []
        for _ in range(steps):
            r = fv.step(t_end / steps)
            if not r.converged:
                failures += 1
                break
            res.append(r)
            bal(fv, r)
        cv = fv.cell_values()
        x = np.concatenate(msh.comm.allgather(cv["x"]))
        sg = np.concatenate(msh.comm.allgather(cv["s_g"]))
        o = np.lexsort((x[:, 0], x[:, 1]))
        finals.append(sg[o])
        rows.append(
            {
                "n": n,
                "steps": len(res),
                "max_newton": max((r.iterations for r in res), default=None),
                "seconds": time.perf_counter() - t0,
            }
        )
        worst_balance = max(worst_balance, bal.worst)
    if failures:
        return {
            "rows": rows,
            "newton_failures": failures,
            "newton_limit": newton_limit,
            "passed": False,
        }
    errs = []
    for i in range(len(ns) - 1):
        diff = finals[i] - _restrict(finals[i + 1], ns[i + 1])
        errs.append(float(np.sqrt(np.mean(diff**2))))
    order = float(np.log2(errs[-2] / errs[-1])) if len(errs) >= 2 else float("nan")
    out = {
        "t_end": t_end,
        "rows": rows,
        "self_differences_L2": errs,
        "order": order,
        "newton_failures": failures,
        "newton_limit": newton_limit,
        "MP-B7_worst": worst_balance,
        "criteria": "MP-B7 ≤ 1e-10; no Newton failure; self-convergence order ≥ 0.5",
    }
    out["passed"] = bool(worst_balance <= 1e-10 and failures == 0 and order >= 0.5)
    return out


# =============================================================================== MP-B5
def _poro_case(kind: str, n: int, gas: bool = False) -> tuple[Any, dict[str, Any]]:
    """DG0/P2 single-phase (or two-phase with gas absent) Terzaghi or Mandel set-up with the
    constants of B-08/B-09 (`fem_common.poroelastic_properties`), incompressible fluid and
    N = M, so that the storage is the linear Biot storage of the references."""
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TractionBC,
        TwoPhaseFV,
    )
    from geosimux.verification import analytical as an
    from geosimux.verification.fem_common import poroelastic_properties

    props = poroelastic_properties()
    mu = 1e-3
    k = props.mobility * mu
    region = [FVRegion((k, k), 0.2, BrooksCorey(1e4, 2.0))]
    poro = [PoroRegion(props.K, props.G, props.alpha, props.M)]
    gas_fluid = PhaseFluid(Constant(100.0), Constant(2e-5)) if gas else None
    liquid = PhaseFluid(Constant(1000.0), Constant(mu))
    info: dict[str, Any] = {"props": props}
    if kind == "terzaghi":
        height, width, load = 10.0, 0.5, 1e6
        msh = _column(n, height, width, 1)
        ft = _facet_tags(msh, {
            1: lambda x: np.isclose(x[1], height),
            2: lambda x: np.isclose(x[1], 0.0),
            3: lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], width),
        })  # fmt: skip
        mech = Poromechanics(poro, [DisplacementBC(3, 0), DisplacementBC(2, 1)],
                             [TractionBC(1, (0.0, -load))])  # fmt: skip
        fv = TwoPhaseFV(msh, region, liquid, gas_fluid, facet_tags=ft,
                        boundaries=[StateBoundary(1, 0.0, 0.0)], mechanics=mech)  # fmt: skip
        info |= {
            "H": height,
            "c_v": props.c_v,
            "p0": an.terzaghi_initial_pressure(
                load, props.alpha, props.M, props.constrained_modulus
            ),
        }
    else:
        from dolfinx import mesh
        from mpi4py import MPI

        a = 1.0
        msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [a, a]], [n, n],
                                    mesh.CellType.quadrilateral,
                                    ghost_mode=mesh.GhostMode.shared_facet)  # fmt: skip
        ft = _facet_tags(msh, {
            1: lambda x: np.isclose(x[0], 0.0),
            2: lambda x: np.isclose(x[1], 0.0),
            3: lambda x: np.isclose(x[1], a),
            4: lambda x: np.isclose(x[0], a),
        })  # fmt: skip
        plate = DisplacementBC(3, 1, 0.0)
        mech = Poromechanics(poro, [DisplacementBC(1, 0), DisplacementBC(2, 1), plate])
        fv = TwoPhaseFV(msh, region, liquid, gas_fluid, facet_tags=ft,
                        boundaries=[StateBoundary(4, 0.0, 0.0)], mechanics=mech)  # fmt: skip
        und = props.undrained
        info |= {
            "a": a,
            "plate": plate,
            "und": und,
            "c": an.mandel_consolidation_coefficient(
                props.mobility, props.G, und["B"], und["nu"], und["nu_u"]
            ),
            "p0": und["B"] * (1 + und["nu_u"]) * 1e6 / 3.0,
        }
    fv.set_initial(0.0, 0.0)
    return fv, info


def _terzaghi(n: int, spd: int) -> dict[str, Any]:
    import math

    from geosimux.verification import analytical as an
    from geosimux.verification.fem_common import _time_grid

    fv, info = _poro_case("terzaghi", n)
    H, c_v, p0 = info["H"], info["c_v"], info["p0"]
    marks_tv = (0.01, 0.05, 0.2, 0.5, 1.0)
    marks = [tv * H**2 / c_v for tv in marks_tv]
    errors: dict[str, float] = {}
    for t in _time_grid(1e-4 * H**2 / c_v, marks[-1], spd, marks)[1:]:
        r = fv.step(t - fv.t)
        if not r.converged:
            raise RuntimeError(f"MP-B5 Terzaghi step failed at t = {t:g}: {r.reason}")
        for tv, tm in zip(marks_tv, marks, strict=True):
            if math.isclose(t, tm, rel_tol=1e-12):
                y, p = _gather_sorted(fv, "p_l", 1)
                pe = an.terzaghi_pressure(H - y, t, p0, H, c_v)
                errors[str(tv)] = float(np.max(np.abs(p - pe)) / p0)
    return {"n": n, "steps_per_decade": spd, "errors_by_Tv": errors, "max": max(errors.values())}


def _undrained_overshoot(n: int, fractions: tuple[float, ...]) -> dict[str, Any]:
    out = {}
    for frac in fractions:
        fv, info = _poro_case("terzaghi", n)
        r = fv.step(frac * info["H"] ** 2 / info["c_v"])
        if not r.converged:
            raise RuntimeError(f"MP-B5 (c) step failed: {r.reason}")
        _, p = _gather_sorted(fv, "p_l", 1)
        out[f"{frac:g}"] = {
            "overshoot": float(max(np.max(p) - info["p0"], 0.0) / info["p0"]),
            "min_over_p0": float(np.min(p) / info["p0"]),
        }
    return out


def _mandel(n: int, spd: int) -> dict[str, Any]:
    import math

    from mpi4py import MPI

    from geosimux.verification import analytical as an
    from geosimux.verification.fem_common import _time_grid

    fv, info = _poro_case("mandel", n)
    a, c, p0, und, plate = info["a"], info["c"], info["p0"], info["und"], info["plate"]
    sigma0 = 1e6
    bc = next(b for d, _, b in fv._u_bcs if d is plate)
    idx, n_owned = bc.dof_indices()
    plate_dofs = idx[:n_owned]
    comm = fv.msh.comm
    marks_t = (0.01, 0.05, 0.1, 0.5, 1.0)
    marks = [tt * a**2 / c for tt in marks_t]
    errors: dict[str, float] = {}
    centre: list[tuple[float, float]] = []
    for t in _time_grid(1e-4 * a**2 / c, marks[-1], spd, marks)[1:]:
        dt = t - fv.t
        start = [f.x.array.copy() for f in fv.unknowns]
        states, reactions = [], []
        d1 = 1e-4  # second plate displacement [m]; the problem is affine in d
        for d in (0.0, d1):
            for f, s0 in zip(fv.unknowns, start, strict=True):
                f.x.array[:] = s0
                f.x.scatter_forward()
            plate.value = d
            r = fv.solve(dt)
            if not r.converged:
                raise RuntimeError(f"MP-B5 Mandel solve failed at t = {t:g}: {r.reason}")
            states.append([f.x.array.copy() for f in fv.unknowns])
            res = fv.mechanics_residual()
            reactions.append(comm.allreduce(float(np.sum(res[plate_dofs])), op=MPI.SUM))
        w = (-sigma0 * a - reactions[0]) / (reactions[1] - reactions[0])
        d = w * d1
        for f, w0, w1 in zip(fv.unknowns, states[0], states[1], strict=True):
            f.x.array[:] = w0 + w * (w1 - w0)
            f.x.scatter_forward()
        plate.value = d
        fv.update_properties()
        fv.accept(dt)
        x, p = _gather_sorted(fv, "p_l", 0)
        centre.append((t, float(p[0])))
        for tt, tm in zip(marks_t, marks, strict=True):
            if math.isclose(t, tm, rel_tol=1e-12):
                pe = an.mandel_pressure(x, t, sigma0 * a, a, und["B"], und["nu"], und["nu_u"], c)
                errors[str(tt)] = float(np.max(np.abs(p - pe)) / p0)
    hist = np.asarray(centre)
    return {
        "n": n,
        "steps_per_decade": spd,
        "errors_by_ct_over_a2": errors,
        "max": max(errors.values()),
        "centre_peak_over_p0": float(np.max(hist[:, 1]) / p0),
        "mandel_cryer_effect": bool(np.max(hist[:, 1]) > p0 * (1 + 1e-3)),
    }


def _gas_absent_vs_single(n: int = 40, steps: int = 30) -> dict[str, float]:
    runs = []
    for gas in (False, True):
        fv, info = _poro_case("terzaghi", n, gas=gas)
        dt = 1e-3 * info["H"] ** 2 / info["c_v"]
        for _ in range(steps):
            r = fv.step(dt)
            if not r.converged:
                raise RuntimeError(f"MP-B5 (a) step failed: {r.reason}")
        runs.append((fv.p.x.array.copy(), fv.u.x.array.copy(), fv.s.x.array.copy()))
    return {
        "max_dp_Pa": float(np.max(np.abs(runs[0][0] - runs[1][0]))),
        "max_du_m": float(np.max(np.abs(runs[0][1] - runs[1][1]))),
        "max_Sg": float(np.max(np.abs(runs[1][2]))),
    }


def mp_b5(quick: bool = False) -> dict[str, Any]:
    """Single-phase limit with P2 mechanics: (a) N = 2 with gas absent = N = 1;
    (b) Terzaghi and Mandel; (c) first-step overshoot down to Δt = 1e-6 H²/c_v."""
    a = _gas_absent_vs_single()
    terz = _terzaghi(50, 50) if quick else _terzaghi(200, 2000)
    mand = _mandel(8, 20) if quick else _mandel(32, 200)
    over = _undrained_overshoot(50 if quick else 200, (1e-2, 1e-4, 1e-6))
    out: dict[str, Any] = {
        "a_gas_absent": a,
        "b_terzaghi": terz,
        "b_mandel": mand,
        "c_first_step": over,
        "criteria": "(a) ≤ 10 × Newton tolerances (1e-5 Pa, 1e-11 m, S_g 1e-9); "
        "(b) Terzaghi ≤ 1e-3, Mandel ≤ 1e-2; (c) overshoot ≤ 1e-3",
    }
    out["passed"] = bool(
        a["max_dp_Pa"] <= 1e-5
        and a["max_du_m"] <= 1e-11
        and a["max_Sg"] <= 1e-9
        and terz["max"] <= 1e-3
        and mand["max"] <= 1e-2
        and max(v["overshoot"] for v in over.values()) <= 1e-3
    )
    return out


# =============================================================================== MP-B9
def _b9_run(
    n: int,
    steps_per_n: int = 1,
    rigid: bool = False,
    overrides: dict[str, float] | None = None,
    effective_pressure: Literal["coussy", "bishop"] = "coussy",
) -> dict[str, float]:
    """One mesh of the manufactured two-phase poroelastic solution.

    ``overrides`` replaces the coupling constants ``b``, ``N``, ``U0`` (diagnostic variants)."""
    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        TwoPhaseFV,
    )

    T, P0, P1, U0 = 10.0, 1e7, 1e5, 1e-4
    k, phi0, b, N, K, G = 1e-13, 0.2, 0.8, 5e9, 1e9, 6e8
    ov = overrides or {}
    b, N, U0 = ov.get("b", b), ov.get("N", N), ov.get("U0", U0)
    bishop = effective_pressure == "bishop"
    rho = {"l": 1000.0, "g": 100.0}  # brine slightly compressible (K_f), gas constant
    K_f = 2e9
    mu = {"l": 1e-3, "g": 2e-5}
    pe, lam, s_lr = 2e4, 2.0, 0.1
    law = BrooksCorey(pe, lam, s_lr, 0.0)
    pi_ = ufl.pi

    def fields(x: Any, t: Any) -> tuple[Any, Any, Any]:
        cc = ufl.cos(pi_ * x[0]) * ufl.cos(pi_ * x[1])
        p = P0 + P1 * cc * (1.0 + 0.5 * t / T)
        sg = 0.4 + 0.15 * cc * ufl.exp(-t / T)
        u = U0 * (t / T) * ufl.as_vector(
            [ufl.sin(pi_ * x[0]) * ufl.sin(pi_ * x[1]),
             ufl.sin(pi_ * x[0]) * ufl.sin(2 * pi_ * x[1])])  # fmt: skip
        return p, sg, u

    def laws_ufl(sg: Any) -> dict[str, Any]:
        se = (1.0 - sg - s_lr) / (1.0 - s_lr)
        return {
            "pc": pe * se ** (-1.0 / lam),
            "krl": se ** ((2.0 + 3.0 * lam) / lam),
            "krg": (1.0 - se) ** 2 * (1.0 - se ** ((2.0 + lam) / lam)),
            "U": pe * (1.0 - s_lr) * (1.0 - se ** (1.0 - 1.0 / lam)) / (1.0 - 1.0 / lam),
        }

    def pressure_pi(x: Any, t: Any) -> Any:
        p, sg, _ = fields(x, t)
        lw = laws_ufl(sg)
        return p + sg * lw["pc"] - (0.0 if bishop else lw["U"])

    def porosity(x: Any, t: Any) -> Any:
        if rigid:
            return phi0
        _, _, u = fields(x, t)
        return phi0 + b * ufl.div(u) + (pressure_pi(x, t) - pressure_pi(x, 0.0)) / N

    def mass_source(phase: str) -> Any:
        def f(x: Any, t: Any) -> Any:
            p, sg, _ = fields(x, t)
            lw = laws_ufl(sg)
            sat = sg if phase == "g" else 1.0 - sg
            pa = p + lw["pc"] if phase == "g" else p
            kr = lw["krg"] if phase == "g" else lw["krl"]
            dens = rho[phase] * (1.0 + (p - P0) / K_f) if phase == "l" else rho[phase]
            m = porosity(x, t) * dens * sat
            flux = -dens * k * kr / mu[phase] * ufl.grad(pa)
            return ufl.diff(m, t) + ufl.div(flux)

        return f

    def body_force(x: Any, t: Any) -> Any:
        _, _, u = fields(x, t)
        eps = ufl.sym(ufl.grad(u))
        sig = 2 * G * eps + (K - 2 * G / 3) * ufl.tr(eps) * ufl.Identity(2)
        sig = sig - b * (pressure_pi(x, t) - pressure_pi(x, 0.0)) * ufl.Identity(2)
        return -ufl.div(sig)

    msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [1.0, 1.0]], [n, n],
                                mesh.CellType.quadrilateral,
                                ghost_mode=mesh.GhostMode.shared_facet)  # fmt: skip
    ft = _facet_tags(msh, {1: lambda x: np.full(x.shape[1], True)})
    mech = None if rigid else Poromechanics([PoroRegion(K, G, b, N)],
                                            [DisplacementBC(1, 0), DisplacementBC(1, 1)],
                                            effective_pressure=effective_pressure)  # fmt: skip
    fv = TwoPhaseFV(
        msh,
        [FVRegion((k, k), phi0, law)],
        PhaseFluid(LinearisedDensity(rho["l"], K_f, 0.0, P0, 293.15), Constant(mu["l"])),
        PhaseFluid(Constant(rho["g"]), Constant(mu["g"])),
        facet_tags=ft,
        mechanics=mech,
        mass_sources={"l": mass_source("l"), "g": mass_source("g")},
        body_force=None if rigid else body_force,
        quadrature_degree=4,
    )
    xx = ufl.SpatialCoordinate(msh)
    pts = fv.V0.element.interpolation_points
    fv.set_initial(lambda x: P0 + P1 * np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]),
                   lambda x: 0.4 + 0.15 * np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]))  # fmt: skip
    steps = n * steps_per_n
    for _ in range(steps):
        r = fv.step(T / steps)
        if not r.converged:
            raise RuntimeError(f"MP-B9 n = {n} failed: {r.reason}")
    comm = msh.comm
    n0 = fv.V0.dofmap.index_map.size_local
    vol = fv._cell_volume[:n0]
    pe_t, se_t, ue_t = fields(xx, T)
    pex = fem.Function(fv.V0)
    pex.interpolate(fem.Expression(pe_t, pts))
    sex = fem.Function(fv.V0)
    sex.interpolate(fem.Expression(se_t, pts))

    def l2(a: np.ndarray) -> float:
        return float(np.sqrt(comm.allreduce(float(np.sum(vol * a**2)), op=MPI.SUM)))

    e_p = l2(fv.p.x.array[:n0] - pex.x.array[:n0]) / P1
    e_s = l2(fv.s.x.array[:n0] - sex.x.array[:n0])
    dxh = ufl.Measure("dx", msh, metadata={"quadrature_degree": 8})
    if rigid:
        e_u = 0.0
    else:
        err_u = fem.assemble_scalar(fem.form(ufl.inner(fv.u - ue_t, fv.u - ue_t) * dxh))
        nrm_u = fem.assemble_scalar(fem.form(ufl.inner(ue_t, ue_t) * dxh))
        e_u = float(np.sqrt(comm.allreduce(err_u, op=MPI.SUM) / comm.allreduce(nrm_u, op=MPI.SUM)))
    return {"n": n, "e_p": e_p, "e_s": e_s, "e_u": e_u}


def mp_b9(ns: tuple[int, ...] = (8, 16, 32, 64)) -> dict[str, Any]:
    """Manufactured two-phase hydro-mechanical solution: fitted orders ≥ 0.9 for
    p_l and S_g (discrete L2 at the cell centres) and ≥ 1.0 for u (L2), Δt ∝ h."""
    rows = [_b9_run(n) for n in ns]
    h = [1.0 / r["n"] for r in rows]
    orders = {k: _fit_order(h, [r[k] for r in rows]) for k in ("e_p", "e_s", "e_u")}
    out: dict[str, Any] = {
        "rows": rows,
        "orders": orders,
        "criteria": "orders ≥ 0.9 (p_l, S_g), ≥ 1.0 (u)",
    }
    out["passed"] = bool(orders["e_p"] >= 0.9 and orders["e_s"] >= 0.9 and orders["e_u"] >= 1.0)
    return out


def run_all(quick: bool = False, only: list[str] | None = None) -> dict[str, Any]:
    """All Stage B benchmarks (or those named in ``only``); ``quick`` is a coarse smoke run whose
    verdicts are not the recorded ones."""
    from geosimux.verification.tpfa_consistency import mp_b6

    ns = (25, 50, 100) if quick else (100, 200, 400, 800)
    runs: dict[str, Callable[[], dict[str, Any]]] = {
        "MP-B1": lambda: mp_b1(ns),
        "MP-B2": lambda: mp_b2(ns),
        "MP-B3": lambda: mp_b3(50 if quick else 100),
        "MP-B4": lambda: mp_b4(50 if quick else 100),
        "MP-B5": lambda: mp_b5(quick),
        "MP-B6": lambda: mp_b6(quick),
        "MP-B8": lambda: mp_b8(20 if quick else 50),
        "MP-B9": lambda: mp_b9((8, 16, 32) if quick else (8, 16, 32, 64)),
        "MP-B10": lambda: mp_b10(),
        "MP-B10-mech": lambda: mp_b10(mech=True),
        "MP-B11": lambda: mp_b11(Path("build") / "multiphase"),
        "MP-B12": lambda: mp_b12((8, 16, 32) if quick else (8, 16, 32, 64)),
    }
    names = only if only else list(runs)
    unknown = [n for n in names if n not in runs]
    if unknown:
        raise ValueError(f"unknown benchmarks {unknown}; available {list(runs)}")
    return {n: runs[n]() for n in names}


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "b11-dump":
        b11_dump(Path(argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated names, e.g. MP-B5,MP-B9")
    args = ap.parse_args(argv)
    only = [n.strip() for n in args.only.split(",") if n.strip()] or None
    res = run_all(args.quick, only)
    text = json.dumps(res, indent=1, ensure_ascii=False)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        name = "MP-B.json" if not only else "MP-B_" + "_".join(only) + ".json"
        (args.out / name).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if all(v.get("passed", True) for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
