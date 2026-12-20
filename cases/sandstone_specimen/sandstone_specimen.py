"""Sandstone specimen set: CO2-brine coreflood through intact and split sandstone under creep.

Bleursville sandstone, CO2-brine coreflood at 75 C, 10 MPa pore pressure and 100 MPa initial
effective confinement; matched intact (I) and axially split (F) 3D specimens; memoryless law M0
(Norton, n shared with M1, rate constant from C-REF) against the history-dependent law M1 (L2 of the
creep-test fits at 75 C); prior histories HA, HB (and the reference path R0), then the common
continuation C. Production classes of Geosimux are used unchanged (TwoPhaseFV with
compositional and thermal mode, constitutive bridge, Heaviside-enriched mechanical fracture).

Geometry: half cylinder y >= 0 (mirror y = 0), radius 12.5 mm, length 52 mm, split x = 0 over
the full length (a fracture with no tips). Mapped hexahedral blocks (square core and two ring
blocks per quarter); the split plane and the mirror plane are mesh planes.

Run inside the Docker image from the repository root, e.g.

    mpirun -n 4 python3 cases/sandstone_specimen/sandstone_specimen.py run frac=F law=M1 hist=HB
    python3 cases/sandstone_specimen/sandstone_specimen.py mesh                       (verification V1)

Options of ``run``: frac=I|F, law=M0|M1, hist=HA|HB|R0, mesh=base|h|hl|hz|lo|coarse, dt=base|fine,
inject=1|0 (CO2 in the continuation), stop=<s> (stop and checkpoint at this time),
reuse=0|1 (factorisation reuse), linear=lu|cudss (GPU linear solver),
chem=<A> (chemical creep-rate factor at X_l = X_ref; empty: none),
chem_e=<J/mol> (activation energy of the chemical factor; 0: none),
out=<dir> (default results/sandstone_specimen/), id=<run id> (default from the options).
Every run checkpoints (atomically) every CK_WALL seconds of rank-0 wall time, at t_C0 and at the end,
and resumes from its own checkpoint when started again with the same options and ranks.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# ----------------------------------------------------------------- frozen inputs
R, L = 0.0125, 0.052  # m
T0 = 348.15  # K (75 C)
P0 = 10.0e6  # Pa, initial and outlet pore pressure
PEFF = 100.0e6  # Pa, initial effective confinement P_c - p
POROSITY, PERM = 0.227, 1.0e-14  # -, m2 (permeability: assumed)
YOUNG, NU = 10.0e9, 0.2  # Pa, - (as in the creep-test fits)
SIGMA_REF = 100.0e6
L2 = {"a": 0.0004988072356551258, "n": 14.137028066455143,
      "gamma_star": 0.004027213464818456, "beta": 0.8286276770042681}  # fmt: skip
A0_M0 = 3.999941045523387e-05  # C-REF (material point on R0, t_ref = 48 h)
SIGMA_C = 1.0e6  # compaction factor p/(p + sigma_c), as in the cylinder cases
# block T: isothermal 150 C. L2 of the creep-test fits at 150 C
# ("parameters", sha256 cb3ef760...); the M0
# rate constant from C-REF at 150 C (``sandstone_specimen.py cref tc=150``, record CREF_T150_FILE)
T150 = 423.15  # K
L2_T150 = {"a": 7.276808478092026e-05, "n": 9.865147430505406,
           "gamma_star": 0.003542547322796658, "beta": 3.0}  # fmt: skip
CREF_T150_FILE = Path(__file__).resolve().parent / "inputs" / "SST-CREF-T150.json"
# isothermal 20 C check run of the cooling block, L2 of the creep-test fits at 20 C
# ("parameters", sha256 8aa651d1...;
# equal to results/creep_test_comparisons/fitB/20_L2.json); M1 only (no C-REF at 20 C)
T20 = 293.15  # K
L2_T20 = {"a": 0.00043630708213519023, "n": 23.05122319172137,
          "gamma_star": 0.004173150513677137, "beta": 0.6604660411308848}  # fmt: skip
EQ_HIGH_T = False  # True in block T: Spycher & Pruess (2010) CO2-brine equilibrium
# sandstone blocks T and Q at 100 C: after the
# history the platens and the jacket are heated from T0 at HEAT_RATE to the target; CO2 injection
# starts INJ_SETTLE after the platens reach it; the continuation after injection lasts 24 h as in
# the reference. The creep rate carries exp(-Q/R (1/T - 1/T0)); Q_ACT is frozen and
# a heated run refuses to start while its value is None. q0=1 (block Q): Q = 0.
# Cooling: a target below T0 (heat=20) ramps down at the same rate; it takes qact=cold,
# the 20-75 C value, and only that.
HEAT_RATE = 10.0 / 3600.0  # K/s, 10 K/h (as salt and claystone)
INJ_SETTLE = 600.0  # s after the platens reach the target (conduction time R^2/kappa about 2 min) [S]
# frozen (from the creep-test fits at q = 65 MPa):
# main 0 (the 75-150 C value is -1,383 J/mol: no resolved thermal creep); sens = cold =
# the 20-75 C value, 61,313 J/mol
Q_ACT: dict[str, float | None] = {"main": 0.0, "sens": 61312.76321974482, "cold": 61312.76321974482}  # J/mol (75-150 C and
# 20-75 C fits;: cold = the 20-75 C value for the cooling runs, the same number as sens)
HEAT: dict[str, Any] = {"on": False, "t_hot": None, "q_act": 0.0}  # set by set_heat()
ALPHA_LIN = 1.0e-5  # 1/K linear thermal expansion of the skeleton [S]
BIOT_MOD = 1.0e18  # Pa: incompressible grains (b = 1, Terzaghi driver as in the calibration)
M_S = 1.0  # mol/kg NaCl
D_CO2 = 2.0e-9  # m2/s CO2 diffusivity in brine [S]
BC_MATRIX = (2.0e4, 2.0, 0.2, 0.0)  # Brooks-Corey p_e, lambda, S_lr, S_gr [A]
S_GT_MAX = 0.3  # Land trapping [A]
# split: hyperbolic closure a_m = a_res + (a_z - a_res)/(1 + s/s_half) linearised at s = PEFF
A_RES, A_ZERO, S_HALF = 5.0e-6, 100.0e-6, 5.0e6
A_M0 = A_RES + (A_ZERO - A_RES) / (1.0 + PEFF / S_HALF)  # post-confinement aperture (9.52 um)
K_N = (S_HALF + PEFF) ** 2 / ((A_ZERO - A_RES) * S_HALF)  # tangent normal stiffness (Pa/m)
H_RATIO = 0.25  # a_h / a_m
BC_FRACTURE = (2.5e4, 2.0, 0.05, 0.0)  # p_e = 2 gamma / a_h with gamma 0.03 N/m [S]
FRICTION = 0.6
Q_INJ = 0.05e-6 / 60.0  # m3/s of CO2 at test conditions (0.05 cm3/min)
RAMP_RATE = 1.0e6 / 60.0  # Pa/s (1 MPa/min)
HOUR = 3600.0
MESH = {"coarse": (2, 2, 6), "base": (6, 6, 30), "h": (9, 9, 45)}  # (n core, n ring, n z)
# locally refined split mesh: base counts, z 1.5 x, and in the direction normal to the split
# HL_NX cells whose widths grow linearly from 1/1.5 of the base width (1/6 of the core) at the
# split towards the core edge; the matching ring block uses the same grading
MESH["hl"] = (6, 6, 45)
# intermediate coarser level for the three-mesh studies (ratio 1.5 below base)
MESH["lo"] = (4, 4, 20)
# intact refinement level below 10,000 cells: base cross-section, z 1.5 x
MESH["hz"] = (6, 6, 45)
HL_NX = 8
HL_H0 = 1.0 / (6 * 1.5)


def split_grading(nx: int = HL_NX, h0: float = HL_H0):  # noqa: ANN201
    """Map of the uniform block parameter p in [0, 1] to the graded coordinate in [0, 1]: nx
    cells with widths h0 + i d (i = 0 ... nx - 1) summing to 1; exact at the nodes p = k/nx."""
    d = 2.0 * (1.0 - nx * h0) / (nx * (nx - 1))

    def g(p: np.ndarray) -> np.ndarray:
        k = p * nx
        return k * h0 + 0.5 * d * k * (k - 1.0)

    return g
TOL = {"base": {"dgamma": 1.0e-4, "ds": 0.05, "dp": 0.2e6, "dt_max": 600.0, "dt_event": 60.0},
       "fine": {"dgamma": 5.0e-5, "ds": 0.025, "dp": 0.1e6, "dt_max": 300.0, "dt_event": 30.0}}
CK_WALL = 1200.0
OUT = Path("results/sandstone_specimen/")


# ------------------------------------------------------------------------------ schedules
def schedule(hist: str, q_c: float | None = None) -> tuple[list[tuple[float, float]], float | None]:
    """Knots (t [s], q [Pa]) of the differential stress, and t_C0 (None for R0)."""
    r = 1.0 / RAMP_RATE  # s per Pa
    if hist == "R0":
        return [(0.0, 0.0), (1.0e-3, 65e6), (48 * HOUR, 65e6)], None
    k = [(0.0, 0.0)]
    stages = [(65e6, 48 * HOUR)] if hist == "HA" else [(55e6, 16 * HOUR), (60e6, 16 * HOUR),
                                                        (65e6, 16 * HOUR)]  # fmt: skip
    for q, hold in stages:
        t, q_prev = k[-1]
        k.append((t + (q - q_prev) * r, q))
        k.append((k[-1][0] + hold, q))
    t_c0 = k[-1][0]
    if q_c is None or q_c == 65e6:
        k.append((t_c0 + 24 * HOUR, 65e6))
    else:  # block S: continuation stress ramped at 1 MPa/min at t_C0
        k.append((t_c0 + abs(q_c - 65e6) * r, q_c))
        k.append((t_c0 + 24 * HOUR, q_c))
    return k, t_c0


def q_of(knots: list[tuple[float, float]]):
    kt = np.array([a for a, _ in knots])
    kq = np.array([b for _, b in knots])
    return lambda t: float(np.interp(t, kt, kq))


# ------------------------------------------------------------------------------------ mesh
def block_points(n: int, nr: int, nz: int, graded: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Points and hexahedra of the half cylinder y >= 0: on each side of x = 0 a square core
    and two ring blocks (as the quarter cylinder of the cylinder cases). ``graded``: HL_NX cells normal
    to the split, refined towards it (:func:`split_grading`)."""
    from geosimux.geometry.structured import HexBlock, _block_cells, _merge_nodes

    cc = 0.55 * R
    gx = split_grading() if graded else (lambda p: p)
    nx = HL_NX if graded else n
    blocks = []
    for sx in (1.0, -1.0):
        def core(p: np.ndarray, sx: float = sx) -> np.ndarray:
            return np.column_stack([sx * cc * gx(p[:, 0]), cc * p[:, 1], L * p[:, 2]])

        blocks.append(HexBlock(core, (nx, n, nz)))
        for major in (0, 1):
            def ring(p: np.ndarray, sx: float = sx, major: int = major) -> np.ndarray:
                w, s = p[:, 0][:, None], p[:, 1]
                ang = 0.25 * np.pi * s
                if major == 0:
                    inner = np.column_stack([np.full_like(s, cc), cc * s])
                    outer = R * np.column_stack([np.cos(ang), np.sin(ang)])
                else:
                    inner = np.column_stack([cc * gx(s), np.full_like(s, cc)])
                    ang = 0.25 * np.pi * gx(s)  # graded towards the split on the outer arc too
                    outer = R * np.column_stack([np.sin(ang), np.cos(ang)])
                xy = (1.0 - w) * inner + w * outer
                return np.column_stack([sx * xy[:, 0], xy[:, 1], L * p[:, 2]])

            blocks.append(HexBlock(ring, (nr, n if major == 0 else nx, nz)))
    xs, cs, off = [], [], 0
    for b in blocks:
        x, c = _block_cells(b, "hexahedron")
        xs.append(x)
        cs.append(c + off)
        off += len(x)
    pts, idx = _merge_nodes(np.concatenate(xs))
    pts[np.abs(pts[:, 0]) < 1e-14 * R, 0] = 0.0  # exact split plane
    return pts, idx[np.concatenate(cs)].astype(np.int64)


def half_cylinder(comm: Any, n: int, nr: int, nz: int, graded: bool = False) -> Any:
    """DOLFINx mesh of :func:`block_points`, distributed with vertex ghosts (fault flow)."""
    import basix.ufl
    import ufl
    from dolfinx import default_real_type, mesh

    from geosimux.coupling.flow_models.mpfa import vertex_ghost_partitioner

    # every rank holds a contiguous block of cells and points (global numbering by rank order);
    # no rank may start empty, because the vertex-ghost partitioner gathers (n, 8) cell blocks
    pts_all, cells_all = block_points(n, nr, nz, graded)
    r, size = comm.rank, comm.size
    cb = np.linspace(0, len(cells_all), size + 1).astype(np.int64)
    pb = np.linspace(0, len(pts_all), size + 1).astype(np.int64)
    pts, cells = pts_all[pb[r]:pb[r + 1]], cells_all[cb[r]:cb[r + 1]]
    el = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,),
                                    dtype=default_real_type))  # fmt: skip
    return mesh.create_mesh(comm, cells, el, pts.astype(default_real_type),
                            vertex_ghost_partitioner())  # fmt: skip


def facet_tags(msh: Any) -> Any:
    from geosimux.verification.fault_benchmarks import _facet_tags

    tol = 1e-9
    return _facet_tags(msh, {
        1: lambda x: np.isclose(x[2], 0.0, atol=tol),
        2: lambda x: np.isclose(x[2], L, atol=tol),
        3: lambda x: np.isclose(x[1], 0.0, atol=tol),
        4: lambda x: np.isclose(np.hypot(x[0], x[1]), R, atol=1e-7 * R),
    })  # fmt: skip


# ------------------------------------------------------------------------------ materials
def make_law(law: str) -> Any:
    from geosimux.constitutive.hardening import MultiplicativeHardening
    from geosimux.constitutive.norton import NortonPerzyna
    from geosimux.constitutive.parameters import (
        CreepParameters,
        MultiplicativeHardeningParameters,
        PoroCouplingParameters,
        ThermoElasticParameters,
        VolumetricCouplingParameters,
    )

    k, g = YOUNG / (3 * (1 - 2 * NU)), YOUNG / (2 * (1 + NU))
    el = ThermoElasticParameters(k, g, thermal_expansion=3.0 * ALPHA_LIN, t_ref=T0)
    vol = VolumetricCouplingParameters("compaction", beta_c0=L2["beta"], sigma_c=SIGMA_C)
    po = PoroCouplingParameters(alpha=1.0, alpha_in=1.0)
    qa = float(HEAT["q_act"])  # 0 except in heated block T runs
    if law == "M0":
        cr = CreepParameters(rate_factor=A0_M0, stress_exponent=L2["n"], sigma_ref=SIGMA_REF,
                             activation_energy=qa)
        return NortonPerzyna(el, cr, volumetric=vol, poro=po)
    cr = CreepParameters(rate_factor=L2["a"], stress_exponent=L2["n"], sigma_ref=SIGMA_REF,
                         activation_energy=qa)
    iso = MultiplicativeHardeningParameters(1.0, L2["gamma_star"], None, form="exponential")
    return MultiplicativeHardening(el, cr, isotropic=iso, volumetric=vol, poro=po)


def co2_models() -> dict[str, Any]:
    from geosimux.fluids.catalogue import VapourEnthalpy, gas_phase, liquid_water
    from geosimux.fluids.equilibrium import SpycherPruessCO2, VantHoffDissolutionEnthalpy
    from geosimux.verification.compositional_benchmarks import _co2_models

    if not EQ_HIGH_T:
        m = _co2_models(M_S, diffusivity=D_CO2)
        eq = SpycherPruessCO2(M_S)
    else:  # block T: the same models with the 2010 equilibrium
        from geosimux.coupling.flow_models.compositional_fv import Dissolution, PhaseFluid
        from geosimux.fluids.brine import BrineDensity, BrineViscosity
        from geosimux.fluids.equilibrium import SpycherPruess2010CO2
        from geosimux.fluids.mixture import EquilibriumGasProperty, GasMixture

        eq = SpycherPruess2010CO2(M_S)
        xl, yw = eq.properties()
        mix = GasMixture("CO2")
        m = {"liquid": PhaseFluid(BrineDensity(M_S), BrineViscosity(M_S)),
             "gas": PhaseFluid(EquilibriumGasProperty(mix, yw, "density"),
                               EquilibriumGasProperty(mix, yw, "viscosity")),
             "dis": Dissolution(xl, yw, diffusivity=D_CO2), "xl": xl, "yw": yw}  # fmt: skip
    m["h_water"] = liquid_water().enthalpy
    m["h_gas"] = gas_phase("CO2").enthalpy
    m["h_vapour"] = VapourEnthalpy()
    m["h_dis"] = VantHoffDissolutionEnthalpy(eq)
    return m


def set_block_t(tc: str) -> None:
    """Block T (tc=150): temperature, L2 set, C-REF rate constant and equilibrium model, set
    before anything is built. Empty tc: the 75 C reference, unchanged."""
    global T0, L2, A0_M0, EQ_HIGH_T
    if not tc:
        return
    if float(tc) == 20.0:  # check run, the 2005 equilibrium (valid 12-100 C)
        T0, L2, EQ_HIGH_T = T20, dict(L2_T20), False
        A0_M0 = float("nan")  # no C-REF at 20 C: an M0 run refuses to start
        return
    if float(tc) != 150.0:
        raise SystemExit(f"tc={tc}: only 150 (block T) and 20 (check run) are defined")
    T0, L2, EQ_HIGH_T = T150, dict(L2_T150), True
    if CREF_T150_FILE.exists():
        A0_M0 = float(json.loads(CREF_T150_FILE.read_text())["A0"])
    else:
        A0_M0 = float("nan")  # set by ``cref tc=150``; an M0 run refuses to start without it


def set_heat(o: dict[str, str]) -> None:
    """Heated sandstone blocks T and Q: target temperature, activation energy and
    the 2010 CO2-brine equilibrium (the 2005 form ends exactly at 100 C). Empty heat: unchanged."""
    global EQ_HIGH_T
    if not o.get("heat"):
        return
    if o["tc"]:
        raise SystemExit("heat= and tc= exclude each other")
    if o["qact"] not in Q_ACT:
        raise SystemExit(f"qact={o['qact']}: one of {sorted(Q_ACT)}")
    cool = float(o["heat"]) + 273.15 < T0
    if o["q0"] != "1" and cool != (o["qact"] == "cold"):
        raise SystemExit("qact=cold goes with a target below T0 and only there")
    qa = 0.0 if o["q0"] == "1" else Q_ACT[o["qact"]]
    if qa is None:
        raise SystemExit(f"Q_ACT[{o['qact']!r}] is not frozen yet: no heated block T run")
    HEAT.update(on=True, t_hot=float(o["heat"]) + 273.15, q_act=float(qa))
    # below 99 C (the 2010 blend window starts at 372.15 K) keep the reference 2005
    # equilibrium (valid 12-100 C), so heated/cooled runs differ from the reference only in T
    EQ_HIGH_T = HEAT["t_hot"] >= 372.15


def cref_point(t_ref: float = 48 * HOUR, npts: int = 4001) -> dict[str, Any]:
    """C-REF on the material point: the M0 rate constant
    A0 such that the axial creep strain of M0 equals that of M1 at t_ref on R0 (stress control:
    lateral effective stress PEFF, axial PEFF + q(t), temperature T0). M0 is linear in A0 at
    constant stress, so one evaluation at A0 = 1 gives it; the check is recomputed with A0."""
    global A0_M0
    from geosimux.driver.material_point import MaterialPointDriver
    from geosimux.loading.waveforms import Constant, PiecewiseLinear
    from geosimux.verification.plasticity_benchmarks import _run

    knots, _ = schedule("R0")
    kt = tuple(a for a, _ in knots)

    def run(law: str) -> float:
        comps = ("xx", "yy", "zz", "yz", "xz", "xy")
        ch = {f"stress.{c}": Constant(0.0) for c in comps}
        ch["stress.xx"] = Constant(-PEFF)
        ch["stress.yy"] = Constant(-PEFF)
        ch["stress.zz"] = PiecewiseLinear(kt, tuple(-PEFF - b for _, b in knots))
        drv = MaterialPointDriver(make_law(law), dict.fromkeys(comps, "stress"), ch,
                                  reference_temperature=T0)  # fmt: skip
        times = np.unique(np.concatenate([[0.0, kt[1]], kt[1] + (t_ref - kt[1]) * np.linspace(0.0, 1.0, npts) ** 2]))
        res = _run(drv, times)
        return float(-np.asarray(res.array("eps_cr"))[-1][2, 2])

    keep = A0_M0
    e1 = run("M1")
    # trial rate constant from the closed form at constant q (gamma* ln(1 + c t/gamma*) / (s^n t));
    # A0 = 1 makes the 150 C point fail (job 197); M0 is linear in A0, so the trial is rescaled
    sn = (knots[1][1] / SIGMA_REF) ** L2["n"]
    c = L2["a"] * sn
    trial = L2["gamma_star"] * np.log1p(c * t_ref / L2["gamma_star"]) / (sn * t_ref)
    A0_M0 = trial
    e0_trial = run("M0")
    a0 = trial * e1 / e0_trial
    A0_M0 = a0
    e0 = run("M0")
    A0_M0 = keep
    return {"t_ref_s": t_ref, "npts": npts, "T_K": T0, "L2": L2, "eps_cr_zz_M1": e1, "A0_trial": trial,
            "eps_cr_zz_M0_trial": e0_trial, "A0": a0, "eps_cr_zz_M0": e0,
            "rel_diff": abs(e0 - e1) / abs(e1)}  # fmt: skip


# ---------------------------------------------------------------------------------- build
def build(o: dict[str, str]) -> tuple[Any, dict[str, Any]]:
    from dolfinx import fem, mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        ComponentFluxBoundary,
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        Thermal,
        ThermalRegion,
        TractionBC,
        Trapping,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary, FaultThermal
    from geosimux.coupling.flow_models.fault_mechanics import FaultMechanics
    from geosimux.fractures.geometry import InterfaceSpec
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.multiphase.saturation import BrooksCorey

    comm = MPI.COMM_WORLD
    n, nr, nz = MESH[o["mesh"]]
    msh = half_cylinder(comm, n, nr, nz, graded=o["mesh"] == "hl")
    ft = facet_tags(msh)
    knots, t_c0 = schedule(o["hist"], float(o["qc"]) * 1e6 if o["qc"] else None)
    q = q_of(knots)
    m = co2_models()
    rho_g = float(m["gas"].density.evaluate(np.array([P0]), np.array([T0])).value[0])
    flux_full = Q_INJ * rho_g / (np.pi * R * R)  # kg/(m2 s) over the inlet face
    h_inj = float(m["h_gas"].evaluate(np.array([P0]), np.array([T0])).value[0])
    inject = o["inject"] == "1" and t_c0 is not None
    t_inj, heatf = t_c0, None
    if HEAT["on"]:  # heat first, then inject; the continuation keeps its 24 h
        if t_c0 is None or o["qc"]:
            raise SystemExit("heat= needs a history HA/HB and the reference continuation stress")
        t_hot = float(HEAT["t_hot"])
        t_heated = t_c0 + abs(t_hot - T0) / HEAT_RATE  # heating or cooling
        t_inj = t_heated + INJ_SETTLE
        knots = knots[:-1] + [(t_inj + 24 * HOUR, knots[-1][1])]
        q = q_of(knots)

        def heatf(t: float) -> float:
            if t <= t_c0:
                return T0
            if t_hot >= T0:
                return min(t_hot, T0 + HEAT_RATE * (t - t_c0))
            return max(t_hot, T0 - HEAT_RATE * (t - t_c0))

    def rate(t: float) -> float:
        if not inject or t <= t_inj:
            return 0.0
        return flux_full * min(1.0, (t - t_inj) / 60.0)

    def h_in(t: float) -> float:  # injected CO2 at the platen temperature
        return float(m["h_gas"].evaluate(np.array([P0]), np.array([heatf(t)])).value[0])

    k_b, g_b = YOUNG / (3 * (1 - 2 * NU)), YOUNG / (2 * (1 + NU))
    poro = Poromechanics(
        [PoroRegion(k_b, g_b, 1.0, BIOT_MOD, solid_density=2650.0, thermal_expansion=ALPHA_LIN,
                    model=make_law(o["law"]), alpha_in=1.0)],
        [DisplacementBC(1, 2), DisplacementBC(3, 1)],
        [TractionBC(2, (0.0, 0.0, lambda t: -q(t)))],
        initial_effective_stress=lambda x3: np.broadcast_to(-PEFF * np.eye(3),
                                                            (x3.shape[0], 3, 3)).copy(),
        bridge_strain=o["bridge"],
    )  # fmt: skip
    faults = []
    bnd: list[Any] = [
        ComponentFluxBoundary(1, "c", rate, enthalpy=h_in if heatf else h_inj),
        StateBoundary(2, P0, 0.0, temperature=heatf or T0),
    ]
    if heatf:  # inlet platen and jacket: closed state boundaries (opening 0): conduction only
        bnd += [StateBoundary(1, P0, 0.0, temperature=heatf, open=0.0),
                StateBoundary(4, P0, 0.0, temperature=heatf, open=0.0)]
    if o["frac"] == "F":
        def normal(x: np.ndarray) -> np.ndarray:
            nv = np.zeros((3, x.shape[1]))
            nv[0] = 1.0
            return nv

        fm = FaultMechanics(
            InterfaceSpec("split", lambda x: x[0], normal),
            InterfaceLaw(kn=K_N, kt=K_N, friction=FRICTION, biot=1.0),
            a_res=A_RES, hydraulic_ratio=H_RATIO,
        )  # fmt: skip
        faults = [Fault("split", lambda x: np.isclose(x[0], 0.0), A_M0,
                        BrooksCorey(*BC_FRACTURE), porosity=1.0, hydraulics="cubic",
                        thermal=FaultThermal(2650.0, 900.0, 2.5), mechanics=fm)]  # fmt: skip
        bnd.append(FaultStateBoundary("split", lambda x: np.isclose(x[2], L, atol=1e-9), P0, 0.0,
                                      temperature=heatf or T0))  # fmt: skip
    th = Thermal([ThermalRegion(2650.0, 900.0, 2.5)], m["h_water"], m["h_gas"], m["h_vapour"],
                 m["h_dis"])  # fmt: skip
    fv = TwoPhaseFV(
        msh, [FVRegion((PERM,) * 3, POROSITY, BrooksCorey(*BC_MATRIX),
                       trapping=Trapping(S_GT_MAX))],
        m["liquid"], m["gas"], facet_tags=ft, gravity=(0.0, 0.0, 0.0), temperature=T0,
        boundaries=bnd, mechanics=poro, dissolution=m["dis"], thermal=th, faults=faults,
        **({"conduction_scheme": "mpfa"} if heatf else {}),  # heated runs, as salt
    )  # fmt: skip
    # rigid x-translation: u_x = 0 on the line x = 0, z = 0 (on the symmetry plane of the
    # specimen, so compatible with homogeneous deformation); the jump is held there as well
    tdim = msh.topology.dim
    msh.topology.create_connectivity(1, 0)
    msh.topology.create_connectivity(1, tdim)  # needed by locate_dofs_topological on edges
    edges = mesh.locate_entities(msh, 1, lambda x: np.isclose(x[0], 0.0) & np.isclose(x[2], 0.0))
    c0 = fem.Constant(msh, 0.0)
    bc = fem.dirichletbc(c0, fem.locate_dofs_topological(fv.Vu.sub(0), 1, edges), fv.Vu.sub(0))
    fv._u_bcs.append((DisplacementBC(0, 0, 0.0), c0, bc))
    fv._bcs.append(bc)
    if fv.fmech is not None:
        for k, mf in enumerate(fv.fmech.faults):
            dj = fem.locate_dofs_topological(mf.V.sub(0), 1, edges)
            bj = fem.dirichletbc(fem.Constant(msh, 0.0), dj, mf.V.sub(0))
            fv._bcs_J[k].append(bj)
            fv._bcs.append(bj)
    del tdim
    fv.set_initial(P0, 0.0, 0.0, T0)
    fv.record_fault_budget = False
    info = {"knots": knots, "t_c0": t_c0, "t_inj": t_inj, "rho_co2": rho_g, "flux_full": flux_full,
            "t_heated": t_heated if heatf else None,  # end of the ramp, a step event
            "h_inj": h_inj, "rate": rate, "q": q, "n_cells": int(comm.allreduce(
                msh.topology.index_map(3).size_local, op=MPI.SUM)),
            "skew_deg": float(fv.max_skewness_deg)}  # fmt: skip
    return fv, info


# ------------------------------------------------------------------------------ observers
class Observer:
    """Volume averages, platen shortening, split displacement, outlet partition, balances."""

    def __init__(self, fv: Any) -> None:
        import basix
        import ufl
        from dolfinx import fem
        from mpi4py import MPI

        self.fv, self.comm = fv, fv.msh.comm
        self.MPI = MPI
        br = fv.bridge
        self.rd = br.regions[0]
        _, wq = basix.make_quadrature(fv.msh.basix_cell(), br.degree)
        det = fem.Expression(abs(ufl.JacobianDeterminant(fv.msh)), br.points)
        dj = br._eval(det, self.rd.cells, 1)[:, 0]
        self.w = np.tile(np.asarray(wq), self.rd.cells.size) * dj  # weights in store order
        self.vol = self.comm.allreduce(float(self.w.sum()), op=MPI.SUM)
        self.nqp = br.n_qp
        one = fem.Constant(fv.msh, 1.0)
        self.area = {t: self.comm.allreduce(fem.assemble_scalar(fem.form(one * fv.ds(t))),
                                            op=MPI.SUM) for t in (1, 2)}  # fmt: skip
        self.f_uz = {t: fem.form(fv.u_tot[2] * fv.ds(t)) for t in (1, 2)}
        # mean (absolute) liquid pressure of the inlet cells
        self.f_pin = fem.form(getattr(fv, "p_abs", fv.p) * fv.ds(1))
        self.f_te = None  # skeleton thermoelastic heat of the step (energy source)
        if getattr(fv, "_te_coef", None) is not None and getattr(fv.therm, "thermoelastic_heat", False):
            self.f_te = fem.form(fv.T_n * fv._te_coef * (ufl.div(fv.u_tot) - fv.ev_n) * fv.dx)
        self.f_jump = None
        if fv.fmech is not None:
            fs = fv.faults
            uj = fv.fmech.faults[0].uJ
            self.f_jump = [fem.form(ufl.avg(uj[i]) * fs.dS(1)) for i in range(3)]
            self.f_farea = fem.form(ufl.avg(one) * fs.dS(1))
            self.farea = self.comm.allreduce(fem.assemble_scalar(self.f_farea), op=MPI.SUM)
        self.vol_check = None

    def _sum(self, v: float) -> float:
        return float(self.comm.allreduce(v, op=self.MPI.SUM))

    def _max(self, v: float) -> float:
        return float(self.comm.allreduce(v, op=self.MPI.MAX))

    def creep(self) -> dict[str, float]:
        st = self.rd.store.committed_view()
        ec = np.asarray(st["eps_cr"]).reshape(-1, 3, 3)
        out = {
            "Y_run": -self._sum(float(self.w @ ec[:, 2, 2])) / self.vol,
            "ecr_xx": self._sum(float(self.w @ ec[:, 0, 0])) / self.vol,
            "ecr_v": self._sum(float(self.w @ np.trace(ec, axis1=1, axis2=2))) / self.vol,
        }
        if "r" in st:
            out["r_mean"] = self._sum(float(self.w @ np.asarray(st["r"]).ravel())) / self.vol
        elif "gamma" in st:
            out["r_mean"] = self._sum(float(self.w @ np.asarray(st["gamma"]).ravel())) / self.vol
        return out

    def v14(self) -> dict[str, float]:
        """V-14: weighted point sum of eps_cr_zz against a UFL quadrature integral."""
        import ufl
        from dolfinx import fem

        br = self.fv.bridge
        st = self.rd.store.committed_view()
        ec = np.asarray(st["eps_cr"]).reshape(-1, 3, 3)[:, 2, 2]
        f = fem.Function(br.space_s)
        f.x.array[:] = 0.0
        f.x.array[self.rd.blocks.ravel()] = ec
        f.x.scatter_forward()
        dxq = ufl.Measure("dx", self.fv.msh, metadata={"quadrature_degree": br.degree})
        a = self._sum(fem.assemble_scalar(fem.form(f * dxq)))
        b = self._sum(float(self.w @ ec))
        return {"ufl": a, "points": b, "rel": abs(a - b) / max(abs(a), 1e-300)}

    def mech(self) -> dict[str, float]:
        from dolfinx import fem

        uz = {t: self._sum(fem.assemble_scalar(self.f_uz[t])) / self.area[t] for t in (1, 2)}
        out = {"short": -(uz[2] - uz[1]) / L}
        if self.f_jump is not None:
            j = [self._sum(fem.assemble_scalar(f)) / self.farea for f in self.f_jump]
            fs = self.fv.faults
            own = fs.dof[: fs.n_own]
            a = fs.a.x.array[own]
            ar = fs.area[: fs.n_own]
            out |= {"gN": j[0], "gT_y": j[1], "gT_z": j[2],
                    "a_m": self._sum(float(a @ ar)) / self._sum(float(ar.sum()))}  # fmt: skip
        return out

    def outlet(self) -> dict[str, float]:
        fv = self.fv
        _, outflow, _ = fv._comp_assemble(jacobian=False)
        op = fv._mpfa["l"]["op"]
        cen = op.centre
        c0 = op.cells[:, 0]
        n_m = fv._n_ext - (fv.faults.n if fv.faults is not None else 0)
        at_out = np.isclose(cen[:, 2], L, atol=1e-9)
        res: dict[str, float] = {}
        for k, v in outflow.items():
            res[f"out_{k}"] = self._sum(float(v.sum()))
            res[f"outlet_{k}"] = self._sum(float(v[at_out].sum()))
            res[f"outlet_{k}_F"] = self._sum(float(v[at_out & (c0 >= n_m)].sum()))
        return res

    def fields(self) -> dict[str, float]:
        fv = self.fv
        own = fv.V0.dofmap.index_map.size_local
        s = fv.s.x.array[:own]
        out = {"sg_max": self._max(float(s.max(initial=0.0))),
               "sg_mean": self._sum(float(s.sum())) / self._sum(float(own)),
               "p_max": self._max(float(fv.p.x.array[:own].max(initial=-1e300)) + getattr(fv, "p_ref", 0.0)),
               "T_min": -self._max(float(-fv.Tf.x.array[:own].min(initial=1e300))),
               "T_max": self._max(float(fv.Tf.x.array[:own].max(initial=-1e300)))}  # fmt: skip
        from dolfinx import fem

        out["p_in"] = self._sum(fem.assemble_scalar(self.f_pin)) / self.area[1]
        if fv.faults is not None:
            fs = fv.faults
            of = fs.dof[: fs.n_own]
            out["sg_max_F"] = self._max(float(fs.s.x.array[of].max(initial=0.0)))
        return out


def _checks(self: Observer) -> dict[str, float]:
    """Porosity identity, porosity bounds, dissipation, effective tension (run rules Sec. 7).

    With b = 1 and incompressible grains the porosity obeys phi - phi_0 = eps_v - (1 - phi)
    3 alpha (T - T_0) up to the product of the small thermal and volumetric increments."""
    fv = self.fv
    own = fv.V0.dofmap.index_map.size_local
    phi = fv.phi_n.x.array[:own]
    ev = fv.ev_n.x.array[:own]
    dT = fv.Tf.x.array[:own] - T0
    ident = phi - POROSITY - ev + (1.0 - phi) * 3.0 * ALPHA_LIN * dT
    sig = fv.bridge.gather_array("sig")[self.rd.region.name]
    from geosimux.core.tensors import from_mandel

    smax = np.linalg.eigvalsh(from_mandel(sig, 3))[:, -1] if sig.size else np.zeros(1)
    return {"phi_ident": self._max(float(np.max(np.abs(ident), initial=0.0))),
            "phi_min": -self._max(float(-phi.min(initial=1.0))),
            "phi_max": self._max(float(phi.max(initial=0.0))),
            "dint_min": -self._max(-float(fv.bridge.metrics.min_dissipation)),
            "sig_eff_max": self._max(float(smax.max()))}  # fmt: skip


Observer.checks = _checks  # type: ignore[attr-defined]


def restart_fields(fv: Any, obs: Observer, path: Path) -> None:
    """Per-rank state at t_C0 for the restart match (aligned later by original cell index)."""
    own = fv.V0.dofmap.index_map.size_local
    dof = fv._dof_of_cell[:own] if hasattr(fv, "_dof_of_cell") else np.arange(own)
    rd = obs.rd
    sig = fv.bridge.gather_array("sig")[rd.region.name]  # (n_pts, 6) Mandel, incl. sigma'_0
    w = obs.w.reshape(-1, obs.nqp)
    sigc = (sig.reshape(-1, obs.nqp, sig.shape[1]) * w[:, :, None]).sum(1) / w.sum(1)[:, None]
    st = rd.store.committed_view()
    oci = np.asarray(fv.msh.topology.original_cell_index)[rd.cells]
    data = {
        "cell": oci, "sig": sigc,
        "p_l": fv.p.x.array[dof] + getattr(fv, "p_ref", 0.0), "s_g": fv.s.x.array[dof], "x_l": fv.x.x.array[dof],
        "T": fv.Tf.x.array[dof], "sg_hist": fv.sg_max.x.array[dof], "phi": fv.phi_n.x.array[dof],
        "cell_of_dof": np.asarray(fv.msh.topology.original_cell_index)[: own],
        "r": np.asarray(st["r"] if "r" in st else st.get("gamma", np.zeros(len(oci) * obs.nqp))
                        ).reshape(-1, obs.nqp).mean(1),
    }  # fmt: skip
    if fv.faults is not None:
        fs = fv.faults
        of = fs.dof[: fs.n_own]
        data |= {"f_centre": fs.centre[: fs.n_own], "f_p": fs.p.x.array[of] + getattr(fv, "p_ref", 0.0),
                 "f_s": fs.s.x.array[of], "f_a": fs.a.x.array[of], "f_T": fs.Tf.x.array[of],
                 "f_sg_hist": fs.sg_max.x.array[of]}  # fmt: skip
    np.savez(path.with_name(f"{path.name}.r{fv.msh.comm.rank}of{fv.msh.comm.size}.npz"), **data)


# --------------------------------------------------------------------------------- driver
def options(argv: list[str]) -> dict[str, str]:
    o = {"frac": "F", "law": "M1", "hist": "HB", "mesh": "base", "dt": "base", "inject": "1",
         "stop": "", "out": str(OUT), "id": "", "rfloor": "1e-10", "rrel": "1e-11",
         "reuse": "0", "linear": "lu", "bridge": "", "qc": "", "tc": "",
         "heat": "", "q0": "0", "qact": "main", "chem": "", "chem_e": "0"}  # fmt: skip
    # chem: factor A of the chemical creep-rate factor F = exp((X_l/X_ref) ln A theta_E(T)) on the
    # matrix creep law (cases/sandstone_specimen/chem_factor.py); chem_e: its activation energy
    # heat: target temperature [C] of the heated sandstone blocks T and Q; q0=1: block Q
    # (creep rate held at T0); qact=main|sens|cold: activation energy of Q_ACT (cold for cooling)
    # tc: block T temperature [C]; empty: 75 C (reference)
    # qc: continuation differential stress [MPa]; empty: 65 MPa (reference)
    # bridge: strain of the constitutive update with the split. New runs use the
    # corrected "total". A run that resumes from a checkpoint keeps the setting it
    # started with: the one in its meta file, or "continuous" for runs started before the fix
    # (meta without "bridge"). An explicit bridge= option overrides both.
    for a in argv:
        k, _, v = a.partition("=")
        if k not in o:
            raise SystemExit(f"unknown option {k}")
        o[k] = v
    if not o["id"]:
        sfx = {"base": "", "h": "-h", "hl": "-hl", "hz": "-hz", "lo": "-lo", "coarse": "-c"}[o["mesh"]] + ("-dt" if o["dt"] == "fine" else "")
        sfx += "" if o["inject"] == "1" else "-noinj"
        if o["qc"] and float(o["qc"]) != 65.0:
            sfx = f"-S{float(o['qc']):g}" + sfx
        if o["tc"]:
            sfx = f"-T{float(o['tc']):g}" + sfx
        if o["heat"]:
            hc = "C" if float(o["heat"]) + 273.15 < T0 else "H"
            sfx = (f"-{hc}{float(o['heat']):g}" + ("-Q0" if o["q0"] == "1" else "")
                   + ("-Qs" if o["qact"] == "sens" and o["q0"] != "1" else "") + sfx)
        if o["chem"]:  # chemistry block: -X01, -X03, -X15, -X20; E for the activation energy
            sfx += f"-X{round(float(o['chem']) * 10):02d}" + ("E" if float(o["chem_e"]) != 0.0 else "")
        o["id"] = f"SST-S-{o['frac']}-{o['law']}-{o['hist']}{sfx}"
    if not o["bridge"]:
        out, rid = Path(o["out"]), o["id"]
        o["bridge"] = "total"
        if (out / f"{rid}_ck_marker.json").exists():  # resume: keep the starting setting
            try:
                started = json.loads((out / f"{rid}_meta.json").read_text())["options"]
            except Exception:  # noqa: BLE001 - no readable meta: started before the fix
                started = {}
            o["bridge"] = started.get("bridge", "continuous")
    return o


def _marker(out: Path, rid: str) -> Path:
    return out / f"{rid}_ck_marker.json"


def _slot(out: Path, rid: str, slot: str) -> Path:
    return out / f"{rid}_ck{slot}.npz"


def checkpoint(fv: Any, out: Path, rid: str, meta: dict[str, Any]) -> None:
    """Two checkpoint slots (A, B) and a marker: the slot not named "latest" is overwritten,
    then the marker is replaced atomically, so an interruption while writing leaves the
    previous checkpoint intact (simulation run rules, Sec. 3)."""
    from geosimux.coupling.checkpoint import save_checkpoint

    comm = fv.msh.comm
    mk = _marker(out, rid)
    prev = json.loads(mk.read_text()) if mk.exists() else {}
    slot = "B" if prev.get("latest") == "A" else "A"
    save_checkpoint(fv, _slot(out, rid, slot), meta)
    comm.Barrier()
    if comm.rank == 0:
        info = {"latest": slot, "previous": prev.get("latest"), "t": {**prev.get("t", {}),
                slot: fv.t}, "ranks": comm.size, "steps": meta.get("loop", {}).get("steps")}
        tmp = mk.with_suffix(".tmp")
        tmp.write_text(json.dumps(info) + "\n")
        os.replace(tmp, mk)
    comm.Barrier()


# Settings added to the code after a checkpoint was written (merge): a
# checkpoint of a run started before them lacks these scalars. They are settings, not state, so
# such a checkpoint is loaded with them at the values of the current build, but only if each has
# the value that reproduces the model the checkpoint was written with (None: any value; the
# value only matters when a switch it belongs to is on, and those switches are listed with their
# off value). Only these names; any other entry missing from a checkpoint is still a mismatch.
NEWER_SETTINGS: dict[str, Any] = {
    "newton.reuse_until": None, "newton.gpu_ir_tol": None,
    "newton.max_dlnpc": None,  # (used only with liquid disappearance on)
    "comp.liquid_disappearance": False, "comp.salt_mass_fraction": 0.0,  # switches, off
    "comp.y_ref": None, "comp.max_dy": None, "comp.y_tol": None,  # (with the switch only)
    "_ld": False,  # the solver's copy of the switch
    "_iT": 3,  # energy-row position (3 without the gas water fraction Y as an unknown)
    "p_ref": 0.0,  # pressure unknowns absolute in checkpoints written before the change
    "comp.kelvin": False,  # Kelvin lowering of the gas water fraction, off before the change
    "comp.gas_molar_mass": None,  # (used only with comp.kelvin on)
    "_has_open": False,  # the solver's flag of the boundary opening switch (off before it)
    "comp.gas_tortuosity": None,  # (used only with vapour diffusion, whose model object
    # adds entries no older checkpoint has, so a resume with it on is refused by the load itself)
}  # fmt: skip


def _parent(fv: Any, path: str) -> tuple[Any, str]:
    obj, *rest = path.split(".")
    parent = fv
    if rest:
        parent, key = getattr(fv, obj), rest[-1]
        for k in rest[:-1]:
            parent = getattr(parent, k)
    else:
        key = obj
    return parent, key


def _load_compat(fv: Any, load: Any, path: Path) -> dict[str, Any]:
    from geosimux.coupling.checkpoint import _rank_path, _walk

    index = json.loads(_rank_path(Path(path), fv).with_suffix(".json").read_text())
    saved = set(index["paths"])
    leaves = {p: v for p, _par, _k, v in _walk(fv)}
    missing = sorted(set(leaves) - saved)
    if not missing or any(n not in NEWER_SETTINGS for n in missing):
        return load(fv, path)  # nothing to bridge, or a real mismatch: load reports it
    wrong = {n: leaves[n] for n in missing
             if NEWER_SETTINGS[n] is not None and leaves[n] != NEWER_SETTINGS[n]}  # fmt: skip
    if wrong:
        raise ValueError(f"{path.name}: written before {sorted(wrong)}, which the current build "
                         f"switches on ({wrong}); the run cannot resume with a different model")  # fmt: skip
    keep = {}
    for n in missing:
        par, key = _parent(fv, n)
        keep[n] = (par, key, getattr(par, key))
        delattr(par, key)  # absent while loading (the walk reads instance attributes only)
    try:
        meta = load(fv, path)
    finally:
        for par, key, v in keep.values():
            setattr(par, key, v)
    meta["settings_not_in_checkpoint"] = missing
    if fv.msh.comm.rank == 0:
        print(f"checkpoint {path.name}: written before {missing}; current values "
              f"{ {n: v[2] for n, v in keep.items()} }", flush=True)  # fmt: skip
    return meta


def restore(fv: Any, out: Path, rid: str) -> dict[str, Any] | None:
    """Load the latest valid slot (or the previous one if the latest cannot be read)."""
    from geosimux.coupling.checkpoint import load_checkpoint

    mk = _marker(out, rid)
    if not mk.exists():
        return None
    info = json.loads(mk.read_text())
    if info.get("ranks") != fv.msh.comm.size:
        raise RuntimeError(f"{rid}: checkpoint written on {info.get('ranks')} ranks")
    for slot in (info.get("latest"), info.get("previous")):
        if not slot:
            continue
        try:
            meta = _load_compat(fv, load_checkpoint, _slot(out, rid, slot))
            meta["slot"] = slot
            return meta
        except Exception as exc:  # noqa: BLE001 (a damaged slot: try the other one)
            if fv.msh.comm.rank == 0:
                print(f"checkpoint slot {slot} unreadable: {exc}", flush=True)
    raise RuntimeError(f"{rid}: no readable checkpoint slot")


def case_run(o: dict[str, str]) -> int:
    from mpi4py import MPI

    if os.environ.get("SPECIMEN_FAULTHANDLER"):  # diagnostics (ZV-5 hang): Python stacks of all threads
        import faulthandler  # every N s to stderr, also while a rank is stuck in C code

        faulthandler.dump_traceback_later(float(os.environ["SPECIMEN_FAULTHANDLER"]), repeat=True)
        faulthandler.enable(all_threads=True)  # print the stack at a segfault (exit 139)
    gc_sync = os.environ.get("SPECIMEN_GC_SYNC") == "1"
    # diagnostic runs: stop with a checkpoint when the largest principal effective stress
    # exceeds this value [Pa] (effective tension, an admissibility violation)
    stop_tension = float(os.environ["SPECIMEN_STOP_TENSION"]) if os.environ.get("SPECIMEN_STOP_TENSION") else None
    if gc_sync:  # hang diagnosis: Python garbage collection only at the same point on every rank
        import gc  # (petsc4py objects with collective destroy; (ix))

        gc.disable()

    comm = MPI.COMM_WORLD
    out = Path(o["out"])
    rid = o["id"]
    if o["law"] == "M0" and not np.isfinite(A0_M0):
        raise SystemExit(f"{rid}: C-REF rate constant missing (run 'sandstone_specimen.py cref tc={o['tc']}')")
    if comm.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    t_wall0 = time.perf_counter()
    fv, info = build(o)
    if os.environ.get("SPECIMEN_FAULTHANDLER"):  # again after PETSc/CUDA set their handlers
        import faulthandler

        faulthandler.enable(all_threads=True)
    # Newton acceptance: a stagnating scaled residual is accepted only below rfloor,
    # and convergence needs every scaled residual <= max(r_tol, rrel x the step's largest)
    fv.newton.r_floor = float(o["rfloor"])
    fv.newton.r_rel = float(o["rrel"])
    # modified Newton: reuse the step's first factorisation (verified on the runs SST-V2 to SST-V4)
    fv.newton.reuse_factorization = o["reuse"] == "1"
    # linear solver of the Newton systems: lu (MUMPS) or cudss (GPU)
    fv.newton.linear_solver = o["linear"]
    obs = Observer(fv)
    tol = TOL[o["dt"]]
    knots, t_c0 = info["knots"], info["t_c0"]
    events = sorted({a for a, _ in knots} | ({t_c0, t_c0 + 60.0} if t_c0 is not None else set())
                    | ({info["t_inj"], info["t_inj"] + 60.0} if info.get("t_inj") not in (None, t_c0) else set())
                    | ({info["t_heated"]} if info.get("t_heated") is not None else set()))
    t_end = knots[-1][0]
    stop = float(o["stop"]) if o["stop"] else None
    steps_file = out / f"{rid}_steps.jsonl"
    meta0 = {"id": rid, "options": o, "ranks": comm.size, "n_cells": info["n_cells"],
             "skew_deg": info["skew_deg"], "t_c0": t_c0, "t_end": t_end, "a_m0": A_M0,
             "a_h0": H_RATIO * A_M0, "k_n": K_N, "rho_co2": info["rho_co2"],
             "flux_full": info["flux_full"], "A0_M0": A0_M0, "tol": tol}  # fmt: skip
    chem_a = float(o["chem"]) if o["chem"] else None
    chem_e = float(o["chem_e"])
    if chem_a is not None:
        from chem_factor import CHEM_TREF, CHEM_XREF, chem_factor

        meta0["chem"] = {"A": chem_a, "E": chem_e, "x_ref": CHEM_XREF, "t_ref": CHEM_TREF}

        def set_chem() -> tuple[float, float, float]:
            """F_chem per local cell from the committed X_l and T (held over the step)."""
            dofs = fv._dof_of_cell
            f = chem_factor(fv.x.x.array[dofs], fv.Tf.x.array[dofs], chem_a, chem_e)
            fv.bridge.set_rate_multiplier(f)
            own = fv.msh.topology.index_map(fv.msh.topology.dim).size_local
            xo = np.maximum(fv.x.x.array[dofs][:own], 0.0)
            return (-obs._max(-float(f[:own].min(initial=1e300))),
                    obs._max(float(f[:own].max(initial=-1e300))),
                    obs._max(float(xo.max(initial=0.0))))
    state = {"h": 1.0, "steps": 0, "rejected": 0, "newton": 0, "wall_prev": 0.0,
             "tC0_done": False, "restarts": 0, "cum": {}, "M0": fv.masses()}  # fmt: skip
    meta_r = restore(fv, out, rid)
    resumed = meta_r is not None
    if resumed:
        state = meta_r["loop"]
        state["restarts"] += 1
        if comm.rank == 0 and steps_file.exists():  # drop steps after the checkpoint
            keep = [ln for ln in steps_file.read_text().splitlines()
                    if ln and json.loads(ln)["t"] <= fv.t * (1 + 1e-12)]  # fmt: skip
            steps_file.write_text("".join(x + "\n" for x in keep))
    elif comm.rank == 0:
        if steps_file.exists():  # a run that never checkpointed: start again cleanly
            os.replace(steps_file, steps_file.with_suffix(".jsonl.orphan"))
        steps_file.write_text("")
        (out / f"{rid}_meta.json").write_text(json.dumps(meta0, indent=1, default=str) + "\n")
    rec0 = obs.creep() | obs.mech()
    if comm.rank == 0 and state["steps"] == 0 and not resumed:
        with steps_file.open("a") as fh:
            fh.write(json.dumps({"t": fv.t, "dt": 0.0, **rec0}) + "\n")
    masses_prev = fv.masses()
    last_ck = time.perf_counter()
    status = "running"

    def _term(signum: int, _f: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, _term)
    unk = list(fv.unknowns)
    i_p = [i for i, f in enumerate(unk) if f is fv.p]
    i_s = [i for i, f in enumerate(unk) if f is fv.s]
    if fv.faults is not None:
        i_p += [i for i, f in enumerate(unk) if f is fv.faults.p]
        i_s += [i for i, f in enumerate(unk) if f is fv.faults.s]
    try:
        while fv.t < t_end * (1 - 1e-12):
            if stop is not None and fv.t >= stop * (1 - 1e-12):
                status = "stopped"
                break
            t = fv.t
            nxt = min(e for e in events + [t_end] if e > t * (1 + 1e-12) + 1e-9)
            last_ev = max([e for e in events if e <= t * (1 + 1e-12) + 1e-9], default=0.0)
            in_ramp = any(abs(b[1] - a[1]) > 0 and a[0] <= t < b[0]
                          for a, b in zip(knots[:-1], knots[1:]))  # fmt: skip
            dt_max = tol["dt_event"] if (t - last_ev) < HOUR else tol["dt_max"]
            if in_ramp:
                seg = [b[0] - a[0] for a, b in zip(knots[:-1], knots[1:]) if a[0] <= t < b[0]]
                dt_max = min(dt_max, seg[0] / 10.0)
            h = min(state["h"], dt_max, nxt - t)  # ``stop`` does not shorten steps (V2)
            if gc_sync:
                gc.collect()
            snap = fv._snapshot()
            chem_rec = set_chem() if chem_a is not None else None
            r = fv.solve(h)
            state["newton"] += r.iterations
            if not r.converged:
                fv._restore(snap)
                state["rejected"] += 1
                state["h"] = h / 2.0
                if state["h"] < 1e-3:
                    raise RuntimeError(f"step below 1e-3 s at t = {t:g}: {r.reason}")
                continue
            dg = obs._max(fv.bridge.metrics.max_dgamma)
            ds = obs._max(max(float(np.max(np.abs(unk[i].x.array - snap[i]), initial=0.0))
                              for i in i_s))  # fmt: skip
            dp = obs._max(max(float(np.max(np.abs(unk[i].x.array - snap[i]), initial=0.0))
                              for i in i_p))  # fmt: skip
            ratio = max(dg / tol["dgamma"], ds / tol["ds"], dp / tol["dp"])
            if ratio > 1.5 and h > 1e-2:
                fv._restore(snap)
                state["rejected"] += 1
                state["h"] = h * max(0.2, 0.9 / ratio)
                continue
            te = 0.0
            if obs.f_te is not None:  # before accept: T_n and ev_n are still those of t_n
                from dolfinx import fem as _fem

                te = obs._sum(_fem.assemble_scalar(obs.f_te))
            # boundary fluxes of the converged step, before accept: the residual was
            # assembled with the lagged references of t_n (phi_n in the dissolved-gas diffusion
            # and porosity-dependent coefficients); commit() replaces them by those of t_n+1
            pre = obs.outlet()
            pre |= {f"bo_{k}": v for k, v in fv.boundary_outflow().items()}
            fv.accept(h)
            state["steps"] += 1
            state["h"] = min(tol["dt_max"], h * min(1.5, 0.9 / max(ratio, 1e-12)))
            if abs(fv.t - nxt) < 1e-9 and nxt in events:
                state["h"] = min(state["h"], 1.0)  # restart small after a load or flow event
            masses = fv.masses()
            rec = {"t": fv.t, "dt": h, "it": r.iterations, "dgamma": dg, "ds": ds, "dp": dp,
                   "q": info["q"](fv.t), "inj": info["rate"](fv.t) * obs.area[1]}  # fmt: skip
            rec |= obs.creep() | obs.mech() | obs.fields() | pre | obs.checks()
            rec["res_last"] = r.residuals[-1] if r.residuals else None
            if chem_rec is not None:  # factor used over this step (from the state at its start)
                rec["F_min"], rec["F_max"], rec["X_max"] = chem_rec
            rec["nfac"] = getattr(fv, "n_factorizations", 0)  # cumulative LU factorisations
            g = getattr(fv, "_cudss", None)
            if g is not None:  # GPU solver statistics (cumulative in this process)
                rec["gpu"] = {"fallbacks": g.stats.fallbacks, "ir_steps": g.stats.refinement_steps,
                              "solves": g.stats.solves, "analyses": g.stats.analyses,
                              "res_last": g.stats.last_residual}  # fmt: skip
            for k, v in masses.items():
                rec[f"M_{k}"] = v
            src = {"b": 0.0, "c": rec["inj"], "E": rec["inj"] * info["h_inj"]}
            # all boundary outflows (facet fluxes and the UFL boundary forms)
            cum = state["cum"]
            for k in ("b", "c", "E"):
                if k in masses and f"bo_{k}" in rec:
                    # boundary_outflow() already contains the prescribed inflow (as negative
                    # outflow), so the net inflow is -bo (second correction)
                    net = -rec[f"bo_{k}"]
                    if k == "E":  # the energy balance has the thermoelastic heat as a sink
                        net -= te / h
                        rec["te_heat"] = te
                    rec[f"bal_{k}"] = (masses[k] - masses_prev[k]) - h * net
                    rec[f"thr_{k}"] = h * (abs(src[k]) + abs(rec[f"bo_{k}"] + src[k])) + abs(
                        te if k == "E" else 0.0)  # step throughput, for normalisation
                    cum[k] = cum.get(k, 0.0) + h * net
                    # state-based: inventory change since t = 0 against the summed net inflow
                    rec[f"cbal_{k}"] = (masses[k] - state["M0"][k]) - cum[k]
            masses_prev = masses
            rec["wall"] = state["wall_prev"] + time.perf_counter() - t_wall0
            rec["rejected"] = state["rejected"]
            if comm.rank == 0:
                with steps_file.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            if stop_tension is not None and rec.get("sig_eff_max", -1e300) > stop_tension:
                status = "stopped: effective tension"  # the same value on every rank (reduced)
                break
            if t_c0 is not None and not state["tC0_done"] and fv.t >= t_c0 - 1e-9:
                restart_fields(fv, obs, out / f"{rid}_tC0")
                state["tC0_done"] = True
                state["wall_prev"] = rec["wall"]
                checkpoint(fv, out, rid, {"loop": state, "t": fv.t})
                t_wall0, last_ck = time.perf_counter(), time.perf_counter()
            # rank 0 decides and broadcasts, so every rank enters checkpoint together
            # (a per-rank wall-clock test let ranks disagree near CK_WALL: deadlock).
            elif comm.bcast(time.perf_counter() - last_ck > CK_WALL, root=0):
                state["wall_prev"] = rec["wall"]
                checkpoint(fv, out, rid, {"loop": state, "t": fv.t})
                t_wall0, last_ck = time.perf_counter(), time.perf_counter()
        if status == "running":
            status = "complete"
    except (RuntimeError, KeyboardInterrupt) as exc:
        status = f"failed: {exc}"
    state["wall_prev"] += time.perf_counter() - t_wall0
    t_wall0 = time.perf_counter()
    if status != "running" and not status.startswith("failed"):
        checkpoint(fv, out, rid, {"loop": state, "t": fv.t})
    extra = {}
    if status == "complete" or o["mesh"] == "coarse":
        extra["v14"] = obs.v14()
    if comm.rank == 0:
        res = {"id": rid, "status": status, "t": fv.t, "loop": state,
               "core_hours": state["wall_prev"] * comm.size / 3600.0, **extra}  # fmt: skip
        (out / f"{rid}_result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        print(json.dumps(res, default=str))
    return 0 if status in ("complete", "stopped") else 1


def case_mesh(o: dict[str, str]) -> int:
    """V1: geometry, split topology, volume, skewness, quadrature weights (V-14 at t = 0)."""
    from mpi4py import MPI

    res: dict[str, Any] = {}
    for mesh_name in ("coarse", "base", "h"):
        for frac in ("I", "F"):
            oo = dict(o, mesh=mesh_name, frac=frac, hist="HA", law="M1")
            t0 = time.perf_counter()
            fv, info = build(oo)
            obs = Observer(fv)
            r = {"cells": info["n_cells"], "skew_deg": info["skew_deg"], "vol": obs.vol,
                 "vol_exact": 0.5 * np.pi * R * R * L, "area_in": obs.area[1],
                 "area_out": obs.area[2], "area_face": 0.5 * np.pi * R * R,
                 "build_s": time.perf_counter() - t0}  # fmt: skip
            r["vol_rel"] = abs(r["vol"] - r["vol_exact"]) / r["vol_exact"]
            if frac == "F":
                fs = fv.faults
                r["split_area"] = obs.farea
                r["split_area_exact"] = R * L
                r["split_cells"] = int(MPI.COMM_WORLD.allreduce(fs.n_own, op=MPI.SUM))
                r["tips"] = fv.fmech.faults[0].geometry.checks.get("n_tip_entities")
                r["a_m"] = obs.mech()["a_m"]
            r["v14"] = obs.v14()
            res[f"{mesh_name}-{frac}"] = r
            del fv, obs
    if MPI.COMM_WORLD.rank == 0:
        Path(o["out"]).mkdir(parents=True, exist_ok=True)
        (Path(o["out"]) / "SST-V1_mesh.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        raise SystemExit(__doc__)
    o = options(argv[1:])
    set_block_t(o["tc"])
    set_heat(o)
    return {"run": case_run, "mesh": case_mesh, "cref": case_cref}[argv[0]](o)


def case_cref(o: dict[str, str]) -> int:
    """C-REF factor on the material point; with tc=150 it writes CREF_T150_FILE."""
    rec = cref_point()
    print(json.dumps(rec, indent=1))
    if o["tc"]:
        CREF_T150_FILE.parent.mkdir(parents=True, exist_ok=True)
        CREF_T150_FILE.write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
