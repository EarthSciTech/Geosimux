"""Rock-salt specimen set: H2 and brine in a split salt specimen under creep.

Rock salt at 60 C, confining pressure 20 MPa; matched intact (I) and axially split (F) 3D
specimens 60 mm x 120 mm; memoryless law M0 (MD-ss: the steady-state member of Munson-Dawson,
rate set by C-REF) against M1 (Munson-Dawson, Calibration 3B, Reedlunn 2018); prior histories HA
(16 MPa differential, 47 days), HB (18 MPa, 47 days, then 16 MPa) and the reference path R0
(16 MPa, 47 days, C-REF); then the common continuation C (24 h from t_C0): brine in the split at
10 MPa from the outlet platen, then H2 at the inlet platen in pressure steps. Intact salt is
impermeable (Biot 0, permeability 0, porosity fixed); the split carries brine and H2 and its
fluid pressure acts on its faces (interface Biot coefficient 1 A1). Isothermal.
Production classes of Geosimux are used unchanged (TwoPhaseFV, compositional mode, constitutive
bridge, Heaviside-enriched split).

Geometry: half cylinder y >= 0 (mirror y = 0), radius 30 mm, length 120 mm, split x = 0 over
the full length (no tips); mapped hexahedral blocks as the sandstone driver.

Run inside the Docker image from the repository root, e.g.

    mpirun -n 4 python3 cases/rock_salt_specimen/rock_salt_specimen.py run frac=F law=M1 hist=HB
    python3 cases/rock_salt_specimen/rock_salt_specimen.py cref                 (C-REF factor on the material point)

Options of ``run``: frac=I|F, law=M0|M1, hist=HA|HB|R0, mesh=base|h|hl|lo|coarse, dt=base|fine,
stop=<s>, reuse=0|1, linear=lu|cudss, out=<dir> (default results/rock_salt_specimen/), id=<run id>.
Checkpoints, restart, records and balances as cases/sandstone_specimen/sandstone_specimen.py.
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
R, L = 0.030, 0.120  # m (inferred IfG specimen size)
T0 = 333.15  # K (60 C)
SIG3 = 20.0e6  # Pa confining pressure (initial stress, hydrostatic after consolidation)
DAY, HOUR = 86400.0, 3600.0
HOLD = 47 * DAY  # prior-history hold and C-REF reference time (S4)
Q_A, Q_B, Q_C = 10.0e6, 12.0e6, 10.0e6  # differential stress HA, HB prior, continuation (set after SALT-V6 finished; V6 used 16/18/16)
RAMP_RATE = 1.0e6 / 60.0  # Pa/s (1 MPa/min) [S]
MD_SET, HOSFORD_A = "cal_3b", 16.0  # S1
F_CREF = None  # MD-ss rate factor from ``cref`` (C-REF, material point, t_ref = HOLD); set below
POROSITY_M = 0.005  # nominal matrix porosity (inactive: b = 0, alpha_in = 0, k = 0)
BIOT_M = 0.0  # matrix Biot coefficient (intact salt; the split's interface coefficient is 1)
BIOT_MOD = 1.0e18
M_S = 5.0  # mol/kg NaCl (upper limit of the H2 solubility model) [S]
W_S = M_S * 0.0584428 / (1.0 + M_S * 0.0584428)  # NaCl mass fraction of the H2-free brine (S-A)
P_MAT = 10.0e6  # matrix pore pressure (inactive)
P_DRY, P_B = 1.1e6, 10.0e6  # split brine before t_C0 (stand-in for the dry split, A2) and after
P_GAS_STEPS = (10.05e6, 10.1e6, 10.2e6, 10.4e6)  # inlet H2, 1 h each from t_C0 + 2 h
# split: closure a_m = a_res + (a_z - a_res)/(1 + s/s_half), a_m = 20 um at s = 10 MPa (S3)
A_RES, A_ZERO, A_M_C = 5.0e-6, 100.0e-6, 20.0e-6
S_C = 10.0e6  # effective normal stress of the continuation, where the law is linearised
S_HALF = S_C / ((A_ZERO - A_RES) / (A_M_C - A_RES) - 1.0)
K_N = (S_HALF + S_C) ** 2 / ((A_ZERO - A_RES) * S_HALF)  # tangent normal stiffness [Pa/m]
H_RATIO = 0.25  # a_h / a_m: a_h = 5 um at the continuation (S3)
A_M_INIT = A_M_C - (SIG3 - P_DRY - S_C) / K_N  # aperture at the initial state (s = 18.9 MPa)
GAMMA_H2 = 0.0665  # N/m: H2-water at 333 K, 10 MPa, interpolated in Chow et al. (2018) Table 4
P_E = 2.0 * GAMMA_H2 / (H_RATIO * A_M_C)  # capillary entry of the split (theta = 0) [Pa]
BC_SPLIT = (P_E, 2.0, 0.05, 0.0)  # Brooks-Corey p_e, lambda, S_lr, S_gr [S]
S_GB = 0.5  # gas saturation of the inlet boundary state (gas-only boundary)
FRICTION = 0.6  # salt-salt [S]
# heating of blocks T and Q: 60 C to t_C0,
# then +10 K/h to 80 C and held to the end of C; temperature prescribed on jacket and platens
T_HOT = 353.15  # K (80 C)
HEAT_TAGS = (1, 2, 4)  # facets with the prescribed temperature: platens 1, 2 and jacket 4 (test hook)
FLUX_SCHEME = "tpfa"  # flux scheme of the solver (test hook: "mpfa" for the H-1 conduction test)
CONDUCTION_SCHEME: str | None = None  # heat-conduction operator ("mpfa"); None: the flux scheme
HEAT_OPEN: float | None = 0.0  # opening of the heated state boundaries (None with FLUX_SCHEME "mpfa")
MATRIX_PERM = 0.0  # m2, intact salt (test hook: a tiny value for the MPFA conduction test, whose local systems are singular at k = 0)
HEAT_RATE = 10.0 / HOUR  # K/s
CP_SALT = 870.0  # J/(kg K): 2.0 MJ/(m3 K) / 2300 kg/m3 (Urquhart & Bauer 2015) [MEAS]
# conductivity: lambda(T) = 5 (300 K/T)^1.14 W/(m K) (S4) at the mean temperature of the heating,
# 70 C (4.29; 4.41 at 60 C, 4.20 at 80 C): ThermalRegion takes a constant [CHOICE, deviation
# from S4 of at most 2.6 %; the conduction time R^2/kappa is about 7 min]
LAMBDA_SALT = 5.0 * (300.0 / 343.15) ** 1.14
LAMBDA_SPLIT = LAMBDA_SALT  # split thermal properties as the salt [S]
MESH = {"coarse": (2, 2, 6), "base": (6, 6, 30), "h": (9, 9, 45)}  # (n core, n ring, n z)
# locally refined split mesh (as cases/sandstone_specimen/sandstone_specimen.py): base counts, z 1.5 x, and
# normal to the split HL_NX cells growing linearly from 1/9 of the core width at the split
MESH["hl"] = (6, 6, 45)
# intermediate coarser level for the three-mesh studies (ratio 1.5 below base)
MESH["lo"] = (4, 4, 20)
HL_NX = 8
HL_H0 = 1.0 / (6 * 1.5)


def split_grading(nx: int = HL_NX, h0: float = HL_H0):  # noqa: ANN201
    """Graded coordinate in [0, 1] of the uniform block parameter p (as sandstone_specimen.split_grading)."""
    d = 2.0 * (1.0 - nx * h0) / (nx * (nx - 1))

    def g(p: np.ndarray) -> np.ndarray:
        k = p * nx
        return k * h0 + 0.5 * d * k * (k - 1.0)

    return g
TOL = {"base": {"dgamma": 1.0e-4, "ds": 0.05, "dp": 0.2e6, "dt_max": 600.0,
                "dt_prior": 6 * HOUR, "dt_event": 60.0},
       "fine": {"dgamma": 5.0e-5, "ds": 0.025, "dp": 0.1e6, "dt_max": 300.0,
                "dt_prior": 3 * HOUR, "dt_event": 30.0}}  # fmt: skip
CK_WALL = 1200.0
OUT = Path("results/rock_salt_specimen/")
CREF_FILE = Path(__file__).resolve().parent / "inputs" / "SALT-CREF.json"


# ------------------------------------------------------------------------------ schedules
def schedule(hist: str) -> tuple[list[tuple[float, float]], float | None]:
    """Knots (t [s], q [Pa]) of the differential stress, and t_C0 (None for R0)."""
    r = 1.0 / RAMP_RATE
    q0 = Q_B if hist == "HB" else Q_A
    k = [(0.0, 0.0), (q0 * r, q0), (q0 * r + HOLD, q0)]
    if hist == "R0":
        return k, None
    t_c0 = k[-1][0]
    if hist == "HB":
        k.append((t_c0 + (Q_B - Q_C) * r, Q_C))
    k.append((t_c0 + 24 * HOUR, Q_C))
    return k, t_c0


def q_of(knots: list[tuple[float, float]]):
    kt = np.array([a for a, _ in knots])
    kq = np.array([b for _, b in knots])
    return lambda t: float(np.interp(t, kt, kq))


def fluid_schedule(t_c0: float | None):
    """(outlet brine pressure, inlet gas pressure) as functions of t, and their event times."""
    if t_c0 is None:
        return (lambda t: P_DRY), (lambda t: P_DRY), []
    ramp_end = t_c0 + 600.0  # outlet to 10 MPa over 10 min [S]
    g0 = t_c0 + 2 * HOUR
    steps = [g0 + i * HOUR for i in range(len(P_GAS_STEPS))]

    def p_out(t: float) -> float:
        return float(np.interp(t, [t_c0, ramp_end], [P_DRY, P_B]))

    def p_gin(t: float) -> float:
        val = P_DRY - 0.06e6  # below the split's gas-entry pressure: no inflow (A2)
        for ts, p in zip(steps, P_GAS_STEPS, strict=True):
            if t >= ts - 1e-9:
                val = p
        return val

    return p_out, p_gin, [t_c0, ramp_end, *steps]


def heat_schedule(t_c0: float | None, tc: str):
    """Boundary temperature T(t) and its event times: T0 (isothermal) or the S4 heating."""
    if not tc:
        return None, []
    if float(tc) != T_HOT - 273.15:
        raise SystemExit(f"tc={tc}: only 80 (blocks T and Q) is defined")
    if t_c0 is None:
        raise SystemExit("heating needs a prior history (t_C0)")
    t1 = t_c0 + (T_HOT - T0) / HEAT_RATE

    def temp(t: float) -> float:
        return float(np.interp(t, [t_c0, t1], [T0, T_HOT]))

    return temp, [t_c0, t1]


# ------------------------------------------------------------------------------------ mesh
def block_points(n: int, nr: int, nz: int, graded: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Points and hexahedra of the half cylinder y >= 0 (as cases/sandstone_specimen/sandstone_specimen.py); ``graded``
    HL_NX cells normal to the split, refined towards it."""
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
    import basix.ufl
    import ufl
    from dolfinx import default_real_type, mesh

    from geosimux.coupling.flow_models.mpfa import vertex_ghost_partitioner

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
def elastic() -> Any:
    from geosimux.constitutive import salt_md_sets as smd
    from geosimux.constitutive.parameters import ThermoElasticParameters

    return ThermoElasticParameters(smd.BULK_MODULUS, smd.SHEAR_MODULUS,
                                   3.0 * smd.LINEAR_EXPANSION, T0)  # fmt: skip


def cref_factor() -> float:
    if F_CREF is not None:
        return F_CREF
    if not CREF_FILE.exists():
        raise SystemExit(f"C-REF factor missing: run 'rock_salt_specimen.py cref' first ({CREF_FILE})")
    return float(json.loads(CREF_FILE.read_text())["factor"])


def q_zero(p: Any, t_ref: float = T0) -> Any:
    """Block Q (S4): every temperature factor frozen at t_ref: A_i and B_i multiplied by
    exp(-Q_i/(R t_ref)) with Q_i = 0; K_j multiplied by exp(c_j t_ref) with c_j = 0. Equal to
    the law at t_ref at every temperature (check H-3)."""
    from dataclasses import replace

    f = [float(np.exp(-qr / t_ref)) for qr in p.Q_over_R]
    return replace(p, A=tuple(a * fi for a, fi in zip(p.A, f, strict=True)),
                   B=tuple(b * fi for b, fi in zip(p.B, f, strict=True)),
                   Q_over_R=(0.0, 0.0, 0.0),
                   K=tuple(k * float(np.exp(c * t_ref)) for k, c in zip(p.K, p.c, strict=True)),
                   c=(0.0, 0.0))  # fmt: skip


def make_law(law: str, factor: float | None = None, q0: bool = False) -> Any:
    """M1: Munson-Dawson (S1); M0: its steady-state member with every steady-rate term (A_i,
    B_i) multiplied by the C-REF factor. ``q0``: the Q = 0 variant of block Q (S4)."""
    from dataclasses import replace

    from geosimux.constitutive import salt_md_sets as smd
    from geosimux.constitutive.equivalent_stress import Hosford
    from geosimux.constitutive.munson_dawson import MunsonDawson

    p = smd.SETS[MD_SET]
    if law == "M1":
        return MunsonDawson(elastic(), q_zero(p) if q0 else p, Hosford(HOSFORD_A))
    f = cref_factor() if factor is None else factor
    ps = replace(p, A=tuple(f * a for a in p.A), B=tuple(f * b for b in p.B))
    return MunsonDawson(elastic(), q_zero(ps) if q0 else ps, Hosford(HOSFORD_A), steady_only=True)


def h2_models(ld: bool = True) -> dict[str, Any]:
    """H2-brine models. ``ld`` (default on): liquid disappearance (gas water fraction Y as
    a variable, gas properties at Y) and the S-A salt bookkeeping (b = water; NaCl of evaporated
    brine booked as precipitate, no porosity feedback). Off: the model of the runs."""
    from geosimux.coupling.flow_models.compositional_fv import Dissolution, PhaseFluid
    from geosimux.fluids.brine import BrineDensity, BrineViscosity
    from geosimux.fluids.equilibrium import ChababH2
    from geosimux.fluids.mixture import EquilibriumGasProperty, GasMixture

    xl, yw = ChababH2(M_S).properties()
    mix = GasMixture("H2")
    return {
        "liquid": PhaseFluid(BrineDensity(M_S), BrineViscosity(M_S)),
        "gas": PhaseFluid(EquilibriumGasProperty(mix, yw, "density"),
                          EquilibriumGasProperty(mix, yw, "viscosity")),  # fmt: skip
        "dis": Dissolution(xl, yw, diffusivity=0.0,  # A3: no matrix or along-split diffusion
                           liquid_disappearance=ld, salt_mass_fraction=W_S if ld else 0.0),
    }


# ---------------------------------------------------------------------------------- build
def build(o: dict[str, str]) -> tuple[Any, dict[str, Any]]:
    from dolfinx import fem, mesh
    from mpi4py import MPI

    from geosimux.constitutive import salt_md_sets as smd
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        TractionBC,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary
    from geosimux.coupling.flow_models.fault_mechanics import FaultMechanics
    from geosimux.fractures.geometry import InterfaceSpec
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.multiphase.saturation import BrooksCorey, DryRegionExtension

    comm = MPI.COMM_WORLD
    n, nr, nz = MESH[o["mesh"]]
    msh = half_cylinder(comm, n, nr, nz, graded=o["mesh"] == "hl")
    ft = facet_tags(msh)
    knots, t_c0 = schedule(o["hist"])
    q = q_of(knots)
    ld = o.get("ld", "1") == "1"
    m = h2_models(ld)

    def bc_law() -> Any:  # Webb (2000) dry-region extension with liquid disappearance
        return DryRegionExtension(BrooksCorey(*BC_SPLIT)) if ld else BrooksCorey(*BC_SPLIT)

    split_law = bc_law()
    heat, heat_ev = heat_schedule(t_c0, o.get("tc", ""))
    q0 = o.get("q0", "0") == "1"
    if q0 and heat is None:
        raise SystemExit("q0=1 (block Q) needs the heating (tc=80)")
    # heated runs (blocks T, Q): thermal expansion of the skeleton (isothermal runs unchanged)
    te = {"thermal_expansion": smd.LINEAR_EXPANSION} if heat is not None else {}
    poro = Poromechanics(
        [PoroRegion(smd.BULK_MODULUS, smd.SHEAR_MODULUS, BIOT_M, BIOT_MOD,
                    solid_density=smd.DENSITY, model=make_law(o["law"], q0=q0), alpha_in=0.0,
                    **te)],
        [DisplacementBC(1, 2), DisplacementBC(3, 1)],
        [TractionBC(2, (0.0, 0.0, lambda t: -q(t)))],
        initial_effective_stress=lambda x3: np.broadcast_to(-SIG3 * np.eye(3),
                                                            (x3.shape[0], 3, 3)).copy(),
        bridge_strain=o.get("bridge", "total"),
    )  # fmt: skip
    faults: list[Any] = []
    bnd: list[Any] = []
    fluid = fluid_schedule(t_c0 if o["frac"] == "F" else None)
    if o["frac"] == "F":
        p_out, p_gin, _ev = fluid
        pc_gb = float(np.asarray(split_law.capillary_pressure(np.array([1.0 - S_GB]))[0])[0])

        def normal(x: np.ndarray) -> np.ndarray:
            nv = np.zeros((3, x.shape[1]))
            nv[0] = 1.0
            return nv

        fm = FaultMechanics(
            InterfaceSpec("split", lambda x: x[0], normal),
            InterfaceLaw(kn=K_N, kt=K_N, friction=FRICTION, biot=1.0),
            a_res=A_RES, hydraulic_ratio=H_RATIO,
        )  # fmt: skip
        fth = {}
        tb = {}
        if heat is not None:
            from geosimux.coupling.flow_models.fault_flow import FaultThermal

            fth = {"thermal": FaultThermal(smd.DENSITY, CP_SALT, LAMBDA_SPLIT)}
            tb = {"temperature": heat}  # inflowing fluids at the platen temperature
        faults = [Fault("split", lambda x: np.isclose(x[0], 0.0), A_M_INIT, split_law,
                        porosity=1.0, hydraulics="cubic", permeability_n=1.0e-9,
                        mechanics=fm, **fth)]  # fmt: skip
        bnd = [
            FaultStateBoundary("split", lambda x: np.isclose(x[2], L, atol=1e-9), p_out, 0.0,
                               **tb),
            FaultStateBoundary("split", lambda x: np.isclose(x[2], 0.0, atol=1e-9),
                               lambda t: p_gin(t) - pc_gb, S_GB, phases=("g",), **tb),
        ]  # fmt: skip
    th = None
    if heat is not None:
        from geosimux.coupling.flow_models.compositional_fv import (
            StateBoundary,
            Thermal,
            ThermalRegion,
        )
        from geosimux.fluids.catalogue import VapourEnthalpy, gas_phase, liquid_water
        from geosimux.fluids.equilibrium import ChababH2, VantHoffDissolutionEnthalpy

        th = Thermal([ThermalRegion(smd.DENSITY, CP_SALT, LAMBDA_SALT)], liquid_water().enthalpy,
                     gas_phase("H2").enthalpy, VapourEnthalpy(),
                     VantHoffDissolutionEnthalpy(ChababH2(M_S)), t_ref=T0)  # fmt: skip
        # temperature on the platens (1, 2) and the jacket (4): closed state boundaries
        # (opening 0: no mass flux; conduction to the prescribed temperature)
        for tag in HEAT_TAGS:
            bnd.append(StateBoundary(tag, P_MAT, 0.0, temperature=heat, open=HEAT_OPEN))
    fv = TwoPhaseFV(
        msh, [FVRegion((MATRIX_PERM,) * 3, POROSITY_M, bc_law())],
        m["liquid"], m["gas"], facet_tags=ft, gravity=(0.0, 0.0, 0.0), temperature=T0,
        boundaries=bnd, mechanics=poro, dissolution=m["dis"], faults=faults,
        flux_scheme=FLUX_SCHEME, **({"thermal": th} if th is not None else {}),
        # heated runs (tc) conduct heat with the multipoint operator (merged option;
        # the two-point conduction failed H-1 on the skewed half-cylinder cells); flow keeps TPFA
        **({"conduction_scheme": CONDUCTION_SCHEME or "mpfa"} if (CONDUCTION_SCHEME or o["tc"]) else {}),
        **({"pressure_reference": float(o["pref"])} if float(o.get("pref", "0")) != 0.0 else {}),
    )  # fmt: skip
    # rigid x-translation: u_x = 0 on the line x = 0, z = 0 (as the sandstone driver)
    tdim = msh.topology.dim
    msh.topology.create_connectivity(1, 0)
    msh.topology.create_connectivity(1, tdim)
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
    fv.set_initial(lambda x: np.where(np.isclose(x[0], 0.0), P_DRY, P_MAT), 0.0, 0.0,
                   **({"temperature": T0} if th is not None else {}))
    _drop_energy_fractions(fv)
    fv.record_fault_budget = False
    info = {"knots": knots, "t_c0": t_c0, "q": q, "fluid": fluid, "heat_events": heat_ev,
            "n_cells": int(comm.allreduce(msh.topology.index_map(3).size_local, op=MPI.SUM)),
            "skew_deg": float(fv.max_skewness_deg)}  # fmt: skip
    return fv, info


def _drop_energy_fractions(fv: Any) -> None:
    """Restart of isothermal compositional runs: TwoPhaseFV creates every boundary
    state's component fractions as {"b", "c", "E"} and replaces them, at the first boundary
    update, by {"b", "c"} when the thermal mode is off. A checkpoint written after the first step
    therefore lacks the "E" entries of a freshly built object, and the loader refuses it. The
    unused "E" entries are removed here, so a fresh build matches every checkpoint. (Reported
    for a src/ fix; isothermal only.)"""
    if fv.therm is not None:
        return
    seen: set[int] = set()

    def walk(o: Any) -> None:
        if id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, dict):
            fr = o.get("frac")
            if isinstance(fr, dict) and "E" in fr and isinstance(fr["E"], float):
                del fr["E"]
            for v in o.values():
                if isinstance(v, dict | list):
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                if isinstance(v, dict | list):
                    walk(v)

    walk(getattr(fv, "_mpfa", {}))
    walk(getattr(fv, "_bnd_consts", []))


# ------------------------------------------------------------------------------ observers
class Observer:
    """Volume averages, platen shortening, split state, outlet, balances, checks."""

    def __init__(self, fv: Any) -> None:
        import basix
        import ufl
        from dolfinx import fem
        from mpi4py import MPI

        self.fv, self.comm, self.MPI = fv, fv.msh.comm, MPI
        br = fv.bridge
        self.rd = br.regions[0]
        _, wq = basix.make_quadrature(fv.msh.basix_cell(), br.degree)
        det = fem.Expression(abs(ufl.JacobianDeterminant(fv.msh)), br.points)
        dj = br._eval(det, self.rd.cells, 1)[:, 0]
        self.w = np.tile(np.asarray(wq), self.rd.cells.size) * dj
        self.vol = self.comm.allreduce(float(self.w.sum()), op=MPI.SUM)
        self.nqp = br.n_qp
        one = fem.Constant(fv.msh, 1.0)
        self.area = {t: self.comm.allreduce(fem.assemble_scalar(fem.form(one * fv.ds(t))),
                                            op=MPI.SUM) for t in (1, 2)}  # fmt: skip
        self.f_uz = {t: fem.form(fv.u_tot[2] * fv.ds(t)) for t in (1, 2)}
        self.f_jump = None
        if fv.fmech is not None:
            uj = fv.fmech.faults[0].uJ
            self.f_jump = [fem.form(ufl.avg(uj[i]) * fv.faults.dS(1)) for i in range(3)]
            self.farea = self.comm.allreduce(
                fem.assemble_scalar(fem.form(ufl.avg(one) * fv.faults.dS(1))), op=MPI.SUM)
        self.m_mat0 = self.matrix_masses()

    def _sum(self, v: float) -> float:
        return float(self.comm.allreduce(v, op=self.MPI.SUM))

    def _max(self, v: float) -> float:
        return float(self.comm.allreduce(v, op=self.MPI.MAX))

    def matrix_masses(self) -> dict[str, float]:
        """Component masses of the matrix cells only (A3: they must not change)."""
        from dolfinx import fem

        fv = self.fv
        return {k: self._sum(fem.assemble_scalar(fem.form(e * fv.dx)))
                for k, e in fv._mass_ufl.items()}  # fmt: skip

    def creep(self) -> dict[str, float]:
        st = self.rd.store.committed_view()
        ec = np.asarray(st["eps_cr"]).reshape(-1, 3, 3)
        out = {"Y_run": -self._sum(float(self.w @ ec[:, 2, 2])) / self.vol,
               "ecr_v": self._sum(float(self.w @ np.trace(ec, axis1=1, axis2=2))) / self.vol}
        if "eps_tr" in st:
            out["etr_mean"] = self._sum(float(self.w @ np.asarray(st["eps_tr"]).ravel())) / self.vol
        return out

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
            out |= {"gN": j[0], "a_m": self._sum(float(a @ ar)) / self._sum(float(ar.sum()))}
        return out

    def fields(self) -> dict[str, float]:
        fv = self.fv
        out: dict[str, float] = {}
        if fv.faults is not None:
            fs = fv.faults
            of = fs.dof[: fs.n_own]
            out |= {"sg_max_F": self._max(float(fs.s.x.array[of].max(initial=0.0))),
                    "p_max_F": self._max(float(fs.p.x.array[of].max(initial=-1e300))) + getattr(fv, "p_ref", 0.0),
                    "p_min_F": -self._max(float(-fs.p.x.array[of].min(initial=1e300))) + getattr(fv, "p_ref", 0.0)}
            # split temperature at every accepted step (heated runs; equal to T0 otherwise)
            out |= {"T_min_F": -self._max(float(-fs.Tf.x.array[of].min(initial=1e300))),
                    "T_max_F": self._max(float(fs.Tf.x.array[of].max(initial=-1e300)))}
        # matrix temperature at every accepted step
        own = fv.V0.dofmap.index_map.size_local
        out |= {"T_min": -self._max(float(-fv.Tf.x.array[:own].min(initial=1e300))),
                "T_max": self._max(float(fv.Tf.x.array[:own].max(initial=-1e300)))}
        mm = self.matrix_masses()
        for k, v in mm.items():
            out[f"dM_mat_{k}"] = (v - self.m_mat0.get(k, 0.0)) / max(abs(self.m_mat0.get(k, 1.0)),
                                                                     1e-300)  # fmt: skip
        return out

    def checks(self) -> dict[str, float]:
        fv = self.fv
        own = fv.V0.dofmap.index_map.size_local
        phi = fv.phi_n.x.array[:own]
        sig = fv.bridge.gather_array("sig")[self.rd.region.name]
        from geosimux.core.tensors import from_mandel

        smax = np.linalg.eigvalsh(from_mandel(sig, 3))[:, -1] if sig.size else np.zeros(1)
        return {"phi_ident": self._max(float(np.max(np.abs(phi - POROSITY_M), initial=0.0))),
                "dint_min": -self._max(-float(fv.bridge.metrics.min_dissipation)),
                "sig_max": self._max(float(smax.max()))}  # fmt: skip


# --------------------------------------------------------------------------------- driver
def options(argv: list[str]) -> dict[str, str]:
    o = {"frac": "F", "law": "M1", "hist": "HB", "mesh": "base", "dt": "base", "stop": "",
         "out": str(OUT), "id": "", "rfloor": "1e-10", "rrel": "1e-11", "reuse": "1",
         "linear": "lu", "bridge": "total", "ld": "1", "ptol": "1e-4", "pref": "1e7", "dpm": "pi",
         "tc": "", "q0": "0"}  # fmt: skip
    # tc: heating of blocks T and Q to tc [C] from t_C0 (only 80); empty: isothermal 60 C
    # q0: 1 = block Q, the creep law with every temperature factor frozen at 60 C (needs tc=80)
    # dpm: pressure measure of the step criterion dp <= tol["dp"] in the split (before
    # the r5 runs): "pi" = effective pressure pi = p_l + S_g p_c = p_g - S_l p_c (bounded in drying
    # cells, equal to p_l when the split is liquid-filled); "pl" = liquid pressure (the runs up to
    # SALT-V6 r4: in a drying cell p_l = p_g - p_c follows p_c towards 1 GPa and stalls the step)
    # pref: reference pressure of the pressure unknowns [Pa] (resolution of potential
    # differences eps|p - p_ref|); default 10 MPa (the reference set); 0 = absolute (earlier runs)
    # ptol: absolute Newton tolerance on the liquid-pressure update [Pa] (post hoc):
    # the closed matrix cells (k = 0, Biot 0) have a pressure fixed only by the brine storage, so
    # round-off in their mass residual gives updates of about 1e-6 Pa (5e-7 with ld=0, 1.4e-6 with
    # ld=1), at the solver default of 1e-6; 1e-4 Pa is 1e-11 of the 10 MPa pressures
    # ld: liquid disappearance and S-A salt bookkeeping, 1 = on (later runs); 0 = the model of the earlier runs (SALT-V6 attempts 1-3)
    for a in argv:
        k, _, v = a.partition("=")
        if k not in o:
            raise SystemExit(f"unknown option {k}")
        o[k] = v
    if not o["id"]:
        sfx = {"base": "", "h": "-h", "hl": "-hl", "lo": "-lo", "coarse": "-c"}[o["mesh"]] + ("-dt" if o["dt"] == "fine" else "")
        if o["q0"] == "1":
            sfx = "-Q0" + sfx
        elif o["tc"]:
            sfx = f"-T{float(o['tc']):g}" + sfx
        o["id"] = f"SALT-S-{o['frac']}-{o['law']}-{o['hist']}{sfx}"
    return o


# checkpoint, restore and the compatibility rule are those of the sandstone driver
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sandstone_specimen"))
from sandstone_specimen import checkpoint, restore  # noqa: E402


def case_run(o: dict[str, str]) -> int:
    from mpi4py import MPI

    if os.environ.get("SPECIMEN_FAULTHANDLER"):  # diagnostics: Python stacks of all threads every N s
        import faulthandler

        faulthandler.dump_traceback_later(float(os.environ["SPECIMEN_FAULTHANDLER"]), repeat=True)
    gc_sync = os.environ.get("SPECIMEN_GC_SYNC") == "1"
    if gc_sync:  # Python garbage collection only at the same point on every rank (GPU hang at
        import gc  # CO2 breakthrough, 1 Dec 2026: petsc4py objects with collective destroy)

        gc.disable()

    comm = MPI.COMM_WORLD
    out = Path(o["out"])
    rid = o["id"]
    if comm.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    t_wall0 = time.perf_counter()
    fv, info = build(o)
    fv.newton.r_floor = float(o["rfloor"])
    fv.newton.r_rel = float(o["rrel"])
    fv.newton.reuse_factorization = o["reuse"] == "1"
    fv.newton.linear_solver = o["linear"]
    fv.newton.p_tol = float(o["ptol"])
    obs = Observer(fv)
    tol = TOL[o["dt"]]
    knots, t_c0 = info["knots"], info["t_c0"]
    _p_out, _p_gin, f_events = info["fluid"]
    events = sorted({a for a, _ in knots} | set(f_events) | set(info.get("heat_events", [])))
    t_end = knots[-1][0]
    stop = float(o["stop"]) if o["stop"] else None
    steps_file = out / f"{rid}_steps.jsonl"
    meta0 = {"id": rid, "options": o, "ranks": comm.size, "n_cells": info["n_cells"],
             "skew_deg": info["skew_deg"], "t_c0": t_c0, "t_end": t_end, "md_set": MD_SET,
             "hosford": HOSFORD_A, "f_cref": None if o["law"] == "M1" else cref_factor(),
             "a_m_init": A_M_INIT, "a_m_c": A_M_C, "k_n": K_N, "p_e": P_E, "tol": tol,
             "m_mat0": obs.m_mat0}  # initial matrix masses (the V6 matrix measure)
    state = {"h": 1.0, "steps": 0, "rejected": 0, "newton": 0, "wall_prev": 0.0,
             "tC0_done": False, "restarts": 0, "cum": {}, "M0": fv.masses()}  # fmt: skip
    meta_r = restore(fv, out, rid)
    resumed = meta_r is not None
    if resumed:
        state = meta_r["loop"]
        state["restarts"] += 1
        if comm.rank == 0 and steps_file.exists():
            keep = [ln for ln in steps_file.read_text().splitlines()
                    if ln and json.loads(ln)["t"] <= fv.t * (1 + 1e-12)]  # fmt: skip
            steps_file.write_text("".join(x + "\n" for x in keep))
    elif comm.rank == 0:
        if steps_file.exists():
            os.replace(steps_file, steps_file.with_suffix(".jsonl.orphan"))
        steps_file.write_text("")
        (out / f"{rid}_meta.json").write_text(json.dumps(meta0, indent=1, default=str) + "\n")
    rec0 = obs.creep() | obs.mech()  # collectives: on every rank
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
    i_p, i_s = [], []
    if fv.faults is not None:
        i_p = [i for i, f in enumerate(unk) if f is fv.faults.p]
        i_s = [i for i, f in enumerate(unk) if f is fv.faults.s]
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
            prior = t_c0 is None or t < t_c0 - 1e-9
            dt_max = tol["dt_prior"] if prior else tol["dt_max"]
            if (t - last_ev) < HOUR:
                dt_max = min(dt_max, tol["dt_event"])
            if in_ramp:
                seg = [b[0] - a[0] for a, b in zip(knots[:-1], knots[1:]) if a[0] <= t < b[0]]
                dt_max = min(dt_max, seg[0] / 10.0)
            h = min(state["h"], dt_max, nxt - t)
            if gc_sync:
                gc.collect()
            snap = fv._snapshot()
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
            ds = obs._max(max([float(np.max(np.abs(unk[i].x.array - snap[i]), initial=0.0))
                               for i in i_s], default=0.0))  # fmt: skip
            if o["dpm"] == "pi" and fv.faults is not None and i_p and i_s:
                fs_ = fv.faults
                of_ = fs_.dof[: fs_.n_own]
                s_o, s_c = snap[i_s[0]], fs_.s.x.array
                pi_o = snap[i_p[0]] + s_o * fs_._pc_of(s_o)
                pi_c = fs_.p.x.array + s_c * fs_._pc_of(s_c)
                dp = obs._max(float(np.max(np.abs(pi_c[of_] - pi_o[of_]), initial=0.0)))
            else:
                dp = obs._max(max([float(np.max(np.abs(unk[i].x.array - snap[i]), initial=0.0))
                                   for i in i_p], default=0.0))  # fmt: skip
            ratio = max(dg / tol["dgamma"], ds / tol["ds"], dp / tol["dp"])
            if ratio > 1.5 and h > 1e-2:
                fv._restore(snap)
                state["rejected"] += 1
                state["h"] = h * max(0.2, 0.9 / ratio)
                continue
            pre = {f"bo_{k}": v for k, v in fv.boundary_outflow().items()}
            fv.accept(h)
            state["steps"] += 1
            state["h"] = h * min(1.5, 0.9 / max(ratio, 1e-12))
            if abs(fv.t - nxt) < 1e-9 and nxt in events:
                state["h"] = min(state["h"], 1.0)
            masses = fv.masses()
            rec = {"t": fv.t, "dt": h, "it": r.iterations, "dgamma": dg, "ds": ds, "dp": dp,
                   "q": info["q"](fv.t)}  # fmt: skip
            rec |= obs.creep() | obs.mech() | obs.fields() | pre | obs.checks()
            rec["res_last"] = r.residuals[-1] if r.residuals else None
            rec["nfac"] = getattr(fv, "n_factorizations", 0)
            if getattr(fv, "salt_precip", None) is not None:
                sm = fv.salt_summary()  # per rank (owned cells): reduce
                for k in ("dissolved", "precipitate"):
                    rec[f"salt_{k}"] = comm.allreduce(sm[k])
                rec["salt_out"] = comm.allreduce(sm["out"])
                rec["salt_min_cell"] = comm.allreduce(sm["min_cell_precipitate"], op=MPI.MIN)
                y = getattr(fv, "yv", None)
                if y is not None:
                    n0 = fv.V0.dofmap.index_map.size_local
                    rec["sl_min"] = comm.allreduce(float(np.min(1.0 - fv.s.x.array[:n0])), op=MPI.MIN)
                if fv.faults is not None and fv.faults.dof.size:
                    rec["sl_min_F"] = comm.allreduce(
                        float(np.min(1.0 - fv.faults.s.x.array[fv.faults.dof])), op=MPI.MIN)
                else:
                    rec["sl_min_F"] = comm.allreduce(2.0, op=MPI.MIN)
            g = getattr(fv, "_cudss", None)
            if g is not None:
                rec["gpu"] = {"fallbacks": g.stats.fallbacks, "solves": g.stats.solves,
                              "res_last": g.stats.last_residual}  # fmt: skip
            cum = state["cum"]
            for k in ("b", "c"):
                if k in masses and f"bo_{k}" in rec:
                    net = -rec[f"bo_{k}"]
                    rec[f"M_{k}"] = masses[k]
                    rec[f"bal_{k}"] = (masses[k] - masses_prev[k]) - h * net
                    rec[f"thr_{k}"] = h * abs(rec[f"bo_{k}"])
                    cum[k] = cum.get(k, 0.0) + h * net
                    rec[f"cbal_{k}"] = (masses[k] - state["M0"][k]) - cum[k]
            masses_prev = masses
            rec["wall"] = state["wall_prev"] + time.perf_counter() - t_wall0
            rec["rejected"] = state["rejected"]
            if comm.rank == 0:
                with steps_file.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            if t_c0 is not None and not state["tC0_done"] and fv.t >= t_c0 - 1e-9:
                state["tC0_done"] = True
                state["wall_prev"] = rec["wall"]
                checkpoint(fv, out, rid, {"loop": state, "t": fv.t})
                t_wall0, last_ck = time.perf_counter(), time.perf_counter()
            elif time.perf_counter() - last_ck > CK_WALL:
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
    if comm.rank == 0:
        res = {"id": rid, "status": status, "t": fv.t, "loop": state,
               "core_hours": state["wall_prev"] * comm.size / 3600.0}  # fmt: skip
        (out / f"{rid}_result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        print(json.dumps(res, default=str))
    return 0 if status in ("complete", "stopped") else 1


def case_cref(o: dict[str, str]) -> int:
    """C-REF (S4): factor of the MD-ss steady-rate terms so that the axial creep strain of
    MD-ss equals that of MD at t_ref = 47 days on R0 (material point, triaxial stress
    control, 60 C, the R0 schedule). MD-ss is linear in the factor at constant stress, so one
    evaluation at factor 1 gives it; the check is recomputed with the factor."""
    from geosimux.driver.material_point import MaterialPointDriver
    from geosimux.loading.waveforms import Constant, PiecewiseLinear
    from geosimux.verification.plasticity_benchmarks import _run

    knots, _ = schedule("R0")
    kt = tuple(a for a, _ in knots)

    def run(model: Any) -> float:
        comps = ("xx", "yy", "zz", "yz", "xz", "xy")
        ch = {f"stress.{c}": Constant(0.0) for c in comps}
        ch["stress.xx"] = Constant(-SIG3)
        ch["stress.yy"] = Constant(-SIG3)
        ch["stress.zz"] = PiecewiseLinear(kt, tuple(-SIG3 - b for _, b in knots))
        drv = MaterialPointDriver(model, dict.fromkeys(comps, "stress"), ch,
                                  reference_temperature=T0)  # fmt: skip
        r = 1.0 / RAMP_RATE
        times = np.unique(np.concatenate([np.linspace(0.0, Q_A * r, 41),
                                          Q_A * r + HOLD * np.linspace(0.0, 1.0, 4001) ** 2]))
        res = _run(drv, times)
        return float(-np.asarray(res.array("eps_cr"))[-1][2, 2])

    e_md = run(make_law("M1"))
    e_ss1 = run(make_law("M0", factor=1.0))
    f = e_md / e_ss1
    e_ss = run(make_law("M0", factor=f))
    rec = {"t_ref_s": HOLD, "eps_md": e_md, "eps_ss_factor1": e_ss1, "factor": f,
           "eps_ss": e_ss, "rel_diff": abs(e_ss - e_md) / e_md, "md_set": MD_SET,
           "hosford": HOSFORD_A, "q_a": Q_A, "q_b": Q_B, "q_c": Q_C}  # fmt: skip
    CREF_FILE.parent.mkdir(parents=True, exist_ok=True)
    CREF_FILE.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        raise SystemExit(__doc__)
    o = options(argv[1:])
    return {"run": case_run, "cref": case_cref}[argv[0]](o)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
