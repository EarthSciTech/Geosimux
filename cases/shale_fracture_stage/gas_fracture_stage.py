"""Gas-shale fracture-stage cases (cyclic gas injection and production), one case per process.

Usage::

    python cases/shale_fracture_stage/gas_fracture_stage.py CASE OUT_DIR   # G1 … G8, mesh variants, 3D cases T1 … T4 …
    python cases/shale_fracture_stage/gas_fracture_stage.py --list

Writes OUT_DIR/CASE.json: the schedule-period history (end of every period) and a per-day
history of the fracture and well quantities, the run status and the solver statistics.
Illustrative parameters; a demonstration, not a validation.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

DAY = 86400.0
LX, LY, XF = 15.0, 90.0, 60.0
LZ, ZF = 30.0, 15.0
"""3D: half pay thickness and fracture half-height above the mid-plane z = 0."""
P0, T0, S0, B_BIOT = 30e6, 360.0, 45e6, 0.8
K_M, G_M, ALPHA = 15e9, 9e9, 1e-5
SIG_REF, N_S, Q_REF, EPS30 = 10e6, 3.0, 10e6, 1e-4
C_L2B, R0_L2B, TAU_R = 24.0, 5e-5, 60 * DAY
PRIMARY, INJ, SOAK, PROD, N_CYC = 180.0, 20.0, 10.0, 30.0, 5

CASES: dict[str, dict[str, Any]] = {
    "G1": {"level": "L1", "injectant": "CO2", "t_inj": 320.0},
    "G2": {"level": "L2b", "injectant": "CO2", "t_inj": 320.0},
    "G3": {"level": "L2b", "injectant": "CH4", "t_inj": 320.0},
    "G4": {"level": "L2b", "injectant": "CO2", "t_inj": 360.0},
    "G5": {"level": "L1", "injectant": "CH4", "t_inj": 320.0},
    "G2-dt": {"level": "L2b", "injectant": "CO2", "t_inj": 320.0, "dt_max": 0.5},
    "G2-h": {"level": "L2b", "injectant": "CO2", "t_inj": 320.0, "refine": 2},
    # mesh study
    "G1-h": {"level": "L1", "injectant": "CO2", "t_inj": 320.0, "refine": 2},
    "G1-h3": {"level": "L1", "injectant": "CO2", "t_inj": 320.0, "refine": 3},
    "G2-h3": {"level": "L2b", "injectant": "CO2", "t_inj": 320.0, "refine": 3},
    # graded-mesh retention study and lean/rich injectants
    "G2-gx15": {
        "level": "L2b",
        "injectant": "CO2",
        "t_inj": 320.0,
        "nx": 15,
        "ny": 45,
        "grade": 1.5,
    },
    "G2-gx30": {
        "level": "L2b",
        "injectant": "CO2",
        "t_inj": 320.0,
        "nx": 30,
        "ny": 45,
        "grade": 1.5,
    },
    "G2-gx60": {
        "level": "L2b",
        "injectant": "CO2",
        "t_inj": 320.0,
        "nx": 60,
        "ny": 45,
        "grade": 1.5,
    },
    "G2-gx30y90": {
        "level": "L2b",
        "injectant": "CO2",
        "t_inj": 320.0,
        "nx": 30,
        "ny": 90,
        "grade": 1.5,
    },
    "G1-gx60": {
        "level": "L1",
        "injectant": "CO2",
        "t_inj": 320.0,
        "nx": 60,
        "ny": 45,
        "grade": 1.5,
    },
    "G6": {"level": "L2b", "injectant": "LEAN", "t_inj": 320.0},
    "G7": {"level": "L2b", "injectant": "RICH", "t_inj": 360.0, "bhp": 15e6},
    "G8": {"level": "L2b", "injectant": "CH4", "t_inj": 360.0, "bhp": 15e6},
}
# limited w reconstruction (R-4): the §12.1 X-series with w_scheme "vanleer"
for _nx in (15, 30, 60):
    CASES[f"G2-gx{_nx}-vl"] = {**CASES[f"G2-gx{_nx}"], "w_scheme": "vanleer"}
# 3D fracture-stage cases (fixed before any run): graded x (γ 1.5), Q1 mechanics
_T3D = {"dim": 3, "nx": 10, "ny": 30, "nz": 10, "grade": 1.5, "degree": 1, "solver": "mumps"}
CASES.update(
    {
        "T1": {**_T3D, "level": "L1", "injectant": "CO2", "t_inj": 320.0},
        "T2": {**_T3D, "level": "L2b", "injectant": "CO2", "t_inj": 320.0},
        "T3": {**_T3D, "level": "L2b", "injectant": "CH4", "t_inj": 320.0},
        "T4": {**_T3D, "level": "L2b", "injectant": "CO2", "t_inj": 360.0},
        "T2-dt": {**_T3D, "level": "L2b", "injectant": "CO2", "t_inj": 320.0, "dt_max": 0.5},
        "T2-h": {
            **_T3D,
            "nx": 15,
            "ny": 45,
            "nz": 15,
            "level": "L2b",
            "injectant": "CO2",
            "t_inj": 320.0,
        },
        "T1-h": {
            **_T3D,
            "nx": 15,
            "ny": 45,
            "nz": 15,
            "level": "L1",
            "injectant": "CO2",
            "t_inj": 320.0,
        },
        # 2D with the 3D element degree and x-grading: separates degree from dimension
        "G2-q1": {
            "level": "L2b",
            "injectant": "CO2",
            "t_inj": 320.0,
            "degree": 1,
            "nx": 10,
            "ny": 30,
            "grade": 1.5,
        },
        "G1-q1": {
            "level": "L1",
            "injectant": "CO2",
            "t_inj": 320.0,
            "degree": 1,
            "nx": 10,
            "ny": 30,
            "grade": 1.5,
        },
    }
)
BATCH_A3 = ("G1", "G2", "G3", "G4", "G5", "G2-dt", "G2-h")
"""Main cases; ``--list`` prints these (the other keys of ``CASES`` are mesh, time-step and injectant variants)."""


def creep_rates() -> tuple[float, float]:
    """A₁ (L1) and A₂ (L2b) with the same 30-day creep strain at q = Q_REF."""
    t30 = 30 * DAY
    a1 = EPS30 / ((Q_REF / SIG_REF) ** N_S * t30)
    g = (1.0 + EPS30 / R0_L2B) ** (C_L2B + 1.0) - 1.0
    a2 = g * R0_L2B / ((C_L2B + 1.0) * (Q_REF / SIG_REF) ** N_S * t30)
    return a1, a2


def schedule(t_inj: float, w_inj: float, bhp: float = 10e6, rate: float = 2e-4) -> list[Any]:
    from geosimux.coupling.flow_models.shale_wells import WellPeriod

    out = [WellPeriod(PRIMARY * DAY, "producer", "bhp", bhp)]
    t = PRIMARY
    for _ in range(N_CYC):
        t += INJ
        out.append(
            WellPeriod(
                t * DAY, "injector", "rate", rate, limit=42e6, w_inj=w_inj, temperature=t_inj
            )
        )
        t += SOAK
        out.append(WellPeriod(t * DAY, "injector", "shut"))
        t += PROD
        out.append(WellPeriod(t * DAY, "producer", "bhp", bhp))
    return out


def build(name: str) -> Any:
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from geosimux.constitutive.hardening import MultiplicativeHardening
    from geosimux.constitutive.norton import NortonPerzyna
    from geosimux.constitutive.parameters import (
        CreepParameters,
        MultiplicativeHardeningParameters,
        ThermoElasticParameters,
    )
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
    )
    from geosimux.coupling.flow_models.shale_wells import Well
    from geosimux.fluids.adsorption import Langmuir
    from geosimux.fluids.gas_mixture import BinaryGas
    from geosimux.fluids.gas_tables import GasPairTables
    from geosimux.fractures.proppant import ContactCreep, ProppantPack
    from geosimux.verification.multiphase_benchmarks import _facet_tags

    c = CASES[name]
    ref = int(c.get("refine", 1))
    nx, ny = int(c.get("nx", 15 * ref)), int(c.get("ny", 45 * ref))
    dim = int(c.get("dim", 2))
    eps = 1e-9
    if dim == 2:
        msh = dmesh.create_rectangle(
            MPI.COMM_SELF,
            [[0.0, 0.0], [LX, LY]],
            [nx, ny],
            dmesh.CellType.quadrilateral,
        )
        in_frac = lambda x: np.isclose(x[0], 0.0) & (x[1] <= XF + eps)  # noqa: E731
        beyond = lambda x: np.isclose(x[0], 0.0) & (x[1] >= XF - eps)  # noqa: E731
    else:
        msh = dmesh.create_box(
            MPI.COMM_SELF,
            [[0.0, 0.0, 0.0], [LX, LY, LZ]],
            [nx, ny, int(c["nz"])],
            dmesh.CellType.hexahedron,
        )
        in_frac = lambda x: (  # noqa: E731
            np.isclose(x[0], 0.0) & (x[1] <= XF + eps) & (x[2] <= ZF + eps)
        )
        beyond = lambda x: (  # noqa: E731
            np.isclose(x[0], 0.0) & ((x[1] >= XF - eps) | (x[2] >= ZF - eps))
        )
    if "grade" in c:  # x = L_X (ξ/L_X)^γ, refined towards the fracture
        g = msh.geometry.x
        g[:, 0] = LX * (g[:, 0] / LX) ** float(c["grade"])
    markers = {
        3: in_frac,
        7: beyond,
        4: lambda x: np.isclose(x[0], LX),
        5: lambda x: np.isclose(x[1], 0.0),
        6: lambda x: np.isclose(x[1], LY),
    }
    if dim == 3:
        markers[8] = lambda x: np.isclose(x[2], 0.0)
        markers[9] = lambda x: np.isclose(x[2], LZ)
    ft = _facet_tags(msh, markers)
    a1, a2 = creep_rates()
    el = ThermoElasticParameters(
        bulk_modulus=K_M, shear_modulus=G_M, thermal_expansion=3.0 * ALPHA, t_ref=T0
    )
    if c["level"] == "L1":
        model: Any = NortonPerzyna(el, CreepParameters(a1, N_S, sigma_ref=SIG_REF))
        contact = ContactCreep(1e-9, 3.0, 100e6, h_r=0.0, c_l=1.0)
    else:
        model = MultiplicativeHardening(
            el,
            CreepParameters(a2, N_S, sigma_ref=SIG_REF),
            isotropic=MultiplicativeHardeningParameters(c=C_L2B, r0=R0_L2B, tau_r=TAU_R),
        )
        contact = ContactCreep(1e-9, 3.0, 100e6, h_r=2e9, r_sat=400e6, tau_r=30 * DAY, c_l=1.0)
    pack = ProppantPack(3e-4, 3.0, 0.35, 70e9, 0.2, 15e9, 0.25, hardness=0.5e9, creep=contact)
    inj = c["injectant"]
    # lean/rich groups adsorb with the CH4 isotherm and strain; the CO2 and
    # CH4 cases keep the A-3 set-up (with w_inj = 0 the I isotherm of CH4 injection is unused)
    ads = {
        "R": Langmuir.heller_zoback("Barnett 31", "CH4"),
        "I": Langmuir.heller_zoback("Barnett 31", "CH4" if inj in ("LEAN", "RICH") else "CO2"),
    }
    mech = ShaleMechanics(
        [
            ShaleSkeleton(
                K_M,
                G_M,
                biot=B_BIOT,
                biot_modulus=50e9,
                thermal_expansion=ALPHA,
                model=model,
                adsorption_strain=(0.004, 0.004 if inj in ("LEAN", "RICH") else 0.012),
            )
        ],
        displacement_bcs=[
            ShaleDisplacementBC(7, 0),
            ShaleDisplacementBC(4, 0),
            ShaleDisplacementBC(5, 1),
            *([ShaleDisplacementBC(8, 2)] if dim == 3 else []),
        ],
        initial_effective_stress=-(S0 - B_BIOT * P0) * np.eye(3),
        degree=int(c.get("degree", 2)),
    )
    if inj in ("LEAN", "RICH"):
        import make_shale_gas_tables as mt

        x_inj = mt.hamdi_injectant(inj.lower())
        x_inj = {k: v for k, v in x_inj.items() if k != "nC10H22"}  # PR set lacks n-decane
        tot = sum(x_inj.values())
        gas = BinaryGas(
            {"CH4": 1.0},
            {k: v / tot for k, v in x_inj.items()},
            tables=GasPairTables(f"CH4-{inj}"),
        )
        w_inj = 1.0
    else:
        gas = BinaryGas({"CH4": 1.0}, {"CO2": 1.0}, tables=GasPairTables("CH4-CO2"))
        w_inj = 1.0 if inj == "CO2" else 0.0
    sh = ShaleFV(
        msh,
        [
            ShaleRegion(
                (1e-19,) * dim,
                0.06,
                s_wi=0.3,
                adsorption=ads,
                slip_factor=0.5e6,
                conductivity=2.0,
                solid_heat_capacity=900.0,
                perm_exponent=3.0,
            )
        ],
        gas,
        facet_tags=ft,
        temperature=T0,
        thermal=ShaleThermal(),
        diffusivity=1e-8,
        wells=[
            Well(
                "W",
                # 3D: the same rate per unit fracture height, over the half-height Z_F
                schedule(
                    c["t_inj"], w_inj, float(c.get("bhp", 10e6)), 2e-4 * (ZF if dim == 3 else 1.0)
                ),
                fracture_tag=3,
                point=(0.0,) * dim,
            )
        ],
        fractures=[
            ShaleFracture(
                3, pack, S0, ShaleRegion((1.0,) * dim, 0.35, conductivity=3.0), coupled=True
            )
        ],
        mechanics=mech,
        newton=ShaleNewton(
            tol=1e-9,
            max_iter=25,
            linear_solver=str(c.get("solver", "auto")),
            equilibrate=bool(c.get("equilibrate", False)),
            lu_reuse=bool(c.get("lu_reuse", False)),
        ),
        w_scheme=str(c.get("w_scheme", "upwind")),
    )
    sh.set_initial(P0, 0.0, temperature=T0)
    return sh


def snapshot(sh: Any) -> dict[str, Any]:
    fr = sh.fractures[0]
    seg = sh.f_seg[0]
    y = sh.xc[seg, 1]
    zc = sh.xc[seg, 2] if sh.xc.shape[1] == 3 else np.zeros_like(y)
    a, sig, _ = sh._coupled_state(0)
    st = sh.f_state[0]
    d = sh._cell()
    cond = d["cond"].v[seg] / 0.5  # full conductivity (the element holds half)
    length = sh.f_len[0]
    # root: next to the well; mid: half-length at the lowest z (mid-height in 3D)
    i_root = int(np.argmin(np.hypot(y, zc)))
    i_mid = int(np.argmin(np.hypot(y - 0.5 * XF, zc)))
    h_c = st.h_c(fr.pack)
    hist = sh.wells[0].history[-1] if sh.wells[0].history else {}
    return {
        "t_day": sh.t / DAY,
        "mode": hist.get("mode"),
        "p_w": float(sh.pw[0]),
        "C_mean": float(np.sum(cond * length) / np.sum(length)),
        "a_mean": float(np.sum(a * length) / np.sum(length)),
        "sigma_n_root": float(sig[i_root]),
        "sigma_n_mid": float(sig[i_mid]),
        "h_p_root": float(st.h_p[i_root]),
        "h_c_root": float(h_c[i_root]),
        "h_p_mid": float(st.h_p[i_mid]),
        "h_c_mid": float(h_c[i_mid]),
        "p_frac_mean": float(np.mean(sh.p[seg])),
        "T_frac_min": float(np.min(sh.T[seg])),
        "well_in": dict(sh.well_in[0]),
        "masses": sh.masses(),
    }


def main(name: str, out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = CASES[name]
    dt_max = float(c.get("dt_max", 1.0)) * DAY
    t_wall = time.time()
    status, msg = "completed", ""
    periods: list[dict[str, Any]] = []
    daily: list[dict[str, Any]] = []
    try:
        sh = build(name)
        ends = sh.breakpoints()
        t_end = ends[-1]
        t = 0.0
        while t < t_end - 1.0:
            t = min(t + DAY, t_end)
            sh.run(t, dt_max, dt_min=60.0)
            snap = snapshot(sh)
            daily.append(snap)
            if any(abs(t - e) < 1.0 for e in ends):
                periods.append(snap)
    except Exception as exc:  # report, do not hide (failed runs give no metrics)
        status, msg = "failed", f"{type(exc).__name__}: {exc}"[:500]
    res = {
        "case": name,
        "config": c,
        "status": status,
        "message": msg,
        "wall_s": time.time() - t_wall,
        "creep_rates": dict(zip(("A1", "A2"), creep_rates(), strict=True)),
        "periods": periods,
        "daily": daily,
    }
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"{name}: {status} {msg} days={len(daily)} wall={res['wall_s']:.0f}s")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        print(" ".join(BATCH_A3))
        sys.exit(0)
    sys.exit(main(sys.argv[1], sys.argv[2]))
