"""Oil-shale fracture-stage cases with the Duvernay fluid and gas dissolution.

Usage::

    python cases/shale_fracture_stage/oil_fracture_stage.py CASE OUT_DIR      # CASE in O1, O2, O3, O2-dt, O2-h, O1-h
    python cases/shale_fracture_stage/oil_fracture_stage.py --list

Writes OUT_DIR/CASE.json as ``cases/shale_fracture_stage/gas_fracture_stage.py`` (period and per-day histories, status)
with the dissolved and free injectant and the oil produced. Illustrative parameters; a
demonstration, not a validation.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import gas_fracture_stage as gc  # noqa: E402

DAY = gc.DAY
T_RES = (230.0 - 32.0) / 1.8 + 273.15
P0 = 8700.0 * 6894.757293168
S0 = 75e6
R0_DISSOLVED = 0.4325
"""r_R of the reservoir fluid at p_b (T-1)."""
BHP_PROD, INJ_LIMIT = 10e6, 18e6

CASES: dict[str, dict[str, Any]] = {
    "O1": {"level": "L1", "injectant": "CO2"},
    "O2": {"level": "L2b", "injectant": "CO2"},
    "O3": {"level": "L2b", "injectant": "LEAN"},
    "O2-dt": {"level": "L2b", "injectant": "CO2", "dt_max": 0.5},
    "O2-h": {"level": "L2b", "injectant": "CO2", "refine": 2},
    "O1-h": {"level": "L1", "injectant": "CO2", "refine": 2},
}


def schedule() -> list[Any]:
    from geosimux.coupling.flow_models.shale_wells import WellPeriod

    out = [WellPeriod(gc.PRIMARY * DAY, "producer", "bhp", BHP_PROD)]
    t = gc.PRIMARY
    for _ in range(gc.N_CYC):
        t += gc.INJ
        out.append(WellPeriod(t * DAY, "injector", "rate", 2e-4, limit=INJ_LIMIT, w_inj=1.0))
        t += gc.SOAK
        out.append(WellPeriod(t * DAY, "injector", "shut"))
        t += gc.PROD
        out.append(WellPeriod(t * DAY, "producer", "bhp", BHP_PROD))
    return out


def _gas(injectant: str) -> Any:
    """R–I gas: density and enthalpy from the pair tables; viscosity and
    fugacities from the PR component model, which lacks n-decane (the C8–C12 lump, 0.06 % of R and
    0.001 % of lean gas: dropped there and renormalised)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import make_shale_gas_tables as mt

    from geosimux.fluids.gas_mixture import BinaryGas
    from geosimux.fluids.gas_tables import GasPairTables

    def drop(x: dict[str, float]) -> dict[str, float]:
        y = {k: v for k, v in x.items() if k != "nC10H22"}
        s = sum(y.values())
        return {k: v / s for k, v in y.items()}

    res_f, inj_f = mt.PAIR_DEFS[f"R-{injectant}"]
    return BinaryGas(
        drop(res_f("C3H8")), drop(inj_f("C3H8")), tables=GasPairTables(f"R-{injectant}")
    )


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
        ShaleDissolution,
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
    )
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
    )
    from geosimux.coupling.flow_models.shale_wells import Well
    from geosimux.fluids.oil import OilModel
    from geosimux.fluids.oil_eos import load_oil_solubility
    from geosimux.fractures.proppant import ContactCreep, ProppantPack
    from geosimux.multiphase import BrooksCorey
    from geosimux.verification.multiphase_benchmarks import _facet_tags

    c = CASES[name]
    ref = int(c.get("refine", 1))
    msh = dmesh.create_rectangle(
        MPI.COMM_SELF,
        [[0.0, 0.0], [gc.LX, gc.LY]],
        [15 * ref, 45 * ref],
        dmesh.CellType.quadrilateral,
    )
    eps = 1e-9
    ft = _facet_tags(
        msh,
        {
            3: lambda x: np.isclose(x[0], 0.0) & (x[1] <= gc.XF + eps),
            7: lambda x: np.isclose(x[0], 0.0) & (x[1] >= gc.XF - eps),
            4: lambda x: np.isclose(x[0], gc.LX),
            5: lambda x: np.isclose(x[1], 0.0),
            6: lambda x: np.isclose(x[1], gc.LY),
        },
    )
    a1, a2 = gc.creep_rates()
    el = ThermoElasticParameters(
        bulk_modulus=gc.K_M, shear_modulus=gc.G_M, thermal_expansion=3.0 * gc.ALPHA, t_ref=T_RES
    )
    if c["level"] == "L1":
        model: Any = NortonPerzyna(el, CreepParameters(a1, gc.N_S, sigma_ref=gc.SIG_REF))
        contact = ContactCreep(1e-9, 3.0, 100e6, h_r=0.0, c_l=1.0)
    else:
        model = MultiplicativeHardening(
            el,
            CreepParameters(a2, gc.N_S, sigma_ref=gc.SIG_REF),
            isotropic=MultiplicativeHardeningParameters(c=gc.C_L2B, r0=gc.R0_L2B, tau_r=gc.TAU_R),
        )
        contact = ContactCreep(1e-9, 3.0, 100e6, h_r=2e9, r_sat=400e6, tau_r=30 * DAY, c_l=1.0)
    pack = ProppantPack(3e-4, 3.0, 0.35, 70e9, 0.2, 15e9, 0.25, hardness=0.5e9, creep=contact)
    mech = ShaleMechanics(
        [
            ShaleSkeleton(
                gc.K_M,
                gc.G_M,
                biot=gc.B_BIOT,
                biot_modulus=50e9,
                thermal_expansion=gc.ALPHA,
                model=model,
            )
        ],
        displacement_bcs=[
            ShaleDisplacementBC(7, 0),
            ShaleDisplacementBC(4, 0),
            ShaleDisplacementBC(5, 1),
        ],
        initial_effective_stress=-(S0 - gc.B_BIOT * P0) * np.eye(3),
    )
    gas = _gas(c["injectant"])
    sol = load_oil_solubility(ROOT / "data/oil_tables/duvernay/oil_solubility.json", extend=True)
    diss = ShaleDissolution(
        solubility={"R": sol["R"], "I": sol[c["injectant"]]},
        molar_mass=(float(gas.molar_mass(0.0)), float(gas.molar_mass(1.0))),
    )
    law = BrooksCorey(5e4, 2.0, s_lr=0.1, s_gr=0.05)
    sh = ShaleFV(
        msh,
        [
            ShaleRegion(
                (1e-19, 1e-19),
                0.06,
                s_wi=0.3,
                law=law,
                capillarity=False,
                conductivity=2.0,
                solid_heat_capacity=900.0,
                perm_exponent=3.0,
            )
        ],
        gas,
        OilModel.from_data(49.14, 0.85),
        facet_tags=ft,
        temperature=T_RES,
        diffusivity=1e-8,
        wells=[Well("W", schedule(), fracture_tag=3, point=(0.0, 0.0))],
        fractures=[
            ShaleFracture(
                3,
                pack,
                S0,
                ShaleRegion((1.0, 1.0), 0.35, law=law, capillarity=False, conductivity=3.0),
                coupled=True,
            )
        ],
        mechanics=mech,
        newton=ShaleNewton(tol=1e-9, max_iter=25),
        dissolution=diss,
    )
    sh.set_initial(P0, 0.0, s_g=0.0, r_R=R0_DISSOLVED, r_I=0.0)
    return sh


def snapshot(sh: Any) -> dict[str, Any]:
    out = gc.snapshot(sh)
    d = sh._cell()
    so_ro = d["phi"].v * d["so"].v * d["ro"].v * sh.vol
    sg_rg = d["phi"].v * d["sg"].v * d["rg"].v * sh.vol
    out["I_dissolved"] = float(np.sum(so_ro * d["xo"]["I"].v))
    out["I_free"] = float(np.sum(sg_rg * d["w"].v))
    out["sg_max"] = float(np.max(sh.sg))
    return out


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
    except Exception as exc:  # report, do not hide
        status, msg = "failed", f"{type(exc).__name__}: {exc}"[:500]
    res = {
        "case": name,
        "config": c,
        "status": status,
        "message": msg,
        "wall_s": time.time() - t_wall,
        "periods": periods,
        "daily": daily,
    }
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"{name}: {status} {msg} days={len(daily)} wall={res['wall_s']:.0f}s")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        print(" ".join(CASES))
        sys.exit(0)
    sys.exit(main(sys.argv[1], sys.argv[2]))
