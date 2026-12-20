"""Application B, case set B-I: CO₂ injection below an Opalinus Clay caprock,
intact or cut by a fault with Mont Terri main-fault properties, continuous or cyclic injection,
caprock levels L0, L1 and L2b-E.

The model is the Stage I model (`co2_faulted_caprock` design v2) configured through
its optional ``CASE`` keys with the cited data of :mod:`geosimux.materials.co2_caprock_b`.

Run:      ``python -m geosimux.applications.co2_caprock_b B-flt-cyc-L2bE --out DIR``
Analyse:  ``python -m geosimux.applications.co2_caprock_b --analyse DIR``
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.applications import co2_faulted_caprock as I
from geosimux.materials import co2_caprock_b as B

DAY = 86400.0
PERIOD = 60.0 * DAY
"""Cyclic schedule: 30 days at 2q, 30 days off."""
N_CYCLES = 6
T_INJ = N_CYCLES * PERIOD
"""Injection ends at 360 days in both schedules, so that the injected mass is equal."""
RATE = 0.01 / 50.0
"""CO₂ injection rate q_B [kg/(m² s)] over the 50 m reservoir face, i.e. 0.01 kg/(s m): a
quarter of Stage I's, so that the cyclic on-rate 2q_B keeps the reservoir overpressure near
4 MPa, below half the minimum effective horizontal stress (item 4)."""
LEVELS = {"L0": "opa_hed_L0", "L1": "opa_hed_L1", "L2bE": "opa_hed_L2bE"}
LEVELS_II = {"L1P-pe": "opa_hed_L1P_pe", "L2bP-pe": "opa_hed_L2bP_pe", "L2bE-R": "opa_hed_L2bE_R"}
"""Set B-II levels: damage with EDZ permeability, and a recovery sensitivity."""
FRACTURES = ((150.0, -1050.0, -1000.0), (300.0, -1050.0, -1000.0), (450.0, -1050.0, -1000.0))
"""Set B-II vertical hydraulic fractures (x, z0, z1) [m]."""


def _hydraulic_aperture(t_hyd: float) -> float:
    """a_h = (12 T μ/(ρ g))^{1/3} [m] of a cubic-law fault with transmissivity T [m²/s]."""
    return (12.0 * t_hyd * B.MU_W / (B.RHO_W * B.G)) ** (1.0 / 3.0)


SIGMA_N_OPEN = 3.0e6
"""Effective normal stress released at the CS-D opening [Pa] `[CHOICE]`: the opening pressure
4.5–4.8 MPa less an in-situ pore pressure of 0.3–2 MPa (not reported) gives 2.6–4.3 MPa
."""


def fault_hydraulic_ratio() -> float:
    """r = Δa_h/Δa_m: the CS-D transmissivity rise (pre-opening mean → after opening) for a
    mechanical opening SIGMA_N_OPEN/k_n."""
    f = B.MAIN_FAULT
    a0 = _hydraulic_aperture(0.5 * sum(f.transmissivity_before))
    a1 = _hydraulic_aperture(f.transmissivity_after)
    return (a1 - a0) / (SIGMA_N_OPEN / f.normal_stiffness)


def fault_mechanical_aperture() -> float:
    """a₀ = a_h,0/r: the initial hydraulic aperture equals that of the mean CS-D pre-opening
    transmissivity."""
    t = 0.5 * sum(B.MAIN_FAULT.transmissivity_before)
    return _hydraulic_aperture(t) / fault_hydraulic_ratio()


def cyclic_factor(t: float) -> float:
    """Rate factor of the cyclic schedule at the step end t: 2 in (kP, kP + P/2], else 0."""
    phase = (t * (1.0 - 1e-12)) / PERIOD
    return 2.0 if phase - math.floor(phase) < 0.5 else 0.0


def configure() -> None:
    """Set the Stage I CASE keys to the application B data (idempotent)."""
    from geosimux.verification.creep_benchmarks import CAPROCKS

    cap, f = B.CAPROCK, B.MAIN_FAULT
    I.CASE.update(
        {
            "k_cap": cap.permeability,
            "bc_cap": (cap.entry_pressure, cap.pore_size_index, cap.residual_liquid, 0.0),
            # Gens et al. (2007), the branch files; the fault mechanics need one Biot
            # coefficient, so the synthetic reservoir takes it too
            "biot": 0.6,
            "biot_cap": 0.6,
            "thermal_cap": (2700.0, 840.0, 2.454),  # ρ_s, c_s, λ_s of the branch files
            "mu": f.friction_static,
            "tau_ratio": 0.87 * f.friction_static,
            "fault_kn": f.normal_stiffness,
            "fault_kt": f.shear_stiffness,
            "fault_tan_dil": f.tan_dilation_range[0],
            "fault_a0": fault_mechanical_aperture(),
            "fault_a_res": 0.1 * fault_mechanical_aperture(),
            "fault_h_ratio": fault_hydraulic_ratio(),
            "bc_fault": (B.SHEAR_ZONE.entry_pressure, 2.0, 0.2, 0.0),
            "fault_kperp": B.SHEAR_ZONE.permeability,
            "t_inj": T_INJ,
            "rate": RATE,
            "fractures": FRACTURES,
            "y1": Y1,
            "ny": NY,
            "frac_a": _hydraulic_aperture(0.5 * sum(f.transmissivity_before)),
        }
    )
    for name, stem in (LEVELS | LEVELS_II).items():
        CAPROCKS[f"OPA-{name}"] = f"clay/{stem}.yaml"


VARIANTS: dict[str, dict[str, Any]] = {}
for _med in ("int", "flt"):
    for _sch in ("cont", "cyc"):
        for _lev in LEVELS:
            VARIANTS[f"B-{_med}-{_sch}-{_lev}"] = {
                "thermal": "cold", "mech": _med == "flt", "cap": f"OPA-{_lev}",
                "intact": _med == "int", "schedule": _sch, "refine": 2,
            }  # fmt: skip
for _sch in ("cont", "cyc"):
    VARIANTS[f"B-flt-{_sch}-L2bE-dt"] = dict(VARIANTS[f"B-flt-{_sch}-L2bE"], dt_factor=0.5)
    VARIANTS[f"B-flt-{_sch}-L2bE-h"] = dict(VARIANTS[f"B-flt-{_sch}-L2bE"], refine=4)
SET_I = tuple(VARIANTS)
# set B-II
for _sch in ("cont", "cyc"):
    for _lev in ("L1", "L2bE"):
        VARIANTS[f"B-frc-{_sch}-{_lev}"] = dict(VARIANTS[f"B-int-{_sch}-{_lev}"], fractures=True)
    for _lev in LEVELS_II:
        VARIANTS[f"B-flt-{_sch}-{_lev}"] = dict(VARIANTS[f"B-flt-{_sch}-L2bE"], cap=f"OPA-{_lev}")
SET_II = tuple(k for k in VARIANTS if k not in SET_I)
# set B-III: 3D extrusion with a limited injection width, and 2D coarse partners
Y1, NY, W_INJ = 400.0, 10, 100.0
NEWTON_3D = {"r_floor": 1e-7}
"""3D Newton: the energy residual stagnates at 5e-8 (scaled) with converged updates (|δp| < 1e-6 Pa,
|δu| ~ 1e-15 m) in the smoke run, above the default floor 1e-8."""
for _sch in ("cont", "cyc"):
    for _lev in ("L1", "L2bE"):
        _base = VARIANTS[f"B-flt-{_sch}-{_lev}"]
        VARIANTS[f"B3D-flt-{_sch}-{_lev}"] = dict(_base, dim=3, refine=1, w_inj=W_INJ,
                                                  newton=NEWTON_3D)  # fmt: skip
        VARIANTS[f"B-flt-{_sch}-{_lev}-c"] = dict(_base, refine=1)
VARIANTS["B3D-0-full"] = dict(VARIANTS["B-flt-cont-L1"], dim=3, refine=1, w_inj=Y1,
                              newton=NEWTON_3D)  # fmt: skip
SET_III = tuple(k for k in VARIANTS if k not in SET_I and k not in SET_II and k != "B3D-0-full")


def prepare(variant: str) -> None:
    """Configure CASE for one variant and register it with the Stage I runner."""
    configure()
    v = VARIANTS[variant]
    if v["schedule"] == "cyc":
        I.CASE["schedule"] = cyclic_factor
        bps = [k * 0.5 * PERIOD for k in range(1, 2 * N_CYCLES + 1)]
    else:
        I.CASE.pop("schedule", None)
        bps = [T_INJ]
    I.CASE["breakpoints"] = (*bps, I.CASE["t_end"])
    I.VARIANTS[variant] = v


def run(variant: str, out: Path | None = None, **kw: Any) -> dict[str, Any]:
    prepare(variant)
    return I.run(variant, out, **kw)


# ============================================================================ analysis
def _at_end(rec: dict[str, Any], key: str) -> float:
    return float(rec["history"][-1][key])


def _slip_increments(rec: dict[str, Any]) -> list[float]:
    """Slip increment over each injection period of the cyclic schedule."""
    h = rec["history"]
    out = []
    for k in range(N_CYCLES):
        t0, t1 = k * PERIOD, k * PERIOD + 0.5 * PERIOD
        s0 = max([r.get("slip_max", 0.0) for r in h if r["t"] <= t0 * (1 + 1e-9)], default=0.0)
        s1 = max([r.get("slip_max", 0.0) for r in h if r["t"] <= t1 * (1 + 1e-9)], default=0.0)
        out.append(s1 - s0)
    return out


def analyse(out_dir: Path) -> dict[str, Any]:
    recs = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(out_dir.glob("B-*.json"))
        if not p.stem.endswith(("_partial", "_latest", "_collapse", "_latest_record"))
    }
    done = {k: r for k, r in recs.items() if not r.get("partial")}
    m = {k: _at_end(r, "co2_above_cap_base_matrix") for k, r in done.items()}
    res: dict[str, Any] = {"completed": sorted(done), "M_cap": m}
    psi = {}
    for med in ("int", "flt", "frc"):
        for lev in (*LEVELS, *LEVELS_II):
            a, b = f"B-{med}-cyc-{lev}", f"B-{med}-cont-{lev}"
            if a in m and b in m and m[b] > 0.0:
                psi[f"{med}-{lev}"] = m[a] / m[b]
    res["Psi"] = psi

    def d_of(sfx: str) -> float | None:
        a, b = f"B-flt-cyc-L2bE{sfx}", f"B-flt-cont-L2bE{sfx}"
        if a in m and b in m and "flt-L1" in psi and m[b] > 0.0:
            return m[a] / m[b] - psi["flt-L1"]
        return None

    d, d_dt, d_h = d_of(""), d_of("-dt"), d_of("-h")
    u = None
    if d is not None and d_dt is not None and d_h is not None:
        u = max(abs(d - d_dt), abs(d - d_h))
    hb1: dict[str, Any] = {"D_flt": d, "D_dt": d_dt, "D_h": d_h, "U": u}
    if d is not None and u is not None:
        hb1["supported_flt"] = bool(abs(d) > 2.0 * u)
    if "int-L2bE" in psi and "int-L1" in psi:
        hb1["D_int"] = psi["int-L2bE"] - psi["int-L1"]
    res["H-B1"] = hb1
    # set B-II, each against the B-I faulted U
    two_u = None if u is None else 2.0 * u
    hb1f: dict[str, Any] = {}
    if "frc-L2bE" in psi and "frc-L1" in psi:
        dfrc = psi["frc-L2bE"] - psi["frc-L1"]
        hb1f = {"D_frc": dfrc, "supported": None if two_u is None else bool(abs(dfrc) > two_u)}
    res["H-B1-frc"] = hb1f
    fmax = {k: max(h.get("k_factor_max", 1.0) for h in r["history"]) for k, r in done.items()}
    damaged = any(v > 1.01 for k, v in fmax.items() if k.endswith("-pe"))
    hb3: dict[str, Any] = {"factor_max": {k: v for k, v in fmax.items() if k.endswith("-pe")},
                           "testable": damaged}  # fmt: skip
    if damaged and "flt-L2bP-pe" in psi and "flt-L2bE" in psi:
        dd = psi["flt-L2bP-pe"] - psi["flt-L2bE"]
        hb3 |= {"difference": dd, "supported": None if two_u is None else bool(abs(dd) > two_u)}
    res["H-B3"] = hb3

    # set B-III: H-B1-3D
    def d_pair(fmt: str) -> float | None:
        vals = []
        for lev in ("L2bE", "L1"):
            a, b = fmt.format(sch="cyc", lev=lev), fmt.format(sch="cont", lev=lev)
            if a not in m or b not in m or m[b] <= 0.0:
                return None
            vals.append(m[a] / m[b])
        return vals[0] - vals[1]

    d3, d2c = d_pair("B3D-flt-{sch}-{lev}"), d_pair("B-flt-{sch}-{lev}-c")
    hb13: dict[str, Any] = {"D_3D": d3, "D_2D_coarse": d2c}
    if d3 is not None and d2c is not None and d is not None and u is not None:
        u3 = max(u, abs(d2c - d))
        hb13 |= {"U_3D": u3, "supported": bool(abs(d3) > 2.0 * u3), "D_3D_minus_2D": d3 - d2c}
    res["H-B1-3D"] = hb13
    if "flt-L2bE-R" in psi and "flt-L2bE" in psi:
        res["recovery_sensitivity"] = {"difference": psi["flt-L2bE-R"] - psi["flt-L2bE"],
                                       "two_U": two_u}  # fmt: skip
    # H-B2: slip ratio cycle 6 / cycle 1
    hb2: dict[str, Any] = {}
    for lev in ("L1", "L2bE"):
        k = f"B-flt-cyc-{lev}"
        if k in done:
            inc = _slip_increments(done[k])
            hb2[lev] = {"increments": inc, "ratio": inc[-1] / inc[0] if inc[0] > 1e-6 else None}
    testable = all(hb2.get(lev, {}).get("ratio") is not None for lev in ("L1", "L2bE"))
    hb2["testable"] = testable
    if testable:
        rs = [hb2["L2bE"]["ratio"]]
        for sfx in ("-dt", "-h"):
            k = f"B-flt-cyc-L2bE{sfx}"
            if k in done:
                inc = _slip_increments(done[k])
                rs.append(inc[-1] / inc[0] if inc[0] > 1e-6 else float("nan"))
        u_r = float(np.nanmax(np.abs(np.array(rs[1:]) - rs[0]))) if len(rs) > 1 else None
        hb2["U_r"] = u_r
        if u_r is not None:
            hb2["supported"] = bool(hb2["L2bE"]["ratio"] < hb2["L1"]["ratio"] - 2.0 * u_r)
    res["H-B2"] = hb2
    # H-B4 (control): the 2-year cooling front of cyclic and continuous runs within 10 %
    front = {k: _at_end(r, "cool_front_x") for k, r in done.items() if "cool_front_x" in
             r["history"][-1]}  # fmt: skip
    hb4: dict[str, Any] = {}
    for med in ("int", "flt", "frc"):
        for lev in (*LEVELS, *LEVELS_II):
            a, b = f"B-{med}-cyc-{lev}", f"B-{med}-cont-{lev}"
            if a in front and b in front and front[b] > 0.0:
                rel = abs(front[a] - front[b]) / front[b]
                hb4[f"{med}-{lev}"] = {"cyc": front[a], "cont": front[b], "rel": rel,
                                       "same": bool(rel <= 0.10)}  # fmt: skip
    res["H-B4"] = hb4
    res["aperture_max"] = {k: max(h.get("aperture_max", 0.0) for h in r["history"])
                           for k, r in done.items()}  # fmt: skip
    res["slip_max"] = {k: max(h.get("slip_max", 0.0) for h in r["history"])
                       for k, r in done.items()}  # fmt: skip
    (out_dir / "b_analysis.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


def b3d_0(days: float = 5.0) -> dict[str, Any]:
    """B3D-0: the 3D model with injection over the full width equals the 2D coarse
    model per metre (≤ 1e-6 relative on M_cap and the reservoir overpressure)."""
    r3 = run("B3D-0-full", None, stop_at=days * DAY)["history"][-1]
    r2 = run("B-flt-cont-L1-c", None, stop_at=days * DAY)["history"][-1]
    m3, m2 = r3["co2_above_cap_base_matrix"] / Y1, r2["co2_above_cap_base_matrix"]
    e_m = abs(m3 - m2) / abs(m2) if m2 else abs(m3)
    e_p = abs(r3["dp_max_res"] - r2["dp_max_res"]) / abs(r2["dp_max_res"])
    return {"M_cap_3D_per_m": m3, "M_cap_2D": m2, "rel_M": e_m, "rel_dp": e_p,
            "criterion": "B3D-0: ≤ 1e-6", "passed": bool(max(e_m, e_p) <= 1e-6)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant", nargs="?", default="")
    ap.add_argument("--out", type=Path, default=Path("build") / "app_b")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--b3d-0", action="store_true", help="the B3D-0 extrusion check")
    ap.add_argument("--stop-at", type=float, default=None)
    ap.add_argument("--checkpoint-every", type=float, default=None)
    ap.add_argument("--restart", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.list:
        print(" ".join(VARIANTS))
        return 0
    if a.analyse:
        print(json.dumps(analyse(a.out), indent=1))
        return 0
    if a.b3d_0:
        r0 = b3d_0()
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "B3D-0.json").write_text(json.dumps(r0, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(r0, indent=1))
        return 0 if r0["passed"] else 1
    r = run(a.variant, a.out, stop_at=a.stop_at, checkpoint_every=a.checkpoint_every,
            restart=a.restart)  # fmt: skip
    print(a.variant, "steps", r["steps"], "seconds", round(r["seconds"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
