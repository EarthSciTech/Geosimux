"""Phase 1 numerical experiments: continuous vs cyclic creep, with and without hardening/recovery.

``geosimux-phase1 [--out DIR] [--quick] [--no-figures]``

**All parameters here are synthetic and illustrative.** They are dimensionally consistent and
chosen to produce creep and hardening on laboratory time scales (days). They are not
calibrated to, and do not represent, any rock. Nothing produced by this module is a
calibration or a validation.

Design of the comparison (what is held equal, so that differences can be attributed)
---------------------------------------------------------------------------------------
* **Same elastic constants, same rate law.** L1 and L2a share A, n and σ_t. With R₀ = 0
  their initial creep rates at the same deviator are identical; every later difference is
  caused by the hardening variable.
* **Same applied history.** Constant confining stress σ₃; the deviator is ramped at the same
  rate in every run; cyclic runs alternate a hold at q_high with a dwell at q_low.
  Continuous runs hold q_high for the same elapsed time as the cyclic runs.
* **Same temperature.** Isothermal at T = T₀ in E1–E5, so all Arrhenius factors are 1. The
  temperature sweep changes T, and only T.
* **Same numerics.** Identical step-control settings for every run; a convergence check
  reruns E1–E5 with all step limits divided by 4 and reports the change in every headline
  metric.
* **Two clocks.** Results are compared at equal elapsed time *and* at equal cumulative time
  at the peak deviator (``time_at_peak``). The second separates "less time under load" from
  "different material response".

Experiments
-----------
E1 L1 continuous · E2 L2a (no recovery) continuous · E3 L1 cyclic · E4 L2a (no recovery)
cyclic · E5 L2a with static recovery, cyclic. Control C1: L2a with recovery, continuous (to
separate the effect of cycling from the effect of recovery). Supplementary loading paths for
all three models: stepped creep, unload–dwell–reload, strain-controlled relaxation and
strain-controlled cycles. Sweeps: cycle period at fixed time-at-peak, dwell duration and
temperature.
"""

from __future__ import annotations

import argparse
import time as _time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.constitutive.base import ConstitutiveModel
from geosimux.constitutive.hardening import AdditiveHardening
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    AdditiveHardeningParameters,
    CreepParameters,
    ThermoElasticParameters,
)
from geosimux.core.provenance import collect_versions
from geosimux.driver.material_point import MaterialPointDriver, MaterialPointResult
from geosimux.experiments import metrics as mt
from geosimux.experiments import programs as pg
from geosimux.loading.waveforms import Constant
from geosimux.postprocessing import export
from geosimux.solvers.time_control import TimeStepPolicy

DAY = 86400.0
DISCLAIMER = (
    "Synthetic illustrative parameters — not calibrated to any rock; no validation is implied. "
    "Isothermal unless stated."
)


@dataclass(frozen=True)
class IllustrativeParameters:
    """SYNTHETIC, ILLUSTRATIVE parameter set (SI units). Not calibrated; not a rock.

    Chosen so that, at q_high, the Norton rate is ~1e-8 1/s (≈ 0.09 %/day), hardening
    approaches saturation within a few days (strain scale ΔR/h_R = 2e-3), the saturated
    rate is 8× lower (((q − R_sat)/q)ⁿ = (10/20)³), and τ_R is comparable to the dwell
    (Π_R = τ_R/t_d = 2), the regime where recovery matters most.
    """

    bulk_modulus: float = 10e9  # K_d [Pa]
    shear_modulus: float = 6e9  # G [Pa]
    rate_factor: float = 1.25e-12  # A [1/s]
    stress_exponent: float = 3.0  # n [-]
    threshold: float = 0.0  # σ_t [Pa]
    r0: float = 0.0  # R₀ [Pa]
    r_sat: float = 10e6  # R_sat [Pa]
    h_r: float = 5e9  # h_R [Pa]
    tau_r: float = 2 * DAY  # τ_R [s] (recovery variant only)
    activation_energy: float = 50e3  # Q [J/mol]; inactive at T = T₀ (temperature sweep only)
    recovery_activation_energy: float = 50e3  # Q_R [J/mol]; idem
    t_ref: float = 293.15  # T₀ [K]
    temperature: float = 293.15  # T [K] for E1–E5 (= T₀)
    confining: float = 10e6  # σ₃ [Pa], compression positive
    q_low: float = 2e6  # dwell deviator [Pa]
    q_high: float = 20e6  # hold deviator [Pa]
    t_ramp: float = 1800.0  # [s]
    t_hold: float = 1 * DAY
    t_dwell: float = 1 * DAY
    n_cycles: int = 10

    @property
    def period(self) -> float:
        return 2 * self.t_ramp + self.t_hold + self.t_dwell

    @property
    def youngs_modulus(self) -> float:
        k, g = self.bulk_modulus, self.shear_modulus
        return 9 * k * g / (3 * k + g)


MODEL_SLOTS = {"L1": 0, "L2a": 1, "L2a+rec": 2}
MODEL_LABELS = {
    "L1": "L1 Norton (no hardening)",
    "L2a": "L2a hardening, no recovery",
    "L2a+rec": "L2a hardening + static recovery",
}


def make_models(p: IllustrativeParameters) -> dict[str, ConstitutiveModel]:
    elastic = ThermoElasticParameters(p.bulk_modulus, p.shear_modulus, 0.0, p.t_ref)
    creep = CreepParameters(p.rate_factor, p.stress_exponent, p.threshold, p.activation_energy)

    def l2a(tau: float | None) -> AdditiveHardening:
        iso = AdditiveHardeningParameters(p.r0, p.r_sat, p.h_r, tau, p.recovery_activation_energy)
        return AdditiveHardening(elastic, creep, isotropic=iso)

    return {"L1": NortonPerzyna(elastic, creep), "L2a": l2a(None), "L2a+rec": l2a(p.tau_r)}


def step_policy(refine: float = 1.0) -> TimeStepPolicy:
    """Identical step control for every run; ``refine`` divides every step limit."""
    return TimeStepPolicy(
        dt_initial=1.0 / refine,
        dt_min=1e-4,
        dt_max=3600.0 / refine,
        dt_after_breakpoint=1.0 / refine,
        max_dgamma=2e-6 / refine,
        max_recovery_increment=0.01 / refine,
    )


@dataclass
class Run:
    key: str
    model_key: str
    program: pg.TriaxialProgram
    result: MaterialPointResult
    history: mt.History
    wall_s: float

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "model": self.model_key,
            **mt.summary(self.history, self.program),
            "wall_s": self.wall_s,
        }

    @property
    def cycles(self) -> list[dict[str, Any]]:
        return mt.cycle_table(self.history, self.program)


def run(
    key: str,
    model_key: str,
    model: ConstitutiveModel,
    program: pg.TriaxialProgram,
    temperature: float,
    refine: float = 1.0,
) -> Run:
    control, channels = program.driver_inputs()
    channels["temperature"] = Constant(temperature)
    driver = MaterialPointDriver(model, control, channels)
    start = _time.perf_counter()
    result = driver.run(step_policy(refine), program.t_end)
    return Run(
        key, model_key, program, result, mt.history(result, model), _time.perf_counter() - start
    )


# ----------------------------------------------------------------------------- programs
def continuous_program(p: IllustrativeParameters, name: str = "continuous") -> pg.TriaxialProgram:
    return pg.continuous(name, p.q_low, p.q_high, p.t_ramp, p.n_cycles * p.period, p.confining)


def cyclic_program(p: IllustrativeParameters, name: str = "cyclic") -> pg.TriaxialProgram:
    return pg.cyclic(
        name, p.q_low, p.q_high, p.t_ramp, p.t_hold, p.t_dwell, p.n_cycles, p.confining
    )


def supplementary_programs(p: IllustrativeParameters) -> dict[str, pg.TriaxialProgram]:
    e_iso = p.confining / (3 * p.bulk_modulus)  # isotropic reference state (compression +)
    e_q = lambda q: q / p.youngs_modulus  # noqa: E731 - elastic axial strain per deviator
    return {
        "S1_stepped": pg.stepped(
            "S1_stepped", p.q_low, (5e6, 10e6, 15e6, 20e6), 2 * DAY, p.t_ramp, p.confining
        ),
        "S2_unload_reload": pg.unload_reload(
            "S2_unload_reload", p.q_low, p.q_high, p.t_ramp, 3 * DAY, 3 * DAY, 3 * DAY, p.confining
        ),
        "S3_relaxation": pg.relaxation(
            "S3_relaxation", e_q(p.q_high), p.t_ramp, 5 * DAY, p.confining, e_iso
        ),
        "S4_strain_cycles": pg.strain_cycles(
            "S4_strain_cycles",
            e_q(p.q_low),
            e_q(p.q_high),
            p.t_ramp,
            p.t_hold,
            p.t_dwell,
            5,
            p.confining,
            e_iso,
        ),
    }


# ----------------------------------------------------------------------------- suite
EXPERIMENTS = {
    "E1": ("L1", "continuous"),
    "E2": ("L2a", "continuous"),
    "E3": ("L1", "cyclic"),
    "E4": ("L2a", "cyclic"),
    "E5": ("L2a+rec", "cyclic"),
    "C1": ("L2a+rec", "continuous"),
}


def main_experiments(p: IllustrativeParameters, refine: float = 1.0) -> dict[str, Run]:
    models = make_models(p)
    programs = {"continuous": continuous_program(p), "cyclic": cyclic_program(p)}
    return {
        key: run(key, mk, models[mk], programs[prog], p.temperature, refine)
        for key, (mk, prog) in EXPERIMENTS.items()
    }


def equal_peak_time_comparison(runs: dict[str, Run]) -> list[dict[str, Any]]:
    """Cyclic vs continuous creep at equal cumulative time at q_high, at the end of each hold."""
    rows = []
    for cyc, cont in (("E3", "E1"), ("E4", "E2"), ("E5", "C1")):
        rc, rk = runs[cyc], runs[cont]
        t_ramp = rk.program.intervals[0].t1
        for row in rc.cycles:
            tap = row["time_at_peak_end_s"]
            e_cont = float(rk.history.at("axial_creep", t_ramp + tap))
            rows.append(
                {
                    "model": rc.model_key,
                    "cyclic_run": cyc,
                    "continuous_run": cont,
                    "cycle": row["cycle"],
                    "time_at_peak_s": tap,
                    "creep_cyclic": row["axial_creep_end_hold"],
                    "creep_continuous": e_cont,
                    "ratio_cyclic_to_continuous": row["axial_creep_end_hold"] / e_cont,
                }
            )
    return rows


def sweep_period(
    p: IllustrativeParameters, periods_day: Sequence[float], continuous: dict[str, Run]
) -> list[dict[str, Any]]:
    """Vary the period with hold = dwell and a fixed total time at peak of n_cycles·t_hold."""
    models = make_models(p)
    total_peak = p.n_cycles * p.t_hold
    rows = []
    for period_day in periods_day:
        half = period_day * DAY / 2
        hold = half - p.t_ramp
        n = round(total_peak / half)
        prog = pg.cyclic(
            f"period_{period_day:g}d", p.q_low, p.q_high, p.t_ramp, hold, hold, n, p.confining
        )
        for mk, model in models.items():
            r = run(prog.name, mk, model, prog, p.temperature)
            tap = float(mt.time_at_peak(prog, prog.t_end))
            cont = continuous[mk]
            e_cont = float(cont.history.at("axial_creep", cont.program.intervals[0].t1 + tap))
            e_holds = sum(c["creep_in_hold"] for c in r.cycles)
            rows.append(
                {
                    "model": mk,
                    "period_s": period_day * DAY,
                    "frequency_1_s": 1.0 / (period_day * DAY),
                    "n_cycles": n,
                    "t_hold_s": hold,
                    "time_at_peak_s": tap,
                    "final_axial_creep": float(r.history.axial_creep[-1]),
                    "creep_in_holds": e_holds,
                    "creep_outside_holds": float(r.history.axial_creep[-1]) - e_holds,
                    "continuous_creep_same_time_at_peak": e_cont,
                    "ratio_to_continuous": float(r.history.axial_creep[-1]) / e_cont,
                    "ratio_holds_to_continuous": e_holds / e_cont,
                    f"final_{r.history.hardening_name}": float(r.history.hardening[-1]),
                    "steps": int(r.history.time.size - 1),
                }
            )
    return rows


def sweep_dwell(p: IllustrativeParameters, dwells_day: Sequence[float]) -> list[dict[str, Any]]:
    """Vary the dwell at q_low with the hold (and number of cycles) fixed."""
    models = make_models(p)
    rows = []
    for dwell_day in dwells_day:
        prog = pg.cyclic(
            f"dwell_{dwell_day:g}d",
            p.q_low,
            p.q_high,
            p.t_ramp,
            p.t_hold,
            dwell_day * DAY,
            p.n_cycles,
            p.confining,
        )
        for mk, model in models.items():
            r = run(prog.name, mk, model, prog, p.temperature)
            cyc = r.cycles
            rec = [c.get("recovered_fraction_in_dwell", np.nan) for c in cyc[:-1]]
            jumps = [
                cyc[k]["rate_hold_initial_1_s"] / cyc[k - 1]["rate_hold_late_1_s"]
                for k in range(1, len(cyc))
            ]
            rows.append(
                {
                    "model": mk,
                    "dwell_s": dwell_day * DAY,
                    "Pi_R_tau_over_dwell": p.tau_r / (dwell_day * DAY) if mk == "L2a+rec" else None,
                    "final_axial_creep": float(r.history.axial_creep[-1]),
                    "creep_in_holds": sum(c["creep_in_hold"] for c in cyc),
                    "mean_recovered_fraction": float(np.nanmean(rec)) if mk != "L1" else None,
                    "mean_reload_rate_jump": float(np.mean(jumps)),
                    "late_rate_last_hold_1_s": cyc[-1]["rate_hold_late_1_s"],
                    "steps": int(r.history.time.size - 1),
                }
            )
    return rows


def sweep_temperature(
    p: IllustrativeParameters, temperatures_c: Sequence[float]
) -> list[dict[str, Any]]:
    """Isothermal cyclic runs at several T; Q = Q_R = 50 kJ/mol (illustrative)."""
    models = make_models(p)
    prog = cyclic_program(p, "cyclic_T")
    rows = []
    for t_c in temperatures_c:
        temp = 273.15 + t_c
        for mk, model in models.items():
            r = run(prog.name, mk, model, prog, temp)
            cyc = r.cycles
            rec = [c.get("recovered_fraction_in_dwell", np.nan) for c in cyc[:-1]]
            rows.append(
                {
                    "model": mk,
                    "temperature_K": temp,
                    "temperature_C": t_c,
                    "final_axial_creep": float(r.history.axial_creep[-1]),
                    "mean_recovered_fraction": float(np.nanmean(rec)) if mk != "L1" else None,
                    "late_rate_last_hold_1_s": cyc[-1]["rate_hold_late_1_s"],
                    f"final_{r.history.hardening_name}": float(r.history.hardening[-1]),
                }
            )
    return rows


def convergence_check(
    p: IllustrativeParameters, base: dict[str, Run], refine: float = 4.0
) -> list[dict[str, Any]]:
    """Rerun E1–E5 and C1 with all step limits divided by ``refine``; report relative changes."""
    fine = main_experiments(p, refine)
    rows = []
    for key in EXPERIMENTS:
        a, b = base[key].summary, fine[key].summary
        hk = next(
            k
            for k in a
            if k.startswith("final_")
            and k not in ("final_axial_creep", "final_gamma", "final_deviator_Pa")
        )
        row: dict[str, Any] = {"experiment": key, "steps": a["steps"], "steps_refined": b["steps"]}
        for metric in ("final_axial_creep", hk, "rate_last_hold_late_1_s", "total_dissipated_J_m3"):
            va, vb = a[metric], b[metric]
            row[f"rel_change_{metric}"] = abs(va - vb) / abs(vb) if vb != 0 else abs(va - vb)
        row["energy_closure_rel"] = a["energy_closure_rel"]
        row["energy_closure_rel_refined"] = b["energy_closure_rel"]
        rows.append(row)
    return rows


def supplementary(p: IllustrativeParameters) -> dict[str, Run]:
    models = make_models(p)
    return {
        f"{name}_{mk}": run(name, mk, model, prog, p.temperature)
        for name, prog in supplementary_programs(p).items()
        for mk, model in models.items()
    }


# ----------------------------------------------------------------------------- driver
def run_suite(out: Path, quick: bool = False, figures: bool = True) -> dict[str, Any]:
    p = IllustrativeParameters()
    if quick:
        p = replace(p, n_cycles=3)
    t0 = _time.perf_counter()
    runs = main_experiments(p)
    supp = supplementary(p)
    periods = (0.5, 2.0, 5.0) if quick else (0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
    dwells = (0.25, 1.0, 4.0) if quick else (1 / 24, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    temps = (20.0, 60.0) if quick else (20.0, 40.0, 60.0)
    continuous = {mk: runs[k] for k, (mk, prog) in EXPERIMENTS.items() if prog == "continuous"}
    s_period = sweep_period(p, periods, continuous)
    s_dwell = sweep_dwell(p, dwells)
    s_temp = sweep_temperature(p, temps)
    conv = convergence_check(p, runs)
    peak = equal_peak_time_comparison(runs)

    csv_dir = out / "csv"
    for key, r in {**runs, **supp}.items():
        stem = key if key.startswith(r.program.name) else f"{key}_{r.program.name}_{r.model_key}"
        export.write_columns(csv_dir / f"{stem}_history.csv", r.history.columns())
        if r.cycles:
            export.write_rows(csv_dir / f"{stem}_cycles.csv", r.cycles)
    export.write_rows(csv_dir / "summary_runs.csv", [r.summary for r in {**runs, **supp}.values()])
    export.write_rows(csv_dir / "equal_time_at_peak.csv", peak)
    export.write_rows(csv_dir / "sweep_period.csv", s_period)
    export.write_rows(csv_dir / "sweep_dwell.csv", s_dwell)
    export.write_rows(csv_dir / "sweep_temperature.csv", s_temp)
    export.write_rows(csv_dir / "convergence_check.csv", conv)

    payload = {
        "title": "Geosimux Phase 1 material-point experiments",
        "disclaimer": DISCLAIMER,
        "parameters": asdict(p),
        "parameter_status": "synthetic, illustrative, not calibrated",
        "models": MODEL_LABELS,
        "experiments": {k: {"model": m, "program": prog} for k, (m, prog) in EXPERIMENTS.items()},
        "runs": {k: r.summary for k, r in runs.items()},
        "cycles": {k: r.cycles for k, r in runs.items()},
        "supplementary": {k: r.summary for k, r in supp.items()},
        "equal_time_at_peak": peak,
        "sweep_period": s_period,
        "sweep_dwell": s_dwell,
        "sweep_temperature": s_temp,
        "convergence_check": conv,
        "versions": collect_versions(include_fenicsx=False),
        "wall_time_s": _time.perf_counter() - t0,
        "quick": quick,
    }
    export.write_json(out / "summary.json", payload)
    if figures:
        from geosimux.experiments.figures import make_all

        payload["figures"] = [
            str(f) for f in make_all(out / "figures", p, runs, supp, s_period, s_dwell, s_temp)
        ]
        export.write_json(out / "summary.json", payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geosimux-phase1", description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("reports/phase1"))
    parser.add_argument(
        "--quick", action="store_true", help="3 cycles and short sweeps (smoke run)"
    )
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    payload = run_suite(args.out, quick=args.quick, figures=not args.no_figures)
    worst_closure = max(r["energy_closure_rel"] for r in payload["runs"].values())
    worst_conv = max(
        v
        for row in payload["convergence_check"]
        for k, v in row.items()
        if k.startswith("rel_change")
    )
    min_d = min(r["min_D_int_W_m3"] for r in payload["runs"].values())
    print(f"Phase 1 suite -> {args.out}  ({payload['wall_time_s']:.0f} s)")
    print(f"  max energy-closure error (E1–E5, C1): {worst_closure:.2e} of work input")
    print(f"  max change under 4x step refinement: {worst_conv:.2e}")
    print(f"  min intrinsic dissipation: {min_d:.3e} W/m^3")
    print("  " + DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
