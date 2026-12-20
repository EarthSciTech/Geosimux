"""Metrics for material-point creep experiments, evaluated over program intervals.

All reported quantities use the **rock-mechanics convention (compression positive)**:
axial stress σ_a = −σ_zz, axial shortening e_a = −ε_zz, axial creep shortening e_cr = −ε^cr_zz.
``deviator`` is the von Mises q ≥ 0; ``deviator_signed`` is σ_a − σ_r, which turns negative when
the specimen is driven into axial extension (e.g. strain-controlled unloading after creep).

Definitions (each metric is evaluated identically for every model and program, so differences
between runs can be attributed to the model or to the applied history, not to post-processing):

accumulated irreversible strain
    Axial creep shortening e_cr(t) and the equivalent creep strain γ(t) (spec 01 D.1).
instantaneous creep rate
    Per accepted step, Δγ/Δt and Δe_cr/Δt. With backward Euler this is the rate at the end
    of the step. The *initial hold rate* of a cycle is that of the first step after the ramp
    (the time controller resets Δt to ``dt_after_breakpoint`` there). The *late hold rate* is
    the mean over the last 10 % of the hold.
residual strain
    Axial shortening at the end of a dwell minus that of the initial state (both at q_low).
    Because elastic strain depends only on the current stress, this must equal the axial creep
    shortening accumulated so far; :func:`cycle_table` records the difference as a check.
hysteresis
    Per cycle: the mechanical work input W = ∮σ:dε (trapezoidal), the intrinsic dissipation
    ∫D_int dt, and the enclosed axial loop area ∮σ_a de_a with the open loop closed at q_low
    (W minus the ratcheting work at the dwell stress).
hardening evolution
    R_st [Pa] (L2a) or r [-] (L2b) at the end of every hold and every dwell, and the fraction
    recovered during each dwell, 1 − X_end_dwell / X_end_hold.
energy closure
    W(t) − Δψ_e − Δψ_R − ∫D_int dt, relative to W. For backward Euler it is O(Δt) and checks
    the dissipation (F.10) and stored energy (F.6) bookkeeping end to end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from geosimux.constitutive.base import ConstitutiveModel
from geosimux.constitutive.hardening import AdditiveHardening
from geosimux.core.tensors import FloatArray, ddot, dev, trace, von_mises
from geosimux.driver.material_point import MaterialPointResult
from geosimux.experiments.programs import Interval, TriaxialProgram

LATE_HOLD_FRACTION = 0.1
"""Fraction of a hold, at its end, over which the late-hold creep rate is averaged."""


@dataclass
class History:
    """Compression-positive time series of one run, plus its energy bookkeeping."""

    time: FloatArray
    deviator: FloatArray
    deviator_signed: FloatArray
    axial_stress: FloatArray
    lateral_stress: FloatArray
    axial_strain: FloatArray
    volumetric_strain: FloatArray
    axial_creep: FloatArray
    gamma: FloatArray
    gamma_rate: FloatArray
    axial_creep_rate: FloatArray
    hardening: FloatArray
    hardening_name: str
    hardening_units: str
    dissipation: FloatArray
    work: FloatArray
    dissipated: FloatArray
    elastic_energy: FloatArray
    hardening_energy: FloatArray

    @property
    def energy_closure(self) -> FloatArray:
        """W − Δψ_e − Δψ_R − ∫D dt [J/m³]."""
        return (
            self.work
            - (self.elastic_energy - self.elastic_energy[0])
            - (self.hardening_energy - self.hardening_energy[0])
            - self.dissipated
        )

    def at(self, name: str, t: float | FloatArray) -> FloatArray:
        """Linear interpolation of a series (step ends include every program breakpoint)."""
        return np.interp(t, self.time, getattr(self, name))

    def columns(self) -> dict[str, tuple[str, FloatArray]]:
        """Columns for CSV export: ``name → (unit, values)``."""
        return {
            "t": ("s", self.time),
            "t_day": ("d", self.time / 86400.0),
            "deviator_q": ("Pa", self.deviator),
            "axial_minus_lateral_stress": ("Pa", self.deviator_signed),
            "axial_stress": ("Pa", self.axial_stress),
            "lateral_stress": ("Pa", self.lateral_stress),
            "axial_shortening": ("-", self.axial_strain),
            "volumetric_compaction": ("-", self.volumetric_strain),
            "axial_creep_shortening": ("-", self.axial_creep),
            "gamma": ("-", self.gamma),
            "gamma_rate": ("1/s", self.gamma_rate),
            "axial_creep_rate": ("1/s", self.axial_creep_rate),
            self.hardening_name: (self.hardening_units, self.hardening),
            "D_int": ("W/m^3", self.dissipation),
            "work_input": ("J/m^3", self.work),
            "dissipated_energy": ("J/m^3", self.dissipated),
            "elastic_energy": ("J/m^3", self.elastic_energy),
            "hardening_energy": ("J/m^3", self.hardening_energy),
        }


def history(result: MaterialPointResult, model: ConstitutiveModel) -> History:
    """Extract a :class:`History` from a material-point result (drained, α p = 0 assumed)."""
    t = result.array("time")
    sig = np.asarray(result.stress)
    eps = np.asarray(result.strain)
    eps_cr = result.array("eps_cr")
    gamma = result.array("gamma")
    dt = np.diff(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma_rate = np.concatenate([[0.0], np.where(dt > 0, np.diff(gamma) / dt, 0.0)])
        e_cr = -eps_cr[:, 2, 2]
        e_cr_rate = np.concatenate([[0.0], np.where(dt > 0, np.diff(e_cr) / dt, 0.0)])
    names = result.state[0].keys() if result.state else ()
    if "R_st" in names:
        hard, hname, hunits = result.array("R_st"), "R_st", "Pa"
    elif "r" in names:
        hard, hname, hunits = result.array("r"), "r", "-"
    else:
        hard, hname, hunits = np.zeros_like(t), "hardening", "-"
    dissipation = np.asarray(result.dissipation)
    work_inc = ddot(0.5 * (sig[1:] + sig[:-1]), eps[1:] - eps[:-1])
    elastic = model.elastic  # type: ignore[attr-defined]
    s = dev(sig)
    psi_e = ddot(s, s) / (4.0 * elastic.shear_modulus) + (trace(sig) / 3.0) ** 2 / (
        2.0 * elastic.bulk_modulus
    )
    psi_r = (
        np.asarray(model.stored_energy(hard))
        if isinstance(model, AdditiveHardening)
        else np.zeros_like(t)
    )
    return History(
        time=t,
        deviator=von_mises(s),
        deviator_signed=-sig[:, 2, 2] + sig[:, 0, 0],
        axial_stress=-sig[:, 2, 2],
        lateral_stress=-sig[:, 0, 0],
        axial_strain=-eps[:, 2, 2],
        volumetric_strain=-trace(eps),
        axial_creep=e_cr,
        gamma=gamma,
        gamma_rate=gamma_rate,
        axial_creep_rate=e_cr_rate,
        hardening=hard,
        hardening_name=hname,
        hardening_units=hunits,
        dissipation=dissipation,
        work=np.concatenate([[0.0], np.cumsum(work_inc)]),
        dissipated=np.concatenate([[0.0], np.cumsum(dissipation[1:] * dt)]),
        elastic_energy=psi_e,
        hardening_energy=psi_r,
    )


def rate_at_start(h: History, interval: Interval) -> float:
    """Axial creep rate of the first accepted step that starts at or after ``interval.t0``."""
    k = int(np.searchsorted(h.time, interval.t0 * (1 + 1e-12) + 1e-9))
    k = min(max(k, 1), len(h.time) - 1)
    return float(h.axial_creep_rate[k])


def rate_late(h: History, interval: Interval, fraction: float = LATE_HOLD_FRACTION) -> float:
    """Mean axial creep rate over the last ``fraction`` of ``interval``."""
    t_a = interval.t1 - fraction * interval.duration
    e = h.at("axial_creep", np.array([t_a, interval.t1]))
    return float((e[1] - e[0]) / (interval.t1 - t_a))


def loop_area(h: History, t0: float, t1: float) -> float:
    """∮σ_a de_a over [t0, t1], closing the path with a straight segment back to the start."""
    sel = (h.time >= t0 - 1e-9) & (h.time <= t1 + 1e-9)
    x, y = h.axial_strain[sel], h.axial_stress[sel]
    if x.size < 3:
        return 0.0
    x = np.append(x, x[0])
    y = np.append(y, y[0])
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def time_at_peak(program: TriaxialProgram, t: FloatArray | float) -> FloatArray:
    """Cumulative time spent in hold intervals up to ``t`` [s] (the creep 'exposure' clock)."""
    tt = np.asarray(t, dtype=float)
    total = np.zeros_like(tt)
    for iv in program.by_kind("hold"):
        total += np.clip(tt - iv.t0, 0.0, iv.duration)
    return total


def cycle_table(h: History, program: TriaxialProgram) -> list[dict[str, Any]]:
    """Per-cycle metrics (module docstring) for every cycle that has a hold."""
    rows: list[dict[str, Any]] = []
    e0 = float(h.axial_strain[0])
    cycles = sorted({iv.cycle for iv in program.intervals if iv.kind == "hold"})
    for k in cycles:
        hold = next(iv for iv in program.intervals if iv.kind == "hold" and iv.cycle == k)
        members = [iv for iv in program.intervals if iv.cycle == k]
        c0, c1 = min(iv.t0 for iv in members), max(iv.t1 for iv in members)
        dwell = next((iv for iv in members if iv.kind == "dwell"), None)
        x_hold = float(h.at("hardening", hold.t1))
        row: dict[str, Any] = {
            "cycle": k + 1,
            "t_hold_start_s": hold.t0,
            "t_hold_end_s": hold.t1,
            "time_at_peak_end_s": float(time_at_peak(program, hold.t1)),
            "axial_creep_end_hold": float(h.at("axial_creep", hold.t1)),
            "creep_in_hold": float(h.at("axial_creep", hold.t1) - h.at("axial_creep", hold.t0)),
            "creep_in_cycle": float(h.at("axial_creep", c1) - h.at("axial_creep", c0)),
            "rate_hold_initial_1_s": rate_at_start(h, hold),
            "rate_hold_late_1_s": rate_late(h, hold),
            f"{h.hardening_name}_end_hold": x_hold,
            "work_cycle_J_m3": float(h.at("work", c1) - h.at("work", c0)),
            "dissipation_cycle_J_m3": float(h.at("dissipated", c1) - h.at("dissipated", c0)),
            "loop_area_J_m3": loop_area(h, c0, c1),
        }
        if dwell is not None:
            x_dwell = float(h.at("hardening", dwell.t1))
            residual = float(h.at("axial_strain", dwell.t1)) - e0
            creep = float(h.at("axial_creep", dwell.t1)) - float(h.axial_creep[0])
            row.update(
                {
                    "residual_strain_end_dwell": residual,
                    "residual_minus_creep": residual - creep,
                    f"{h.hardening_name}_end_dwell": x_dwell,
                    "recovered_fraction_in_dwell": (
                        1.0 - x_dwell / x_hold if x_hold > 0.0 else float("nan")
                    ),
                }
            )
        rows.append(row)
    return rows


def summary(h: History, program: TriaxialProgram) -> dict[str, Any]:
    """Run-level metrics."""
    holds = program.by_kind("hold")
    tap_end = float(time_at_peak(program, program.t_end))
    out: dict[str, Any] = {
        "program": program.name,
        "description": program.description,
        "control": program.control,
        "steps": int(h.time.size - 1),
        "t_end_s": float(h.time[-1]),
        "time_at_peak_s": tap_end,
        "final_axial_creep": float(h.axial_creep[-1]),
        "final_gamma": float(h.gamma[-1]),
        f"final_{h.hardening_name}": float(h.hardening[-1]),
        "max_deviator_Pa": float(h.deviator.max()),
        "final_deviator_Pa": float(h.deviator[-1]),
        "total_work_J_m3": float(h.work[-1]),
        "total_dissipated_J_m3": float(h.dissipated[-1]),
        "min_D_int_W_m3": float(h.dissipation.min()),
        "energy_closure_rel": float(abs(h.energy_closure[-1]) / max(abs(h.work[-1]), 1e-300)),
    }
    if holds:
        out["rate_first_hold_initial_1_s"] = rate_at_start(h, holds[0])
        out["rate_last_hold_late_1_s"] = rate_late(h, holds[-1])
    return out
