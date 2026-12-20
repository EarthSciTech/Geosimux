"""Figures for the Phase 1 experiment suite (uses :mod:`geosimux.postprocessing.plotting`).

Colour = model (L1 slot 1, L2a slot 2, L2a + recovery slot 3), identical in every figure.
Line style = loading (continuous solid, cyclic dashed). Every figure carries the synthetic-
parameter disclaimer. Every plotted series is also in the CSV output (the table view).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.experiments.metrics import time_at_peak
from geosimux.experiments.phase1 import (
    DAY,
    DISCLAIMER,
    EXPERIMENTS,
    MODEL_LABELS,
    MODEL_SLOTS,
    IllustrativeParameters,
    Run,
)
from geosimux.postprocessing import plotting as pl

MILLI = 1e3  # strain → milli-strain (‰)
MPA = 1e-6


def _series(r: Run, x: np.ndarray, y: np.ndarray, label: str | None = None) -> pl.Series:
    return pl.Series(
        x,
        y,
        label or MODEL_LABELS[r.model_key],
        MODEL_SLOTS[r.model_key],
        dashed=r.program.name.startswith("cyclic"),
    )


def _by_loading(runs: dict[str, Run], loading: str) -> list[Run]:
    return [runs[k] for k, (_, prog) in EXPERIMENTS.items() if prog == loading]


def fig_creep(out: Path, runs: dict[str, Run]) -> list[Path]:
    fig, (a, b) = pl.figure(2)
    for ax, loading, title in (
        (a, "continuous", "Continuous creep (E1, E2, C1)"),
        (b, "cyclic", "Cyclic creep (E3, E4, E5)"),
    ):
        rs = _by_loading(runs, loading)
        pl.draw(ax, [_series(r, r.history.time / DAY, r.history.axial_creep * MILLI) for r in rs])
        pl.label(ax, title, "time [day]", "axial creep shortening [‰]")
    ymax = max(r.history.axial_creep.max() for r in runs.values()) * MILLI * 1.05
    for ax in (a, b):
        ax.set_ylim(0, ymax)
    pl.caption(fig, DISCLAIMER)
    return pl.save(fig, out / "fig01_creep_vs_time")


def fig_time_at_peak(out: Path, runs: dict[str, Run]) -> list[Path]:
    fig, (a,) = pl.figure(1, width=6.5, height=4.2)
    series = []
    for r in runs.values():
        tap = time_at_peak(r.program, r.history.time) / DAY
        name = MODEL_LABELS[r.model_key] + (
            " — cyclic" if r.program.name == "cyclic" else " — continuous"
        )
        series.append(_series(r, tap, r.history.axial_creep * MILLI, name))
    pl.draw(a, series)
    x_max = max(
        time_at_peak(r.program, r.program.t_end)
        for r in runs.values()
        if r.program.name == "cyclic"
    )
    y_max = max(
        float(np.max(r.history.axial_creep[time_at_peak(r.program, r.history.time) <= x_max]))
        for r in runs.values()
    )
    a.set_xlim(0, x_max / DAY)
    a.set_ylim(0, 1.08 * y_max * MILLI)
    pl.label(
        a,
        "Creep vs cumulative time at peak deviator",
        "time at q_high [day]",
        "axial creep shortening [‰]",
    )
    pl.caption(fig, DISCLAIMER)
    return pl.save(fig, out / "fig02_creep_vs_time_at_peak")


def fig_rate(out: Path, runs: dict[str, Run]) -> list[Path]:
    fig, (a, b) = pl.figure(2)
    floor = 1e-13
    for ax, loading, title in (
        (a, "continuous", "Instantaneous creep rate, continuous"),
        (b, "cyclic", "Instantaneous creep rate, cyclic"),
    ):
        series = []
        for r in _by_loading(runs, loading):
            rate = np.where(r.history.axial_creep_rate > floor, r.history.axial_creep_rate, np.nan)
            series.append(_series(r, r.history.time[1:] / DAY, rate[1:]))
        pl.draw(ax, series, logy=True)
        ax.set_ylim(floor, 3e-8)
        pl.label(ax, title, "time [day]", "axial creep rate [1/s]")
    pl.caption(fig, DISCLAIMER + " Rates below 1e-13 1/s (dwells at q_low) not drawn.")
    return pl.save(fig, out / "fig03_creep_rate")


def fig_hardening(out: Path, runs: dict[str, Run], p: IllustrativeParameters) -> list[Path]:
    fig, (a, b) = pl.figure(2)
    for ax, loading, title in (
        (a, "continuous", "Hardening R_st, continuous (E2, C1)"),
        (b, "cyclic", "Hardening R_st, cyclic (E4, E5)"),
    ):
        rs = [r for r in _by_loading(runs, loading) if r.model_key != "L1"]
        pl.draw(ax, [_series(r, r.history.time / DAY, r.history.hardening * MPA) for r in rs])
        ax.axhline(p.r_sat * MPA, color=pl.TEXT_SECONDARY, linewidth=0.8)
        ax.text(0.2, p.r_sat * MPA, " R_sat − R₀", color=pl.TEXT_SECONDARY, fontsize=8, va="bottom")
        ax.set_ylim(0, p.r_sat * MPA * 1.12)
        pl.label(ax, title, "time [day]", "stored drag R_st [MPa]")
    pl.caption(fig, DISCLAIMER + " L1 has no hardening variable.")
    return pl.save(fig, out / "fig04_hardening")


def fig_hysteresis(out: Path, runs: dict[str, Run]) -> list[Path]:
    fig, axes = pl.figure(3, height=3.6)
    for ax, key in zip(axes, ("E3", "E4", "E5"), strict=True):
        r = runs[key]
        h = r.history
        line = _series(r, h.axial_strain * MILLI, h.axial_stress * MPA)
        pl.draw(ax, [pl.Series(line.x, line.y, line.label, line.slot)], legend=False)
        # label the first and last loop at their hold ends
        for cyc in (r.cycles[0], r.cycles[-1]):
            t1 = cyc["t_hold_end_s"]
            ax.annotate(
                f"cycle {cyc['cycle']}",
                (float(h.at("axial_strain", t1)) * MILLI, float(h.at("axial_stress", t1)) * MPA),
                textcoords="offset points",
                xytext=(-8, 6),
                fontsize=7,
                color=pl.TEXT_SECONDARY,
                ha="right",
            )
        pl.label(
            ax,
            f"{key}: {MODEL_LABELS[r.model_key]}",
            "axial shortening [‰]",
            "axial stress σ₁ [MPa]",
        )
    pl.caption(fig, DISCLAIMER + " Loops open (ratchet) by the creep accumulated in each cycle.")
    return pl.save(fig, out / "fig05_hysteresis")


def fig_per_cycle(out: Path, runs: dict[str, Run]) -> list[Path]:
    fig, axes = pl.figure(4, ncols=2, width=10.5, height=3.3)
    rs = [runs[k] for k in ("E3", "E4", "E5")]
    cyc = {r.key: r.cycles for r in rs}

    def col(r: Run, name: str) -> np.ndarray:
        return np.array([c[name] for c in cyc[r.key]], dtype=float)

    def n(r: Run) -> np.ndarray:
        return col(r, "cycle")

    def mk(r: Run, y: np.ndarray) -> pl.Series:
        return pl.Series(n(r), y, MODEL_LABELS[r.model_key], MODEL_SLOTS[r.model_key], True, True)

    pl.draw(axes[0], [mk(r, col(r, "creep_in_hold") * MILLI) for r in rs])
    pl.label(axes[0], "Creep accumulated in each hold", "cycle", "Δ axial creep [‰]")
    pl.draw(axes[1], [mk(r, col(r, "rate_hold_late_1_s")) for r in rs], logy=True)
    pl.label(axes[1], "Late-hold creep rate (last 10 % of hold)", "cycle", "axial creep rate [1/s]")
    pl.draw(axes[2], [mk(r, col(r, "residual_strain_end_dwell") * MILLI) for r in rs])
    pl.label(
        axes[2], "Residual strain at end of dwell (q_low)", "cycle", "residual axial shortening [‰]"
    )
    series = []
    for r in rs[1:]:
        series.append(
            pl.Series(
                n(r),
                col(r, "R_st_end_hold") * MPA,
                MODEL_LABELS[r.model_key] + " — end of hold",
                MODEL_SLOTS[r.model_key],
                marker=True,
            )
        )
        series.append(
            pl.Series(
                n(r),
                col(r, "R_st_end_dwell") * MPA,
                MODEL_LABELS[r.model_key] + " — end of dwell",
                MODEL_SLOTS[r.model_key],
                dashed=True,
                marker=True,
            )
        )
    pl.draw(axes[3], series, legend_loc="upper left")
    axes[3].set_ylim(0, None)
    pl.label(
        axes[3],
        "Hardening at end of hold and dwell (≈ equal without recovery)",
        "cycle",
        "R_st [MPa]",
    )
    for ax in axes:
        ax.set_xticks(n(rs[0]))
    pl.caption(fig, DISCLAIMER)
    return pl.save(fig, out / "fig06_per_cycle_metrics")


def _sweep_series(
    rows: Sequence[dict[str, Any]], x: str, y: str, xscale: float = 1.0, yscale: float = 1.0
) -> list[pl.Series]:
    out = []
    for mk, slot in MODEL_SLOTS.items():
        sel = [r for r in rows if r["model"] == mk and r.get(y) is not None]
        if sel:
            out.append(
                pl.Series(
                    np.array([r[x] for r in sel]) * xscale,
                    np.array([r[y] for r in sel]) * yscale,
                    MODEL_LABELS[mk],
                    slot,
                    dashed=True,
                    marker=True,
                )
            )
    return out


def fig_sweeps(
    out: Path,
    s_period: list[dict[str, Any]],
    s_dwell: list[dict[str, Any]],
    s_temp: list[dict[str, Any]],
    p: IllustrativeParameters,
) -> list[Path]:
    paths: list[Path] = []
    fig, (a, b, c) = pl.figure(3, height=3.5)
    pl.draw(
        a,
        _sweep_series(s_period, "period_s", "final_axial_creep", 1 / DAY, MILLI),
        legend_loc="lower center",
    )
    a.set_ylim(0, None)
    pl.label(
        a,
        f"Period at fixed time at peak ({p.n_cycles * p.t_hold / DAY:g} d)",
        "period [day] (hold = dwell)",
        "final axial creep [‰]",
    )
    pl.draw(b, _sweep_series(s_period, "period_s", "ratio_to_continuous", 1 / DAY))
    pl.label(b, "Total creep / continuous", "period [day]", "ratio at equal time at peak [-]")
    pl.draw(c, _sweep_series(s_period, "period_s", "ratio_holds_to_continuous", 1 / DAY))
    pl.label(
        c, "Creep in holds only / continuous", "period [day]", "ratio at equal time at peak [-]"
    )
    for ax in (a, b, c):
        pl.plain_log_axis(ax)
    for ax in (b, c):
        ax.axhline(1.0, color=pl.TEXT_SECONDARY, linewidth=0.8)
    pl.caption(fig, DISCLAIMER + " Total includes creep during ramps; 'holds only' excludes it.")
    paths += pl.save(fig, out / "fig07_sweep_period")

    fig, (a, b, c) = pl.figure(3, height=3.5)
    pl.draw(a, _sweep_series(s_dwell, "dwell_s", "final_axial_creep", 1 / DAY, MILLI))
    pl.label(
        a,
        f"Dwell duration ({p.n_cycles} cycles, hold {p.t_hold / DAY:g} d)",
        "dwell at q_low [day]",
        "final axial creep [‰]",
    )
    pl.draw(
        b,
        _sweep_series(s_dwell, "dwell_s", "mean_recovered_fraction", 1 / DAY),
        legend_loc="upper left",
    )
    rec = [r for r in s_dwell if r["model"] == "L2a+rec"]
    td = np.geomspace(min(r["dwell_s"] for r in rec), max(r["dwell_s"] for r in rec), 100)
    b.plot(td / DAY, 1 - np.exp(-td / p.tau_r), color=pl.TEXT_SECONDARY, linewidth=0.8)
    b.annotate(
        "closed form 1 − exp(−t_d/τ_R)",
        (td[-1] / DAY, 1 - np.exp(-td[-1] / p.tau_r)),
        textcoords="offset points",
        xytext=(-4, -28),
        ha="right",
        fontsize=7,
        color=pl.TEXT_SECONDARY,
    )
    pl.label(b, "Hardening recovered per dwell", "dwell at q_low [day]", "recovered fraction [-]")
    pl.draw(c, _sweep_series(s_dwell, "dwell_s", "mean_reload_rate_jump", 1 / DAY))
    c.axhline(1.0, color=pl.TEXT_SECONDARY, linewidth=0.8)
    pl.label(c, "Reload rate jump", "dwell at q_low [day]", "initial / previous late-hold rate [-]")
    for ax in (a, b, c):
        pl.plain_log_axis(ax)
    pl.caption(fig, DISCLAIMER + f" τ_R = {p.tau_r / DAY:g} d.")
    paths += pl.save(fig, out / "fig08_sweep_dwell")

    fig, (a, b) = pl.figure(2)
    pl.draw(a, _sweep_series(s_temp, "temperature_C", "final_axial_creep", 1.0, MILLI))
    a.set_yscale("log")
    pl.label(a, "Temperature (isothermal runs)", "temperature [°C]", "final axial creep [‰]")
    pl.draw(b, _sweep_series(s_temp, "temperature_C", "mean_recovered_fraction"))
    pl.label(b, "Hardening recovered per dwell", "temperature [°C]", "recovered fraction [-]")
    pl.caption(
        fig,
        DISCLAIMER + f" Q = Q_R = {p.activation_energy / 1e3:g} kJ/mol (illustrative); T₀ = 20 °C.",
    )
    paths += pl.save(fig, out / "fig09_sweep_temperature")
    return paths


def fig_paths(out: Path, supp: dict[str, Run]) -> list[Path]:
    fig, axes = pl.figure(4, ncols=2, width=10.5, height=3.3)
    groups = (
        ("S1_stepped", "S1 Stepped creep 5/10/15/20 MPa", "axial_creep", MILLI, "axial creep [‰]"),
        (
            "S2_unload_reload",
            "S2 Creep – unload – 3 d dwell – reload",
            "axial_creep",
            MILLI,
            "axial creep [‰]",
        ),
        (
            "S3_relaxation",
            "S3 Strain-controlled relaxation",
            "deviator_signed",
            MPA,
            "σ₁ − σ₃ [MPa]",
        ),
        (
            "S4_strain_cycles",
            "S4 Strain-controlled cycles",
            "deviator_signed",
            MPA,
            "σ₁ − σ₃ [MPa]",
        ),
    )
    for ax, (name, title, field, scale, ylabel) in zip(axes, groups, strict=True):
        series = []
        for mk in MODEL_SLOTS:
            r = supp[f"{name}_{mk}"]
            series.append(
                pl.Series(
                    r.history.time / DAY,
                    getattr(r.history, field) * scale,
                    MODEL_LABELS[mk],
                    MODEL_SLOTS[mk],
                )
            )
        pl.draw(ax, series)
        pl.label(ax, title, "time [day]", ylabel)
    axes[3].axhline(0.0, color=pl.TEXT_SECONDARY, linewidth=0.8)
    pl.caption(
        fig,
        DISCLAIMER + " S4: after creep, returning to the initial axial strain puts the specimen in "
        "axial extension (σ₁ < σ₃).",
    )
    return pl.save(fig, out / "fig10_loading_paths")


def make_all(
    out: Path,
    p: IllustrativeParameters,
    runs: dict[str, Run],
    supp: dict[str, Run],
    s_period: list[dict[str, Any]],
    s_dwell: list[dict[str, Any]],
    s_temp: list[dict[str, Any]],
) -> list[Path]:
    paths: list[Path] = []
    paths += fig_creep(out, runs)
    paths += fig_time_at_peak(out, runs)
    paths += fig_rate(out, runs)
    paths += fig_hardening(out, runs, p)
    paths += fig_hysteresis(out, runs)
    paths += fig_per_cycle(out, runs)
    paths += fig_sweeps(out, s_period, s_dwell, s_temp, p)
    paths += fig_paths(out, supp)
    return paths
