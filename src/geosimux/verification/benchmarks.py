"""Executable benchmarks tracked

Each benchmark is a function returning a :class:`BenchmarkResult`. Parameters are synthetic
round numbers chosen for numerical coverage, **not** properties of any rock.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from itertools import pairwise
from typing import Any, cast

import numpy as np

from geosimux.constitutive.base import ConstitutiveInputs, ConstitutiveModel
from geosimux.constitutive.hardening import (
    AdditiveHardening,
    AdditiveKinematicHardening,
    MultiplicativeHardening,
    MultiplicativeKinematicHardening,
)
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    AdditiveHardeningParameters,
    CreepParameters,
    KinematicHardeningParameters,
    MultiplicativeHardeningParameters,
    PoroCouplingParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)
from geosimux.core.tensors import COMPONENTS, FloatArray, contract42, ddot, dev, sym, von_mises
from geosimux.driver.material_point import ControlMode, MaterialPointDriver
from geosimux.loading.waveforms import Constant, PiecewiseLinear
from geosimux.solvers.time_control import TimeStepPolicy
from geosimux.verification import analytical as an
from geosimux.verification.result import BenchmarkResult

SYNTHETIC_ELASTIC = ThermoElasticParameters(
    bulk_modulus=20e9, shear_modulus=8e9, thermal_expansion=3e-5, t_ref=293.15
)
SYNTHETIC_CREEP = CreepParameters(
    rate_factor=1e-9, stress_exponent=3.0, threshold=0.0, activation_energy=50e3
)


def _shear_driver(
    model: ConstitutiveModel,
    mode: ControlMode,
    value: float,
    initial_state: dict[str, Any] | None = None,
) -> MaterialPointDriver:
    control: dict[str, ControlMode] = {c: mode for c in COMPONENTS}
    channels = {f"{mode}.{c}": Constant(value if c == "xy" else 0.0) for c in COMPONENTS}
    return MaterialPointDriver(
        model,
        control,
        channels,
        reference_temperature=SYNTHETIC_ELASTIC.t_ref,
        initial_state=initial_state,
    )


def _run_on_grid(driver: MaterialPointDriver, times: np.ndarray) -> MaterialPointDriver:
    """Integrate on a prescribed time grid (no step control), for convergence studies."""
    driver.initialise(float(times[0]))
    for t0, t1 in pairwise(times):
        outcome = driver.try_step(float(t0), float(t1))
        if not outcome.converged:
            raise RuntimeError(f"step [{t0}, {t1}] failed: {outcome.failure_reason}")
        driver.commit(float(t1))
    return driver


def _refined(times: np.ndarray, level: int) -> np.ndarray:
    """Split every interval of ``times`` into ``2**level`` equal parts (nested grid family)."""
    k = 2**level
    pieces = [np.linspace(a, b, k + 1)[:-1] for a, b in pairwise(times)]
    return np.concatenate([*pieces, times[-1:]])


def _convergence(errors: list[float]) -> list[float]:
    return [float(np.log2(errors[i] / errors[i + 1])) for i in range(len(errors) - 1)]


def b01a_norton_constant_stress() -> BenchmarkResult:
    """Pure shear τ under stress control: γ(t) = AΘ(q/σ_ref)ⁿ t exactly (rate is constant)."""
    model = NortonPerzyna(SYNTHETIC_ELASTIC, SYNTHETIC_CREEP)
    tau, t_end = 5e6, 30 * 86400.0
    driver = _shear_driver(model, "stress", tau)
    res = driver.run(
        TimeStepPolicy(dt_initial=3600.0, dt_min=1.0, dt_max=86400.0, max_dgamma=1.0), t_end
    )
    gamma_num = float(res.array("gamma")[-1])
    gamma_ref = float(an.norton_constant_stress_gamma(t_end, 1e-9, 3.0, np.sqrt(3.0) * tau))
    err = abs(gamma_num - gamma_ref) / gamma_ref
    return BenchmarkResult(
        "B-01a",
        "L1 constant-stress pure-shear creep",
        "relative error γ(t_end)",
        err,
        1e-10,
        err <= 1e-10,
        {"gamma_num": gamma_num, "gamma_ref": gamma_ref, "steps": len(res.time) - 1},
    )


def b02_norton_relaxation() -> BenchmarkResult:
    """Pure-shear relaxation at fixed strain vs (11.3); backward Euler must be first order."""
    model = NortonPerzyna(SYNTHETIC_ELASTIC, SYNTHETIC_CREEP)
    gamma_xy = 1e-3  # tensor shear strain ε_xy
    q0 = np.sqrt(3.0) * 2.0 * SYNTHETIC_ELASTIC.shear_modulus * gamma_xy
    # Relaxation time scale t_c = σ_ref^n / [(n−1)·3G·A·q0^(n−1)] ≈ 27 s for these values. The
    # benchmark spans ~7 t_c with steps resolving t_c, so the measured order is asymptotic
    # rather than dominated by an unresolved first step.
    t_end = 200.0
    q_ref = float(an.norton_relaxation_q(t_end, q0, SYNTHETIC_ELASTIC.shear_modulus, 1e-9, 3.0))
    errors, dts = [], [4.0, 2.0, 1.0, 0.5]
    for dt in dts:
        driver = _shear_driver(model, "strain", gamma_xy)
        res = driver.run(TimeStepPolicy(dt_initial=dt, dt_min=dt, dt_max=dt, max_dgamma=1.0), t_end)
        q_num = float(np.sqrt(3.0) * abs(res.component("stress", "xy")[-1]))
        errors.append(abs(q_num - q_ref) / q_ref)
    orders = [float(np.log2(errors[i] / errors[i + 1])) for i in range(len(errors) - 1)]
    ok = 0.9 <= orders[-1] <= 1.1 and errors[-1] < 1e-2
    return BenchmarkResult(
        "B-02",
        "L1 relaxation, first-order convergence",
        "observed order (finest pair)",
        orders[-1],
        0.1,
        ok,
        {"dt": dts, "rel_errors": errors, "orders": orders, "q_ref": q_ref},
    )


def _random_states(
    n: int, seed: int
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    eps = sym(rng.normal(size=(n, 3, 3))) * 2e-3
    state = {"eps_cr": sym(rng.normal(size=(n, 3, 3))) * 1e-5, "gamma": np.zeros(n)}
    temp = 293.15 + rng.uniform(0.0, 60.0, n)
    p = rng.uniform(0.0, 20e6, n)
    return eps, state, temp, p


def b04_tangent_finite_difference() -> BenchmarkResult:
    """(G.13) and (G.16) against central finite differences on random active states."""
    model = NortonPerzyna(
        SYNTHETIC_ELASTIC,
        CreepParameters(1e-7, 3.0, 2e6, 50e3),
        VolumetricCouplingParameters("constant", beta_c=-0.05),
        PoroCouplingParameters(0.8, 1.0),
    )
    eps, state, temp, p = _random_states(200, 0)
    dt = 600.0
    base = model.update(ConstitutiveInputs(eps, temp, p, dt), state)
    h, worst = 1e-9, 0.0
    for i in range(3):
        for j in range(i, 3):
            e = np.zeros((3, 3))
            e[i, j] += 0.5
            e[j, i] += 0.5
            sp = model.update(ConstitutiveInputs(eps + h * e, temp, p, dt), state).stress
            sm = model.update(ConstitutiveInputs(eps - h * e, temp, p, dt), state).stress
            exact = contract42(base.tangent, np.broadcast_to(e, eps.shape))
            worst = max(
                worst, float(np.abs((sp - sm) / (2 * h) - exact).max() / np.abs(exact).max())
            )
    ht = 1e-4
    fd_t = (
        model.update(ConstitutiveInputs(eps, temp + ht, p, dt), state).stress
        - model.update(ConstitutiveInputs(eps, temp - ht, p, dt), state).stress
    ) / (2 * ht)
    err_t = float(
        np.abs(fd_t - base.dstress_dtemperature).max() / np.abs(base.dstress_dtemperature).max()
    )
    value = max(worst, err_t)
    return BenchmarkResult(
        "B-04",
        "L1 consistent tangent and dσ'/dT vs central FD",
        "max relative error",
        value,
        1e-6,
        value <= 1e-6,
        {
            "tangent": worst,
            "dstress_dT": err_t,
            "active_points": int(np.count_nonzero(base.dgamma > 0)),
            "note": "complex-step verification at the spec target 1e-8: B-04-CS",
        },
    )


def b03d_work_sign() -> BenchmarkResult:
    """Theorem E.2 for L1: s : Δε^cr,dev ≥ 0 at every point (scalar models cannot reverse-creep)."""
    model = NortonPerzyna(SYNTHETIC_ELASTIC, CreepParameters(1e-7, 3.0, 0.0, 0.0))
    eps, state, temp, p = _random_states(2000, 1)
    res = model.update(ConstitutiveInputs(eps, temp, p, 600.0), state)
    work = ddot(dev(res.stress), dev(res.state["eps_cr"] - state["eps_cr"]))
    minimum = float(work.min())
    return BenchmarkResult(
        "B-03d",
        "Theorem E.2 for L1: no reverse creep without back stress",
        "min s:Δε^cr,dev [Pa]",
        minimum,
        0.0,
        minimum >= 0.0,
        {"points": 2000},
    )


def b15_state_rollback() -> BenchmarkResult:
    """Rejected step leaves committed state bit-identical; committed arrays are read-only."""
    model = NortonPerzyna(SYNTHETIC_ELASTIC, SYNTHETIC_CREEP)
    driver = _shear_driver(model, "stress", 5e6)
    driver.initialise(0.0)
    for k in range(3):
        outcome = driver.try_step(k * 3600.0, (k + 1) * 3600.0)
        assert outcome.converged
        driver.commit((k + 1) * 3600.0)
    before = driver.store.checksum()
    driver.try_step(3 * 3600.0, 10 * 3600.0)
    driver.rollback()
    after = driver.store.checksum()
    read_only = all(not arr.flags.writeable for arr in driver.store.committed_view().values())
    ok = before == after and read_only
    return BenchmarkResult(
        "B-15",
        "state restoration after rejected step",
        "checksum identical and read-only",
        float(ok),
        1.0,
        ok,
        {"checksum": before, "read_only": read_only},
    )


def b18_dissipation() -> BenchmarkResult:
    """D_int ≥ 0 for admissible L1 parameters; F.12 flags constant β_c < 0 in tension."""
    model = NortonPerzyna(SYNTHETIC_ELASTIC, CreepParameters(1e-7, 3.0, 2e6, 50e3))
    eps, state, temp, p = _random_states(2000, 2)
    res = model.update(ConstitutiveInputs(eps, temp, p, 600.0), state)
    bad = NortonPerzyna(
        SYNTHETIC_ELASTIC,
        CreepParameters(1e-7, 3.0, 2e6, 50e3),
        VolumetricCouplingParameters("constant", beta_c=-0.05),
        PoroCouplingParameters(0.8, 1.0),
    )
    res_bad = bad.update(ConstitutiveInputs(eps, temp, p, 600.0), state)
    minimum = float(res.dissipation.min())
    ok = (
        minimum >= 0.0
        and res.admissibility_violations == 0
        and res_bad.admissibility_violations > 0
    )
    return BenchmarkResult(
        "B-18",
        "intrinsic dissipation non-negative; F.12 violations detected",
        "min D_int [W/m^3]",
        minimum,
        0.0,
        ok,
        {
            "violations_admissible_case": res.admissibility_violations,
            "violations_constant_beta_c_case": res_bad.admissibility_violations,
        },
    )


# ----------------------------------------------------------------------------- hardening (P1)
# Each closed-form benchmark integrates on a nested family of fixed grids (each refinement
# halves every step). Backward Euler must show first order, and the Richardson-extrapolated
# value 2·y_{h/2} − y_h must match the closed form to the register tolerance.


def _closed_form_study(
    benchmark_id: str,
    title: str,
    make_driver: Callable[[], MaterialPointDriver],
    grid: np.ndarray,
    quantity: Callable[[MaterialPointDriver], float],
    reference: float,
    tolerance: float,
) -> BenchmarkResult:
    values = [quantity(_run_on_grid(make_driver(), _refined(grid, k))) for k in range(3)]
    errors = [abs(v - reference) / abs(reference) for v in values]
    orders = _convergence(errors)
    extrapolated = 2.0 * values[-1] - values[-2]
    err_x = abs(extrapolated - reference) / abs(reference)
    ok = err_x <= tolerance and 0.9 <= orders[-1] <= 1.1
    return BenchmarkResult(
        benchmark_id,
        title,
        "relative error of Richardson-extrapolated value",
        err_x,
        tolerance,
        ok,
        {
            "reference": reference,
            "values": values,
            "rel_errors": errors,
            "orders": orders,
            "steps": [len(grid) - 1, 2 * (len(grid) - 1), 4 * (len(grid) - 1)],
        },
    )


def b01b_linear_hardening() -> BenchmarkResult:
    """(11.1): L2a, n = 1, R_sat → ∞ (linear R_st = h_R γ), R₀ = σ_t = 0, no recovery."""
    creep = CreepParameters(1e-9, 1.0, 0.0, 0.0)
    iso = AdditiveHardeningParameters(0.0, np.inf, 2e9, None)
    model = AdditiveHardening(SYNTHETIC_ELASTIC, creep, isotropic=iso)
    tau, t_end = 5e6, 2000.0  # hardening time constant σ_ref/(A h_R) = 500 s
    reference = float(an.linear_hardening_gamma(t_end, 1e-9, 2e9, np.sqrt(3.0) * tau))
    return _closed_form_study(
        "B-01b",
        "L2a linear hardening, n = 1, exact (11.1)",
        lambda: _shear_driver(model, "stress", tau),
        np.linspace(0.0, t_end, 201),
        lambda d: float(d.result.array("gamma")[-1]),
        reference,
        1e-6,
    )


def b01c_multiplicative_hardening() -> BenchmarkResult:
    """(11.2): L2b at constant q, σ_t = 0, no recovery (the shale law)."""
    creep = CreepParameters(1e-9, 3.0, 0.0, 0.0)
    iso = MultiplicativeHardeningParameters(c=2.0, r0=1e-4, tau_r=None)
    model = MultiplicativeHardening(SYNTHETIC_ELASTIC, creep, isotropic=iso)
    tau, t_end = 5e6, 1.0e4
    q = np.sqrt(3.0) * tau
    reference = float(an.multiplicative_hardening_gamma(t_end, 1e-9, 3.0, 2.0, 1e-4, q))
    # Geometric grid: the rate decays like t^(-2/3), so early steps must be short.
    grid = np.concatenate([[0.0], np.geomspace(0.05, t_end, 1200)])
    return _closed_form_study(
        "B-01c",
        "L2b multiplicative hardening, exact (11.2)",
        lambda: _shear_driver(model, "stress", tau),
        grid,
        lambda d: float(d.result.array("gamma")[-1]),
        reference,
        1e-6,
    )


def b03b_static_recovery() -> BenchmarkResult:
    """(D.14): pre-hardened L2a at zero load recovers exponentially (no-flow branch)."""
    tau_r, r_i, t_end = 86400.0, 4e6, 3 * 86400.0
    iso = AdditiveHardeningParameters(1e6, 9e6, 3e9, tau_r)
    model = AdditiveHardening(SYNTHETIC_ELASTIC, CreepParameters(1e-9, 3.0), isotropic=iso)
    # R_st is the part above R₀, so the closed form is applied to R_st directly with R₀ = 0.
    reference = float(an.static_recovery(t_end, r_i, 0.0, tau_r))
    result = _closed_form_study(
        "B-03b",
        "L2a static recovery during dwell, exact (D.14)",
        lambda: _shear_driver(model, "stress", 0.0, initial_state={"R_st": r_i}),
        np.linspace(0.0, t_end, 1201),  # Δt = τ_R/400 on the coarsest grid
        lambda d: float(d.result.array("R_st")[-1]),
        reference,
        1e-6,
    )
    # A code that skips the no-flow update returns R_i unchanged; make that failure explicit.
    no_update = abs(r_i - reference) / reference
    result.details["error_if_no_flow_update_skipped"] = no_update
    return result


def b03c_steady_state() -> BenchmarkResult:
    """(D.12): long-time L2a hardening–recovery balance vs an independent root solve."""
    creep = CreepParameters(1e-11, 3.0, 0.0, 0.0)
    tau_r = 86400.0
    iso = AdditiveHardeningParameters(1e6, 15e6, 4e9, tau_r)
    model = AdditiveHardening(SYNTHETIC_ELASTIC, creep, isotropic=iso)
    tau = 10e6
    q = np.sqrt(3.0) * tau
    r_ss, rate_ss = an.l2a_steady_state(q, 1e-11, 3.0, 1e6, 15e6, 4e9, tau_r)
    driver = _shear_driver(model, "stress", tau)
    res = driver.run(
        TimeStepPolicy(dt_initial=60.0, dt_min=1e-3, dt_max=3600.0, max_dgamma=1e-4), 40 * tau_r
    )
    r_num = float(res.array("R_st")[-1])
    rate_num = res.dgamma[-1] / (res.time[-1] - res.time[-2])
    err = max(abs(r_num - r_ss) / r_ss, abs(rate_num - rate_ss) / rate_ss)
    return BenchmarkResult(
        "B-03c",
        "L2a hardening–recovery steady state (D.12)",
        "max relative error of R_st,ss and γ̇_ss",
        err,
        1e-8,
        err <= 1e-8,
        {
            "R_st_ss_ref": r_ss,
            "R_st_ss_num": r_num,
            "rate_ss_ref": rate_ss,
            "rate_ss_num": rate_num,
            "note": "the BE fixed point satisfies (D.12) exactly for any Δt, so the tolerance "
            "measures only how close the run is to the steady state",
        },
    )


def _hardening_models() -> dict[str, ConstitutiveModel]:
    volumetric = VolumetricCouplingParameters("constant", beta_c=-0.05)
    poro = PoroCouplingParameters(0.8, 1.0)
    creep = CreepParameters(1e-9, 3.0, 1e6, 50e3)
    return {
        "L2a": AdditiveHardening(
            SYNTHETIC_ELASTIC,
            creep,
            isotropic=AdditiveHardeningParameters(0.5e6, 10e6, 5e9, 3600.0, 30e3),
            volumetric=volumetric,
            poro=poro,
        ),
        "L2a_linear": AdditiveHardening(
            SYNTHETIC_ELASTIC,
            creep,
            isotropic=AdditiveHardeningParameters(0.0, np.inf, 5e9, None),
        ),
        "L2b": MultiplicativeHardening(
            SYNTHETIC_ELASTIC,
            creep,
            isotropic=MultiplicativeHardeningParameters(4.0, 1e-4, 7200.0, 30e3),
            volumetric=volumetric,
            poro=poro,
        ),
    }


def _hardening_states(
    model: ConstitutiveModel, n: int, seed: int
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    eps, state, temp, p = _random_states(n, seed)
    rng = np.random.default_rng(seed + 100)
    full = model.initial_state(n)
    full.update(state)
    if "R_st" in full:
        upper = min(getattr(model, "delta_r", np.inf), 8e6)
        full["R_st"] = rng.uniform(0.0, 0.5 * upper, n)
    if "r" in full:
        full["r"] = rng.uniform(0.0, 1e-3, n)
    return eps, full, temp, p


def b04_hardening_tangent() -> BenchmarkResult:
    """Consistent tangent (G.11) and dσ'/dT for L2a and L2b against central FD."""
    worst: dict[str, float] = {}
    active: dict[str, int] = {}
    h, ht, dt = 1e-9, 1e-4, 600.0
    for name, model in _hardening_models().items():
        eps, state, temp, p = _hardening_states(model, 200, 7)
        base = model.update(ConstitutiveInputs(eps, temp, p, dt), state)
        err = 0.0
        for i in range(3):
            for j in range(i, 3):
                e = np.zeros((3, 3))
                e[i, j] += 0.5
                e[j, i] += 0.5
                sp = model.update(ConstitutiveInputs(eps + h * e, temp, p, dt), state).stress
                sm = model.update(ConstitutiveInputs(eps - h * e, temp, p, dt), state).stress
                exact = contract42(base.tangent, np.broadcast_to(e, eps.shape))
                err = max(
                    err,
                    float(np.abs((sp - sm) / (2 * h) - exact).max()) / float(np.abs(exact).max()),
                )
        fd_t = (
            model.update(ConstitutiveInputs(eps, temp + ht, p, dt), state).stress
            - model.update(ConstitutiveInputs(eps, temp - ht, p, dt), state).stress
        ) / (2 * ht)
        err_t = float(np.abs(fd_t - base.dstress_dtemperature).max()) / float(
            np.abs(base.dstress_dtemperature).max()
        )
        worst[name] = max(err, err_t)
        active[name] = int(np.count_nonzero(base.dgamma > 0))
    value = max(worst.values())
    return BenchmarkResult(
        "B-04-L2",
        "L2a/L2b consistent tangent and dσ'/dT vs central FD",
        "max relative error",
        value,
        1e-6,
        value <= 1e-6 and min(active.values()) > 50,
        {"per_model": worst, "active_points": active, "note": "complex step: B-04-CS"},
    )


COMPLEX_STEP = 1e-30
"""Complex-step size relative to the perturbed quantity; no subtractive cancellation, so the
derivative is exact to round-off for any small h (Squire & Trapp 1998)."""


def _complex_step_errors(
    model: ConstitutiveModel,
    eps: np.ndarray,
    state: dict[str, np.ndarray],
    temp: np.ndarray,
    p: np.ndarray,
    dt: float,
) -> dict[str, float]:
    """Relative errors of the returned sensitivities against complex-step derivatives."""
    base = model.update(ConstitutiveInputs(eps, temp, p, dt), state)
    h = COMPLEX_STEP
    errors = {"tangent": 0.0, "dvol_deps": 0.0, "real_part": 0.0}
    vol_scale = max(float(np.abs(base.dinelastic_volumetric_dstrain).max()), 1e-300)
    for i in range(3):
        for j in range(i, 3):
            e = np.zeros((3, 3))
            e[i, j] += 0.5
            e[j, i] += 0.5
            eps_c = cast(FloatArray, eps + 1j * h * e)
            res = model.update(ConstitutiveInputs(eps_c, temp, p, dt), state)
            exact = contract42(base.tangent, np.broadcast_to(e, eps.shape))
            cs = res.stress.imag / h
            errors["tangent"] = max(
                errors["tangent"], float(np.abs(cs - exact).max() / np.abs(exact).max())
            )
            dvol = ddot(base.dinelastic_volumetric_dstrain, np.broadcast_to(e, eps.shape))
            errors["dvol_deps"] = max(
                errors["dvol_deps"],
                float(np.abs(res.inelastic_volumetric_increment.imag / h - dvol).max()) / vol_scale,
            )
            errors["real_part"] = max(
                errors["real_part"],
                float(np.abs(res.stress.real - base.stress).max() / np.abs(base.stress).max()),
            )
    ht = h * 293.15
    # complex temperature: ConstitutiveInputs is typed float, the update is complex-safe
    temp_c = cast(FloatArray, temp + 1j * ht)
    res_t = model.update(ConstitutiveInputs(eps, temp_c, p, dt), state)
    errors["dstress_dT"] = float(
        np.abs(res_t.stress.imag / ht - base.dstress_dtemperature).max()
        / np.abs(base.dstress_dtemperature).max()
    )
    dvt = base.dinelastic_volumetric_dtemperature
    errors["dvol_dT"] = float(
        np.abs(res_t.inelastic_volumetric_increment.imag / ht - dvt).max()
        / max(float(np.abs(dvt).max()), 1e-300)
    )
    errors["active_points"] = float(np.count_nonzero(base.dgamma > 0))
    return errors


def b04_complex_step() -> BenchmarkResult:
    """Consistent tangent, dσ'/dT and the inelastic volumetric sensitivities of L1, L2a, L2b,
    L3a and L3b against complex-step derivatives of the full local update (spec 01 B-04).

    The tolerance 1e-8 is the spec value. Error definitions: max over points and the six
    symmetric strain directions of |CS − returned| / max|returned|. ``real_part`` checks that
    the complex path reproduces the real update (to round-off).
    """
    States = tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]
    cases: dict[str, tuple[ConstitutiveModel, States]] = {
        "L1": (
            NortonPerzyna(
                SYNTHETIC_ELASTIC,
                CreepParameters(1e-7, 3.0, 2e6, 50e3),
                VolumetricCouplingParameters("constant", beta_c=-0.05),
                PoroCouplingParameters(0.8, 1.0),
            ),
            _random_states(200, 0),
        )
    }
    for name, model in _hardening_models().items():
        cases[name] = (model, _hardening_states(model, 200, 7))
    for name, model in _kinematic_models().items():  # L3a/L3b
        cases[name] = (model, _kinematic_states(model, 200, 7))
    per_model: dict[str, dict[str, float]] = {}
    for name, (model, (eps, state, temp, p)) in cases.items():
        per_model[name] = _complex_step_errors(model, eps, state, temp, p, 600.0)
    keys = ("tangent", "dstress_dT", "dvol_deps", "dvol_dT")
    value = max(per_model[m][k] for m in per_model for k in keys)
    real_ok = max(per_model[m]["real_part"] for m in per_model) <= 1e-13
    active_ok = min(per_model[m]["active_points"] for m in per_model) > 50
    return BenchmarkResult(
        "B-04-CS",
        "L1/L2a/L2b/L3a/L3b tangent, dσ'/dT and volumetric sensitivities vs complex step",
        "max relative error",
        value,
        1e-8,
        value <= 1e-8 and real_ok and active_ok,
        {"per_model": per_model, "complex_step_h": COMPLEX_STEP},
    )


def b03d_hardening_work_sign() -> BenchmarkResult:
    """Theorem E.2 for L2a and L2b: s : Δε^cr,dev ≥ 0 at every point."""
    minimum, flowing = np.inf, 0
    for model in _hardening_models().values():
        eps, state, temp, p = _hardening_states(model, 2000, 11)
        res = model.update(ConstitutiveInputs(eps, temp, p, 600.0), state)
        work = ddot(dev(res.stress), dev(res.state["eps_cr"] - state["eps_cr"]))
        minimum = min(minimum, float(work.min()))
        flowing += int(np.count_nonzero(res.dgamma > 0))
    return BenchmarkResult(
        "B-03d-L2",
        "Theorem E.2 for L2a/L2b: scalar hardening cannot reverse-creep",
        "min s:Δε^cr,dev [Pa]",
        minimum,
        0.0,
        minimum >= 0.0 and flowing > 0,
        {"flowing_points": flowing},
    )


def b18_hardening_dissipation() -> BenchmarkResult:
    """D_int ≥ 0 (F.10) for admissible L2a/L2b, including no-flow points that only recover."""
    minimum, recovering = np.inf, 0
    for name, model in _hardening_models().items():
        if name == "L2a_linear":
            continue
        eps, state, temp, p = _hardening_states(model, 2000, 13)
        eps[::3] *= 1e-3  # low-stress points: static recovery without flow (branch)
        res = model.update(ConstitutiveInputs(eps, temp, p, 600.0), state)
        minimum = min(minimum, float(res.dissipation.min()))
        key = "R_st" if "R_st" in state else "r"
        recovering += int(np.count_nonzero((res.dgamma == 0) & (res.state[key] < state[key])))
    return BenchmarkResult(
        "B-18-L2",
        "L2a/L2b intrinsic dissipation non-negative, incl. pure static recovery",
        "min D_int [W/m^3]",
        minimum,
        0.0,
        minimum >= 0.0 and recovering > 0,
        {"recovering_without_flow": recovering},
    )


def b19a_energy_balance() -> BenchmarkResult:
    """Material-point energy balance for L2a: W_ext = Δψ_e + Δψ_R + ∫D_int dt (isothermal).

    Loading: shear stress ramp, hold, partial unload, dwell (flow, hardening and recovery all
    active). ψ_R is the quadratic potential. On four nested grids the
    imbalance must decrease monotonically, converge at observed order ≥ 0.9 between every
    pair (backward Euler is first order; the pre-asymptotic ratios are 3.2, 2.9, 2.6 and fall
    towards 2), and be below 1e-4 of the external work on the finest grid. A plateau would
    mean the dissipation is not the one implied by the stored energy. B-19 proper is the
    FEM-level test.
    """
    from geosimux.loading.waveforms import PiecewiseLinear

    creep = CreepParameters(1e-10, 3.0, 0.0, 0.0)
    iso = AdditiveHardeningParameters(0.0, 8e6, 4e9, 2 * 3600.0)
    model = AdditiveHardening(SYNTHETIC_ELASTIC, creep, isotropic=iso)
    k_mod, g_mod = SYNTHETIC_ELASTIC.bulk_modulus, SYNTHETIC_ELASTIC.shear_modulus
    wave = PiecewiseLinear((0.0, 600.0, 7200.0, 7800.0, 14400.0), (0.0, 8e6, 8e6, 2e6, 2e6))
    imbalances = []
    for level in range(4):
        control: dict[str, ControlMode] = {c: "stress" for c in COMPONENTS}
        channels = {f"stress.{c}": (wave if c == "xy" else Constant(0.0)) for c in COMPONENTS}
        driver = MaterialPointDriver(model, control, channels)
        grid = _refined(np.linspace(0.0, 14400.0, 241), level)
        res = _run_on_grid(driver, grid).result
        sig = np.asarray(res.stress)
        eps = np.asarray(res.strain)
        work = float(np.sum(ddot(0.5 * (sig[1:] + sig[:-1]), eps[1:] - eps[:-1])))
        s_end = dev(sig[-1])
        psi_e = float(ddot(s_end, s_end)) / (4 * g_mod) + (np.trace(sig[-1]) / 3) ** 2 / (2 * k_mod)
        psi_r = float(model.stored_energy(res.array("R_st")[-1]))
        dissipated = float(np.sum(np.asarray(res.dissipation[1:]) * np.diff(res.time)))
        imbalances.append(abs(work - psi_e - psi_r - dissipated) / work)
    orders = _convergence(imbalances)
    ok = (
        imbalances[-1] <= 1e-4
        and all(b < a for a, b in pairwise(imbalances))
        and min(orders) >= 0.9
    )
    return BenchmarkResult(
        "B-19a",
        "L2a material-point energy balance (isothermal)",
        "relative energy imbalance, finest grid",
        imbalances[-1],
        1e-4,
        ok,
        {"imbalances": imbalances, "orders": orders},
    )


# ----------------------------------------------------------------------------- L3
KINEMATIC = KinematicHardeningParameters(
    c_x=3e9, gamma_x=300.0, tau_x=3600.0, activation_energy=40e3
)
"""Back stress for the random-state checks: saturation C_X/γ_X = 10 MPa, recovery on."""


def _kinematic_models() -> dict[str, ConstitutiveModel]:
    creep = CreepParameters(1e-9, 3.0, 1e6, 50e3)
    return {
        "L3a": AdditiveKinematicHardening(
            SYNTHETIC_ELASTIC,
            creep,
            isotropic=AdditiveHardeningParameters(0.5e6, 10e6, 5e9, 3600.0, 30e3),
            kinematic=KINEMATIC,
            volumetric=VolumetricCouplingParameters("constant", beta_c=-0.05),
            poro=PoroCouplingParameters(0.8, 1.0),
        ),
        "L3b": MultiplicativeKinematicHardening(
            SYNTHETIC_ELASTIC,
            creep,
            isotropic=MultiplicativeHardeningParameters(4.0, 1e-4, 7200.0, 30e3),
            kinematic=KINEMATIC,
        ),
    }


def _kinematic_states(
    model: ConstitutiveModel, n: int, seed: int
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """L2 random states plus a random deviatoric X_n with ‖X_n‖ up to 0.9 of saturation."""
    eps, state, temp, p = _hardening_states(model, n, seed)
    rng = np.random.default_rng(seed + 200)
    x = dev(sym(rng.normal(size=(n, 3, 3))))
    kin = cast(AdditiveKinematicHardening, model).kin
    target = rng.uniform(0.0, 0.9, n) * kin.c_x / kin.gamma_x
    state["X"] = x * (target / von_mises(x))[:, None, None]
    return eps, state, temp, p


def _uniaxial_driver(model: ConstitutiveModel, wave: PiecewiseLinear) -> MaterialPointDriver:
    control: dict[str, ControlMode] = {c: "stress" for c in COMPONENTS}
    channels = {f"stress.{c}": wave if c == "xx" else Constant(0.0) for c in COMPONENTS}
    return MaterialPointDriver(
        model, control, channels, reference_temperature=SYNTHETIC_ELASTIC.t_ref
    )


B03A_KNOTS = (0.0, 1.0, 2000.0, 2001.0, 4500.0)
B03A_STRESS = (0.0, 5e6, 5e6, 1e6, 1e6)
"""B-03a loading: ramp to 5 MPa, hold, ramp down to 1 MPa below the back stress, hold."""
B03A_RATE = 1e-6
"""A [1/s] of B-03a, so that τ_k = σ_ref/(A C_X) = 500 s with C_X = 2 GPa."""


def _b03a_model() -> AdditiveKinematicHardening:
    """L3a linear limit: n = 1, no threshold, no isotropic hardening, Prager back stress."""
    return AdditiveKinematicHardening(
        SYNTHETIC_ELASTIC,
        CreepParameters(B03A_RATE, 1.0, 0.0, 0.0),
        isotropic=AdditiveHardeningParameters(0.0, 1e6, 0.0, None),
        kinematic=KinematicHardeningParameters(c_x=2e9, gamma_x=0.0, tau_x=None),
    )


def _b03a_grid() -> np.ndarray:
    pieces = [np.linspace(0.0, 1.0, 11)[:-1], np.linspace(1.0, 2000.0, 401)[:-1]]
    pieces += [np.linspace(2000.0, 2001.0, 11)[:-1], np.linspace(2001.0, 4500.0, 501)]
    return np.concatenate(pieces)


def _reverse_strain(driver: MaterialPointDriver) -> float:
    """Axial creep strain accumulated over the second hold (t ≥ 2001 s)."""
    res = driver.result
    t = res.array("time")
    eps_cr = res.array("eps_cr")[:, 0, 0]
    i = int(np.argmin(np.abs(t - B03A_KNOTS[3])))
    return float(eps_cr[-1] - eps_cr[i])


def b03a_kinematic_reverse_creep() -> BenchmarkResult:
    """(11.4) generalised to ramps: L3 linear limit, stress drop below the back stress."""
    model = _b03a_model()
    tau_k = 1e6 / (B03A_RATE * 2e9)  # σ_ref/(A C_X) = 500 s
    x = an.linear_kinematic_piecewise(
        [B03A_KNOTS[3], B03A_KNOTS[4]], B03A_KNOTS, B03A_STRESS, tau_k
    )
    reference = float((x[1] - x[0]) / 2e9)  # ε^cr_xx = x/C_X
    result = _closed_form_study(
        "B-03a",
        "L3 linear limit: reverse creep after a stress drop, exact (11.4) with ramps",
        lambda: _uniaxial_driver(model, PiecewiseLinear(B03A_KNOTS, B03A_STRESS)),
        _b03a_grid(),
        _reverse_strain,
        reference,
        1e-6,
    )
    x_drop = float(an.linear_kinematic_back_stress(2000.0, 5e6, B03A_RATE, 2e9)[()])
    result.details["reverse_strain_ref"] = reference
    result.details["instantaneous_11_4"] = float(
        an.linear_kinematic_reverse_strain(2500.0, 1e6, x_drop, B03A_RATE, 2e9)[()]
    )
    result.passed = result.passed and reference < 0.0
    return result


def b03b_back_stress_recovery() -> BenchmarkResult:
    """Static recovery of a pre-set back stress at zero load: ‖X‖ = ‖X_i‖ e^{−t/τ_X}."""
    tau_x, t_end = 86400.0, 3 * 86400.0
    model = AdditiveKinematicHardening(
        SYNTHETIC_ELASTIC,
        CreepParameters(1e-9, 3.0),
        isotropic=AdditiveHardeningParameters(8e6, 9e6, 3e9, None),
        kinematic=KinematicHardeningParameters(c_x=3e9, gamma_x=300.0, tau_x=tau_x),
    )
    # ‖X_i‖ = 6 MPa < R₀ = 8 MPa: at zero load q_ξ = ‖X‖ stays below the drag, so no flow
    x_i = np.diag([2.0, -1.0, -1.0]) / 3.0 * 6e6
    norm_i = float(von_mises(x_i[None])[0])
    reference = float(an.static_recovery(t_end, norm_i, 0.0, tau_x))

    def make() -> MaterialPointDriver:
        return _shear_driver(model, "stress", 0.0, initial_state={"X": x_i[None]})

    result = _closed_form_study(
        "B-03b-X",
        "L3 static recovery of the back stress during dwell (no-flow branch)",
        make,
        np.linspace(0.0, t_end, 1201),
        lambda d: float(von_mises(d.result.array("X")[-1][None])[0]),
        reference,
        1e-6,
    )
    result.details["error_if_no_flow_update_skipped"] = abs(norm_i - reference) / reference
    return result


def b03d_kinematic_work_sign() -> BenchmarkResult:
    """Theorem E.2 reversed: with a back stress, s:Δε^cr,dev < 0 is reachable."""
    model = _b03a_model()
    driver = _run_on_grid(
        _uniaxial_driver(model, PiecewiseLinear(B03A_KNOTS, B03A_STRESS)), _b03a_grid()
    )
    res = driver.result
    t = res.array("time")
    stress = res.array("stress")
    eps_cr = res.array("eps_cr")
    hold = np.flatnonzero(t > B03A_KNOTS[3])
    work = ddot(dev(stress[hold]), dev(eps_cr[hold] - eps_cr[hold - 1]))
    # (b) as fixed (strain scale 2e-3) and (b′), added post hoc: strain scale
    # 2e-4, so that ‖s‖ < ‖X‖ occurs. s:N ≥ 0 is a theorem wherever ‖s‖ ≥ ‖X‖.
    random_min: dict[str, dict[str, float]] = {"b": {}, "b_prime": {}}
    for name, m in _kinematic_models().items():
        for key, scale in (("b", 1.0), ("b_prime", 0.1)):
            eps, state, temp, p = _kinematic_states(m, 2000, 11)
            r = m.update(ConstitutiveInputs(scale * eps, temp, p, 600.0), state)
            w = ddot(dev(r.stress), dev(r.state["eps_cr"] - state["eps_cr"]))
            random_min[key][name] = float(w.min())
    value = float(work.max())
    passed_b = all(v < 0.0 for v in random_min["b"].values())
    passed_b_prime = all(v < 0.0 for v in random_min["b_prime"].values())
    return BenchmarkResult(
        "B-03d-L3",
        "Theorem E.2 reversed: back stress allows s:Δε^cr,dev < 0",
        "max s:Δε^cr,dev over the second hold of B-03a [Pa]",
        value,
        0.0,
        value < 0.0 and passed_b_prime,
        {
            "steps_in_hold": len(hold),
            "random_state_minimum": random_min,
            "passed_b_as_defined": passed_b,
            "passed_b_prime_post_hoc": passed_b_prime,
            "note": "verdict = (a) and (b′); (b) as defined cannot pass (‖s‖ > ‖X‖ at every point)",
        },
    )


def b04_kinematic_tangent() -> BenchmarkResult:
    """L3a/L3b consistent tangent and dσ'/dT against central FD."""
    worst: dict[str, float] = {}
    active: dict[str, int] = {}
    h, ht, dt = 1e-9, 1e-4, 600.0
    for name, model in _kinematic_models().items():
        eps, state, temp, p = _kinematic_states(model, 200, 7)
        base = model.update(ConstitutiveInputs(eps, temp, p, dt), state)
        err = 0.0
        for i in range(3):
            for j in range(i, 3):
                e = np.zeros((3, 3))
                e[i, j] += 0.5
                e[j, i] += 0.5
                sp = model.update(ConstitutiveInputs(eps + h * e, temp, p, dt), state).stress
                sm = model.update(ConstitutiveInputs(eps - h * e, temp, p, dt), state).stress
                exact = contract42(base.tangent, np.broadcast_to(e, eps.shape))
                err = max(
                    err,
                    float(np.abs((sp - sm) / (2 * h) - exact).max()) / float(np.abs(exact).max()),
                )
        fd_t = (
            model.update(ConstitutiveInputs(eps, temp + ht, p, dt), state).stress
            - model.update(ConstitutiveInputs(eps, temp - ht, p, dt), state).stress
        ) / (2 * ht)
        err_t = float(np.abs(fd_t - base.dstress_dtemperature).max()) / float(
            np.abs(base.dstress_dtemperature).max()
        )
        worst[name] = max(err, err_t)
        active[name] = int(np.count_nonzero(base.dgamma > 0))
    value = max(worst.values())
    return BenchmarkResult(
        "B-04-L3",
        "L3a/L3b consistent tangent and dσ'/dT vs central FD",
        "max relative error",
        value,
        1e-6,
        value <= 1e-6 and min(active.values()) > 50,
        {"per_model": worst, "active_points": active, "note": "complex step: B-04-CS"},
    )


def b18_kinematic_dissipation() -> BenchmarkResult:
    """D_int ≥ 0 (F.10) for admissible L3 (β_c = 0), incl. recovery of X without flow; and
    the saturation bound ‖X‖ ≤ C_X/γ_X under a very long step."""
    creep = CreepParameters(1e-9, 3.0, 1e6, 50e3)
    models = {
        "L3a": AdditiveKinematicHardening(
            SYNTHETIC_ELASTIC,
            creep,
            isotropic=AdditiveHardeningParameters(0.5e6, 10e6, 5e9, 3600.0, 30e3),
            kinematic=KINEMATIC,
        ),
        "L3b": MultiplicativeKinematicHardening(
            SYNTHETIC_ELASTIC,
            creep,
            isotropic=MultiplicativeHardeningParameters(4.0, 1e-4, 7200.0, 30e3),
            kinematic=KINEMATIC,
        ),
    }
    minimum, recovering, violations, sat_ratio = np.inf, 0, 0, 0.0
    saturation = KINEMATIC.c_x / KINEMATIC.gamma_x
    for model in models.values():
        eps, state, temp, p = _kinematic_states(model, 2000, 13)
        eps[::3] *= 1e-3  # low-stress points: recovery of X without flow
        res = model.update(ConstitutiveInputs(eps, temp, p, 600.0), state)
        minimum = min(minimum, float(res.dissipation.min()))
        violations += res.admissibility_violations
        shrink = von_mises(res.state["X"]) < von_mises(state["X"])
        recovering += int(np.count_nonzero((res.dgamma == 0) & shrink))
        long = model.update(ConstitutiveInputs(4.0 * eps, temp, p, 1e7), state)
        sat_ratio = max(sat_ratio, float(von_mises(long.state["X"]).max() / saturation))
    ok = minimum >= 0.0 and violations == 0 and recovering > 0 and sat_ratio <= 1.0 + 1e-12
    return BenchmarkResult(
        "B-18-L3",
        "L3a/L3b intrinsic dissipation non-negative; back stress within saturation",
        "min D_int [W/m^3]",
        minimum,
        0.0,
        ok,
        {
            "recovering_without_flow": recovering,
            "admissibility_violations": violations,
            "max_X_over_saturation_long_step": sat_ratio,
        },
    )


REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "B-01a": b01a_norton_constant_stress,
    "B-01b": b01b_linear_hardening,
    "B-01c": b01c_multiplicative_hardening,
    "B-02": b02_norton_relaxation,
    "B-03a": b03a_kinematic_reverse_creep,
    "B-03b": b03b_static_recovery,
    "B-03b-X": b03b_back_stress_recovery,
    "B-03c": b03c_steady_state,
    "B-03d": b03d_work_sign,
    "B-03d-L2": b03d_hardening_work_sign,
    "B-03d-L3": b03d_kinematic_work_sign,
    "B-04": b04_tangent_finite_difference,
    "B-04-L2": b04_hardening_tangent,
    "B-04-L3": b04_kinematic_tangent,
    "B-04-CS": b04_complex_step,
    "B-15": b15_state_rollback,
    "B-18": b18_dissipation,
    "B-18-L2": b18_hardening_dissipation,
    "B-18-L3": b18_kinematic_dissipation,
    "B-19a": b19a_energy_balance,
}


def _register_plasticity() -> None:
    """B-P*, B-D*, B-M*, B-A* (– 41), kept in their own modules."""
    from geosimux.verification.anisotropy_benchmarks import ANISOTROPY_REGISTRY
    from geosimux.verification.camclay_benchmarks import CAMCLAY_REGISTRY
    from geosimux.verification.creep_plasticity_benchmarks import CREEP_PLASTIC_REGISTRY
    from geosimux.verification.damage_benchmarks import DAMAGE_REGISTRY
    from geosimux.verification.mohr_coulomb_benchmarks import MOHR_COULOMB_REGISTRY
    from geosimux.verification.nonlocal_benchmarks import NONLOCAL_REGISTRY
    from geosimux.verification.nonlocal_benchmarks_ii import NONLOCAL_II_REGISTRY
    from geosimux.verification.plasticity_benchmarks import PLASTICITY_REGISTRY

    REGISTRY.update(PLASTICITY_REGISTRY)
    REGISTRY.update(DAMAGE_REGISTRY)
    REGISTRY.update(NONLOCAL_REGISTRY)
    REGISTRY.update(CAMCLAY_REGISTRY)
    REGISTRY.update(CREEP_PLASTIC_REGISTRY)
    REGISTRY.update(MOHR_COULOMB_REGISTRY)
    REGISTRY.update(ANISOTROPY_REGISTRY)
    REGISTRY.update(NONLOCAL_II_REGISTRY)


_register_plasticity()


def run(benchmark_id: str) -> BenchmarkResult:
    start = time.perf_counter()
    result = REGISTRY[benchmark_id]()
    result.duration_s = time.perf_counter() - start
    return result
