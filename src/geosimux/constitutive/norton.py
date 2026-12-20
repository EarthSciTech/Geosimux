"""Level L1: Norton–Perzyna creep without hardening (spec 01 eqs. D.1–D.4, G.3, G.8, G.13).

γ̇ = A Θ_c(T) ⟨(q − σ_t)/σ_ref⟩ⁿ,  ε̇^cr = γ̇ (N + β_c/3 I),  N = (3/2) s/q.

Integration: backward Euler with radial return. The scalar equation for Δγ is solved in the
well-conditioned overstress form (spec 01 G.8),

    F̃(Δγ) = (q_tr − 3GΔγ − σ_t)/σ_ref − (Δγ/(Δt A Θ_c))^{1/n} = 0,

by safeguarded Newton inside the bracket [0, (q_tr − σ_t)/(3G)], where F̃ changes sign
(spec 01 §G.3 step 8). The algorithmic tangent is the closed form (G.13) with G̃ = G.

Scaffold limits: no Kelvin branch; constant β_c only (the
admissible compaction form F.13 arrives with the generic return map).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from geosimux.constitutive.base import (
    ConstitutiveInputs,
    ConstitutiveModel,
    ConstitutiveResult,
    IntArray,
    StateSpec,
    StateVariable,
)
from geosimux.constitutive.parameters import (
    CreepParameters,
    PoroCouplingParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.radial_return import compaction_return, polish
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import I2, I4_DEV, I4_VOL, FloatArray, dev, outer, trace, von_mises
from geosimux.materials.thermal_activation import arrhenius_factor, dlog_arrhenius_dT

CREEP_STATE = (
    StateVariable("eps_cr", (3, 3), "-", "creep strain tensor ε^cr (spec 01 C.1)"),
    StateVariable("gamma", (), "-", "accumulated equivalent creep strain γ (diagnostic)"),
)

MAX_LOCAL_ITERATIONS = 200
"""Bisection alone halves the bracket each time, so 200 iterations always suffice."""


def norton_rate_tensor(
    stress: FloatArray,
    temperature: FloatArray,
    elastic: ThermoElasticParameters,
    creep: CreepParameters,
    beta_c: float,
    *,
    back_stress: FloatArray | None = None,
    extra_threshold: FloatArray | float = 0.0,
    multiplier: FloatArray | float = 1.0,
) -> FloatArray:
    """ε̇ = γ̇ (N + β_c/3 I), γ̇ = m A Θ_c ⟨(q_ξ − σ_t − R)/σ_ref⟩ⁿ, N = (3/2) ξ/q_ξ, ξ = s − X.

    The Norton–Perzyna rate at a given state; with X = 0, R = 0 and m = 1 it is L1.
    """
    s = dev(np.asarray(stress))
    xi = s if back_stress is None else s - np.asarray(back_stress)
    q = von_mises(xi)
    theta = arrhenius_factor(np.asarray(temperature), creep.activation_energy, elastic.t_ref)
    over = (q - creep.threshold - extra_threshold) / creep.sigma_ref
    over = np.where(over > 0.0, over, 0.0)
    gdot = multiplier * creep.rate_factor * theta * over**creep.stress_exponent
    safe_q = np.where(q > 0.0, q, 1.0)
    flow = np.where((q > 0.0)[:, None, None], 1.5 * xi / safe_q[:, None, None], 0.0)
    return np.asarray(gdot[:, None, None] * (flow + beta_c / 3.0 * I2))


class NortonPerzyna(ConstitutiveModel):
    """L1 creep model. See module docstring for equations and integration scheme."""

    level = "L1"

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        creep: CreepParameters,
        volumetric: VolumetricCouplingParameters | None = None,
        poro: PoroCouplingParameters | None = None,
    ) -> None:
        self.elastic = elastic
        self.creep = creep
        self.volumetric = volumetric or VolumetricCouplingParameters()
        self.poro = poro or PoroCouplingParameters()
        if self.volumetric.form == "compaction" and (
            self.volumetric.beta_c0 < 0.0 or not (0.0 < self.volumetric.sigma_c < math.inf)
        ):
            raise ValueError("compaction form: beta_c0 >= 0 and 0 < sigma_c < inf (F.13)")

    @property
    def beta_c(self) -> float:
        return self.volumetric.beta_c if self.volumetric.form == "constant" else 0.0

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec(CREEP_STATE)

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """L1 is memoryless: its frozen-state rate is its own rate."""
        return norton_rate_tensor(stress, temperature, self.elastic, self.creep, self.beta_c)

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e, c = self.elastic, self.creep
        bulk, shear, beta_c = e.bulk_modulus, e.shear_modulus, self.beta_c
        n_pts, dt = inputs.n_points, inputs.dt
        eps, temp, p = inputs.strain, inputs.temperature, inputs.pore_pressure
        eps_cr_n, gamma_n = state_n["eps_cr"], state_n["gamma"]

        theta = arrhenius_factor(temp, c.activation_energy, e.t_ref)
        s_tr = 2.0 * shear * dev(eps - eps_cr_n)
        q_tr = von_mises(s_tr)
        over0 = (q_tr - c.threshold) / c.sigma_ref
        rate_scale = dt * c.rate_factor * theta  # w = Δt A Θ_c [-]
        if inputs.rate_multiplier is not None:  # chemical creep-rate factor, fixed in the step
            rate_scale = rate_scale * inputs.rate_multiplier
        active = (np.real(over0) > 0.0) & (np.real(rate_scale) > 0.0)

        dgamma = np.zeros(n_pts, dtype=np.result_type(eps, temp, float))
        iterations = np.zeros(n_pts, dtype=np.int64)
        if np.any(active):
            dgamma[active], iterations[active] = self._solve_dgamma(
                q_tr[active], over0[active], rate_scale[active]
            )

        safe_q = np.where(np.real(q_tr) > 0.0, q_tr, 1.0)
        flow = np.where(active[:, None, None], 1.5 * s_tr / safe_q[:, None, None], 0.0)
        s_new = s_tr - 2.0 * shear * dgamma[:, None, None] * flow
        d_temp = temp - e.t_ref
        shift = self.poro.alpha_in - self.poro.alpha
        comp = None
        beta_pt = beta_c * np.ones(n_pts)
        if self.volumetric.form == "compaction":
            # F.13: the L1 residual does not depend on σ'_m, so the mean stress follows from
            # the solved Δγ by one scalar (closed-form) equation
            mean_trial = bulk * (trace(eps) - trace(eps_cr_n) - e.thermal_expansion * d_temp)
            comp = compaction_return(
                bulk, self.volumetric.beta_c0, self.volumetric.sigma_c, mean_trial, shift * p, dgamma
            )
            beta_pt = comp.beta_c
        d_eps_cr = dgamma[:, None, None] * (flow + beta_pt[:, None, None] / 3.0 * I2)
        eps_cr = eps_cr_n + d_eps_cr
        mean = bulk * (trace(eps) - trace(eps_cr) - e.thermal_expansion * d_temp)
        stress = s_new + mean[:, None, None] * I2

        # ---- algorithmic tangent (spec 01 G.13 with G̃ = G) -----------------------------
        q_new = q_tr - 3.0 * shear * dgamma
        over_raw = (q_new - c.threshold) / c.sigma_ref
        over = np.where(np.real(over_raw) > 0.0, over_raw, 0.0)
        kappa = np.where(
            active,
            rate_scale * c.stress_exponent / c.sigma_ref * over ** (c.stress_exponent - 1.0),
            0.0,
        )
        denom = 1.0 + 3.0 * shear * kappa
        ratio = np.where(active, dgamma / safe_q, 0.0)
        tangent = (
            3.0 * bulk * I4_VOL
            + (2.0 * shear * (1.0 - 3.0 * shear * ratio))[:, None, None, None, None] * I4_DEV
            + (4.0 * shear**2 * (ratio - kappa / denom))[:, None, None, None, None]
            * outer(flow, flow)
            - (2.0 * shear * bulk * beta_pt * kappa / denom)[:, None, None, None, None]
            * outer(np.broadcast_to(I2, (n_pts, 3, 3)), flow)
        )

        # ---- temperature and volumetric sensitivities (spec 01 G.16) -----------------------
        ddgamma_dtemp = np.where(
            active, dgamma * dlog_arrhenius_dT(temp, c.activation_energy) / denom, 0.0
        )
        mean_dtemp = -bulk * e.thermal_expansion - bulk * beta_pt * ddgamma_dtemp
        dstress_dtemp = (
            mean_dtemp[:, None, None] * I2 - (2.0 * shear * ddgamma_dtemp)[:, None, None] * flow
        )
        ddgamma_deps = (2.0 * shear * kappa / denom)[:, None, None] * flow
        dstress_dp = np.zeros((n_pts, 3, 3), dtype=stress.dtype)
        dvin_deps = beta_pt[:, None, None] * ddgamma_deps
        dvin_dtemp = beta_pt * ddgamma_dtemp
        dvin_dp = np.zeros(n_pts, dtype=stress.dtype)
        if comp is not None:
            # every derivative of σ'_m is scaled by 1/D_h; β_c follows p'' = −σ''_m (F.13)
            eye = np.broadcast_to(I2, (n_pts, 3, 3))
            mean_deps = bulk * eye - (bulk * beta_pt)[:, None, None] * ddgamma_deps
            cut = 1.0 - comp.inv_dh
            tangent = tangent - cut[:, None, None, None, None] * outer(eye, mean_deps)
            dstress_dtemp = dstress_dtemp - (cut * mean_dtemp)[:, None, None] * I2
            dstress_dp = (shift * (comp.inv_dh - 1.0))[:, None, None] * eye
            gain = dgamma * comp.dbeta_dpp * comp.inv_dh
            dvin_deps = dvin_deps + gain[:, None, None] * mean_deps
            dvin_dtemp = dvin_dtemp + gain * mean_dtemp
            dvin_dp = gain * shift

        # ---- dissipation (spec 01 F.10 with R_st = 0, X = 0) ------------------------------
        sigma_m_eff = mean + shift * p
        flow_power = q_new + beta_pt * sigma_m_eff
        dissipation = np.where(dt > 0.0, dgamma / max(dt, np.finfo(float).tiny) * flow_power, 0.0)
        violations = int(np.count_nonzero((np.real(dgamma) > 0.0) & (np.real(flow_power) < 0.0)))

        return ConstitutiveResult(
            stress=stress,
            state={"eps_cr": eps_cr, "gamma": gamma_n + dgamma},
            tangent=tangent,
            dstress_dtemperature=dstress_dtemp,
            dstress_dpressure=dstress_dp,
            inelastic_volumetric_increment=beta_pt * dgamma,
            dinelastic_volumetric_dstrain=dvin_deps,
            dinelastic_volumetric_dtemperature=dvin_dtemp,
            dinelastic_volumetric_dpressure=dvin_dp,
            dissipation=dissipation,
            dgamma=dgamma,
            recovery_increment=np.zeros(n_pts),
            local_iterations=iterations,
            admissibility_violations=violations,
        )

    def _solve_dgamma(
        self, q_tr: FloatArray, over0: FloatArray, w: FloatArray
    ) -> tuple[FloatArray, IntArray]:
        """Safeguarded Newton on F̃ (spec 01 G.8), vectorised over active points."""
        shear = self.elastic.shear_modulus
        sigma_ref, sigma_t = self.creep.sigma_ref, self.creep.threshold
        inv_n = 1.0 / self.creep.stress_exponent

        def residual(x: FloatArray) -> FloatArray:
            return (q_tr - 3.0 * shear * x - sigma_t) / sigma_ref - (x / w) ** inv_n

        def dres(x: FloatArray) -> FloatArray:
            return -3.0 * shear / sigma_ref - inv_n * (x / w) ** (inv_n - 1.0) / w

        lo = np.zeros_like(q_tr)
        hi = (q_tr - sigma_t) / (3.0 * shear)  # overstress vanishes here: F̃(hi) < 0
        guess = w * over0**self.creep.stress_exponent
        x = np.where(np.real(guess) < np.real(0.5 * hi), guess, 0.5 * hi)
        its = np.zeros(q_tr.shape, dtype=np.int64)
        done = np.zeros(q_tr.shape, dtype=bool)
        for _ in range(MAX_LOCAL_ITERATIONS):
            f = residual(x)
            # Residual test first: a converged point keeps its current x. (Taking a further
            # Newton step here can land outside a bracket that has collapsed onto x, and the
            # bisection fallback would then return a far-away midpoint.)
            done |= np.abs(np.real(f)) <= 1e-13 * (1.0 + np.real(over0))
            if np.all(done):
                return polish(lambda y: (residual(y), dres(y)), x), its
            positive = np.real(f) > 0.0
            lo = np.where(positive, x, lo)
            hi = np.where(positive, hi, x)
            df = dres(x)
            with np.errstate(divide="ignore", invalid="ignore"):
                x_new = x - f / df
            bad = (
                ~np.isfinite(x_new)
                | (np.real(x_new) <= np.real(lo))
                | (np.real(x_new) >= np.real(hi))
            )
            x_new = np.where(bad, 0.5 * (lo + hi), x_new)
            stagnated = np.abs(np.real(x_new - x)) <= 1e-15 * np.maximum(np.abs(np.real(x)), 1e-300)
            its = its + (~done).astype(np.int64)
            x = np.where(done, x, x_new)
            done |= stagnated
        failed = tuple(int(i) for i in np.flatnonzero(~done))
        raise LocalSolveFailure("Norton–Perzyna local solve did not converge", failed)
