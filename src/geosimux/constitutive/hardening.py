"""Isotropic creep hardening: levels L2a and L2b (implemented); L3a and L3b (declared).

L2a — additive Voce drag with static recovery (spec 01 D.4, D.7, F.6, F.10, F.11)
-------------------------------------------------------------------------------
    γ̇   = A Θ_c(T) ⟨(q − R₀ − R_st − σ_t)/σ_ref⟩ⁿ
    Ṙ_st = h_R (1 − R_st/ΔR) γ̇ − (Θ_R(T)/τ_R) R_st,      ΔR = R_sat − R₀,   m_R = 1

``R_st = R − R₀`` is the stored (energetic) part of the drag. ``ΔR = ∞`` gives linear
hardening (B-01b). ``τ_R = None`` switches static recovery off. ``r_R = 1/τ_R`` at T₀, and
recovery is Arrhenius-activated with Q_R.

Backward Euler (spec 01 G.3, G.4) gives, explicitly in Δγ,

    D_R = 1 + h_R Δγ/ΔR + ρ,   ρ = Δt Θ_R/τ_R,   R_st,n+1 = (R_st,n + h_R Δγ)/D_R,

and the overstress residual (G.8)

    F̃(Δγ) = (q^tr − 3GΔγ − R₀ − R_st,n+1(Δγ) − σ_t)/σ_ref − (Δγ/(Δt A Θ_c))^{1/n}.

L2b — multiplicative strain hardening with static recovery (spec 01 D.5, D.8)
---------------------------------------------------------------------------
    γ̇ = A Θ_c ⟨(q − σ_t)/σ_ref⟩ⁿ ((r₀ + r)/r₀)^{−c},     ṙ = γ̇ − (Θ_R/τ_R) r

Backward Euler gives ``r_n+1 = (r_n + Δγ)/(1 + ρ)`` and the residual

    F̃(Δγ) = (q^tr − 3GΔγ − σ_t)/σ_ref − (Δγ/(Δt A Θ_c))^{1/n} ((r₀ + r_n+1)/r₀)^{c/n}.

Common to both
--------------
* Radial return with the direction fixed by the predictor (:mod:`.radial_return`).
* **No-flow branch updates state** (spec 01 §G.3 step 7). Where the
  overstress at Δγ = 0, *with static recovery already applied*, is ≤ 0, Δγ = 0 but the
  recovered hardening ``R_st,n/(1+ρ)`` or ``r_n/(1+ρ)`` is still returned. This is what
  makes dwell periods recover hardening; B-03b fails if it is skipped.
* Consistent tangent by the implicit-function theorem (G.11). ∂σ'/∂T includes the
  Arrhenius terms of both creep and recovery (G.16 and its recovery extension).
* Intrinsic dissipation (F.10) at the end-of-step state. L2a stores the quadratic
  (Chaboche-type) energy ``ψ^R = R_st²/(2h_R)`` (spec 01 F.6, which resolved
  open issue O-1). Its flow term is ``γ̇(q − R_st + R_st²/ΔR + β_c σ''_m)``: the
  dynamic-recovery part ``h_R γ̇ R_st/ΔR`` of the drag growth is dissipated, not stored, so
  the stored fraction → 0 at saturation (F.7). The static-recovery release is
  ``(Θ_R/τ_R) R_st²/h_R`` (F.11). L2b: no stored hardening energy (F.3), so
  ``D = γ̇(q + β_c σ''_m)``.

Volumetric coupling: ``form="constant"`` (β_c fixed) or, for L2b only, ``form="compaction"``
(spec 01 F.13): β_c = −β_c0 ⟨−σ''_m⟩/(⟨−σ''_m⟩ + σ_c) at the end-of-step state, solved
by :func:`.radial_return.compaction_return`. Then the flow power is q + β_c0 g p'' ≥ 0 for
every state, σ' depends on the pore pressure when α_in ≠ α, and the pressure sensitivities
returned to the global Jacobian are non-zero.

Not yet in these levels: the Kelvin branch, the compaction form for L2a and L3, and
back stress (L3).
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
from geosimux.constitutive.norton import CREEP_STATE, norton_rate_tensor
from geosimux.constitutive.parameters import (
    AdditiveHardeningParameters,
    CreepParameters,
    KelvinParameters,
    KinematicHardeningParameters,
    MultiplicativeHardeningParameters,
    PoroCouplingParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.radial_return import (
    compaction_return,
    elastic_trial,
    isotropic_tangent,
    rate_root,
    solve_bracketed,
)
from geosimux.core.tensors import I2, FloatArray, outer, trace, von_mises
from geosimux.materials.thermal_activation import arrhenius_factor, dlog_arrhenius_dT


def _complex_safe_min(a: FloatArray, b: FloatArray) -> FloatArray:
    """Elementwise minimum by real part (keeps complex-step perturbations intact)."""
    return np.where(np.real(a) < np.real(b), a, b)


R_ST = StateVariable("R_st", (), "Pa", "stored isotropic hardening R − R0 (spec 01 F.6)")
R_MULT = StateVariable("r", (), "-", "multiplicative hardening variable r (spec 01 D.5)")
BACK_STRESS = StateVariable("X", (3, 3), "Pa", "deviatoric back stress X (spec 01 D.9)")
KELVIN = StateVariable("e_ve", (3, 3), "-", "deviatoric viscoelastic strain (spec 01 C.4)")


class _IsotropicHardeningModel(ConstitutiveModel):
    """Common constructor, option checks and post-processing for L2a and L2b."""

    backlog_item: str = "P1"
    has_back_stress: bool = False
    _extra_state: tuple[StateVariable, ...] = ()

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        creep: CreepParameters,
        *,
        isotropic: AdditiveHardeningParameters | MultiplicativeHardeningParameters,
        kinematic: KinematicHardeningParameters | None = None,
        volumetric: VolumetricCouplingParameters | None = None,
        poro: PoroCouplingParameters | None = None,
        kelvin: KelvinParameters | None = None,
    ) -> None:
        self.elastic = elastic
        self.creep = creep
        self.isotropic = isotropic
        self.kinematic = kinematic
        self.volumetric = volumetric or VolumetricCouplingParameters()
        self.poro = poro or PoroCouplingParameters()
        self.kelvin = kelvin
        if self.implemented:
            if kelvin is not None:
                raise NotImplementedError("Kelvin branch: planned")
            if self.volumetric.form == "compaction":
                if self.level != "L2b":
                    raise NotImplementedError(
                        "pressure-dependent compaction β_c(σ''_m) (spec 01 F.13) is implemented "
                        "for L1 and L2b only: planned"
                    )
                if self.volumetric.beta_c0 < 0.0 or not (
                    0.0 < self.volumetric.sigma_c < math.inf
                ):
                    raise ValueError("compaction form: beta_c0 >= 0 and 0 < sigma_c < inf (F.13)")
            if kinematic is not None and not self.has_back_stress:
                raise ValueError(f"{self.level} has no back stress; use L3a/L3b")
        if self.has_back_stress:
            if kinematic is None:
                raise ValueError(f"{self.level} requires KinematicHardeningParameters")
            if kinematic.c_x <= 0.0 or kinematic.gamma_x < 0.0:
                raise ValueError("L3 admissibility: C_X > 0 and γ_X >= 0 (spec 01 §F.5)")
            if kinematic.tau_x is not None and kinematic.tau_x <= 0.0:
                raise ValueError("tau_X must be positive, or None to disable static recovery")

    @property
    def kin(self) -> KinematicHardeningParameters:
        """The back-stress parameters (L3 levels only)."""
        if self.kinematic is None:
            raise AttributeError(f"{self.level} has no back stress")
        return self.kinematic

    @property
    def beta_c(self) -> float:
        return self.volumetric.beta_c if self.volumetric.form == "constant" else 0.0

    @property
    def state_spec(self) -> StateSpec:
        extra = (KELVIN,) if self.kelvin is not None else ()
        return StateSpec(CREEP_STATE + self._extra_state + extra)

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """Rate of this level's law with R_st, r and X at their initial values."""
        init = self.initial_state(1)
        extra: float = 0.0
        mult: float = 1.0
        iso = self.isotropic
        if isinstance(iso, AdditiveHardeningParameters):
            extra = iso.r0 + float(init.get("R_st", np.zeros(1))[0])
        else:
            r_init = float(init.get("r", np.zeros(1))[0])
            mult = float(np.exp(-iso.c * iso.log_factor(r_init)))
        back = None
        if "X" in init:
            n = np.asarray(temperature).shape[0]
            back = np.broadcast_to(init["X"][0], (n, 3, 3))
        return norton_rate_tensor(
            stress,
            temperature,
            self.elastic,
            self.creep,
            self.beta_c,
            back_stress=back,
            extra_threshold=extra,
            multiplier=mult,
        )

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        raise NotImplementedError(
            f"{self.level} integration is {self.backlog_item}: "
            "the state layout and parameters are fixed, the return map is not yet implemented"
        )

    # ------------------------------------------------------------------ shared helpers
    def _recovery_factor(self, temperature: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
        """``ρ = Δt Θ_R/τ_R`` and ``dρ/dT`` (zero when static recovery is off)."""
        iso = self.isotropic
        if iso.tau_r is None or dt == 0.0:
            zeros = np.zeros_like(temperature)
            return zeros, zeros
        theta_r = arrhenius_factor(temperature, iso.activation_energy, self.elastic.t_ref)
        rho = dt * theta_r / iso.tau_r
        return rho, rho * dlog_arrhenius_dT(temperature, iso.activation_energy)

    def _finish(
        self,
        inputs: ConstitutiveInputs,
        state_n: Mapping[str, FloatArray],
        trial: tuple[FloatArray, FloatArray, FloatArray],
        dgamma: FloatArray,
        a: FloatArray,
        ddgamma_dtemp: FloatArray,
        hardening: dict[str, FloatArray],
        hardening_drag: FloatArray,
        stored_release: FloatArray,
        rho: FloatArray,
        iterations: FloatArray,
        q_new: FloatArray | None = None,
        extra_tangent: FloatArray | None = None,
        extra_dstress_dtemp: FloatArray | None = None,
    ) -> ConstitutiveResult:
        """Stress, tangent, sensitivities and dissipation from the solved Δγ (spec 01 G.9, G.10).

        ``trial`` is ``(s^tr, q, N)`` with ``s_{n+1} = s^tr − 2GΔγN``: the elastic trial for L2,
        and ``(s^tr, q*, N)`` of (G.5) for L3. L3 also passes its ``q_{n+1}`` (of ξ, G.6) and
        the terms from the Δγ- and T-dependence of N (``extra_*``).

        ``hardening_drag`` is the rate of stored energy per unit γ̇ subtracted in the flow
        term of (F.10): ``R_st(1 − R_st/ΔR)`` for L2a, zero for L2b. ``stored_release`` is the
        static-recovery term of (F.10).
        """
        s_tr, q_tr, flow = trial
        e = self.elastic
        bulk, shear = e.bulk_modulus, e.shear_modulus
        n_pts, dt = inputs.n_points, inputs.dt
        d_temp = inputs.temperature - e.t_ref
        shift = self.poro.alpha_in - self.poro.alpha
        comp = None
        beta_c: FloatArray | float = self.beta_c
        if self.volumetric.form == "compaction":
            mean_trial = bulk * (
                trace(inputs.strain) - trace(state_n["eps_cr"]) - e.thermal_expansion * d_temp
            )
            comp = compaction_return(
                bulk,
                self.volumetric.beta_c0,
                self.volumetric.sigma_c,
                mean_trial,
                shift * inputs.pore_pressure,
                dgamma,
            )
            beta_c = comp.beta_c
        beta_pt = beta_c * np.ones(n_pts)
        eps_cr = state_n["eps_cr"] + dgamma[:, None, None] * (
            flow + beta_pt[:, None, None] / 3.0 * I2
        )
        mean = bulk * (trace(inputs.strain) - trace(eps_cr) - e.thermal_expansion * d_temp)
        stress = s_tr - 2.0 * shear * dgamma[:, None, None] * flow + mean[:, None, None] * I2
        tangent = isotropic_tangent(bulk, shear, beta_pt, flow, dgamma, q_tr, a)
        mean_dtemp = -bulk * e.thermal_expansion - bulk * beta_pt * ddgamma_dtemp
        dstress_dtemp = (
            mean_dtemp[:, None, None] * I2
            - (2.0 * shear * ddgamma_dtemp)[:, None, None] * flow
        )
        dstress_dp = np.zeros((n_pts, 3, 3), dtype=stress.dtype)
        dvin_deps = (beta_pt * a)[:, None, None] * flow
        dvin_dtemp = beta_pt * ddgamma_dtemp
        dvin_dp = np.zeros(n_pts, dtype=stress.dtype)
        if comp is not None:
            # every derivative of σ'_m is scaled by 1/D_h; β_c follows p'' = −σ''_m (F.13)
            eye = np.broadcast_to(I2, (n_pts, 3, 3))
            mean_deps = bulk * eye - (bulk * beta_pt * a)[:, None, None] * flow
            cut = 1.0 - comp.inv_dh
            tangent = tangent - cut[:, None, None, None, None] * outer(eye, mean_deps)
            dstress_dtemp = dstress_dtemp - (cut * mean_dtemp)[:, None, None] * I2
            dstress_dp = (shift * (comp.inv_dh - 1.0))[:, None, None] * eye
            gain = dgamma * comp.dbeta_dpp * comp.inv_dh
            dvin_deps = dvin_deps + gain[:, None, None] * mean_deps
            dvin_dtemp = dvin_dtemp + gain * mean_dtemp
            dvin_dp = gain * shift
        if extra_tangent is not None:
            tangent = tangent + extra_tangent
        if extra_dstress_dtemp is not None:
            dstress_dtemp = dstress_dtemp + extra_dstress_dtemp
        if q_new is None:
            q_new = q_tr - 3.0 * shear * dgamma
        sigma_m_eff = mean + shift * inputs.pore_pressure
        flow_power = q_new - hardening_drag + beta_pt * sigma_m_eff
        rate = dgamma / dt if dt > 0.0 else np.zeros_like(dgamma)
        dissipation = rate * flow_power + stored_release
        violations = int(np.count_nonzero((np.real(dgamma) > 0.0) & (np.real(flow_power) < 0.0)))
        state = {"eps_cr": eps_cr, "gamma": state_n["gamma"] + dgamma, **hardening}
        return ConstitutiveResult(
            stress=stress,
            state=state,
            tangent=tangent,
            dstress_dtemperature=dstress_dtemp,
            dstress_dpressure=dstress_dp,
            inelastic_volumetric_increment=beta_pt * dgamma,
            dinelastic_volumetric_dstrain=dvin_deps,
            dinelastic_volumetric_dtemperature=dvin_dtemp,
            dinelastic_volumetric_dpressure=dvin_dp,
            dissipation=dissipation,
            dgamma=dgamma,
            recovery_increment=rho,
            local_iterations=iterations.astype(np.int64),
            admissibility_violations=violations,
        )


class AdditiveHardening(_IsotropicHardeningModel):
    """L2a: Voce isotropic drag with static recovery. Equations in the module docstring."""

    level = "L2a"
    backlog_item = "planned"
    implemented = True
    _extra_state: tuple[StateVariable, ...] = (R_ST,)

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        creep: CreepParameters,
        *,
        isotropic: AdditiveHardeningParameters | MultiplicativeHardeningParameters,
        kinematic: KinematicHardeningParameters | None = None,
        volumetric: VolumetricCouplingParameters | None = None,
        poro: PoroCouplingParameters | None = None,
        kelvin: KelvinParameters | None = None,
    ) -> None:
        super().__init__(
            elastic,
            creep,
            isotropic=isotropic,
            kinematic=kinematic,
            volumetric=volumetric,
            poro=poro,
            kelvin=kelvin,
        )
        if not isinstance(isotropic, AdditiveHardeningParameters):
            raise TypeError("L2a requires AdditiveHardeningParameters")
        self.params: AdditiveHardeningParameters = isotropic
        if not (0.0 <= isotropic.r0 < isotropic.r_sat) or isotropic.h_r < 0.0:
            raise ValueError("L2a admissibility: 0 <= R0 < R_sat and h_R >= 0 (spec 01 §F.5)")
        if isotropic.tau_r is not None and isotropic.tau_r <= 0.0:
            raise ValueError("tau_R must be positive, or None to disable static recovery")
        self.delta_r = isotropic.r_sat - isotropic.r0
        """Saturation range ΔR = R_sat − R₀ [Pa]; ``inf`` gives linear hardening."""

    def hardening_modulus(self, r_st: FloatArray) -> FloatArray:
        """``dR_st/dr = h_R (1 − R_st/ΔR)`` [Pa]."""
        return self.params.h_r * (1.0 - np.asarray(r_st) / self.delta_r)

    def stored_energy(self, r_st: FloatArray) -> FloatArray:
        """Stored hardening energy ``ψ^R = R_st²/(2h_R)`` [J/m³] (spec 01 F.6).

        Quadratic in the energetic internal variable α = R_st/h_R, whose conjugate force is
        R_st. Bounded by ``ΔR²/(2h_R)`` at saturation. Zero when ``h_R = 0``.
        """
        h = self.params.h_r
        r_st = np.asarray(r_st, dtype=float)
        if h == 0.0:
            return np.zeros_like(r_st)
        return r_st**2 / (2.0 * h)

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        iso, e, c = self.params, self.elastic, self.creep
        shear, n_pts, dt = e.shear_modulus, inputs.n_points, inputs.dt
        h_r, r0, delta_r = iso.h_r, iso.r0, self.delta_r
        temp = inputs.temperature
        r_n = state_n["R_st"]
        # R_st = ΔR is the saturation limit, reached to round-off without static recovery after
        # long creep (J-L2ai-cont): admissible; values beyond it by more than
        # round-off are not
        if np.any(r_n < 0.0) or np.any(np.real(r_n) > delta_r * (1.0 + 1e-12)):
            raise ValueError("committed R_st outside [0, R_sat − R0] (spec 01 §F.5)")
        r_n = np.minimum(r_n, delta_r) if np.isrealobj(r_n) else r_n

        trial = elastic_trial(shear, inputs.strain, state_n["eps_cr"])
        q_tr = trial[1]
        theta_c = arrhenius_factor(temp, c.activation_energy, e.t_ref)
        w_all = dt * c.rate_factor * theta_c
        if inputs.rate_multiplier is not None:  # chemical creep-rate factor, fixed in the step
            w_all = w_all * inputs.rate_multiplier
        rho_all, drho_dt_all = self._recovery_factor(temp, dt)
        # Overstress at Δγ = 0 with static recovery already applied (spec 01 G.3 step 7).
        r_recovered = r_n / (1.0 + rho_all)
        over0 = (q_tr - r0 - r_recovered - c.threshold) / c.sigma_ref
        active = (np.real(over0) > 0.0) & (np.real(w_all) > 0.0)

        dtype = np.result_type(inputs.strain, temp, float)
        dgamma = np.zeros(n_pts, dtype=dtype)
        r_new = r_recovered.astype(dtype)  # no-flow branch: the recovered state is still returned
        a = np.zeros(n_pts, dtype=dtype)
        ddgamma_dtemp = np.zeros(n_pts, dtype=dtype)
        iterations = np.zeros(n_pts)
        if np.any(active):
            qa, rna, wa = q_tr[active], r_n[active], w_all[active]
            rhoa, inv_n = rho_all[active], 1.0 / c.stress_exponent

            def harden(x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
                d_r = 1.0 + h_r * x / delta_r + rhoa
                r_st = (rna + h_r * x) / d_r
                return r_st, h_r / d_r * (1.0 - r_st / delta_r), d_r

            def residual(x: FloatArray) -> tuple[FloatArray, FloatArray]:
                r_st, h_mod, _ = harden(x)
                root, droot = rate_root(x, wa, inv_n)
                f = (qa - 3.0 * shear * x - r0 - r_st - c.threshold) / c.sigma_ref - root
                return f, -(3.0 * shear + h_mod) / c.sigma_ref - droot

            upper = (qa - r0 - c.threshold) / (3.0 * shear)
            guess = _complex_safe_min(wa * over0[active] ** c.stress_exponent, 0.5 * upper)
            x, its = solve_bracketed(residual, upper, guess, over0[active], "L2a")
            r_st, h_mod, d_r = harden(x)
            root, droot = rate_root(x, wa, inv_n)
            jac = (3.0 * shear + h_mod) / c.sigma_ref + droot  # −∂F̃/∂Δγ > 0
            dlog_c = dlog_arrhenius_dT(temp[active], c.activation_energy)
            df_dtemp = inv_n * root * dlog_c + r_st * drho_dt_all[active] / (d_r * c.sigma_ref)
            dgamma[active], r_new[active], iterations[active] = x, r_st, its
            a[active] = 2.0 * shear / c.sigma_ref / jac
            ddgamma_dtemp[active] = df_dtemp / jac

        # Static-recovery energy release R_st·α̇_static = (Θ_R/τ_R) R_st²/h_R (spec 01 F.11).
        release = np.zeros(n_pts, dtype=dtype)
        if iso.tau_r is not None and dt > 0.0 and h_r > 0.0:
            theta_r = arrhenius_factor(temp, iso.activation_energy, e.t_ref)
            release = theta_r / iso.tau_r * r_new**2 / h_r
        # Stored power per unit γ̇: R_st·(1 − R_st/ΔR); the rest of R_st·γ̇ is dissipated (F.10).
        drag = r_new * (1.0 - r_new / delta_r)
        return self._finish(
            inputs,
            state_n,
            trial,
            dgamma,
            a,
            ddgamma_dtemp,
            {"R_st": r_new},
            hardening_drag=drag,
            stored_release=release,
            rho=rho_all,
            iterations=iterations,
        )


class MultiplicativeHardening(_IsotropicHardeningModel):
    """L2b: power-law strain hardening with static recovery — the shale law (spec 01 D.5, D.8)."""

    level = "L2b"
    backlog_item = "planned"
    implemented = True
    _extra_state: tuple[StateVariable, ...] = (R_MULT,)

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        creep: CreepParameters,
        *,
        isotropic: AdditiveHardeningParameters | MultiplicativeHardeningParameters,
        kinematic: KinematicHardeningParameters | None = None,
        volumetric: VolumetricCouplingParameters | None = None,
        poro: PoroCouplingParameters | None = None,
        kelvin: KelvinParameters | None = None,
    ) -> None:
        super().__init__(
            elastic,
            creep,
            isotropic=isotropic,
            kinematic=kinematic,
            volumetric=volumetric,
            poro=poro,
            kelvin=kelvin,
        )
        if not isinstance(isotropic, MultiplicativeHardeningParameters):
            raise TypeError("L2b requires MultiplicativeHardeningParameters")
        self.params: MultiplicativeHardeningParameters = isotropic
        if isotropic.c < 0.0 or isotropic.r0 <= 0.0:
            raise ValueError("L2b admissibility: c >= 0 and r0 > 0 (spec 01 §13.1)")
        if isotropic.tau_r is not None and isotropic.tau_r <= 0.0:
            raise ValueError("tau_R must be positive, or None to disable static recovery")

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        iso, e, c = self.params, self.elastic, self.creep
        shear, n_pts, dt = e.shear_modulus, inputs.n_points, inputs.dt
        temp = inputs.temperature
        r_n = state_n["r"]
        if np.any(r_n < 0.0):
            raise ValueError("committed r must be non-negative")
        expo = iso.c / c.stress_exponent  # c/n

        trial = elastic_trial(shear, inputs.strain, state_n["eps_cr"])
        q_tr = trial[1]
        theta_c = arrhenius_factor(temp, c.activation_energy, e.t_ref)
        w_all = dt * c.rate_factor * theta_c
        if inputs.rate_multiplier is not None:  # chemical creep-rate factor, fixed in the step
            w_all = w_all * inputs.rate_multiplier
        rho_all, drho_dt_all = self._recovery_factor(temp, dt)
        over0 = (q_tr - c.threshold) / c.sigma_ref
        active = (np.real(over0) > 0.0) & (np.real(w_all) > 0.0)

        dtype = np.result_type(inputs.strain, temp, float)
        dgamma = np.zeros(n_pts, dtype=dtype)
        r_new = (r_n / (1.0 + rho_all)).astype(
            dtype
        )  # no-flow branch: the recovered state is still returned
        a = np.zeros(n_pts, dtype=dtype)
        ddgamma_dtemp = np.zeros(n_pts, dtype=dtype)
        iterations = np.zeros(n_pts)
        if np.any(active):
            qa, rna, wa = q_tr[active], r_n[active], w_all[active]
            rhoa, inv_n = rho_all[active], 1.0 / c.stress_exponent

            def parts(x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
                r_x = (rna + x) / (1.0 + rhoa)
                mult = np.exp(expo * iso.log_factor(r_x))
                root, droot = rate_root(x, wa, inv_n)
                return r_x, mult, root, droot

            def residual(x: FloatArray) -> tuple[FloatArray, FloatArray]:
                r_x, mult, root, droot = parts(x)
                f = (qa - 3.0 * shear * x - c.threshold) / c.sigma_ref - root * mult
                dmult = mult * expo * iso.dlog_factor(r_x) / (1.0 + rhoa)
                return f, -3.0 * shear / c.sigma_ref - droot * mult - root * dmult

            upper = (qa - c.threshold) / (3.0 * shear)
            start_mult = np.exp(-iso.c * iso.log_factor(rna))
            guess = _complex_safe_min(
                wa * over0[active] ** c.stress_exponent * start_mult, 0.5 * upper
            )
            x, its = solve_bracketed(residual, upper, guess, over0[active], "L2b")
            r_x, mult, root, droot = parts(x)
            dmult = mult * expo * iso.dlog_factor(r_x) / (1.0 + rhoa)
            jac = 3.0 * shear / c.sigma_ref + droot * mult + root * dmult
            dlog_c = dlog_arrhenius_dT(temp[active], c.activation_energy)
            recovery_term = expo * iso.dlog_factor(r_x) * r_x * drho_dt_all[active] / (1.0 + rhoa)
            df_dtemp = root * mult * (inv_n * dlog_c + recovery_term)
            dgamma[active], r_new[active], iterations[active] = x, r_x, its
            a[active] = 2.0 * shear / c.sigma_ref / jac
            ddgamma_dtemp[active] = df_dtemp / jac

        return self._finish(
            inputs,
            state_n,
            trial,
            dgamma,
            a,
            ddgamma_dtemp,
            {"r": r_new},
            hardening_drag=np.zeros(n_pts),
            stored_release=np.zeros(n_pts),
            rho=rho_all,
            iterations=iterations,
        )


Ctx = dict[str, FloatArray]
"""Per-point arrays of the isotropic part, restricted to the active points inside the solve."""


class _KinematicMixin(_IsotropicHardeningModel):
    """L3 return map: an L2 drag plus an Armstrong–Frederick back stress (module docstring)."""

    has_back_stress = True
    implemented = True
    backlog_item = "planned"

    # ------------------------------------------------------------ isotropic part (per level)
    def _drag_setup(
        self, state_n: Mapping[str, FloatArray], rho: FloatArray, drho_dt: FloatArray
    ) -> tuple[dict[str, FloatArray], FloatArray, FloatArray, Ctx]:
        """Recovered isotropic state at Δγ = 0, its drag (``R₀ + R_st`` or 0), the lower bound
        of the drag used for the bracket (``R₀`` or 0) and the arrays :meth:`_drag` needs."""
        raise NotImplementedError

    def _drag(
        self, x: FloatArray, ctx: Ctx
    ) -> tuple[FloatArray, FloatArray, FloatArray, dict[str, FloatArray], FloatArray]:
        """Isotropic part ``H(Δγ)`` of ``F̃ = q_{n+1}/σ_ref − H(Δγ)``.

        Returns ``H``, ``dH/dΔγ``, ``∂H/∂T`` at fixed Δγ, the new isotropic state and the
        stored power per unit γ̇ subtracted in the flow term of (F.10).
        """
        raise NotImplementedError

    def _drag_release(
        self, iso_state: dict[str, FloatArray], temp: FloatArray, dt: float
    ) -> FloatArray:
        """Static-recovery energy release of the isotropic part (F.11); zero by default."""
        return np.zeros_like(temp)

    def _guess_factor(self, ctx: Ctx) -> FloatArray | float:
        """Factor on the Norton initial guess (the L2b multiplier at the committed state)."""
        return 1.0

    # ------------------------------------------------------------------- back stress
    def _back_stress_recovery(
        self, temperature: FloatArray, dt: float
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``ρ_X = Δt Θ_X/τ_X``, ``dρ_X/dT`` and the rate ``Θ_X/τ_X`` (zeros when off)."""
        kin = self.kin
        if kin.tau_x is None:
            zeros = np.zeros_like(temperature)
            return zeros, zeros, zeros
        theta_x = arrhenius_factor(temperature, kin.activation_energy, self.elastic.t_ref)
        rate = theta_x / kin.tau_x
        rho = dt * rate
        return rho, rho * dlog_arrhenius_dT(temperature, kin.activation_energy), rate

    def stored_back_stress_energy(self, x: FloatArray) -> FloatArray:
        """``ψ^X = ‖X‖²/(2C_X)`` [J/m³] (spec 01 F.7 with X = (2/3)C_X a)."""
        return np.asarray(von_mises(np.asarray(x)) ** 2 / (2.0 * self.kin.c_x))

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e, c, kin = self.elastic, self.creep, self.kin
        shear, n_pts, dt = e.shear_modulus, inputs.n_points, inputs.dt
        c_x, g_x = kin.c_x, kin.gamma_x
        temp = inputs.temperature
        x_n = state_n["X"]
        norm_xn = von_mises(x_n)
        if g_x > 0.0 and np.any(np.real(norm_xn) > c_x / g_x * (1.0 + 1e-10)):
            raise ValueError("committed back stress beyond saturation C_X/γ_X (spec 01 §F.5)")

        s_tr, q_tr, _ = elastic_trial(shear, inputs.strain, state_n["eps_cr"])
        w_all = dt * c.rate_factor * arrhenius_factor(temp, c.activation_energy, e.t_ref)
        if inputs.rate_multiplier is not None:  # chemical creep-rate factor, fixed in the step
            w_all = w_all * inputs.rate_multiplier
        rho_r, drho_r_dt = self._recovery_factor(temp, dt)
        rho_x, drho_x_dt, rate_x = self._back_stress_recovery(temp, dt)
        iso_recovered, drag0, drag_floor, iso_ctx = self._drag_setup(state_n, rho_r, drho_r_dt)

        def direction(d: FloatArray, sl: IntArray | slice) -> tuple[FloatArray, FloatArray]:
            """``q*`` and ``N = (3/2) ξ*/q*`` with ``ξ* = s^tr − X_n/D_X`` (spec 01 G.5)."""
            xi = s_tr[sl] - x_n[sl] / d[:, None, None]
            qs = von_mises(xi)
            positive = np.real(qs) > 0.0
            safe = np.where(positive, qs, 1.0)
            return qs, np.where(positive[:, None, None], 1.5 * xi / safe[:, None, None], 0.0)

        # Overstress at Δγ = 0 with static recovery already applied (spec 01 G.3 step 7).
        dtype = np.result_type(inputs.strain, temp, x_n, float)
        d_x = (1.0 + rho_x).astype(dtype)
        q_star, flow = direction(d_x, slice(None))
        q_star, flow = q_star.astype(dtype), flow.astype(dtype)
        over0 = (q_star - drag0 - c.threshold) / c.sigma_ref
        active = (np.real(over0) > 0.0) & (np.real(w_all) > 0.0)

        dgamma = np.zeros(n_pts, dtype=dtype)
        a = np.zeros(n_pts, dtype=dtype)
        ddgamma_dtemp = np.zeros(n_pts, dtype=dtype)
        iterations = np.zeros(n_pts)
        iso_new = {k: v.astype(dtype) for k, v in iso_recovered.items()}
        drag_power = np.zeros(n_pts, dtype=dtype)
        y_vec = np.zeros((n_pts, 3, 3), dtype=dtype)  # Y = dξ*/dΔγ = γ_X X_n / D_X²
        if np.any(active):
            idx = np.flatnonzero(active)
            wa, rxa, xna = w_all[idx], rho_x[idx], x_n[idx]
            ctx: Ctx = {k: v[idx] for k, v in iso_ctx.items()}
            ctx["w"] = wa
            ctx["dlog_c"] = dlog_arrhenius_dT(temp[idx], c.activation_energy)

            def kinematic(
                x: FloatArray,
            ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
                d = 1.0 + g_x * x + rxa
                qs, n_dir = direction(d, idx)
                y = g_x * xna / (d**2)[:, None, None]
                q_new = qs - (3.0 * shear + c_x / d) * x  # (G.6)
                dq = _ddot(n_dir, y) - 3.0 * shear - c_x * (1.0 + rxa) / d**2
                return q_new, dq, d, qs, n_dir, y

            def residual(x: FloatArray) -> tuple[FloatArray, FloatArray]:
                q_new, dq, *_ = kinematic(x)
                h, dh, *_ = self._drag(x, ctx)
                return q_new / c.sigma_ref - h, dq / c.sigma_ref - dh

            # ‖ξ*‖ ≤ q^tr + ‖X_n‖ and the drag is at least its floor, so the overstress is ≤ 0
            # at this Δγ (spec 01 G.3 step 8) and F̃ < 0 there.
            upper = (q_tr[idx] + norm_xn[idx] - drag_floor[idx] - c.threshold) / (3.0 * shear)
            guess = _complex_safe_min(
                wa * over0[idx] ** c.stress_exponent * self._guess_factor(ctx), 0.5 * upper
            )
            x, its = solve_bracketed(residual, upper, guess, over0[idx], self.level)
            _, dq, d, qs, n_dir, y = kinematic(x)
            _, dh, dh_dtemp, iso_x, power_x = self._drag(x, ctx)
            jac = dh - dq / c.sigma_ref  # −∂F̃/∂Δγ
            # ∂q_{n+1}/∂T at fixed Δγ, through D_X(ρ_X(T)): (N:X_n + C_X Δγ) dρ_X/dT / D_X².
            dq_dtemp = (_ddot(n_dir, xna) + c_x * x) * drho_x_dt[idx] / d**2
            dgamma[idx], iterations[idx] = x, its
            a[idx] = 2.0 * shear / c.sigma_ref / jac
            ddgamma_dtemp[idx] = (dq_dtemp / c.sigma_ref - dh_dtemp) / jac
            d_x[idx], q_star[idx], flow[idx], y_vec[idx] = d, qs, n_dir, y
            for k, v in iso_x.items():
                iso_new[k][idx] = v
            drag_power[idx] = power_x

        x_new = (x_n + (2.0 / 3.0) * c_x * dgamma[:, None, None] * flow) / d_x[:, None, None]
        q_new_all = q_star - (3.0 * shear + c_x / d_x) * dgamma
        # Terms from the dependence of N on Δγ and T through D_X (module docstring):
        # dN = (3/(2q*)) P_N dξ*, P_N t = t − (2/3)(N:t) N, dξ* = Y dΔγ + X_n dρ_X / D_X².
        safe_q = np.where(np.real(q_star) > 0.0, q_star, 1.0)
        coef = np.where(np.real(dgamma) > 0.0, 3.0 * shear * dgamma / safe_q, 0.0)

        def project(t: FloatArray) -> FloatArray:
            return t - (2.0 / 3.0) * _ddot(flow, t)[:, None, None] * flow

        dxi_dtemp = y_vec * ddgamma_dtemp[:, None, None] + x_n * (drho_x_dt / d_x**2)[:, None, None]
        extra_dtemp = -coef[:, None, None] * project(dxi_dtemp)
        extra_tangent = -(coef * a)[:, None, None, None, None] * outer(project(y_vec), flow)

        # Dissipation (F.10): dynamic and static recovery of X, plus the isotropic release.
        rate = dgamma / dt if dt > 0.0 else np.zeros_like(dgamma)
        release = (g_x * rate + rate_x) * von_mises(x_new) ** 2 / c_x + self._drag_release(
            iso_new, temp, dt
        )
        return self._finish(
            inputs,
            state_n,
            (s_tr, q_star, flow),
            dgamma,
            a,
            ddgamma_dtemp,
            {**iso_new, "X": x_new},
            hardening_drag=drag_power,
            stored_release=release,
            rho=rho_r,
            iterations=iterations,
            q_new=q_new_all,
            extra_tangent=extra_tangent,
            extra_dstress_dtemp=extra_dtemp,
        )


def _ddot(a: FloatArray, b: FloatArray) -> FloatArray:
    """Pointwise ``a:b`` of (n,3,3) arrays (no conjugation, complex-step safe)."""
    return np.einsum("pij,pij->p", a, b)


class AdditiveKinematicHardening(_KinematicMixin, AdditiveHardening):
    """L3a: L2a + Armstrong–Frederick back stress with static recovery (spec 01 D.9)."""

    level = "L3a"
    _extra_state = (R_ST, BACK_STRESS)

    def _drag_setup(
        self, state_n: Mapping[str, FloatArray], rho: FloatArray, drho_dt: FloatArray
    ) -> tuple[dict[str, FloatArray], FloatArray, FloatArray, Ctx]:
        r_n = state_n["R_st"]
        if np.any(np.real(r_n) < 0.0) or np.any(np.real(r_n) > self.delta_r * (1.0 + 1e-12)):
            raise ValueError("committed R_st outside [0, R_sat − R0] (spec 01 §F.5)")
        recovered = r_n / (1.0 + rho)
        r0 = self.params.r0
        floor = np.full(np.shape(r_n), r0)
        return (
            {"R_st": recovered},
            r0 + recovered,
            floor,
            {"r_n": r_n, "rho": rho, "drho_dt": drho_dt},
        )

    def _drag(
        self, x: FloatArray, ctx: Ctx
    ) -> tuple[FloatArray, FloatArray, FloatArray, dict[str, FloatArray], FloatArray]:
        iso, c = self.params, self.creep
        h_r, delta_r = iso.h_r, self.delta_r
        d_r = 1.0 + h_r * x / delta_r + ctx["rho"]
        r_st = (ctx["r_n"] + h_r * x) / d_r
        h_mod = h_r / d_r * (1.0 - r_st / delta_r)
        root, droot = rate_root(x, ctx["w"], 1.0 / c.stress_exponent)
        h = (iso.r0 + r_st + c.threshold) / c.sigma_ref + root
        # ∂H/∂T: R_st falls with ρ_R(T), the rate root falls with Θ_c(T).
        dh_dtemp = (
            -r_st * ctx["drho_dt"] / (d_r * c.sigma_ref) - root * ctx["dlog_c"] / c.stress_exponent
        )
        power = r_st * (1.0 - r_st / delta_r)
        return h, h_mod / c.sigma_ref + droot, dh_dtemp, {"R_st": r_st}, power

    def _drag_release(
        self, iso_state: dict[str, FloatArray], temp: FloatArray, dt: float
    ) -> FloatArray:
        iso = self.params
        if iso.tau_r is None or dt == 0.0 or iso.h_r == 0.0:
            return np.zeros_like(temp)
        theta_r = arrhenius_factor(temp, iso.activation_energy, self.elastic.t_ref)
        return theta_r / iso.tau_r * iso_state["R_st"] ** 2 / iso.h_r


class MultiplicativeKinematicHardening(_KinematicMixin, MultiplicativeHardening):
    """L3b: L2b + back stress (used to test whether shale needs a kinematic term, P5′)."""

    level = "L3b"
    _extra_state = (R_MULT, BACK_STRESS)

    def _drag_setup(
        self, state_n: Mapping[str, FloatArray], rho: FloatArray, drho_dt: FloatArray
    ) -> tuple[dict[str, FloatArray], FloatArray, FloatArray, Ctx]:
        r_n = state_n["r"]
        if np.any(np.real(r_n) < 0.0):
            raise ValueError("committed r must be non-negative")
        zeros = np.zeros(np.shape(r_n))
        ctx = {"r_n": r_n, "rho": rho, "drho_dt": drho_dt}
        return {"r": r_n / (1.0 + rho)}, zeros, zeros, ctx

    def _guess_factor(self, ctx: Ctx) -> FloatArray | float:
        iso = self.params
        return np.exp(-iso.c * iso.log_factor(ctx["r_n"]))

    def _drag(
        self, x: FloatArray, ctx: Ctx
    ) -> tuple[FloatArray, FloatArray, FloatArray, dict[str, FloatArray], FloatArray]:
        iso, c = self.params, self.creep
        expo = iso.c / c.stress_exponent
        rho = ctx["rho"]
        r_x = (ctx["r_n"] + x) / (1.0 + rho)
        mult = np.exp(expo * iso.log_factor(r_x))
        root, droot = rate_root(x, ctx["w"], 1.0 / c.stress_exponent)
        dmult = mult * expo * iso.dlog_factor(r_x) / (1.0 + rho)
        recovery_term = expo * iso.dlog_factor(r_x) * r_x * ctx["drho_dt"] / (1.0 + rho)
        dh_dtemp = -root * mult * (ctx["dlog_c"] / c.stress_exponent + recovery_term)
        h = c.threshold / c.sigma_ref + root * mult
        return h, droot * mult + root * dmult, dh_dtemp, {"r": r_x}, np.zeros_like(x)
