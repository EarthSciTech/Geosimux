"""Levels L1A and L2bA: creep with an anisotropic equivalent stress and stiffness.

    σ = ℂ : (ε − ε^cr − A ΔT),   Δε^cr = Δγ N(σ),   N = ∂q/∂σ,

(A = β/3 I, or the anisotropic skeleton expansion tensor),
    Δγ = Δt A Θ(T) ⟨(q(σ) − σ_t)/σ_ref⟩ⁿ,

with ℂ isotropic or transversely isotropic (:class:`TransverseIsotropy`) and q von Mises, Hill
or Hosford (:mod:`geosimux.constitutive.equivalent_stress`). The flow is deviatoric (all three
measures are pressure-insensitive), so Δε_v^in = 0 and σ′ does not depend on p_f. Backward Euler
with the flow direction at σ_{n+1}: a 6×6 Newton on σ in Mandel form,

    R(σ) = σ − ℂ:(ε − ε^cr_n − β/3 ΔT I − Δγ N),
    ∂R/∂σ = 𝕀 + ℂ:(Δγ′ N⊗N + Δγ ∂N/∂σ),

with backtracking on |R|. Tangent dσ/dε = (∂R/∂σ)⁻¹ ℂ; dσ/dT from the thermal strain and the
Arrhenius factor. Dissipation Δγ q/Δt ≥ 0 (q is homogeneous of degree one).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from geosimux.constitutive.base import (
    ConstitutiveInputs,
    ConstitutiveModel,
    ConstitutiveResult,
    StateSpec,
    zero_result_fields,
)
from geosimux.constitutive.equivalent_stress import EquivalentStress
from geosimux.constitutive.hardening import R_MULT
from geosimux.constitutive.norton import CREEP_STATE
from geosimux.constitutive.parameters import (
    CreepParameters,
    MultiplicativeHardeningParameters,
    ThermoElasticParameters,
)
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import (
    I2,
    I4_DEV,
    FloatArray,
    dev,
    from_mandel6,
    mandel6_to_tangent,
    tangent_to_mandel6,
    to_mandel6,
)
from geosimux.materials.thermal_activation import arrhenius_factor, dlog_arrhenius_dT

MAX_ITERATIONS = 60


class AnisotropicNorton(ConstitutiveModel):
    """Level L1A."""

    level = "L1A"

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        stiffness: FloatArray,
        creep: CreepParameters,
        measure: EquivalentStress,
        thermal_strain: FloatArray | None = None,
    ) -> None:
        self.elastic = elastic  # thermal expansion, T_ref; isotropic moduli for other consumers
        self.stiffness = np.asarray(stiffness, dtype=float)
        # linear thermal-expansion tensor A of the skeleton; β_s/3 I by default
        self.thermal_strain = (
            elastic.thermal_expansion / 3.0 * I2
            if thermal_strain is None
            else np.asarray(thermal_strain, dtype=float)
        )
        if self.thermal_strain.shape != (3, 3) or not np.allclose(
            self.thermal_strain, self.thermal_strain.T
        ):
            raise ValueError("the thermal-strain tensor must be symmetric 3 x 3")
        self.creep = creep
        self.measure = measure
        self._c6 = tangent_to_mandel6(self.stiffness)
        if np.min(np.linalg.eigvalsh(0.5 * (self._c6 + self._c6.T))) <= 0.0:
            raise ValueError("L1A: the stiffness is not positive definite")

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec(CREEP_STATE)

    def _rate(self, q: FloatArray, temp: FloatArray) -> tuple[FloatArray, FloatArray]:
        """γ̇ and dγ̇/dq."""
        c = self.creep
        theta = arrhenius_factor(np.asarray(temp), c.activation_energy, self.elastic.t_ref)
        over = np.maximum((q - c.threshold) / c.sigma_ref, 0.0)
        n = c.stress_exponent
        g = c.rate_factor * theta * over**n
        dg = np.where(over > 0.0, c.rate_factor * theta * n * over ** (n - 1.0) / c.sigma_ref, 0.0)
        return g, dg

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """Memoryless already: the rate at ``stress``."""
        s = dev(np.asarray(stress))
        g, _ = self._rate(self.measure.value(s), np.asarray(temperature))
        return np.asarray(g[:, None, None] * self.measure.direction(s))

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e = self.elastic
        n = inputs.n_points
        temp, dt = inputs.temperature, inputs.dt
        eps_cr_n, gamma_n = state_n["eps_cr"], state_n["gamma"]
        th = (temp - e.t_ref)[:, None, None] * self.thermal_strain
        eps_e_tr = inputs.strain - eps_cr_n - th
        sig_tr = np.einsum("ijkl,nkl->nij", self.stiffness, eps_e_tr)
        c6 = self._c6
        sigma = sig_tr.copy()
        dgam = np.zeros(n)
        tangent = np.broadcast_to(self.stiffness, (n, 3, 3, 3, 3)).copy()
        cb = np.einsum("ijkl,kl->ij", self.stiffness, self.thermal_strain)
        dsdT = np.broadcast_to(-cb, (n, 3, 3)).copy()
        its = np.zeros(n, dtype=np.int64)
        q_tr = self.measure.value(dev(sig_tr))
        active = (q_tr > self.creep.threshold) & (dt > 0.0) & (self.creep.rate_factor > 0.0)
        if np.any(active):
            sel = np.flatnonzero(active)
            sg = sig_tr[sel].copy()
            ee = eps_e_tr[sel]
            tsel = temp[sel]

            def residual(sig: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
                s = dev(sig)
                q = self.measure.value(s)
                g, _dg = self._rate(q, tsel)
                nn = self.measure.direction(s)
                r = sig - np.einsum(
                    "ijkl,nkl->nij", self.stiffness, ee - dt * g[:, None, None] * nn
                )
                return r, q, g, nn

            scale = np.maximum(np.max(np.abs(sig_tr[sel]), axis=(1, 2)), self.creep.sigma_ref)
            for it in range(1, MAX_ITERATIONS + 1):
                r, q, g, nn = residual(sg)
                norm = np.max(np.abs(r), axis=(1, 2)) / scale
                if np.all(norm <= 1e-13):
                    break
                _g, dg = self._rate(q, tsel)
                dn = np.einsum(
                    "nijab,abkl->nijkl", self.measure.direction_derivative(dev(sg)), I4_DEV
                )
                inner = dt * (
                    dg[:, None, None, None, None] * np.einsum("nij,nkl->nijkl", nn, nn)
                    + g[:, None, None, None, None] * dn
                )
                jm = np.eye(6)[None] + c6[None] @ tangent_to_mandel6(inner)
                # float cast: newer NumPy stubs infer floating[Any] (Docker Z-1)
                sol = np.asarray(np.linalg.solve(jm, -to_mandel6(r)[:, :, None]), dtype=float)
                step = from_mandel6(sol[:, :, 0])
                lam = np.ones(sel.size)
                for _ in range(20):  # backtracking on |R|
                    trial = sg + lam[:, None, None] * step
                    rt, *_ = residual(trial)
                    worse = np.max(np.abs(rt), axis=(1, 2)) > np.max(np.abs(r), axis=(1, 2))
                    if not np.any(worse & (lam > 1e-6)):
                        break
                    lam = np.where(worse, 0.5 * lam, lam)
                sg = sg + lam[:, None, None] * step
                its[sel] = it
            else:
                raise LocalSolveFailure(
                    "L1A local solve did not converge", tuple(int(i) for i in sel)
                )
            r, q, g, nn = residual(sg)
            _g, dg = self._rate(q, tsel)
            dn = np.einsum("nijab,abkl->nijkl", self.measure.direction_derivative(dev(sg)), I4_DEV)
            inner = dt * (
                dg[:, None, None, None, None] * np.einsum("nij,nkl->nijkl", nn, nn)
                + g[:, None, None, None, None] * dn
            )
            jinv = np.linalg.inv(np.eye(6)[None] + c6[None] @ tangent_to_mandel6(inner))
            tangent[sel] = mandel6_to_tangent(jinv @ c6[None])
            dlog = dlog_arrhenius_dT(tsel, self.creep.activation_energy) * np.ones_like(tsel)
            # ∂R/∂T = ℂ:(β/3 I) + ℂ:N Δt γ̇ d ln Θ/dT  →  dσ/dT = −J⁻¹ ∂R/∂T
            rT = cb[None] + np.einsum(
                "ijkl,nkl->nij", self.stiffness, (dt * g * dlog)[:, None, None] * nn
            )
            dsdT[sel] = -from_mandel6(np.einsum("nab,nb->na", jinv, to_mandel6(rT)))
            sigma[sel] = sg
            dgam[sel] = dt * g
            eps_cr = eps_cr_n.copy()
            eps_cr[sel] = eps_cr_n[sel] + (dt * g)[:, None, None] * nn
        else:
            eps_cr = eps_cr_n.copy()
        q_end = self.measure.value(dev(sigma))
        return ConstitutiveResult(
            stress=sigma,
            state={"eps_cr": eps_cr, "gamma": gamma_n + dgam},
            tangent=tangent,
            dstress_dtemperature=dsdT,
            dissipation=dgam * q_end / dt if dt > 0.0 else np.zeros(n),
            dgamma=dgam,
            recovery_increment=np.zeros(n),
            local_iterations=its,
            **zero_result_fields(n),
        )


class AnisotropicHardening(AnisotropicNorton):
    """Level L2bA: L1A with the multiplicative strain hardening of L2b,

        Δγ = Δt A Θ(T) ⟨(q(σ) − σ_t)/σ_ref⟩ⁿ exp[−c L(r_{n+1})],   r_{n+1} = r_n + Δγ,

    L(r) = ln((r₀ + r)/r₀) (power form) or r/r₀ (exponential form), no static recovery. Backward
    Euler with N at σ_{n+1}: a 7×7 Newton on (σ, Δγ) with backtracking,

        R_σ = σ − ℂ:(ε^e,tr − Δγ N),   R_γ = Δγ − w ⟨·⟩ⁿ exp[−c L(r_n + Δγ)],

    tangent dσ/dε = [J⁻¹]_σσ ℂ (static condensation; ∂R_γ/∂ε = 0). With isotropic ℂ and von
    Mises it equals L2b (the reduction checked in tests). Multiplicative hardening stores no
    energy, so the dissipation is Δγ q/Δt ≥ 0 as for L1A.
    """

    level = "L2bA"

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        stiffness: FloatArray,
        creep: CreepParameters,
        measure: EquivalentStress,
        isotropic: MultiplicativeHardeningParameters,
        thermal_strain: FloatArray | None = None,
    ) -> None:
        super().__init__(elastic, stiffness, creep, measure, thermal_strain)
        if isotropic.tau_r is not None:
            raise NotImplementedError("L2bA: static recovery (tau_R) is not implemented")
        if isotropic.c < 0.0 or isotropic.r0 <= 0.0:
            raise ValueError("L2bA admissibility: c >= 0 and r0 > 0 (spec 01 §13.1)")
        self.iso = isotropic

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec((*CREEP_STATE, R_MULT))

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """Frozen-state rate: the law with r at its initial value 0."""
        return super().reference_creep_rate(stress, temperature)

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e, cr, iso = self.elastic, self.creep, self.iso
        n = inputs.n_points
        temp, dt = inputs.temperature, inputs.dt
        eps_cr_n, gamma_n, r_n = state_n["eps_cr"], state_n["gamma"], state_n["r"]
        if np.any(r_n < 0.0):
            raise ValueError("committed r must be non-negative")
        th = (temp - e.t_ref)[:, None, None] * self.thermal_strain
        eps_e_tr = inputs.strain - eps_cr_n - th
        sig_tr = np.einsum("ijkl,nkl->nij", self.stiffness, eps_e_tr)
        c6 = self._c6
        sigma = sig_tr.copy()
        dgam = np.zeros(n)
        tangent = np.broadcast_to(self.stiffness, (n, 3, 3, 3, 3)).copy()
        cb = np.einsum("ijkl,kl->ij", self.stiffness, self.thermal_strain)
        dsdT = np.broadcast_to(-cb, (n, 3, 3)).copy()
        its = np.zeros(n, dtype=np.int64)
        q_tr = self.measure.value(dev(sig_tr))
        active = (q_tr > cr.threshold) & (dt > 0.0) & (cr.rate_factor > 0.0)
        if np.any(active):
            sel = np.flatnonzero(active)
            ee, tsel, rn = eps_e_tr[sel], temp[sel], r_n[sel]
            w = dt * cr.rate_factor * arrhenius_factor(tsel, cr.activation_energy, e.t_ref)
            nexp = cr.stress_exponent

            def parts(sig: FloatArray, x: FloatArray) -> dict[str, FloatArray]:
                s = dev(sig)
                q = self.measure.value(s)
                over = np.maximum((q - cr.threshold) / cr.sigma_ref, 0.0)
                mult = np.exp(-iso.c * iso.log_factor(rn + x))
                nn = self.measure.direction(s)
                rs = sig - np.einsum("ijkl,nkl->nij", self.stiffness, ee - x[:, None, None] * nn)
                rg = x - w * over**nexp * mult
                return {"q": q, "over": over, "mult": mult, "nn": nn, "rs": rs, "rg": rg}

            def norm(p: dict[str, FloatArray], scale: FloatArray, xs: FloatArray) -> FloatArray:
                return np.maximum(
                    np.max(np.abs(p["rs"]), axis=(1, 2)) / scale, np.abs(p["rg"]) / xs
                )

            def jacobian(sig: FloatArray, x: FloatArray, p: dict[str, FloatArray]) -> FloatArray:
                over, mult, nn = p["over"], p["mult"], p["nn"]
                dn = np.einsum(
                    "nijab,abkl->nijkl", self.measure.direction_derivative(dev(sig)), I4_DEV
                )
                n6 = to_mandel6(nn)
                jac = np.zeros((sel.size, 7, 7))
                jac[:, :6, :6] = np.eye(6)[None] + c6[None] @ tangent_to_mandel6(
                    x[:, None, None, None, None] * dn
                )
                jac[:, :6, 6] = np.einsum("ab,nb->na", c6, n6)
                dover = np.where(over > 0.0, nexp * over ** (nexp - 1.0) / cr.sigma_ref, 0.0)
                jac[:, 6, :6] = -(w * dover * mult)[:, None] * n6
                jac[:, 6, 6] = 1.0 + w * over**nexp * mult * iso.c * iso.dlog_factor(rn + x)
                return jac

            sg = sig_tr[sel].copy()
            x = np.zeros(sel.size)
            scale = np.maximum(np.max(np.abs(sig_tr[sel]), axis=(1, 2)), cr.sigma_ref)
            # Δγ scale: the explicit (Norton at the committed r) increment, floored
            p0 = parts(sg, x)
            xs = np.maximum(w * p0["over"] ** nexp * p0["mult"], 1e-30)
            for it in range(1, MAX_ITERATIONS + 1):
                p = parts(sg, x)
                nr = norm(p, scale, xs)
                if np.all(nr <= 1e-12):
                    break
                jac = jacobian(sg, x, p)
                rhs = np.concatenate([to_mandel6(p["rs"]), p["rg"][:, None]], axis=1)
                sol = np.asarray(np.linalg.solve(jac, -rhs[:, :, None]), dtype=float)[:, :, 0]
                dsig, dx = from_mandel6(sol[:, :6]), sol[:, 6]
                lam = np.ones(sel.size)
                for _ in range(30):  # backtracking on the scaled residual; Δγ ≥ 0
                    xt = np.maximum(x + lam * dx, 0.0)
                    pt = parts(sg + lam[:, None, None] * dsig, xt)
                    worse = norm(pt, scale, xs) > nr
                    if not np.any(worse & (lam > 1e-8)):
                        break
                    lam = np.where(worse, 0.5 * lam, lam)
                sg = sg + lam[:, None, None] * dsig
                x = np.maximum(x + lam * dx, 0.0)
                its[sel] = it
            else:
                raise LocalSolveFailure(
                    "L2bA local solve did not converge", tuple(int(i) for i in sel)
                )
            p = parts(sg, x)
            jinv = np.linalg.inv(jacobian(sg, x, p))
            tangent[sel] = mandel6_to_tangent(jinv[:, :6, :6] @ c6[None])
            dlog = dlog_arrhenius_dT(tsel, cr.activation_energy) * np.ones_like(tsel)
            # ∂R_σ/∂T = ℂ:(β/3 I);  ∂R_γ/∂T = −w ⟨·⟩ⁿ exp(−cL) d ln Θ/dT
            rT = np.zeros((sel.size, 7))
            rT[:, :6] = to_mandel6(np.broadcast_to(cb, (sel.size, 3, 3)))
            rT[:, 6] = -w * p["over"] ** nexp * p["mult"] * dlog
            dsdT[sel] = -from_mandel6(np.einsum("nab,nb->na", jinv, rT)[:, :6])
            sigma[sel] = sg
            dgam[sel] = x
            eps_cr = eps_cr_n.copy()
            eps_cr[sel] = eps_cr_n[sel] + x[:, None, None] * p["nn"]
        else:
            eps_cr = eps_cr_n.copy()
        q_end = self.measure.value(dev(sigma))
        return ConstitutiveResult(
            stress=sigma,
            state={"eps_cr": eps_cr, "gamma": gamma_n + dgam, "r": r_n + dgam},
            tangent=tangent,
            dstress_dtemperature=dsdT,
            dissipation=dgam * q_end / dt if dt > 0.0 else np.zeros(n),
            dgamma=dgam,
            recovery_increment=np.zeros(n),
            local_iterations=its,
            **zero_result_fields(n),
        )
