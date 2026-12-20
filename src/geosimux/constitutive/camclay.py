"""Level MCC: Modified Cam-Clay (critical-state) plasticity with linear elasticity.

Tension positive. With p = −tr σ″/3 (compression positive), q = √(3/2)|s| and σ″ = σ′ +
(α_in − α) p_f I (spec 01 F.3):

    f = q²/M² + p (p − p_c),   associated flow Δε^p = Δγ ∂f/∂σ″
      = Δγ (−(2p − p_c)/3 I + 3 s/M²),
    p_c = p_c,n exp(Δε_vc^p / χ),   Δε_vc^p = −tr Δε^p = Δγ (2p − p_c)   (compaction > 0),

with χ = λ* − κ* = (λ − κ)/(1 + e₀) (Roscoe and Burland 1968; the exponential hardening law
of the linear-elastic variant). Elasticity is linear (constant K, G) and
thermoelastic; the pressure-dependent bulk modulus of the original model is not included.

Return mapping: elastic predictor; at plastic points a 3×3 Newton in (p, p_c, Δγ) with the
deviatoric part returned radially, q = q^tr/(1 + 6GΔγ/M²) (Borja and Lee 1990). The tangent and
the sensitivities follow from the implicit-function theorem on the three residuals. Plasticity
acts at Δt = 0 (rate independent).

Nonlocal hardening: with ``nonlocal_length`` the hardening law is used in
total form, p_c = p_c0 exp(ŝ/χ) with ŝ = m ε̄_vc + (1 − m) ε_vc, ε_vc = −tr ε^p (channel
``alpha``); without a nonlocal field (material point) the local law applies.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from geosimux.constitutive.base import (
    ConstitutiveInputs,
    ConstitutiveModel,
    ConstitutiveResult,
    NonlocalSource,
    StateSpec,
    StateVariable,
)
from geosimux.constitutive.parameters import PoroCouplingParameters, ThermoElasticParameters
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import I2, I4_DEV, I4_VOL, FloatArray, dev, outer, trace

SQ23 = math.sqrt(2.0 / 3.0)
SQ32 = math.sqrt(1.5)

CAMCLAY_STATE = (
    StateVariable("eps_p", (3, 3), "-", "plastic strain tensor ε^p"),
    StateVariable("p_c", (), "Pa", "preconsolidation pressure p_c"),
)

YIELD_TOLERANCE = 1e-12
"""Relative tolerance on f/p_c²: smaller trial violations are treated as elastic."""


@dataclass(frozen=True)
class CamClayParameters:
    """Critical-state parameters.

    Attributes
    ----------
    m_cs
        Slope M of the critical-state line in (p, q).
    chi
        Plastic compressibility χ = λ* − κ* = (λ − κ)/(1 + e₀) [-].
    p_c0
        Initial preconsolidation pressure [Pa] (compression positive).
    """

    m_cs: float
    chi: float
    p_c0: float

    def __post_init__(self) -> None:
        if not (self.m_cs > 0.0 and self.chi > 0.0 and self.p_c0 > 0.0):
            raise ValueError("Cam-Clay: M, chi and p_c0 must be positive")

    @classmethod
    def from_friction_angle(cls, phi_deg: float, chi: float, p_c0: float) -> CamClayParameters:
        """M from the critical-state friction angle in triaxial compression, 6 sin φ/(3 − sin φ)."""
        s = math.sin(math.radians(phi_deg))
        return cls(6.0 * s / (3.0 - s), chi, p_c0)


class ModifiedCamClay(ConstitutiveModel):
    """Level MCC: thermoelasticity with Modified Cam-Clay plasticity."""

    level = "MCC"

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        camclay: CamClayParameters,
        poro: PoroCouplingParameters | None = None,
        nonlocal_length: float | None = None,
        over_nonlocal: float = 2.0,
    ) -> None:
        self.elastic = elastic
        self.camclay = camclay
        self.poro = poro or PoroCouplingParameters()
        if nonlocal_length is not None and not nonlocal_length > 0.0:
            raise ValueError("MCC: the nonlocal length must be positive")
        if not over_nonlocal >= 1.0:
            raise ValueError("MCC: over_nonlocal (m) must be >= 1")
        self.nl_length = nonlocal_length
        self.over_nonlocal = over_nonlocal

    def nonlocal_lengths(self) -> dict[str, float]:
        return {"alpha": self.nl_length} if self.nl_length is not None else {}

    @property
    def state_spec(self) -> StateSpec:
        v0 = StateVariable("p_c", (), "Pa", "preconsolidation pressure p_c", self.camclay.p_c0)
        return StateSpec((CAMCLAY_STATE[0], v0))

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """No creep: the frozen-state reference rate is zero."""
        return np.zeros((np.asarray(temperature).shape[0], 3, 3))

    # ------------------------------------------------------------------ local return
    def _return(
        self, p_tr: FloatArray, q_tr: FloatArray, pc_n: FloatArray, cfac: float = 1.0
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, np.ndarray]:
        """Solve (p, p_c, Δγ); return them, dy/d(p^tr, q^tr, A) and the iteration counts.

        The hardening residual is p_c − A exp(c Δγ (2p − p_c)/χ) with A = ``pc_n`` and
        c = ``cfac`` (1 for the local law; 1 − m with the nonlocal total form).
        """
        K, G = self.elastic.bulk_modulus, self.elastic.shear_modulus
        M2, chi = self.camclay.m_cs**2, self.camclay.chi
        a = 6.0 * G / M2
        m = p_tr.size
        p, pc, dg = p_tr.copy(), pc_n.copy(), np.zeros(m)
        ref = np.maximum(pc_n, 1.0)
        its = np.zeros(m, dtype=np.int64)
        active = np.ones(m, dtype=bool)

        def residual(p: FloatArray, pc: FloatArray, dg: FloatArray) -> tuple[FloatArray, ...]:
            q = q_tr / (1.0 + a * dg)
            ex = np.exp(np.clip(cfac * dg * (2.0 * p - pc) / chi, -700.0, 700.0))
            r1 = p - p_tr + K * dg * (2.0 * p - pc)
            r2 = pc - pc_n * ex
            r3 = q**2 / M2 + p * (p - pc)
            return r1, r2, r3, q, pc_n * ex

        def jac(
            p: FloatArray, pc: FloatArray, dg: FloatArray, q: FloatArray, pe: FloatArray
        ) -> FloatArray:
            J = np.zeros((p.size, 3, 3))
            J[:, 0, 0] = 1.0 + 2.0 * K * dg
            J[:, 0, 1] = -K * dg
            J[:, 0, 2] = K * (2.0 * p - pc)
            J[:, 1, 0] = -pe * cfac * 2.0 * dg / chi
            J[:, 1, 1] = 1.0 + pe * cfac * dg / chi
            J[:, 1, 2] = -pe * cfac * (2.0 * p - pc) / chi
            J[:, 2, 0] = 2.0 * p - pc
            J[:, 2, 1] = -p
            J[:, 2, 2] = -2.0 * a * q**2 / (M2 * (1.0 + a * dg))
            return J

        for it in range(1, 101):
            r1, r2, r3, q, pe = residual(p, pc, dg)
            norm = np.sqrt((r1 / ref) ** 2 + (r2 / ref) ** 2 + (r3 / ref**2) ** 2)
            active = norm > 1e-13
            if not np.any(active):
                break
            its[active] = it
            J = jac(p, pc, dg, q, pe)
            rhs = -np.stack([r1, r2, r3], axis=1)
            step = np.linalg.solve(J[active], rhs[active][:, :, None])[:, :, 0]
            # damped update: keep Δγ ≥ 0 and p_c > 0
            lam = np.ones(int(np.count_nonzero(active)))
            for _ in range(30):
                dg_new = dg[active] + lam * step[:, 2]
                pc_new = pc[active] + lam * step[:, 1]
                bad = (dg_new < 0.0) | (pc_new <= 0.0) | (1.0 + a * dg_new <= 0.0)
                if not np.any(bad):
                    break
                lam = np.where(bad, 0.5 * lam, lam)
            p[active] += lam * step[:, 0]
            pc[active] += lam * step[:, 1]
            dg[active] = np.maximum(dg[active] + lam * step[:, 2], 0.0)
        else:
            bad = np.flatnonzero(active)
            k = int(bad[0])
            raise LocalSolveFailure(
                f"MCC local solve did not converge (first point: p^tr = {p_tr[k]:.4e}, "
                f"q^tr = {q_tr[k]:.4e}, p_c,n = {pc_n[k]:.4e} Pa)",
                tuple(int(i) for i in bad),
            )
        _r1, _r2, _r3, q, pe = residual(p, pc, dg)
        J = jac(p, pc, dg, q, pe)
        dx = np.zeros((m, 3, 3))
        dx[:, 0, 0] = -1.0  # ∂R1/∂p^tr
        dx[:, 2, 1] = 2.0 * q / (M2 * (1.0 + a * dg))  # ∂R3/∂q^tr
        dx[:, 1, 2] = -pe / pc_n  # ∂R2/∂A
        dy = -np.linalg.solve(J, dx)  # (m, 3, 3): d(p, p_c, Δγ)/d(p^tr, q^tr, A)
        # float casts: newer NumPy stubs infer floating[Any] from np.linalg.solve (Docker Y-1)
        f = float
        return p, pc, np.asarray(dg, dtype=f), np.asarray(q, dtype=f), np.asarray(dy, dtype=f), its

    # ------------------------------------------------------------------ update
    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e, cc = self.elastic, self.camclay
        K, G = e.bulk_modulus, e.shear_modulus
        n = inputs.n_points
        eps, temp, pf = inputs.strain, inputs.temperature, inputs.pore_pressure
        eps_p_n, pc_n = state_n["eps_p"], state_n["p_c"]
        da = self.poro.alpha_in - self.poro.alpha
        s_tr = 2.0 * G * dev(eps - eps_p_n)
        mean_tr = K * (trace(eps) - trace(eps_p_n) - e.thermal_expansion * (temp - e.t_ref))
        p_tr = -mean_tr - da * pf  # p″ (compression positive)
        norm_s = np.sqrt(np.einsum("nij,nij->n", s_tr, s_tr))
        q_tr = SQ32 * norm_s
        stress = s_tr + mean_tr[:, None, None] * I2
        tangent = np.broadcast_to(3.0 * K * I4_VOL + 2.0 * G * I4_DEV, (n, 3, 3, 3, 3)).copy()
        dsdT = np.broadcast_to(-K * e.thermal_expansion * I2, (n, 3, 3)).copy()
        dsdp = np.zeros((n, 3, 3))
        dvin = np.zeros(n)
        dv_de = np.zeros((n, 3, 3))
        dv_dT = np.zeros(n)
        dv_dp = np.zeros(n)
        diss = np.zeros(n)
        its_all = np.zeros(n, dtype=np.int64)
        eps_p, pc = eps_p_n.copy(), pc_n.copy()
        # hardening prefactor A and exponent factor c
        kbar = None
        if self.nl_length is not None and inputs.nonlocal_values:
            v = inputs.nonlocal_values.get("alpha")
            kbar = None if v is None else np.asarray(v, dtype=float)
        evc_n = -trace(eps_p_n)
        if kbar is None:
            amp, cfac = pc_n.copy(), 1.0
        else:
            mo = self.over_nonlocal
            amp = cc.p_c0 * np.exp((mo * kbar + (1.0 - mo) * evc_n) / cc.chi)
            cfac = 1.0 - mo
        f = q_tr**2 / cc.m_cs**2 + p_tr * (p_tr - amp)
        plastic = f > YIELD_TOLERANCE * amp**2
        violations = 0
        pc_new = amp.copy()
        ds_z = np.zeros((n, 3, 3))
        dv_z = np.zeros(n)
        if np.any(plastic):
            sel = plastic
            p, pcs, dg, q, dy, its = self._return(p_tr[sel], q_tr[sel], amp[sel], cfac)
            its_all[sel] = its
            ns = norm_s[sel]
            safe = np.where(ns > 0.0, ns, 1.0)
            nh = np.where((ns > 0.0)[:, None, None], s_tr[sel] / safe[:, None, None], 0.0)
            ratio = 1.0 / (1.0 + 6.0 * G / cc.m_cs**2 * dg)  # q/q^tr, also for q^tr = 0
            # σ′ = −p″ I + √(2/3) q n̂ − (α_in − α) p_f I
            stress[sel] = (-p - da * pf[sel])[:, None, None] * I2 + (SQ23 * q)[:, None, None] * nh
            dptr_de = -K * I2  # dp^tr/dε
            dqtr_de = (math.sqrt(6.0) * G) * nh  # dq^tr/dε
            dp_de = dy[:, 0, 0, None, None] * dptr_de + dy[:, 0, 1, None, None] * dqtr_de
            dq_dptr = -(6.0 * G / cc.m_cs**2) * q / (1.0 + 6.0 * G / cc.m_cs**2 * dg) * dy[:, 2, 0]
            dq_dqtr = (
                1.0 / (1.0 + 6.0 * G / cc.m_cs**2 * dg)
                - (6.0 * G / cc.m_cs**2) * q / (1.0 + 6.0 * G / cc.m_cs**2 * dg) * dy[:, 2, 1]
            )
            dq_de = dq_dptr[:, None, None] * dptr_de + dq_dqtr[:, None, None] * dqtr_de
            ex = (slice(None), None, None, None, None)
            idt = np.broadcast_to(I2, nh.shape)
            tangent[sel] = (
                -outer(idt, dp_de)
                + SQ23 * outer(nh, dq_de)
                + (2.0 * G * ratio)[ex] * (I4_DEV - outer(nh, nh))
            )
            dptr_dT = K * e.thermal_expansion
            dp_dT = dy[:, 0, 0] * dptr_dT
            dq_dT = dq_dptr * dptr_dT
            dsdT[sel] = -dp_dT[:, None, None] * I2 + SQ23 * dq_dT[:, None, None] * nh
            dp_dpf = dy[:, 0, 0] * (-da)
            dq_dpf = dq_dptr * (-da)
            dsdp[sel] = (-dp_dpf - da)[:, None, None] * I2 + SQ23 * dq_dpf[:, None, None] * nh
            # plastic strain and Δε_v^in = tr Δε^p = −Δγ (2p − p_c)
            w = 2.0 * p - pcs
            d_eps_p = dg[:, None, None] * (
                (-w / 3.0)[:, None, None] * I2 + (3.0 * SQ23 * q / cc.m_cs**2)[:, None, None] * nh
            )
            eps_p[sel] = eps_p_n[sel] + d_eps_p
            pc_new[sel] = pcs
            dvin[sel] = -dg * w
            # d(Δγ w)/dy = (w, −Δγ, 2Δγ)·(dΔγ, dp_c, dp) arranged per input
            dvin_dx = -(w[:, None] * dy[:, 2, :] + dg[:, None] * (2.0 * dy[:, 0, :] - dy[:, 1, :]))
            dv_de[sel] = dvin_dx[:, 0, None, None] * dptr_de + dvin_dx[:, 1, None, None] * dqtr_de
            dv_dT[sel] = dvin_dx[:, 0] * dptr_dT
            dv_dp[sel] = dvin_dx[:, 0] * (-da)
            if kbar is not None:  # d/dε̄_vc through A: dA/dε̄ = A m/χ
                dA = amp[sel] * self.over_nonlocal / cc.chi
                dp_z = dy[:, 0, 2] * dA
                dq_z = (
                    -(6.0 * G / cc.m_cs**2)
                    * q
                    / (1.0 + 6.0 * G / cc.m_cs**2 * dg)
                    * (dy[:, 2, 2] * dA)
                )
                ds_z[sel] = -dp_z[:, None, None] * I2 + SQ23 * dq_z[:, None, None] * nh
                dv_z[sel] = dvin_dx[:, 2] * dA
            # plastic work σ″:Δε^p = Δγ p p_c (at yield); negative on the tension side
            work = dg * p * pcs
            violations = int(np.count_nonzero(work < -1e-12 * pcs**2 * np.maximum(dg, 1e-300)))
            diss[sel] = work / inputs.dt if inputs.dt > 0.0 else 0.0
        pc = pc_new
        res = ConstitutiveResult(
            stress=stress,
            state={"eps_p": eps_p, "p_c": pc},
            tangent=tangent,
            dstress_dtemperature=dsdT,
            dstress_dpressure=dsdp,
            inelastic_volumetric_increment=dvin,
            dinelastic_volumetric_dstrain=dv_de,
            dinelastic_volumetric_dtemperature=dv_dT,
            dinelastic_volumetric_dpressure=dv_dp,
            dissipation=diss,
            dgamma=np.zeros(n),
            recovery_increment=np.zeros(n),
            local_iterations=its_all,
            admissibility_violations=violations,
        )
        if self.nl_length is not None:
            # source s = ε_vc = ε_vc,n − Δε_v^in; derivatives are minus those of Δε_v^in
            res.nonlocal_sources["alpha"] = NonlocalSource(
                evc_n - dvin, -dv_de, -dv_dT, -dv_dp, {"alpha": -dv_z}
            )
            res.dstress_dnonlocal["alpha"] = ds_z
            res.dinelastic_volumetric_dnonlocal["alpha"] = dv_z
        return res
