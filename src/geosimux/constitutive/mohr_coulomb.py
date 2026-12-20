"""Level MC: Mohr–Coulomb plasticity with corners (multi-surface return) and linear hardening.

. Tension positive; principal stresses ordered σ₁ ≥ σ₂ ≥ σ₃. With
σ″ = σ′ + (α_in − α) p_f I and the planes k = (i, j) ∈ {(1, 3), (2, 3), (1, 2)},

    f_k = (σ_i − σ_j) + (σ_i + σ_j) sin φ − 2 c cos φ,
    g_k = (σ_i − σ_j) + (σ_i + σ_j) sin ψ,   c = c₀ + H ε̄^p,  Δε̄^p = 2 cos φ Σ Δγ_k.

The return is in principal space (de Souza Neto, Perić and Owen 2008, §8.2):
1. main plane (1, 3);
2. if the ordering fails, the right edge (σ₁ = σ₂; planes (1, 3) and (2, 3)) or the left
   edge (σ₂ = σ₃; planes (1, 3) and (1, 2));
3. if that fails, the apex σ = c cot φ I (requires ψ > 0).

With linear elasticity and linear hardening every return is a linear system, solved exactly
with no iteration. The tangent combines the principal elastoplastic matrix D^ep with the spin
terms of an isotropic tensor function,

    C = Σ_ab D^ep_ab (n_a⊗n_a)⊗(n_b⊗n_b)
        + Σ_{a≠b} ¼ (σ_a − σ_b)/(ε_a − ε_b) (n_a⊗n_b + n_b⊗n_a)⊗(n_a⊗n_b + n_b⊗n_a),

where ε_a are the trial elastic principal strains. Near-equal ε_a use the limit
½(D^ep_aa − D^ep_ab − D^ep_ba + D^ep_bb) (zero on an edge, where σ_a = σ_b).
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
    StateSpec,
    StateVariable,
)
from geosimux.constitutive.parameters import PoroCouplingParameters, ThermoElasticParameters
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import I2, FloatArray, trace

MC_STATE = (
    StateVariable("eps_p", (3, 3), "-", "plastic strain tensor ε^p"),
    StateVariable("alpha_p", (), "-", "equivalent plastic strain ε̄^p"),
)
PLANES = ((0, 2), (1, 2), (0, 1))


@dataclass(frozen=True)
class MohrCoulombParameters:
    """Friction and dilation angles [deg], cohesion c₀ [Pa] and linear hardening H [Pa]."""

    phi_deg: float
    psi_deg: float
    c0: float
    h: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.phi_deg < 90.0 and 0.0 <= self.psi_deg <= self.phi_deg):
            raise ValueError("Mohr–Coulomb: 0 < φ < 90° and 0 <= ψ <= φ")
        if not self.c0 > 0.0:
            raise ValueError("Mohr–Coulomb: c0 must be positive")
        if self.h < 0.0:
            raise ValueError("Mohr–Coulomb: softening (H < 0) is not supported")


class MohrCoulomb(ConstitutiveModel):
    """Level MC: thermoelasticity with Mohr–Coulomb plasticity."""

    level = "MC"

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        params: MohrCoulombParameters,
        poro: PoroCouplingParameters | None = None,
    ) -> None:
        self.elastic = elastic
        self.params = params
        self.poro = poro or PoroCouplingParameters()
        self.sphi = math.sin(math.radians(params.phi_deg))
        self.cphi = math.cos(math.radians(params.phi_deg))
        self.spsi = math.sin(math.radians(params.psi_deg))
        K, G = elastic.bulk_modulus, elastic.shear_modulus
        self.D = (K - 2.0 * G / 3.0) * np.ones((3, 3)) + 2.0 * G * np.eye(3)
        self.a = [self._vec(i, j, self.sphi) for i, j in PLANES]
        self.b = [self._vec(i, j, self.spsi) for i, j in PLANES]

    @staticmethod
    def _vec(i: int, j: int, s: float) -> np.ndarray:
        v = np.zeros(3)
        v[i] += 1.0 + s
        v[j] += -1.0 + s
        return v

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec(MC_STATE)

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        return np.zeros((np.asarray(temperature).shape[0], 3, 3))

    # ------------------------------------------------------------------ principal return
    def _surface(
        self, s_tr: np.ndarray, ebar: float, planes: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Return on the active planes; (σ, D^ep, Δγ) or None if some Δγ < 0."""
        c = self.params.c0 + self.params.h * ebar
        hh = 4.0 * self.params.h * self.cphi**2
        A = np.array([self.a[k] for k in planes])  # (m, 3)
        B = np.array([self.b[k] for k in planes])  # (m, 3)
        M = A @ self.D @ B.T + hh
        f = A @ s_tr - 2.0 * c * self.cphi
        dg = np.linalg.solve(M, f)
        if np.any(dg < -1e-14 * max(1.0, float(np.max(np.abs(dg))))):
            return None
        sig = s_tr - self.D @ B.T @ dg
        Dep = self.D - self.D @ B.T @ np.linalg.solve(M, A @ self.D)
        return sig, Dep, dg

    def _principal(
        self, s_tr: np.ndarray, ebar: float
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, str]:
        """σ, D^ep, Δε̄^p, Δε^p (principal) and the return type for ordered trial stresses."""
        tol = 1e-12 * self.params.c0
        res = self._surface(s_tr, ebar, (0,))
        if res is not None and res[0][0] + tol >= res[0][1] >= res[0][2] - tol:
            kind = "main"
            planes: tuple[int, ...] = (0,)
        else:
            # right edge (σ₁ = σ₂) when the main return gives σ₂ > σ₁, else the left edge
            right = res is not None and res[0][1] > res[0][0]
            if res is None:
                right = (s_tr[0] - s_tr[1]) < (s_tr[1] - s_tr[2])
            planes = (0, 1) if right else (0, 2)
            res = self._surface(s_tr, ebar, planes)
            kind = "right_edge" if right else "left_edge"
            ok = res is not None and res[0][0] + tol >= res[0][1] >= res[0][2] - tol
            if not ok:
                return self._apex(s_tr, ebar)
        assert res is not None
        sig, Dep, dg = res
        B = np.array([self.b[k] for k in planes])
        deps = B.T @ dg
        return sig, Dep, 2.0 * self.cphi * float(np.sum(dg)), deps, kind

    def _apex(
        self, s_tr: np.ndarray, ebar: float
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, str]:
        if self.spsi <= 0.0:
            raise LocalSolveFailure(
                "MC: trial state beyond the apex with ψ = 0; no admissible return"
            )
        K = self.elastic.bulk_modulus
        p_tr = float(np.sum(s_tr)) / 3.0
        cot = self.cphi / self.sphi
        r = self.params.h * self.cphi / self.spsi * cot
        c_n = self.params.c0 + self.params.h * ebar
        dev_v = (p_tr - c_n * cot) / (K + r)
        p = p_tr - K * dev_v
        dpdp = 1.0 - K / (K + r)
        Dep = np.full((3, 3), dpdp * K)
        sig = np.full(3, p)
        deps = s_tr - sig  # Δε^p = D⁻¹(σ^tr − σ) in principal space
        deps = np.linalg.solve(self.D, deps)
        return sig, Dep, dev_v * self.cphi / self.spsi, deps, "apex"

    # ------------------------------------------------------------------ update
    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e = self.elastic
        K, G = e.bulk_modulus, e.shear_modulus
        n = inputs.n_points
        da = self.poro.alpha_in - self.poro.alpha
        eps_p_n, ebar_n = state_n["eps_p"], state_n["alpha_p"]
        eps_e = inputs.strain - eps_p_n
        th = e.thermal_expansion * (inputs.temperature - e.t_ref)
        sig_tr = (
            2.0 * G * eps_e
            + ((K - 2.0 * G / 3.0) * trace(eps_e) - 3.0 * K * th)[:, None, None] * I2
        )
        sig_trpp = sig_tr + (da * inputs.pore_pressure)[:, None, None] * I2  # σ″ trial
        stress = sig_tr.copy()
        Cel = np.zeros((3, 3, 3, 3))
        for i in range(3):
            for j in range(3):
                Cel[i, i, j, j] += K - 2.0 * G / 3.0
                Cel[i, j, i, j] += G
                Cel[i, j, j, i] += G
        tangent = np.broadcast_to(Cel, (n, 3, 3, 3, 3)).copy()
        dsdT = np.broadcast_to(-3.0 * K * e.thermal_expansion * I2, (n, 3, 3)).copy()
        dsdp = np.zeros((n, 3, 3))
        dvin = np.zeros(n)
        dv_de = np.zeros((n, 3, 3))
        dv_dT = np.zeros(n)
        dv_dp = np.zeros(n)
        diss = np.zeros(n)
        eps_p, ebar = eps_p_n.copy(), ebar_n.copy()
        tol = 1e-12 * self.params.c0
        for k in range(n):
            w, vec = np.linalg.eigh(sig_trpp[k])
            order = np.argsort(w)[::-1]
            w, vec = w[order], vec[:, order]
            c = self.params.c0 + self.params.h * ebar_n[k]
            if self.a[0] @ w - 2.0 * c * self.cphi <= tol:
                continue
            sig_p, Dep, debar, deps_p, _kind = self._principal(w, float(ebar_n[k]))
            G_aa = [np.outer(vec[:, a], vec[:, a]) for a in range(3)]
            pk = da * inputs.pore_pressure[k]
            stress[k] = sum(sig_p[a] * G_aa[a] for a in range(3)) - pk * I2
            eps_p[k] = eps_p_n[k] + sum(deps_p[a] * G_aa[a] for a in range(3))
            ebar[k] = ebar_n[k] + debar
            # tangent: D^ep part + spin part (ε_a: trial elastic principal strains)
            eps_a = np.linalg.solve(self.D, w)
            C = np.einsum("ab,aij,bkl->ijkl", Dep, np.array(G_aa), np.array(G_aa))
            for a in range(3):
                for b in range(3):
                    if a == b:
                        continue
                    de = eps_a[a] - eps_a[b]
                    if abs(de) > 1e-12 * max(1e-12, float(np.max(np.abs(eps_a)))):
                        theta = (sig_p[a] - sig_p[b]) / de
                    else:
                        # limit along ε_a − ε_b: ½(D_aa − D_ab − D_ba + D_bb); 0 on an edge
                        theta = 0.5 * (Dep[a, a] - Dep[a, b] - Dep[b, a] + Dep[b, b])
                    Gs = np.outer(vec[:, a], vec[:, b]) + np.outer(vec[:, b], vec[:, a])
                    C += 0.25 * theta * np.einsum("ij,kl->ijkl", Gs, Gs)
            tangent[k] = C
            # dσ″^tr/dT = −3Kβ I and dσ″^tr/dp_f = da I are isotropic: dσ_a = (D^ep D⁻¹ dσ^tr)_a
            one = np.ones(3)
            dT_p = Dep @ np.linalg.solve(self.D, -3.0 * K * e.thermal_expansion * one)
            dp_p = Dep @ np.linalg.solve(self.D, da * one)
            dsdT[k] = sum(dT_p[a] * G_aa[a] for a in range(3))
            dsdp[k] = sum(dp_p[a] * G_aa[a] for a in range(3)) - da * I2
            # Δε_v^in = tr Δε^p = tr D⁻¹(σ″^tr − σ″) in principal space
            dvin[k] = float(np.sum(deps_p))
            Dinv1 = np.linalg.solve(self.D, one)
            # d tr Δε^p / dσ^tr (principal) = (I − D^ep D⁻¹)ᵀ D⁻¹ 1
            dvdsig = Dinv1 - np.linalg.solve(self.D.T, Dep.T @ Dinv1)
            dv_dsig_tr = sum(dvdsig[a] * G_aa[a] for a in range(3))
            dv_de[k] = 2.0 * G * dv_dsig_tr + (K - 2.0 * G / 3.0) * float(np.sum(dvdsig)) * I2
            dv_dT[k] = -3.0 * K * e.thermal_expansion * float(np.sum(dvdsig))
            dv_dp[k] = da * float(np.sum(dvdsig))
            work = float(sig_p @ deps_p)
            diss[k] = work / inputs.dt if inputs.dt > 0.0 else 0.0
        return ConstitutiveResult(
            stress=stress,
            state={"eps_p": eps_p, "alpha_p": ebar},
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
            local_iterations=np.zeros(n, dtype=np.int64),
        )
