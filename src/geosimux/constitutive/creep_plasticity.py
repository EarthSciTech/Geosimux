"""Drucker–Prager plasticity in series with any creep level, e.g. L2/L3 hardening creep.

Levels L2aP, L2bP, L3aP, L3bP (and L1P via the generic path, for verification). The creep level
is used as a black box: it receives the strain minus the plastic strain and returns its stress,
tangent and states. Plasticity adds Δε^p = Δλ g(σ″), g = s/(2J) + η̄/3 I, and Δᾱ = ξ Δλ
with the yield condition

    f(σ″, ᾱ) = J + η p″ − ξ c(ᾱ) = 0,   σ = S(ε − ε^p_n − Δλ g(σ), T, p_f).

The flow direction is taken at the converged stress (fully implicit). With the back stress X of
L3 the deviator rotates during the step, so the return is **not radial**; it is solved by a
coupled Newton on (Δε^p, Δλ) with the base model re-evaluated at every iterate.
The consistent tangent follows from

    A dσ = C_b (dε − g dΔλ) + S_T dT + S_p dp_f,   A = I + Δλ C_b : ∂g/∂σ,
    N : dσ + (α_in − α) tr N dp_f − ξ² c′ dΔλ = 0,   N = ∂f/∂σ = s/(2J) + η/3 I.

Only the cone is supported: a return that would need J → 0 (apex) raises LocalSolveFailure.

Nonlocal hardening: with ``nonlocal_length`` the cohesion argument is the
over-nonlocal ŝ = m ᾱ̄ + (1 − m) ᾱ (channel ``alpha``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from geosimux.constitutive.base import (
    ConstitutiveInputs,
    ConstitutiveModel,
    ConstitutiveResult,
    NonlocalSource,
    StateSpec,
)
from geosimux.constitutive.parameters import PoroCouplingParameters
from geosimux.constitutive.plasticity import (
    PLASTIC_STATE,
    YIELD_TOLERANCE,
    DruckerPragerParameters,
)
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import (
    I2,
    I4_DEV,
    I4_SYM,
    FloatArray,
    dev,
    from_mandel6,
    mandel6_to_tangent,
    outer,
    tangent_to_mandel6,
    to_mandel6,
    trace,
)

MAX_ITERATIONS = 60
F_TOL = 1e-10
"""Yield-residual tolerance relative to ξ c₀."""
G_TOL = 1e-10
"""Change of the flow direction g between iterates (g is O(1))."""


class CreepPlastic(ConstitutiveModel):
    """Drucker–Prager plasticity in series with a creep level."""

    level = "creep+DP"

    def __init__(
        self,
        base: ConstitutiveModel,
        plastic: DruckerPragerParameters,
        poro: PoroCouplingParameters | None = None,
        nonlocal_length: float | None = None,
        over_nonlocal: float = 2.0,
    ) -> None:
        clash = set(base.state_spec.names) & {v.name for v in PLASTIC_STATE}
        if clash:
            raise ValueError(f"state names {clash} clash with the creep level")
        elastic = getattr(base, "elastic", None)
        if elastic is None:
            raise ValueError("the creep level needs isotropic elasticity")
        self.base = base
        self.elastic = elastic
        self.plastic = plastic
        self.poro = poro or getattr(base, "poro", None) or PoroCouplingParameters()
        if nonlocal_length is not None and not nonlocal_length > 0.0:
            raise ValueError("the nonlocal length must be positive")
        if not over_nonlocal >= 1.0:
            raise ValueError("over_nonlocal (m) must be >= 1")
        self.nl_length = nonlocal_length
        self.over_nonlocal = over_nonlocal
        h = elastic.shear_modulus + elastic.bulk_modulus * plastic.eta * plastic.eta_bar
        if nonlocal_length is None:
            h += plastic.xi**2 * plastic.min_slope
        else:  # local slope (1 − m) c′ of the over-nonlocal return
            m = over_nonlocal
            h += plastic.xi**2 * min((1.0 - m) * plastic.min_slope, (1.0 - m) * plastic.max_slope)
        if not h > 0.0:
            raise ValueError(f"{self.name}: softening too steep for a unique return")

    @property
    def name(self) -> str:
        return f"{self.base.level}P"

    def nonlocal_lengths(self) -> dict[str, float]:
        return {"alpha": self.nl_length} if self.nl_length is not None else {}

    def _coh(
        self, alpha: FloatArray, kbar: FloatArray | None
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """c, dc/dᾱ (local) and dc/dᾱ̄."""
        if kbar is None:
            c, dc = self.plastic.cohesion(alpha)
            return c, dc, np.zeros_like(c)
        m = self.over_nonlocal
        c, dca = self.plastic.cohesion(m * kbar + (1.0 - m) * alpha)
        return c, (1.0 - m) * dca, m * dca

    def _kbar(self, inputs: ConstitutiveInputs) -> FloatArray | None:
        if self.nl_length is None or not inputs.nonlocal_values:
            return None
        v = inputs.nonlocal_values.get("alpha")
        return None if v is None else np.asarray(v, dtype=float)

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec(self.base.state_spec.variables + PLASTIC_STATE)

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """The creep level's frozen-state rate (plasticity has no rate)."""
        return self.base.reference_creep_rate(stress, temperature)

    # ------------------------------------------------------------------ helpers
    def _base(
        self,
        inputs: ConstitutiveInputs,
        sel: np.ndarray,
        strain: FloatArray,
        state_n: Mapping[str, FloatArray],
    ) -> ConstitutiveResult:
        names = self.base.state_spec.names
        sub = ConstitutiveInputs(
            strain, inputs.temperature[sel], inputs.pore_pressure[sel], inputs.dt
        )
        return self.base.update(sub, {k: np.asarray(state_n[k])[sel] for k in names})

    def _invariants(
        self, stress: FloatArray, pf: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        da = self.poro.alpha_in - self.poro.alpha
        s = dev(stress)
        J = np.sqrt(0.5 * np.einsum("nij,nij->n", s, s))
        p = trace(stress) / 3.0 + da * pf
        safe = np.where(J > 0.0, J, 1.0)
        return s, J, p, safe

    # ------------------------------------------------------------------ update
    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        d = self.plastic
        eps_p_n, alpha_n = state_n["eps_p"], state_n["alpha_p"]
        names = self.base.state_spec.names
        res = self.base.update(
            replace(inputs, strain=inputs.strain - eps_p_n), {k: state_n[k] for k in names}
        )
        _s, J, p, _safe = self._invariants(res.stress, inputs.pore_pressure)
        kbar = self._kbar(inputs)
        c_n, _, _ = self._coh(alpha_n, kbar)
        f = J + d.eta * p - d.xi * c_n
        plastic = f > YIELD_TOLERANCE * d.xi * d.c0
        eps_p, alpha = eps_p_n.copy(), alpha_n.copy()
        state = dict(res.state)
        n = alpha.shape[0]
        nl = {
            "d_e": np.zeros((n, 3, 3)),
            "d_t": np.zeros(n),
            "d_p": np.zeros(n),
            "d_z": np.zeros(n),
            "ds_z": np.zeros((n, 3, 3)),
            "dv_z": np.zeros(n),
        }
        if np.any(plastic):
            self._plastic(res, inputs, state_n, plastic, eps_p, alpha, state, kbar, nl)
        state.update({"eps_p": eps_p, "alpha_p": alpha})
        res.state = state
        if self.nl_length is not None:
            res.nonlocal_sources["alpha"] = NonlocalSource(
                alpha.copy(), nl["d_e"], nl["d_t"], nl["d_p"], {"alpha": nl["d_z"]}
            )
            res.dstress_dnonlocal["alpha"] = nl["ds_z"]
            res.dinelastic_volumetric_dnonlocal["alpha"] = nl["dv_z"]
        return res

    def _plastic(
        self,
        res: ConstitutiveResult,
        inputs: ConstitutiveInputs,
        state_n: Mapping[str, FloatArray],
        sel: np.ndarray,
        eps_p: FloatArray,
        alpha: FloatArray,
        state: dict[str, FloatArray],
        kbar: FloatArray | None,
        nl: dict[str, FloatArray],
    ) -> None:
        d = self.plastic
        da = self.poro.alpha_in - self.poro.alpha
        idx = np.flatnonzero(sel)
        m = idx.size
        eps0 = inputs.strain[sel] - state_n["eps_p"][sel]
        an = state_n["alpha_p"][sel]
        kb = None if kbar is None else kbar[sel]
        pf = inputs.pore_pressure[sel]
        # full Newton on (Δε^p, Δλ): R_E = Δε^p − Δλ g(σ) = 0, R_f = f(σ, ᾱ_n + ξΔλ) = 0 with
        # σ = S(ε − ε^p_n − Δε^p). A fixed point on the flow direction diverges when the back
        # stress rotates the deviator strongly, hence the coupled 7×7 system.
        lam = np.zeros(m)
        E = np.zeros((m, 3, 3))
        r = None
        for it in range(1, MAX_ITERATIONS + 1):
            r = self._base(inputs, sel, eps0 - E, state_n)
            s, J, p, safe = self._invariants(r.stress, pf)
            if np.any(J <= 0.0):
                raise LocalSolveFailure(
                    f"{self.name}: return reaches the Drucker–Prager apex (not supported)",
                    tuple(int(i) for i in idx[J <= 0.0]),
                )
            nvec = s / (math.sqrt(2.0) * safe[:, None, None])
            g = nvec / math.sqrt(2.0) + d.eta_bar / 3.0 * I2
            N = nvec / math.sqrt(2.0) + d.eta / 3.0 * I2
            c, dc, _ = self._coh(an + d.xi * lam, kb)
            fv = J + d.eta * p - d.xi * c
            rE = to_mandel6(E - lam[:, None, None] * g)
            scale_e = np.maximum(np.max(np.abs(to_mandel6(E)), axis=1), 1e-12)
            # tolerances above the creep levels' own local-solve precision
            if (
                it > 1
                and np.all(np.abs(fv) <= F_TOL * d.xi * d.c0)
                and np.all(np.max(np.abs(rE), axis=1) <= G_TOL * scale_e)
            ):
                break
            Cb = tangent_to_mandel6(r.tangent)
            G4 = (1.0 / (2.0 * safe))[:, None, None, None, None] * (I4_DEV - outer(nvec, nvec))
            Jm = np.zeros((m, 7, 7))
            Jm[:, :6, :6] = np.eye(6) + lam[:, None, None] * (tangent_to_mandel6(G4) @ Cb)
            Jm[:, :6, 6] = -to_mandel6(g)
            Jm[:, 6, :6] = -np.einsum("na,nab->nb", to_mandel6(N), Cb)
            Jm[:, 6, 6] = -(d.xi**2) * dc
            rhs = -np.concatenate([rE, fv[:, None]], axis=1)
            step = np.linalg.solve(Jm, rhs[:, :, None])[:, :, 0]
            E = E + from_mandel6(step[:, :6])
            lam = np.maximum(lam + step[:, 6], 0.0)
        else:
            raise LocalSolveFailure(
                f"{self.name}: plastic return did not converge", tuple(int(i) for i in idx)
            )
        assert r is not None
        s, J, p, safe = self._invariants(r.stress, pf)
        nvec = s / (math.sqrt(2.0) * safe[:, None, None])
        g = nvec / math.sqrt(2.0) + d.eta_bar / 3.0 * I2
        N = nvec / math.sqrt(2.0) + d.eta / 3.0 * I2
        _c, dc, dcz = self._coh(an + d.xi * lam, kb)
        # ∂g/∂σ = (1/(2J)) (I_dev − n⊗n)
        G4 = (1.0 / (2.0 * safe))[:, None, None, None, None] * (I4_DEV - outer(nvec, nvec))
        Cb = tangent_to_mandel6(r.tangent)
        Am = np.broadcast_to(np.eye(6), (m, 6, 6)) + lam[:, None, None] * (
            Cb @ tangent_to_mandel6(G4)
        )
        Ainv = np.linalg.inv(Am)
        B = mandel6_to_tangent(Ainv @ Cb)

        def a_inv(t: FloatArray) -> FloatArray:  # A⁻¹ applied to a second-order tensor
            return from_mandel6(np.einsum("nab,nb->na", Ainv, to_mandel6(t)))

        bg = np.einsum("nijkl,nkl->nij", B, g)
        bT = a_inv(r.dstress_dtemperature)
        bp = a_inv(r.dstress_dpressure)
        den = np.einsum("nij,nij->n", N, bg) + d.xi**2 * dc
        NB = np.einsum("nij,nijkl->nkl", N, B)
        trN = np.einsum("nii->n", N)
        dl_de = NB / den[:, None, None]
        dl_dT = np.einsum("nij,nij->n", N, bT) / den
        dl_dp = (np.einsum("nij,nij->n", N, bp) + da * trN) / den
        tangent = B - outer(bg, dl_de)
        dsdT = bT - bg * dl_dT[:, None, None]
        dsdp = bp - bg * dl_dp[:, None, None]
        # base Δε_v^in with ε_base = ε − ε^p: dε_base = dε − g dΔλ − Δλ ∂g/∂σ : dσ
        lam4 = lam[:, None, None, None, None]
        deb_de = I4_SYM - outer(g, dl_de) - lam4 * np.einsum("nijab,nabkl->nijkl", G4, tangent)
        deb_dT = -g * dl_dT[:, None, None] - lam[:, None, None] * np.einsum(
            "nijab,nab->nij", G4, dsdT
        )
        deb_dp = -g * dl_dp[:, None, None] - lam[:, None, None] * np.einsum(
            "nijab,nab->nij", G4, dsdp
        )
        dv_de = np.einsum("nij,nijkl->nkl", r.dinelastic_volumetric_dstrain, deb_de)
        dv_de += d.eta_bar * dl_de
        dv_dT = (
            np.einsum("nij,nij->n", r.dinelastic_volumetric_dstrain, deb_dT)
            + r.dinelastic_volumetric_dtemperature
            + d.eta_bar * dl_dT
        )
        dv_dp = (
            np.einsum("nij,nij->n", r.dinelastic_volumetric_dstrain, deb_dp)
            + r.dinelastic_volumetric_dpressure
            + d.eta_bar * dl_dp
        )
        # results
        res.stress[sel] = r.stress
        res.tangent[sel] = tangent
        res.dstress_dtemperature[sel] = dsdT
        res.dstress_dpressure[sel] = dsdp
        res.inelastic_volumetric_increment[sel] = r.inelastic_volumetric_increment + d.eta_bar * lam
        res.dinelastic_volumetric_dstrain[sel] = dv_de
        res.dinelastic_volumetric_dtemperature[sel] = dv_dT
        res.dinelastic_volumetric_dpressure[sel] = dv_dp
        res.dgamma[sel] = r.dgamma
        res.recovery_increment[sel] = r.recovery_increment
        # nonlocal channel: dΔλ/dᾱ̄ = −ξ c_z / den with c_z = dc/dᾱ̄
        dl_dz = -d.xi * dcz / den
        ds_z = -bg * dl_dz[:, None, None]
        deb_dz = -g * dl_dz[:, None, None] - lam[:, None, None] * np.einsum(
            "nijab,nab->nij", G4, ds_z
        )
        dv_dz = np.einsum("nij,nij->n", r.dinelastic_volumetric_dstrain, deb_dz) + d.eta_bar * dl_dz
        nl["d_e"][sel] = d.xi * dl_de
        nl["d_t"][sel] = d.xi * dl_dT
        nl["d_p"][sel] = d.xi * dl_dp
        nl["d_z"][sel] = d.xi * dl_dz
        nl["ds_z"][sel] = ds_z
        nl["dv_z"][sel] = dv_dz
        c_new, _, _ = self._coh(an + d.xi * lam, kb)
        work = lam * (J + d.eta_bar * p) - d.xi * d.stored_force(c_new) * lam
        dt = inputs.dt
        res.dissipation[sel] = r.dissipation + (work / dt if dt > 0.0 else 0.0)
        tol = 1e-12 * d.xi * d.c0 * lam
        res.admissibility_violations += int(np.count_nonzero(work < -tol))
        eps_p[sel] = eps_p[sel] + E
        alpha[sel] = alpha[sel] + d.xi * lam
        for k, v in r.state.items():
            arr = np.array(state[k], copy=True)
            arr[sel] = v
            state[k] = arr
