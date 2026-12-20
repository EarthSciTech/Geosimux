"""Level MD: Munson–Dawson transient creep of rock salt (Reedlunn 2018, SAND2018-12601,
doi:10.2172/1481508, Eqs. 2.1–2.13).

    σ = ℂ : (ε − ε^vp − α ΔT I),   Δε^vp = Δγ N(σ),   N = ∂σ̄/∂σ (Hosford σ̄),
    Δγ = Δt F(σ̄, T, ε̄_tr) ε̄̇^ss(σ̄, T),   ε̄_tr,n+1 = ε̄_tr,n + Δγ − Δt ε̄̇^ss,
    ε̄̇^ss = Σ_i A_i e^{−Q_i/RT} (σ̄/μ)^{n_i} + H(σ̄ − σ̄_g) Σ_i B_i e^{−Q_i/RT} sinh[q(σ̄ − σ̄_g)/μ],
    F = exp[s κ (1 − ε̄_tr/ε̄*)²],  s = sign(ε̄* − ε̄_tr),  ε̄* = Σ_j K_j e^{c_j T} (σ̄/μ)^{m_j},
    κ = α_h + β_h log₁₀(σ̄/μ) (s > 0) or α_r + β_r log₁₀(σ̄/μ) (s ≤ 0).

Backward Euler with N at σ_{n+1}: a 7×7 Newton on (σ, Δγ) with the transient variable
eliminated, backtracking on the scaled residual. Tangent dσ/dε = [J⁻¹]_σσ ℂ (static
condensation); dσ/dT analytical. With ``steady_only`` the law is F ≡ 1 (the memoryless member,
"MD-ss"). Flow is deviatoric (Hosford is pressure-insensitive). The stored energy of the
transient variable is not modelled, so the dissipation is reported as Δγ σ̄/Δt (as for L1A).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from geosimux.constitutive.base import (
    ConstitutiveInputs,
    ConstitutiveModel,
    ConstitutiveResult,
    StateSpec,
    StateVariable,
    zero_result_fields,
)
from geosimux.constitutive.equivalent_stress import EquivalentStress
from geosimux.constitutive.norton import CREEP_STATE
from geosimux.constitutive.parameters import ThermoElasticParameters
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import (
    I2,
    I4_DEV,
    FloatArray,
    dev,
    from_mandel6,
    isotropic_stiffness,
    mandel6_to_tangent,
    tangent_to_mandel6,
    to_mandel6,
)

MAX_ITERATIONS = 80
LN10 = float(np.log(10.0))

EPS_TR = StateVariable("eps_tr", (), "-", "M–D transient equivalent strain ε̄_tr")


@dataclass(frozen=True)
class MunsonDawsonParameters:
    """Reedlunn (2018) Table 5.1 notation; temperatures in K, rates in 1/s, stresses in Pa."""

    mu: float
    """Shear modulus μ normalising σ̄ [Pa]."""
    A: tuple[float, float, float]
    Q_over_R: tuple[float, float, float]
    n: tuple[float, float, float]
    B: tuple[float, float, float]
    sigma_g: float
    q: float
    K: tuple[float, float]
    c: tuple[float, float]
    m: tuple[float, float]
    alpha_h: float
    beta_h: float
    alpha_r: float
    beta_r: float

    def steady_rate(
        self, sb: FloatArray, temp: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """ε̄̇^ss, ∂/∂σ̄ and ∂/∂T."""
        x = sb / self.mu
        rate = np.zeros_like(sb)
        d_s = np.zeros_like(sb)
        d_t = np.zeros_like(sb)
        for a_i, qr, n_i in zip(self.A, self.Q_over_R, self.n, strict=True):
            if a_i == 0.0:
                continue
            e = a_i * np.exp(-qr / temp)
            r = e * np.power(np.maximum(x, 0.0), n_i)
            rate += r
            d_s += np.where(x > 0.0, n_i * r / np.maximum(sb, 1e-300), 0.0)
            d_t += r * qr / temp**2
        over = sb - self.sigma_g
        on = over > 0.0
        b = np.zeros_like(sb)
        db_t = np.zeros_like(sb)
        for b_i, qr in zip(self.B, self.Q_over_R, strict=True):
            if b_i == 0.0:
                continue
            e = b_i * np.exp(-qr / temp)
            b += e
            db_t += e * qr / temp**2
        arg = np.where(on, self.q * over / self.mu, 0.0)
        sh, ch = np.sinh(arg), np.cosh(arg)
        rate += np.where(on, b * sh, 0.0)
        d_s += np.where(on, b * ch * self.q / self.mu, 0.0)
        d_t += np.where(on, db_t * sh, 0.0)
        return rate, d_s, d_t

    def transient_limit(
        self, sb: FloatArray, temp: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """ε̄*, ∂/∂σ̄, ∂/∂T."""
        x = np.maximum(sb / self.mu, 1e-300)
        lim = np.zeros_like(sb)
        d_s = np.zeros_like(sb)
        d_t = np.zeros_like(sb)
        for k_j, c_j, m_j in zip(self.K, self.c, self.m, strict=True):
            if k_j == 0.0:
                continue
            v = k_j * np.exp(c_j * temp) * x**m_j
            lim += v
            d_s += m_j * v / np.maximum(sb, 1e-300)
            d_t += c_j * v
        return lim, d_s, d_t


class MunsonDawson(ConstitutiveModel):
    """Level MD."""

    level = "MD"

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        params: MunsonDawsonParameters,
        measure: EquivalentStress,
        steady_only: bool = False,
    ) -> None:
        self.elastic = elastic
        self.params = params
        self.measure = measure
        self.steady_only = steady_only
        self.stiffness = isotropic_stiffness(elastic.bulk_modulus, elastic.shear_modulus)
        self._c6 = tangent_to_mandel6(self.stiffness)

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec((*CREEP_STATE, EPS_TR))

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """Frozen state ε̄_tr = 0: F at zero transient strain times the steady rate."""
        s = dev(np.asarray(stress))
        sb = self.measure.value(s)
        temp = np.asarray(temperature, dtype=float)
        rss, _, _ = self.params.steady_rate(sb, temp)
        f = np.ones_like(sb)
        if not self.steady_only:
            f, *_ = self._factor(sb, np.zeros_like(sb), temp)
        return np.asarray((f * rss)[:, None, None] * self.measure.direction(s))

    # ------------------------------------------------------------------ transient factor
    def _factor(
        self, sb: FloatArray, etr: FloatArray, temp: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """F, ∂F/∂ε̄_tr, ∂F/∂σ̄ (ε̄_tr fixed) and ∂F/∂T."""
        p = self.params
        lim, dl_s, dl_t = p.transient_limit(sb, temp)
        lim = np.maximum(lim, 1e-300)
        hard = etr < lim
        lg = np.log10(np.maximum(sb / p.mu, 1e-300))
        kap = np.where(hard, p.alpha_h + p.beta_h * lg, p.alpha_r + p.beta_r * lg)
        dkap_s = np.where(hard, p.beta_h, p.beta_r) / (LN10 * np.maximum(sb, 1e-300))
        sgn = np.where(hard, 1.0, -1.0)
        u = 1.0 - etr / lim
        f = np.exp(sgn * kap * u * u)
        du_de = -1.0 / lim
        du_dlim = etr / lim**2
        df_de = f * sgn * kap * 2.0 * u * du_de
        df_ds = f * sgn * (dkap_s * u * u + kap * 2.0 * u * du_dlim * dl_s)
        df_dt = f * sgn * kap * 2.0 * u * du_dlim * dl_t
        return f, df_de, df_ds, df_dt

    # ------------------------------------------------------------------ update
    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e = self.elastic
        n = inputs.n_points
        temp, dt = np.asarray(inputs.temperature, dtype=float), inputs.dt
        eps_cr_n, gamma_n, etr_n = state_n["eps_cr"], state_n["gamma"], state_n["eps_tr"]
        th = (e.thermal_expansion / 3.0 * (temp - e.t_ref))[:, None, None] * I2
        eps_e_tr = inputs.strain - eps_cr_n - th
        sig_tr = np.einsum("ijkl,nkl->nij", self.stiffness, eps_e_tr)
        c6 = self._c6
        sigma = sig_tr.copy()
        dgam = np.zeros(n)
        etr_new = etr_n.copy()
        tangent = np.broadcast_to(self.stiffness, (n, 3, 3, 3, 3)).copy()
        cb = np.einsum("ijkl,kl->ij", self.stiffness, e.thermal_expansion / 3.0 * I2)
        dsdT = np.broadcast_to(-cb, (n, 3, 3)).copy()
        its = np.zeros(n, dtype=np.int64)
        q_tr = self.measure.value(dev(sig_tr))
        active = (q_tr > 0.0) & (dt > 0.0)
        if np.any(active):
            sel = np.flatnonzero(active)
            ee, tsel, en = eps_e_tr[sel], temp[sel], etr_n[sel]

            def parts(
                sig: FloatArray, x: FloatArray, ii: Any = slice(None)
            ) -> dict[str, FloatArray]:
                s = dev(sig)
                sb = self.measure.value(s)
                rss, drs, drt = self.params.steady_rate(sb, tsel[ii])
                etr = en[ii] + x - dt * rss
                if self.steady_only:
                    f = np.ones_like(sb)
                    df_e = df_s = df_t = np.zeros_like(sb)
                else:
                    f, df_e, df_s, df_t = self._factor(sb, etr, tsel[ii])
                nn = self.measure.direction(s)
                rs = sig - np.einsum(
                    "ijkl,nkl->nij", self.stiffness, ee[ii] - x[:, None, None] * nn
                )
                rg = x - dt * f * rss
                return {
                    "sb": sb, "rss": rss, "drs": drs, "drt": drt, "etr": etr, "f": f,
                    "df_e": df_e, "df_s": df_s, "df_t": df_t, "nn": nn, "rs": rs, "rg": rg,
                }  # fmt: skip

            def jacobian(sig: FloatArray, x: FloatArray, p: dict[str, FloatArray]) -> FloatArray:
                dn = np.einsum(
                    "nijab,abkl->nijkl", self.measure.direction_derivative(dev(sig)), I4_DEV
                )
                n6 = to_mandel6(p["nn"])
                jac = np.zeros((x.size, 7, 7))
                jac[:, :6, :6] = np.eye(6)[None] + c6[None] @ tangent_to_mandel6(
                    x[:, None, None, None, None] * dn
                )
                jac[:, :6, 6] = np.einsum("ab,nb->na", c6, n6)
                # R_γ = x − Δt F(σ̄, ε̄_tr(σ̄, x)) ε̄̇^ss(σ̄);  ε̄_tr = ε_n + x − Δt ε̄̇^ss
                f, rss, drs = p["f"], p["rss"], p["drs"]
                df_dsb = p["df_s"] + p["df_e"] * (-dt * drs)
                d_sb = -dt * (df_dsb * rss + f * drs)
                jac[:, 6, :6] = d_sb[:, None] * n6
                jac[:, 6, 6] = 1.0 - dt * p["df_e"] * rss
                return jac

            def norm(p: dict[str, FloatArray], scale: FloatArray, xs: FloatArray) -> FloatArray:
                return np.maximum(
                    np.max(np.abs(p["rs"]), axis=(1, 2)) / scale, np.abs(p["rg"]) / xs
                )

            sg = sig_tr[sel].copy()
            x = np.zeros(sel.size)
            scale = np.maximum(np.max(np.abs(sig_tr[sel]), axis=(1, 2)), 1e6)
            p0 = parts(sg, x)
            xs = np.maximum(dt * p0["f"] * p0["rss"], 1e-30)
            todo = np.arange(sel.size)
            for it in range(1, MAX_ITERATIONS + 1):
                # only the points not yet converged are iterated
                ii = todo
                sgi, xi_ = sg[ii], x[ii]
                p = parts(sgi, xi_, ii)
                nr = norm(p, scale[ii], xs[ii])
                keep = ~(nr <= 1e-12)
                todo = ii[keep]
                if todo.size == 0:
                    break
                ii, sgi, xi_ = todo, sgi[keep], xi_[keep]
                p = {k: v[keep] for k, v in p.items()}
                nr = nr[keep]
                jac = jacobian(sgi, xi_, p)
                rhs = np.concatenate([to_mandel6(p["rs"]), p["rg"][:, None]], axis=1)
                sol = np.asarray(np.linalg.solve(jac, -rhs[:, :, None]), dtype=float)[:, :, 0]
                dsig, dx = from_mandel6(sol[:, :6]), sol[:, 6]
                lam = np.ones(ii.size)
                trial_sig = sgi + dsig
                trial_x = np.maximum(xi_ + dx, 0.0)
                bad = ~(norm(parts(trial_sig, trial_x, ii), scale[ii], xs[ii]) <= nr)
                for _ in range(40):  # backtracking only where the full step does not reduce
                    if not np.any(bad):
                        break
                    jb = np.flatnonzero(bad)
                    lam[jb] *= 0.5
                    trial_sig[jb] = sgi[jb] + lam[jb, None, None] * dsig[jb]
                    trial_x[jb] = np.maximum(xi_[jb] + lam[jb] * dx[jb], 0.0)
                    nb = norm(parts(trial_sig[jb], trial_x[jb], ii[jb]), scale[ii[jb]], xs[ii[jb]])
                    still = ~(nb <= nr[jb]) & (lam[jb] > 1e-10)
                    bad[:] = False
                    bad[jb[still]] = True
                sg[ii] = trial_sig
                x[ii] = trial_x
                its[sel[ii]] = it
            else:
                raise LocalSolveFailure(
                    "MD local solve did not converge", tuple(int(i) for i in sel[todo])
                )
            p = parts(sg, x)
            jinv = np.linalg.inv(jacobian(sg, x, p))
            tangent[sel] = mandel6_to_tangent(jinv[:, :6, :6] @ c6[None])
            # ∂R_σ/∂T = ℂ:(β/3 I);  ∂R_γ/∂T = −Δt [(∂F/∂T + ∂F/∂ε̄_tr · (−Δt ∂ε̄̇^ss/∂T)) ε̄̇^ss
            #                                      + F ∂ε̄̇^ss/∂T]
            df_dt = p["df_t"] + p["df_e"] * (-dt * p["drt"])
            rT = np.zeros((sel.size, 7))
            rT[:, :6] = to_mandel6(np.broadcast_to(cb, (sel.size, 3, 3)))
            rT[:, 6] = -dt * (df_dt * p["rss"] + p["f"] * p["drt"])
            dsdT[sel] = -from_mandel6(np.einsum("nab,nb->na", jinv, rT)[:, :6])
            sigma[sel] = sg
            dgam[sel] = x
            etr_new[sel] = p["etr"]
            eps_cr = eps_cr_n.copy()
            eps_cr[sel] = eps_cr_n[sel] + x[:, None, None] * p["nn"]
        else:
            eps_cr = eps_cr_n.copy()
        q_end = self.measure.value(dev(sigma))
        return ConstitutiveResult(
            stress=sigma,
            state={"eps_cr": eps_cr, "gamma": gamma_n + dgam, "eps_tr": etr_new},
            tangent=tangent,
            dstress_dtemperature=dsdT,
            dissipation=dgam * q_end / dt if dt > 0.0 else np.zeros(n),
            dgamma=dgam,
            recovery_increment=np.zeros(n),
            local_iterations=its,
            **zero_result_fields(n),
        )


__all__ = ["EPS_TR", "MunsonDawson", "MunsonDawsonParameters"]
