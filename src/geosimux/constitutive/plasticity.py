"""Levels EP and L1P: rate-independent Drucker–Prager plasticity, alone and with L1 creep.

Formulation, algorithms, tangent and dissipation. Tension positive.

    f = J + η p″ − ξ c(ᾱ),   g = J + η̄ p″,   Δε^p = Δλ (s/(2J) + η̄/3 I),   Δᾱ = ξ Δλ,

with J = √(½ s:s), p″ = tr σ″/3 and σ″ = σ′ + (α_in − α) p I (spec 01 F.3).

* **EP**: elastic predictor; cone return (scalar Δλ, bracketed Newton); apex return (scalar
  Δε_v^p) when the cone return would need J < 0.
* **L1P**: L1 creep in series. The creep predictor *is* L1's update; where it violates the
  yield condition, the coupled return solves Δλ (outer) with Δγ(Δλ) from L1's local solve
  (inner). Both flows are coaxial with s, so the return is radial.

The algorithmic tangent and the sensitivities follow from the implicit-function theorem on
the active residuals; for L1P the inner creep solve is differentiated with
dΔγ = (κ dq + Δγ d ln w)/(1 + 3Gκ), κ = w n over^{n−1}/σ_ref (L1's κ), which stays regular
as Δγ → 0. Plasticity acts also at Δt = 0 (rate independence).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from geosimux.constitutive.base import (
    ConstitutiveInputs,
    ConstitutiveModel,
    ConstitutiveResult,
    NonlocalSource,
    StateSpec,
    StateVariable,
)
from geosimux.constitutive.norton import CREEP_STATE, NortonPerzyna, norton_rate_tensor
from geosimux.constitutive.parameters import (
    CreepParameters,
    PoroCouplingParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.radial_return import solve_bracketed
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import I2, I4_DEV, I4_VOL, FloatArray, dev, outer, trace
from geosimux.materials.thermal_activation import arrhenius_factor, dlog_arrhenius_dT

SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)

PLASTIC_STATE = (
    StateVariable("eps_p", (3, 3), "-", "plastic strain tensor ε^p"),
    StateVariable("alpha_p", (), "-", "accumulated hardening variable ᾱ"),
)

YIELD_TOLERANCE = 1e-12
"""Relative tolerance on f/(ξ c₀): smaller trial violations are treated as elastic."""


@dataclass(frozen=True)
class DruckerPragerParameters:
    """Drucker–Prager surface, flow potential and cohesion law.

    Attributes
    ----------
    eta, xi, eta_bar
        Friction, cohesion and dilatancy coefficients (η̄ = η is associated flow).
    c0
        Initial cohesion [Pa].
    hardening
        ``"linear"``: c = max(c_res, c₀ + H ᾱ); ``"exponential"``:
        c = c_res + (c₀ − c_res) exp(−ᾱ/ᾱ_s).
    h, c_res, alpha_s
        Linear slope H [Pa], residual cohesion [Pa], exponential scale ᾱ_s [-].
    """

    eta: float
    xi: float
    eta_bar: float
    c0: float
    hardening: Literal["linear", "exponential"] = "linear"
    h: float = 0.0
    c_res: float = 0.0
    alpha_s: float = math.inf

    def __post_init__(self) -> None:
        if not self.xi > 0.0:
            raise ValueError("Drucker–Prager: ξ must be positive")
        if not (0.0 <= self.eta_bar <= self.eta * (1.0 + 1e-12) + 1e-15):
            raise ValueError("Drucker–Prager: admissibility requires 0 <= η̄ <= η (ψ <= φ)")
        if not self.c0 > 0.0:
            raise ValueError("Drucker–Prager: c0 must be positive")
        if self.c_res < 0.0:
            raise ValueError("Drucker–Prager: c_res must be non-negative")
        if self.hardening == "linear" and self.h < 0.0 and not self.c_res <= self.c0:
            raise ValueError("linear softening requires c_res <= c0")
        if self.hardening == "exponential" and not (0.0 < self.alpha_s < math.inf):
            raise ValueError("exponential cohesion law requires 0 < alpha_s < inf")

    @classmethod
    def from_angles(
        cls,
        friction_angle_deg: float,
        dilation_angle_deg: float,
        c0: float,
        match: Literal["outer", "inner", "plane_strain"] = "outer",
        **kwargs: float | str,
    ) -> DruckerPragerParameters:
        """η, ξ, η̄ from φ and ψ by a Mohr–Coulomb matching (table)."""
        phi = math.radians(friction_angle_deg)
        psi = math.radians(dilation_angle_deg)

        def coeffs(a: float) -> tuple[float, float]:
            if match == "outer":
                d = SQRT3 * (3.0 - math.sin(a))
                return 6.0 * math.sin(a) / d, 6.0 * math.cos(a) / d
            if match == "inner":
                d = SQRT3 * (3.0 + math.sin(a))
                return 6.0 * math.sin(a) / d, 6.0 * math.cos(a) / d
            if match == "plane_strain":
                d = math.sqrt(9.0 + 12.0 * math.tan(a) ** 2)
                return 3.0 * math.tan(a) / d, 3.0 / d
            raise ValueError(f"unknown Mohr–Coulomb matching {match!r}")

        eta, xi = coeffs(phi)
        eta_bar, _ = coeffs(psi)
        return cls(eta=eta, xi=xi, eta_bar=eta_bar, c0=c0, **kwargs)  # type: ignore[arg-type]

    def cohesion(self, alpha: FloatArray) -> tuple[FloatArray, FloatArray]:
        """c(ᾱ) and dc/dᾱ."""
        alpha = np.asarray(alpha, dtype=float)
        if self.hardening == "linear":
            c = self.c0 + self.h * alpha
            if self.h < 0.0:
                floor = c <= self.c_res
                return np.where(floor, self.c_res, c), np.where(floor, 0.0, self.h)
            return c, np.full_like(alpha, self.h)
        e = np.exp(-alpha / self.alpha_s)
        return self.c_res + (self.c0 - self.c_res) * e, -(self.c0 - self.c_res) / self.alpha_s * e

    @property
    def min_slope(self) -> float:
        """Most negative dc/dᾱ over ᾱ ≥ 0 (0 if the law never softens)."""
        if self.hardening == "linear":
            return min(self.h, 0.0)
        return min(-(self.c0 - self.c_res) / self.alpha_s, 0.0)

    @property
    def max_slope(self) -> float:
        """Largest dc/dᾱ over ᾱ ≥ 0 (0 if the law never hardens)."""
        if self.hardening == "linear":
            return max(self.h, 0.0)
        return max(-(self.c0 - self.c_res) / self.alpha_s, 0.0)

    @property
    def softens(self) -> bool:
        return self.min_slope < 0.0

    def stored_force(self, c: FloatArray) -> FloatArray:
        """Thermodynamic force of the stored hardening energy, A = max(c − c₀, 0)."""
        return np.maximum(c - self.c0, 0.0)


@dataclass
class _Return:
    """Per-point solution of the plastic return and its sensitivities.

    The derivative columns are y = (J^tr, p″^tr, ln w, ᾱ̄); the last one is zero without a
    nonlocal hardening variable.
    """

    J: FloatArray
    p: FloatArray
    dgamma: FloatArray
    dlam: FloatArray
    dev_apex: FloatArray  # apex Δε_v^p (0 on the cone)
    apex: np.ndarray
    dJ: FloatArray  # (m, 3)
    dp: FloatArray  # (m, 3)
    dvin: FloatArray  # (m, 4)
    dalpha: FloatArray  # (m, 4): dΔᾱ/d(J^tr, p″^tr, ln w, ᾱ̄)
    iterations: np.ndarray


class _DruckerPragerCore:
    """Shared return mapping for EP and L1P (creep optional)."""

    elastic: ThermoElasticParameters
    plastic: DruckerPragerParameters
    poro: PoroCouplingParameters
    _l1: NortonPerzyna | None
    nl_length: float | None = None
    """ℓ of the nonlocal hardening variable (channel ``alpha``); None = local."""
    over_nonlocal: float = 2.0
    """m of the over-nonlocal cohesion argument m ᾱ̄ + (1 − m) ᾱ."""

    def _set_nonlocal(self, length: float | None, over_nonlocal: float) -> None:
        if length is not None and not length > 0.0:
            raise ValueError(f"{self._name}: the nonlocal length must be positive")
        if not over_nonlocal >= 1.0:
            raise ValueError(f"{self._name}: over_nonlocal (m) must be >= 1")
        self.nl_length = length
        self.over_nonlocal = over_nonlocal

    def nonlocal_lengths(self) -> dict[str, float]:
        return {"alpha": self.nl_length} if self.nl_length is not None else {}

    def _coh(
        self, alpha: FloatArray, kbar: FloatArray | None
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """c, dc/dᾱ (local, inside the return) and dc/dᾱ̄."""
        if kbar is None:
            c, dc = self.plastic.cohesion(alpha)
            return c, dc, np.zeros_like(c)
        m = self.over_nonlocal
        c, dca = self.plastic.cohesion(m * kbar + (1.0 - m) * alpha)
        return c, (1.0 - m) * dca, m * dca

    @property
    def _name(self) -> str:
        return str(getattr(self, "level", "Drucker–Prager"))

    def _check_uniqueness(self) -> None:
        e, d = self.elastic, self.plastic
        if self.nl_length is None:
            slope = d.min_slope
        else:  # local slope (1 − m) c′ of the over-nonlocal return
            m = self.over_nonlocal
            slope = min((1.0 - m) * d.min_slope, (1.0 - m) * d.max_slope)
        h = e.shear_modulus + e.bulk_modulus * d.eta * d.eta_bar + d.xi**2 * slope
        if not h > 0.0:
            raise ValueError(
                f"{self._name}: softening too steep for a unique return: G + K η η̄ + ξ² c'_min "
                f"= {h:.3e} Pa must be positive"
            )
        if d.eta > 0.0 and d.eta_bar > 0.0:
            ha = e.bulk_modulus + d.xi**2 * slope / (d.eta * d.eta_bar)
            if not ha > 0.0:
                raise ValueError(f"{self._name}: softening too steep for a unique apex return")

    @property
    def beta_c(self) -> float:
        return 0.0 if self._l1 is None else self._l1.beta_c

    def _yield(
        self, J: FloatArray, p: FloatArray, alpha: FloatArray, kbar: FloatArray | None = None
    ) -> FloatArray:
        c, _, _ = self._coh(alpha, kbar)
        return J + self.plastic.eta * p - self.plastic.xi * c

    def _inner_creep(self, qeff: FloatArray, w: FloatArray) -> tuple[FloatArray, FloatArray]:
        """L1's Δγ at trial q ``qeff`` and its κ (zero without creep)."""
        dg = np.zeros_like(qeff)
        kap = np.zeros_like(qeff)
        if self._l1 is None:
            return dg, kap
        c = self._l1.creep
        over0 = (qeff - c.threshold) / c.sigma_ref
        act = (over0 > 0.0) & (w > 0.0)
        if np.any(act):
            dg[act], _ = self._l1._solve_dgamma(qeff[act], over0[act], w[act])
            over = (qeff[act] - 3.0 * self.elastic.shear_modulus * dg[act] - c.threshold) / (
                c.sigma_ref
            )
            over = np.maximum(over, 0.0)
            kap[act] = w[act] * c.stress_exponent / c.sigma_ref * over ** (c.stress_exponent - 1.0)
        return dg, kap

    def _return(
        self,
        j_tr: FloatArray,
        p_tr: FloatArray,
        alpha_n: FloatArray,
        w: FloatArray,
        kbar: FloatArray | None = None,
    ) -> _Return:
        """Plastic return at points whose (creep-)predictor violates the yield condition."""
        K, G = self.elastic.bulk_modulus, self.elastic.shear_modulus
        d = self.plastic
        eta, xi, eb, bc = d.eta, d.xi, d.eta_bar, self.beta_c
        m = j_tr.size
        scale = xi * d.c0
        ub = j_tr / G

        def kb(sel: np.ndarray) -> FloatArray | None:
            return None if kbar is None else kbar[sel]

        def state(lam: FloatArray, sel: np.ndarray) -> tuple[FloatArray, ...]:
            dg, kap = self._inner_creep(SQRT3 * (j_tr[sel] - G * lam), w[sel])
            J = j_tr[sel] - G * lam - SQRT3 * G * dg
            p = p_tr[sel] - K * (bc * dg + eb * lam)
            c, dc, cz = self._coh(alpha_n[sel] + xi * lam, kb(sel))
            return J, p, dg, kap, c, dc, cz

        # cone feasibility: residual at Δλ = J^tr/G (J = 0, no creep)
        c_ub, _, _ = self._coh(alpha_n + xi * ub, kbar)
        r_ub = eta * (p_tr - K * eb * ub) - xi * c_ub
        apex = r_ub >= 0.0
        cone = ~apex
        out_J = np.zeros(m)
        out_p = np.zeros(m)
        out_dg = np.zeros(m)
        out_lam = np.zeros(m)
        out_x = np.zeros(m)
        dJ = np.zeros((m, 4))
        dp = np.zeros((m, 4))
        dv = np.zeros((m, 4))
        dal = np.zeros((m, 4))
        its = np.zeros(m, dtype=np.int64)

        if np.any(cone):
            sel = cone

            def residual(lam: FloatArray) -> tuple[FloatArray, FloatArray]:
                J, p, _dg, kap, c, dc, _cz = state(lam, sel)
                den = 1.0 + 3.0 * G * kap
                dr = -G / den + K * eta * bc * SQRT3 * G * kap / den - K * eta * eb - xi**2 * dc
                return (J + eta * p - xi * c) / scale, dr / scale

            r0, _ = residual(np.zeros(int(np.count_nonzero(sel))))
            h0 = G + K * eta * eb + xi**2 * max(d.min_slope, 0.0)
            guess = np.minimum(r0 * scale / h0, 0.5 * ub[sel])
            lam, its[sel] = solve_bracketed(residual, ub[sel], guess, np.abs(r0), self._name)
            J, p, dg, kap, _c, dc, cz = state(lam, sel)
            den = 1.0 + 3.0 * G * kap
            dq = kap / den  # dΔγ/dq
            dw = dg / den  # dΔγ/d ln w
            a = SQRT3 * G + K * eta * bc  # −∂R_p/∂Δγ
            h_eff = (G + K * eta * eb + xi**2 * dc) - a * SQRT3 * G * dq
            dlam = np.stack(
                [1.0 - a * SQRT3 * dq, np.full_like(dq, eta), -a * dw, -xi * cz], axis=1
            )
            dlam /= h_eff[:, None]
            e_j = np.array([1.0, 0.0, 0.0, 0.0])
            e_p = np.array([0.0, 1.0, 0.0, 0.0])
            e_w = np.array([0.0, 0.0, 1.0, 0.0])
            ddg = dq[:, None] * (SQRT3 * e_j[None, :] - SQRT3 * G * dlam) + dw[:, None] * e_w
            dJ[sel] = e_j[None, :] - SQRT3 * G * ddg - G * dlam
            dp[sel] = e_p[None, :] - K * (bc * ddg + eb * dlam)
            dv[sel] = bc * ddg + eb * dlam
            dal[sel] = xi * dlam
            out_J[sel], out_p[sel], out_dg[sel], out_lam[sel] = J, p, dg, lam

        if np.any(apex):
            if eta <= 0.0:
                raise LocalSolveFailure(
                    f"{self._name}: trial state beyond the Drucker–Prager apex with η = {eta}; "
                    "no plastically admissible return",
                    tuple(int(i) for i in np.flatnonzero(apex)),
                )
            # η̄ = 0: tension cut-off at the apex, no hardening change
            sel = apex
            pa, an = p_tr[sel], alpha_n[sel]
            ka = kb(sel)
            c_n, _, _ = self._coh(an, ka)
            soft = d.softens or kbar is not None
            c_lo = np.minimum(c_n, d.c_res) if soft else c_n
            x_ub = (pa - xi / eta * c_lo) / K
            k_ap = xi / eb if eb > 0.0 else 0.0

            def r_apex(x: FloatArray) -> tuple[FloatArray, FloatArray]:
                c, dc, _ = self._coh(an + k_ap * x, ka)
                return (pa - K * x - xi / eta * c) / scale, (-K - xi / eta * k_ap * dc) / scale

            r_top, _ = r_apex(x_ub)
            at_top = r_top >= 0.0  # root at the bound (e.g. perfect plasticity)
            x = x_ub.copy()
            if np.any(~at_top):
                sub = ~at_top

                ks = None if ka is None else ka[sub]

                def r_sub(xx: FloatArray) -> tuple[FloatArray, FloatArray]:
                    c, dc, _ = self._coh(an[sub] + k_ap * xx, ks)
                    return (pa[sub] - K * xx - xi / eta * c) / scale, (
                        -K - xi / eta * k_ap * dc
                    ) / scale

                r0, _ = r_sub(np.zeros(int(np.count_nonzero(sub))))
                if np.any(r0 <= 0.0):
                    raise LocalSolveFailure(
                        f"{self._name}: no apex return (softening)",
                        tuple(int(i) for i in np.flatnonzero(apex)),
                    )

                x[sub], it = solve_bracketed(
                    r_sub, x_ub[sub], 0.5 * x_ub[sub], np.abs(r0), self._name
                )
                tmp = its[sel]
                tmp[sub] = it
                its[sel] = tmp
            _, dc, cz = self._coh(an + k_ap * x, ka)
            h_a = K + xi / eta * k_ap * dc
            dxdp = 1.0 / h_a
            dxdz = -xi / eta * cz / h_a
            dJ[sel] = 0.0
            dp_apex = np.zeros((int(np.count_nonzero(sel)), 4))
            dp_apex[:, 1] = 1.0 - K * dxdp
            dp_apex[:, 3] = -K * dxdz
            dp[sel] = dp_apex
            dv_apex = np.zeros_like(dp_apex)
            dv_apex[:, 1] = dxdp
            dv_apex[:, 3] = dxdz
            dv[sel] = dv_apex
            dal[sel] = k_ap * dv_apex
            out_J[sel] = 0.0
            out_p[sel] = pa - K * x
            out_x[sel] = x
        return _Return(out_J, out_p, out_dg, out_lam, out_x, apex, dJ, dp, dv, dal, its)

    def _plastic_result(
        self,
        base: ConstitutiveResult,
        inputs: ConstitutiveInputs,
        sel: np.ndarray,
        s_tr: FloatArray,
        p_tr: FloatArray,
        alpha_n: FloatArray,
        w: FloatArray,
        dlnw_dT: FloatArray,
        eps_p_n: FloatArray,
        eps_cr_n: FloatArray | None,
        gamma_n: FloatArray | None,
        kbar: FloatArray | None = None,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray | None,
        FloatArray | None,
        int,
        dict[str, FloatArray],
    ]:
        """Overwrite ``base`` at plastic points ``sel``; return the new states.

        The last element holds the nonlocal sensitivities at ``sel``:
        ``dstress_dz``, ``dvin_dz``, ``dalpha_de``, ``dalpha_dT``, ``dalpha_dp``, ``dalpha_dz``.
        """
        K, G = self.elastic.bulk_modulus, self.elastic.shear_modulus
        d = self.plastic
        da = self.poro.alpha_in - self.poro.alpha
        pp = inputs.pore_pressure[sel]
        st = s_tr[sel]
        j_tr = np.sqrt(0.5 * np.einsum("nij,nij->n", st, st))
        rr = self._return(
            j_tr, p_tr[sel], alpha_n[sel], w[sel], None if kbar is None else kbar[sel]
        )
        safe = np.where(j_tr > 0.0, j_tr, 1.0)
        nvec = np.where((j_tr > 0.0)[:, None, None], st / (SQRT2 * safe)[:, None, None], 0.0)
        ratio = np.where(rr.apex | (j_tr <= 0.0), 0.0, rr.J / safe)

        # stress
        stress = SQRT2 * rr.J[:, None, None] * nvec + (rr.p - da * pp)[:, None, None] * I2
        # tangent
        dj_de = (rr.dJ[:, 0] * SQRT2 * G)[:, None, None] * nvec + (rr.dJ[:, 1] * K)[
            :, None, None
        ] * I2
        dp_de = (rr.dp[:, 0] * SQRT2 * G)[:, None, None] * nvec + (rr.dp[:, 1] * K)[
            :, None, None
        ] * I2
        dv_de = (rr.dvin[:, 0] * SQRT2 * G)[:, None, None] * nvec + (rr.dvin[:, 1] * K)[
            :, None, None
        ] * I2
        idt = np.broadcast_to(I2, nvec.shape)
        ex = (slice(None), None, None, None, None)
        tangent = (
            SQRT2 * outer(nvec, dj_de)
            + (2.0 * G * ratio)[ex] * (I4_DEV - outer(nvec, nvec))
            + outer(idt, dp_de)
        )
        dptr_dT = -K * self.elastic.thermal_expansion
        dJ_dT = rr.dJ[:, 1] * dptr_dT + rr.dJ[:, 2] * dlnw_dT[sel]
        dp_dT = rr.dp[:, 1] * dptr_dT + rr.dp[:, 2] * dlnw_dT[sel]
        dv_dT = rr.dvin[:, 1] * dptr_dT + rr.dvin[:, 2] * dlnw_dT[sel]
        dstress_dT = SQRT2 * dJ_dT[:, None, None] * nvec + dp_dT[:, None, None] * I2
        dstress_dp = da * (
            SQRT2 * rr.dJ[:, 1][:, None, None] * nvec + (rr.dp[:, 1] - 1.0)[:, None, None] * I2
        )
        dv_dp = da * rr.dvin[:, 1]

        # strain increments and states
        bc = self.beta_c
        cone = ~rr.apex
        d_eps_p = np.where(
            cone[:, None, None],
            rr.dlam[:, None, None] * (nvec / SQRT2 + d.eta_bar / 3.0 * I2),
            st / (2.0 * G) + (rr.dev_apex / 3.0)[:, None, None] * I2,
        )
        k_apex = d.xi / d.eta_bar if d.eta_bar > 0.0 else 0.0  # 0: tension cut-off
        d_alpha = np.where(cone, d.xi * rr.dlam, k_apex * rr.dev_apex)
        eps_p = eps_p_n.copy()
        eps_p[sel] = eps_p_n[sel] + d_eps_p
        alpha = alpha_n.copy()
        alpha[sel] = alpha_n[sel] + d_alpha
        eps_cr = gamma = None
        if eps_cr_n is not None and gamma_n is not None:
            d_eps_cr = rr.dgamma[:, None, None] * (math.sqrt(1.5) * nvec + bc / 3.0 * I2)
            eps_cr = eps_cr_n.copy()
            eps_cr[sel] = eps_cr_n[sel] + d_eps_cr
            gamma = gamma_n.copy()
            gamma[sel] = gamma_n[sel] + rr.dgamma

        # dissipation
        c_new, _ = d.cohesion(alpha[sel])
        A = d.stored_force(c_new)
        dp_work = np.where(
            cone,
            rr.dlam * (rr.J + d.eta_bar * rr.p) - d.xi * A * rr.dlam,
            rr.dev_apex * rr.p - k_apex * A * rr.dev_apex,
        )
        dc_work = rr.dgamma * (SQRT3 * rr.J + bc * rr.p)
        tol = 1e-12 * d.xi * d.c0 * (rr.dlam + rr.dev_apex)
        violations = int(np.count_nonzero(dp_work < -tol))
        dt = inputs.dt
        dissipation = (dp_work + dc_work) / dt if dt > 0.0 else np.zeros_like(dp_work)

        base.stress[sel] = stress
        base.tangent[sel] = tangent
        base.dstress_dtemperature[sel] = dstress_dT
        base.dstress_dpressure[sel] = dstress_dp
        base.inelastic_volumetric_increment[sel] = bc * rr.dgamma + np.where(
            cone, d.eta_bar * rr.dlam, rr.dev_apex
        )
        base.dinelastic_volumetric_dstrain[sel] = dv_de
        base.dinelastic_volumetric_dtemperature[sel] = dv_dT
        base.dinelastic_volumetric_dpressure[sel] = dv_dp
        base.dissipation[sel] = dissipation
        base.dgamma[sel] = rr.dgamma
        base.local_iterations[sel] = rr.iterations
        extra = {
            "dstress_dz": SQRT2 * rr.dJ[:, 3][:, None, None] * nvec
            + rr.dp[:, 3][:, None, None] * I2,
            "dvin_dz": rr.dvin[:, 3],
            "dalpha_de": (rr.dalpha[:, 0] * SQRT2 * G)[:, None, None] * nvec
            + (rr.dalpha[:, 1] * K)[:, None, None] * I2,
            "dalpha_dT": rr.dalpha[:, 1] * dptr_dT + rr.dalpha[:, 2] * dlnw_dT[sel],
            "dalpha_dp": da * rr.dalpha[:, 1],
            "dalpha_dz": rr.dalpha[:, 3],
        }
        return eps_p, alpha, d_alpha, eps_cr, gamma, violations, extra

    def _kbar(self, inputs: ConstitutiveInputs) -> FloatArray | None:
        """ᾱ̄ at the points, or None (local model or material point: the local limit)."""
        if self.nl_length is None or not inputs.nonlocal_values:
            return None
        v = inputs.nonlocal_values.get("alpha")
        return None if v is None else np.asarray(v, dtype=float)

    def _nonlocal_outputs(
        self,
        res: ConstitutiveResult,
        alpha: FloatArray,
        plastic: np.ndarray,
        extra: dict[str, FloatArray] | None,
    ) -> None:
        """Channel ``alpha``: source ᾱ_{n+1}, dσ′/dᾱ̄, dΔε_v^in/dᾱ̄."""
        if self.nl_length is None:
            return
        n = alpha.shape[0]
        d_e = np.zeros((n, 3, 3))
        d_t, d_p, d_z, dv_z = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        ds_z = np.zeros((n, 3, 3))
        if extra is not None:
            d_e[plastic] = extra["dalpha_de"]
            d_t[plastic] = extra["dalpha_dT"]
            d_p[plastic] = extra["dalpha_dp"]
            d_z[plastic] = extra["dalpha_dz"]
            ds_z[plastic] = extra["dstress_dz"]
            dv_z[plastic] = extra["dvin_dz"]
        res.nonlocal_sources["alpha"] = NonlocalSource(alpha.copy(), d_e, d_t, d_p, {"alpha": d_z})
        res.dstress_dnonlocal["alpha"] = ds_z
        res.dinelastic_volumetric_dnonlocal["alpha"] = dv_z


def _empty_result(n: int) -> ConstitutiveResult:
    return ConstitutiveResult(
        stress=np.zeros((n, 3, 3)),
        state={},
        tangent=np.zeros((n, 3, 3, 3, 3)),
        dstress_dtemperature=np.zeros((n, 3, 3)),
        dstress_dpressure=np.zeros((n, 3, 3)),
        inelastic_volumetric_increment=np.zeros(n),
        dinelastic_volumetric_dstrain=np.zeros((n, 3, 3)),
        dinelastic_volumetric_dtemperature=np.zeros(n),
        dinelastic_volumetric_dpressure=np.zeros(n),
        dissipation=np.zeros(n),
        dgamma=np.zeros(n),
        recovery_increment=np.zeros(n),
        local_iterations=np.zeros(n, dtype=np.int64),
    )


class ElastoPlastic(_DruckerPragerCore, ConstitutiveModel):
    """Level EP: thermoelasticity with Drucker–Prager plasticity."""

    level = "EP"

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        plastic: DruckerPragerParameters,
        poro: PoroCouplingParameters | None = None,
        *,
        nonlocal_length: float | None = None,
        over_nonlocal: float = 2.0,
    ) -> None:
        self.elastic = elastic
        self.plastic = plastic
        self.poro = poro or PoroCouplingParameters()
        self._l1 = None
        self._set_nonlocal(nonlocal_length, over_nonlocal)
        self._check_uniqueness()

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec(PLASTIC_STATE)

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """No creep: the frozen-state reference rate is zero."""
        return np.zeros((np.asarray(temperature).shape[0], 3, 3))

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e = self.elastic
        K, G = e.bulk_modulus, e.shear_modulus
        n = inputs.n_points
        eps, temp, pp = inputs.strain, inputs.temperature, inputs.pore_pressure
        eps_p_n, alpha_n = state_n["eps_p"], state_n["alpha_p"]
        s_tr = 2.0 * G * dev(eps - eps_p_n)
        mean_tr = K * (trace(eps) - trace(eps_p_n) - e.thermal_expansion * (temp - e.t_ref))
        da = self.poro.alpha_in - self.poro.alpha
        p_tr = mean_tr + da * pp
        res = _empty_result(n)
        res.stress[:] = s_tr + mean_tr[:, None, None] * I2
        res.tangent[:] = 3.0 * K * I4_VOL + 2.0 * G * I4_DEV
        res.dstress_dtemperature[:] = -K * e.thermal_expansion * I2
        j_tr = np.sqrt(0.5 * np.einsum("nij,nij->n", s_tr, s_tr))
        kbar = self._kbar(inputs)
        f = self._yield(j_tr, p_tr, alpha_n, kbar)
        plastic = f > YIELD_TOLERANCE * self.plastic.xi * self.plastic.c0
        eps_p, alpha = eps_p_n.copy(), alpha_n.copy()
        extra = None
        if np.any(plastic):
            zeros = np.zeros(n)
            eps_p, alpha, _, _, _, viol, extra = self._plastic_result(
                res, inputs, plastic, s_tr, p_tr, alpha_n, zeros, zeros, eps_p_n, None, None, kbar
            )
            res.admissibility_violations += viol
        res.state = {"eps_p": eps_p, "alpha_p": alpha}
        self._nonlocal_outputs(res, alpha, plastic, extra if kbar is not None else None)
        return res


class NortonPlastic(_DruckerPragerCore, ConstitutiveModel):
    """Level L1P: L1 Norton creep in series with Drucker–Prager plasticity."""

    level = "L1P"

    def __init__(
        self,
        elastic: ThermoElasticParameters,
        creep: CreepParameters,
        plastic: DruckerPragerParameters,
        volumetric: VolumetricCouplingParameters | None = None,
        poro: PoroCouplingParameters | None = None,
        *,
        nonlocal_length: float | None = None,
        over_nonlocal: float = 2.0,
    ) -> None:
        self._set_nonlocal(nonlocal_length, over_nonlocal)
        self.elastic = elastic
        self.creep = creep
        self.plastic = plastic
        self.poro = poro or PoroCouplingParameters()
        self._creep_model = NortonPerzyna(elastic, creep, volumetric, self.poro)
        self._l1 = self._creep_model
        self.volumetric = self._creep_model.volumetric
        self._check_uniqueness()

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec(CREEP_STATE + PLASTIC_STATE)

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """The creep part is L1 (memoryless); plasticity has no rate."""
        return norton_rate_tensor(stress, temperature, self.elastic, self.creep, self.beta_c)

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e, c = self.elastic, self.creep
        K, G = e.bulk_modulus, e.shear_modulus
        eps, temp, pp = inputs.strain, inputs.temperature, inputs.pore_pressure
        eps_cr_n, gamma_n = state_n["eps_cr"], state_n["gamma"]
        eps_p_n, alpha_n = state_n["eps_p"], state_n["alpha_p"]
        # creep predictor = L1's own update with the total inelastic strain
        res = self._creep_model.update(inputs, {"eps_cr": eps_cr_n + eps_p_n, "gamma": gamma_n})
        eps_cr = res.state["eps_cr"] - eps_p_n
        gamma = res.state["gamma"]
        da = self.poro.alpha_in - self.poro.alpha
        s_pred = dev(res.stress)
        j_pred = np.sqrt(0.5 * np.einsum("nij,nij->n", s_pred, s_pred))
        p_pred = trace(res.stress) / 3.0 + da * pp
        kbar = self._kbar(inputs)
        f = self._yield(j_pred, p_pred, alpha_n, kbar)
        plastic = f > YIELD_TOLERANCE * self.plastic.xi * self.plastic.c0
        eps_p, alpha = eps_p_n.copy(), alpha_n.copy()
        extra = None
        if np.any(plastic):
            s_tr = 2.0 * G * dev(eps - eps_cr_n - eps_p_n)
            mean_tr = K * (
                trace(eps)
                - trace(eps_cr_n)
                - trace(eps_p_n)
                - e.thermal_expansion * (temp - e.t_ref)
            )
            p_tr = mean_tr + da * pp
            w = inputs.dt * c.rate_factor * arrhenius_factor(temp, c.activation_energy, e.t_ref)
            dlnw = dlog_arrhenius_dT(temp, c.activation_energy) * np.ones_like(temp)
            eps_p, alpha, _, eps_cr_pl, gamma_pl, viol, extra = self._plastic_result(
                res, inputs, plastic, s_tr, p_tr, alpha_n, w, dlnw, eps_p_n, eps_cr_n, gamma_n, kbar
            )
            res.admissibility_violations += viol
            assert eps_cr_pl is not None and gamma_pl is not None
            eps_cr[plastic] = eps_cr_pl[plastic]
            gamma[plastic] = gamma_pl[plastic]
        res.state = {"eps_cr": eps_cr, "gamma": gamma, "eps_p": eps_p, "alpha_p": alpha}
        self._nonlocal_outputs(res, alpha, plastic, extra if kbar is not None else None)
        return res
