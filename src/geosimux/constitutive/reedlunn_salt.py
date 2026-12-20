"""Level RB: rock-salt viscoplasticity with back stress and drag stress.

Reedlunn (2022), "A new rock salt constitutive model with back stress and drag stress
hardening", SAND2022-2298C (OSTI 2001925), Eqs. 1–15:

    ε̇^vp = ε̇^ps + ε̇^dg,   ε̇^ps = (3/2) a s,  a = P₁ e^{−P₂/θ}/θ,
    ε̇^dg = (3/2) ε̃̇^dg (s − b)/σ̃_dg,   ε̃̇^dg = G₁ e^{−G₂/θ} sinh(σ̃_dg/y)^{G₃}  (g = σ̃_dg − G₀y ≥ 0),
    ẏ = Y₁ (Y₁/y)^{Y₂} (1 − y/ȳ) ε̃̇^dg,  y/ȳ = σ̃_dg/(σ̄ − b̄)  (by the flow law),
    σ̄ = Y₄ asinh[(ε̃̇^dg/(Y₃ e^{−G₂/θ}))^{1/Y₅}],
    ḃ_j = B_j1 [(2/3) ε̇^dg − (b_j/b̄_j) ε̃̇^dg],  b̄_j = B_j2 B_j3 tanh(σ̄/B_j3),  b̄ = b̄₁ + b̄₂.

Backward Euler with every rate at t_{n+1}. With N = (s − b)/σ̃_dg
(equivalent norm 1) and Δγ = Δt ε̃̇^dg:

    b_j = (b_j,n + B_j1 Δγ N)/d_j,  d_j = 1 + B_j1 Δγ/b̄_j,
    s = (s_tr − 3GΔγ N)/c,           c = 1 + 3G a Δt,
    N = ζ/ζ̃,  ζ = s_tr/c − Σ b_j,n/d_j,  σ̃_dg = ζ̃ − 3GΔγ/c − Σ B_j1 Δγ/d_j,

which leaves two scalar equations in (ln Δγ, y):

    R₁ = σ̃_dg − y asinh[(Δγ/(Δt G₁e^{−G₂/θ}))^{1/G₃}],
    R₂ = y − y_n − Y₁ (Y₁/y)^{Y₂} [1 − σ̃_dg/(σ̄ − b̄)] Δγ.

The local Jacobian and the consistent tangent (dσ/dε, dσ/dT) come from complex steps through
the same closed-form expressions. The model is pressure-insensitive; tension is positive here
(compression positive in the source), which changes no equation in deviatoric invariants.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from geosimux.constitutive.base import (
    ConstitutiveInputs,
    ConstitutiveModel,
    ConstitutiveResult,
    StateSpec,
    StateVariable,
    zero_result_fields,
)
from geosimux.constitutive.norton import CREEP_STATE
from geosimux.constitutive.parameters import ThermoElasticParameters
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import I2, FloatArray, dev, isotropic_stiffness

MAX_ITERATIONS = 60
RATE_FLOOR = 1e-25
"""Equivalent inelastic rates Δγ/Δt below this [1/s] are treated as zero:
3e-18 per year, far below any resolvable creep."""
H_CS = 1e-30
"""Complex-step size (relative)."""


@dataclass(frozen=True)
class ReedlunnSaltParameters:
    """Inelastic parameters of Reedlunn (2022), SI units (Pa, K, s); names as in the source."""

    P1: float
    P2: float
    G1: float
    G2: float
    G3: float
    Y0: float
    Y1: float
    Y2: float
    Y3: float
    Y4: float
    Y5: float
    B11: float
    B12: float
    B13: float
    B21: float
    B22: float
    B23: float

    def g0(self, shear_modulus: float) -> float:
        """Default G₀ = E₂ 1e−10/Y₀ (source, Table note)."""
        return shear_modulus * 1e-10 / self.Y0

    def steady_rate(self, stress: Any, temperature: Any) -> Any:
        """Total steady equivalent rate: P₁e^{−P₂/θ}σ̃/θ + Y₃e^{−G₂/θ} sinh(σ̃/Y₄)^{Y₅} (RB-1)."""
        th = temperature
        return (
            self.P1 * np.exp(-self.P2 / th) * stress / th
            + self.Y3 * np.exp(-self.G2 / th) * np.sinh(stress / self.Y4) ** self.Y5
        )


B_STATE = (
    StateVariable("b1", (3, 3), "Pa", "short-range back stress b₁"),
    StateVariable("b2", (3, 3), "Pa", "long-range back stress b₂"),
)


def _x_minus_tanh(x: Any) -> Any:
    """x − tanh x, by its series below |x| = 0.05 (complex-safe)."""
    x2 = x * x
    series = x * x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0 - x2 * 17.0 / 315.0))
    return np.where(np.abs(np.real(x)) < 0.05, series, x - np.tanh(x))


def _eqn(a: Any) -> Any:
    """√(3/2 a:a) of (n, 3, 3) arrays (complex-safe: no conjugate)."""
    return np.sqrt(1.5 * np.einsum("nij,nij->n", a, a))


class ReedlunnSalt(ConstitutiveModel):
    """Level RB."""

    level = "RB"

    def __init__(self, elastic: ThermoElasticParameters, params: ReedlunnSaltParameters) -> None:
        self.elastic = elastic
        self.params = params
        self.stiffness = isotropic_stiffness(elastic.bulk_modulus, elastic.shear_modulus)
        self._g0 = params.g0(elastic.shear_modulus)

    @property
    def state_spec(self) -> StateSpec:
        y = StateVariable("y", (), "Pa", "drag stress y", initial=self.params.Y0)
        return StateSpec((*CREEP_STATE, y, *B_STATE))

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """Steady rate in the deviatoric direction (frozen saturated state)."""
        s = dev(np.asarray(stress))
        q = _eqn(s)
        r = self.params.steady_rate(q, np.asarray(temperature, dtype=float))
        n = 1.5 * s / np.maximum(q, 1e-300)[:, None, None]
        return np.asarray(r[:, None, None] * n)

    # ------------------------------------------------------------------ closed form
    def _ctx(self, eps_e: Any, temp: Any, dt: float) -> dict[str, Any]:
        p, e = self.params, self.elastic
        g = e.shear_modulus
        s_tr = 2.0 * g * dev(eps_e)
        a = p.P1 * np.exp(-p.P2 / temp) / temp
        return {
            "s_tr": s_tr,
            "p_tr": e.bulk_modulus * np.einsum("nii->n", eps_e),
            "kg": p.G1 * np.exp(-p.G2 / temp),
            "ky": p.Y3 * np.exp(-p.G2 / temp),
            "a": a,
            "c": 1.0 + 3.0 * g * a * dt,
        }

    def _back_bar(self, sbar: Any) -> tuple[Any, Any]:
        p = self.params
        return (
            p.B12 * p.B13 * np.tanh(sbar / p.B13),
            p.B22 * p.B23 * np.tanh(sbar / p.B23),
        )

    def _fields(
        self, lnx: Any, y: Any, ctx: dict[str, Any], b1n: Any, b2n: Any, dt: float
    ) -> dict[str, Any]:
        p = self.params
        g = self.elastic.shear_modulus
        dg = np.exp(lnx)
        r = dg / dt
        sbar = p.Y4 * np.arcsinh((r / ctx["ky"]) ** (1.0 / p.Y5))
        bb1, bb2 = self._back_bar(sbar)
        # σ̄ − b̄ without cancellation: σ̄(1 − B₁₂ − B₂₂) + Σ B_j2 B_j3 (x_j − tanh x_j)
        gap = (
            sbar * (1.0 - p.B12 - p.B22)
            + p.B12 * p.B13 * _x_minus_tanh(sbar / p.B13)
            + p.B22 * p.B23 * _x_minus_tanh(sbar / p.B23)
        )
        d1 = 1.0 + p.B11 * dg / bb1
        d2 = 1.0 + p.B21 * dg / bb2
        c = ctx["c"]
        zeta = ctx["s_tr"] / c[:, None, None] - b1n / d1[:, None, None] - b2n / d2[:, None, None]
        zt = _eqn(zeta)
        sdg = zt - 3.0 * g * dg / c - p.B11 * dg / d1 - p.B21 * dg / d2
        flow = y * np.arcsinh((r / ctx["kg"]) ** (1.0 / p.G3))
        return {
            "dg": dg, "sbar": sbar, "bb": bb1 + bb2, "gap": gap, "d1": d1, "d2": d2,
            "zeta": zeta, "zt": zt, "sdg": sdg, "flow": flow,
        }  # fmt: skip

    def _residual(
        self, lnx: Any, y: Any, ctx: dict[str, Any], b1n: Any, b2n: Any, yn: Any, dt: float
    ) -> tuple[Any, Any]:
        p = self.params
        f = self._fields(lnx, y, ctx, b1n, b2n, dt)
        r1 = f["sdg"] - f["flow"]
        r2 = y - yn - p.Y1 * (p.Y1 / y) ** p.Y2 * (1.0 - f["sdg"] / f["gap"]) * f["dg"]
        return r1, r2

    def _jacobian(
        self, lnx: Any, y: Any, ctx: dict[str, Any], b1n: Any, b2n: Any, yn: Any, dt: float
    ) -> FloatArray:
        hy = H_CS * np.maximum(np.abs(y), 1.0)
        a1, a2 = self._residual(lnx + 1j * H_CS, y + 0j, ctx, b1n, b2n, yn, dt)
        c1, c2 = self._residual(lnx + 0j, y + 1j * hy, ctx, b1n, b2n, yn, dt)
        jac = np.empty((np.size(lnx), 2, 2))
        jac[:, 0, 0] = np.imag(a1) / H_CS
        jac[:, 1, 0] = np.imag(a2) / H_CS
        jac[:, 0, 1] = np.imag(c1) / hy
        jac[:, 1, 1] = np.imag(c2) / hy
        return jac

    def _stress(
        self, lnx: Any, y: Any, ctx: dict[str, Any], b1n: Any, b2n: Any, dt: float
    ) -> dict[str, Any]:
        """Stress, back stresses and the inelastic increment at the solution."""
        g = self.elastic.shear_modulus
        p = self.params
        f = self._fields(lnx, y, ctx, b1n, b2n, dt)
        nn = f["zeta"] / f["zt"][:, None, None]
        dg = f["dg"][:, None, None]
        c = ctx["c"][:, None, None]
        s = (ctx["s_tr"] - 3.0 * g * dg * nn) / c
        b1 = (b1n + p.B11 * dg * nn) / f["d1"][:, None, None]
        b2 = (b2n + p.B21 * dg * nn) / f["d2"][:, None, None]
        sig = s + ctx["p_tr"][:, None, None] * I2
        deps = 1.5 * dg * nn + 1.5 * (ctx["a"] * dt)[:, None, None] * s
        return {"sig": sig, "b1": b1, "b2": b2, "deps": deps, "f": f}

    # ------------------------------------------------------------------ local solve
    def _solve(
        self, ctx: dict[str, Any], b1n: FloatArray, b2n: FloatArray, yn: FloatArray, dt: float
    ) -> tuple[FloatArray, FloatArray, NDArray[np.int64]]:
        """(ln Δγ, y, iterations) for points that flow."""
        n = yn.size
        g = self.elastic.shear_modulus
        c = ctx["c"]
        # bracket of ln Δγ at y = y_n by bisection on R₁ (an initial guess)
        zt0 = _eqn(ctx["s_tr"] / c[:, None, None] - b1n - b2n)
        hi = np.log(np.maximum(zt0 * c / (3.0 * g), 1e-300)) + 1.0
        # rates below 1e-25 1/s are negligible; 20 halvings leave a bracket of ~1e-4 in ln Δγ
        lo = np.minimum(np.full(n, np.log(RATE_FLOOR * dt)), hi - 1.0)
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            r1, _ = self._residual(mid, yn, ctx, b1n, b2n, yn, dt)
            pos = np.real(r1) > 0.0
            lo = np.where(pos, mid, lo)
            hi = np.where(pos, hi, mid)
        x = 0.5 * (lo + hi)
        y = yn.copy()
        s_scale = np.maximum(zt0, 1e5)
        y_scale = np.maximum(yn, 1e5)
        its = np.zeros(n, dtype=np.int64)

        def norm(r1: Any, r2: Any, ii: Any) -> FloatArray:
            return np.asarray(
                np.maximum(np.abs(r1) / s_scale[ii], np.abs(r2) / y_scale[ii]), dtype=float
            )

        def sub(ii: Any) -> dict[str, Any]:
            return {k: v[ii] for k, v in ctx.items()}

        todo = np.arange(n)
        for it in range(1, MAX_ITERATIONS + 1):
            ii = todo
            cx = sub(ii)
            r1, r2 = self._residual(x[ii], y[ii], cx, b1n[ii], b2n[ii], yn[ii], dt)
            nr = norm(r1, r2, ii)
            keep = ~(nr <= 1e-13)
            todo = ii[keep]
            if todo.size == 0:
                break
            ii = todo
            cx = sub(ii)
            r1, r2, nr = r1[keep], r2[keep], nr[keep]
            jac = self._jacobian(x[ii], y[ii], cx, b1n[ii], b2n[ii], yn[ii], dt)
            rhs = np.stack([r1, r2], axis=1)
            try:
                step = -np.linalg.solve(jac, rhs[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError as exc:
                raise LocalSolveFailure("RB local Jacobian singular", ()) from exc
            # bounded steps: ln Δγ by at most 2, y by at most half its value
            dx = np.clip(step[:, 0], -2.0, 2.0)
            dy = np.clip(step[:, 1], -0.5 * y[ii], 0.5 * y[ii])
            lam = np.ones(ii.size)
            for _ in range(30):
                tx, ty = x[ii] + lam * dx, y[ii] + lam * dy
                t1, t2 = self._residual(tx, ty, cx, b1n[ii], b2n[ii], yn[ii], dt)
                nt = norm(t1, t2, ii)
                bad = ~(nt < nr) & (lam > 1e-6)
                if not np.any(bad):
                    break
                lam = np.where(bad, 0.5 * lam, lam)
            x[ii] = x[ii] + lam * dx
            y[ii] = y[ii] + lam * dy
            its[ii] = it
        else:
            raise LocalSolveFailure("RB local solve did not converge", tuple(int(i) for i in todo))
        return x, y, its

    # ------------------------------------------------------------------ update
    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e = self.elastic
        n = inputs.n_points
        temp, dt = np.asarray(inputs.temperature, dtype=float), float(inputs.dt)
        eps_cr_n, gamma_n = state_n["eps_cr"], state_n["gamma"]
        yn, b1n, b2n = state_n["y"], state_n["b1"], state_n["b2"]

        ee = self._eps_e(inputs.strain, temp, eps_cr_n)
        sig_tr = np.einsum("ijkl,nkl->nij", self.stiffness, ee)
        sigma = sig_tr.copy()
        tangent = np.broadcast_to(self.stiffness, (n, 3, 3, 3, 3)).copy()
        cb = np.einsum("ijkl,kl->ij", self.stiffness, e.thermal_expansion / 3.0 * I2)
        dsdT = np.broadcast_to(-cb, (n, 3, 3)).copy()
        eps_cr = eps_cr_n.copy()
        y_new, b1, b2 = yn.copy(), b1n.copy(), b2n.copy()
        dgam = np.zeros(n)
        its = np.zeros(n, dtype=np.int64)
        diss = np.zeros(n)
        if dt > 0.0:
            ctx = self._ctx(ee, temp, dt)
            zt0 = _eqn(ctx["s_tr"] / ctx["c"][:, None, None] - b1n - b2n)
            active = zt0 > self._g0 * yn
            # R₁ falls monotonically with ln Δγ: R₁ ≤ 0 at the rate floor puts the root below it,
            # and the point is treated as not flowing
            cand = np.flatnonzero(active)
            if cand.size:
                cc = {k: v[cand] for k, v in ctx.items()}
                r1f, _ = self._residual(
                    np.full(cand.size, np.log(RATE_FLOOR * dt)), yn[cand], cc, b1n[cand],
                    b2n[cand], yn[cand], dt,
                )  # fmt: skip
                active[cand[~(np.real(r1f) > 0.0)]] = False
            sel = np.flatnonzero(active)
            if sel.size:
                cs = {k: v[sel] for k, v in ctx.items()}
                x, yy, it = self._solve(cs, b1n[sel], b2n[sel], yn[sel], dt)
                out = self._stress(x, yy, cs, b1n[sel], b2n[sel], dt)
                sigma[sel] = out["sig"]
                b1[sel], b2[sel] = out["b1"], out["b2"]
                y_new[sel] = yy
                eps_cr[sel] = eps_cr_n[sel] + out["deps"]
                dgam[sel] = out["f"]["dg"]
                its[sel] = it
                diss[sel] = np.einsum("nij,nij->n", out["sig"], out["deps"]) / dt
                tangent[sel], dsdT[sel] = self._tangent(
                    inputs.strain[sel],
                    temp[sel],
                    eps_cr_n[sel],
                    (x, yy),
                    (b1n[sel], b2n[sel], yn[sel]),
                    dt,
                )
            # points without flow keep the pressure-solution part (linear, no hardening)
            rest = np.flatnonzero(~active)
            if rest.size:
                cr = {k: v[rest] for k, v in ctx.items()}
                s = cr["s_tr"] / cr["c"][:, None, None]
                sigma[rest] = s + cr["p_tr"][:, None, None] * I2
                deps = 1.5 * (cr["a"] * dt)[:, None, None] * s
                eps_cr[rest] = eps_cr_n[rest] + deps
                diss[rest] = np.einsum("nij,nij->n", sigma[rest], deps) / dt
                tangent[rest], dsdT[rest] = self._tangent_ps(
                    inputs.strain[rest], temp[rest], eps_cr_n[rest], dt
                )
        return ConstitutiveResult(
            stress=sigma,
            state={"eps_cr": eps_cr, "gamma": gamma_n + dgam, "y": y_new, "b1": b1, "b2": b2},
            tangent=tangent,
            dstress_dtemperature=dsdT,
            dissipation=diss,
            dgamma=dgam,
            recovery_increment=np.zeros(n),
            local_iterations=its,
            **zero_result_fields(n),
        )

    # ------------------------------------------------------------------ tangents
    def _directions(self, n: int) -> list[tuple[int, int, FloatArray]]:
        out = []
        for k in range(3):
            for m in range(k, 3):
                d = np.zeros((3, 3))
                d[k, m] += 0.5
                d[m, k] += 0.5
                out.append((k, m, np.broadcast_to(d, (n, 3, 3))))
        return out

    def _tangent(
        self,
        strain: FloatArray,
        temp: FloatArray,
        eps_cr_n: FloatArray,
        sol: tuple[FloatArray, FloatArray],
        hist: tuple[FloatArray, FloatArray, FloatArray],
        dt: float,
    ) -> tuple[FloatArray, FloatArray]:
        """dσ/dε and dσ/dT by complex steps through the converged local system."""
        x, y = sol
        b1n, b2n, yn = hist
        n = x.size
        ctx_r = self._ctx(self._eps_e(strain, temp, eps_cr_n), temp, dt)
        jac = self._jacobian(x, y, ctx_r, b1n, b2n, yn, dt)
        jinv = np.linalg.inv(jac)

        def sens(strain_c: Any, temp_c: Any) -> Any:
            ctx = self._ctx(self._eps_e(strain_c, temp_c, eps_cr_n), temp_c, dt)
            # one Newton step with the converged Jacobian gives the first-order sensitivity
            r1, r2 = self._residual(x + 0j, y + 0j, ctx, b1n, b2n, yn, dt)
            st = np.einsum("nab,nb->na", jinv, np.stack([r1, r2], axis=1))
            xc, yc = x - st[:, 0], y - st[:, 1]
            return self._stress(xc, yc, ctx, b1n, b2n, dt)["sig"]

        tan = np.zeros((n, 3, 3, 3, 3))
        for k, m, d in self._directions(n):
            sc = sens(strain + 1j * H_CS * d, temp + 0j)
            col = np.imag(sc) / H_CS
            tan[:, :, :, k, m] = col
            tan[:, :, :, m, k] = col
        ht = H_CS * np.maximum(np.abs(temp), 1.0)
        dsdT = np.imag(sens(strain + 0j, temp + 1j * ht)) / ht[:, None, None]
        return tan, dsdT

    def _tangent_ps(
        self, strain: FloatArray, temp: FloatArray, eps_cr_n: FloatArray, dt: float
    ) -> tuple[FloatArray, FloatArray]:
        n = temp.size

        def sig(strain_c: Any, temp_c: Any) -> Any:
            ctx = self._ctx(self._eps_e(strain_c, temp_c, eps_cr_n), temp_c, dt)
            s = ctx["s_tr"] / ctx["c"][:, None, None]
            return s + ctx["p_tr"][:, None, None] * I2

        tan = np.zeros((n, 3, 3, 3, 3))
        for k, m, d in self._directions(n):
            col = np.imag(sig(strain + 1j * H_CS * d, temp + 0j)) / H_CS
            tan[:, :, :, k, m] = col
            tan[:, :, :, m, k] = col
        ht = H_CS * np.maximum(np.abs(temp), 1.0)
        dsdT = np.imag(sig(strain + 0j, temp + 1j * ht)) / ht[:, None, None]
        return tan, dsdT

    def _eps_e(self, strain: Any, temp: Any, eps_cr_n: Any) -> Any:
        e = self.elastic
        th = (e.thermal_expansion / 3.0 * (temp - e.t_ref))[:, None, None] * I2
        return strain - eps_cr_n - th


__all__ = ["B_STATE", "ReedlunnSalt", "ReedlunnSaltParameters"]
