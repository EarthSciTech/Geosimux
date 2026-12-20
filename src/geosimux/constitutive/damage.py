"""Isotropic damage with crack-band regularisation, attachable to every level.

Strain equivalence (Lemaitre): the base level computes the effective stress σ̃ and its internal
states from the strains alone; the model returns σ′ = (1 − D) σ̃ with

    D = 1 − (1 − D_t)(1 − D_v),  0 ≤ D ≤ D_max,

* D_t: tensile driver, Mazars equivalent elastic strain ε_eq = √Σ⟨ε^e_i⟩², history κ_t,
  exponential softening with the crack band κ_f = κ₀/2 + G_f/(h f_t), κ₀ = f_t/E;
* D_v: dilatant driver, ζ = Σ⟨Δε_v^in⟩ (plastic dilation, dilatant creep),
  D_v = D_v,max (1 − exp(−⟨ζ − ζ₀⟩/ζ_D)), ζ_D = ζ_D,ref h_ref/h.

Element-wise damage (post hoc after F-D1): the drivers are averaged over the points
of each cell, so D is one value per cell, as the crack band assumes; the tangent uses the
derivative of the cell driver as if the strain were uniform in the cell (exact then).
h is the projection of the cell onto the largest principal direction of the cell-mean elastic
strain at damage initiation, frozen in the state ``h_c``; at a material point (no cell)
h = h_ref or 1 m. The update is fully implicit and needs no iteration (the base update does not
depend on D).
Tangent: dσ′/dε = (1 − D) C̃ − σ̃ ⊗ dD/dε. Dissipation: Y ΔD/Δt + (1 − D) D̃_base with
Y = ½ σ̃:ℂ⁻¹:σ̃. Permeability factor exp(b_k D) (applied lagged by the FEM).

Gradient-enhanced mode (Peerlings et al. 1996): with ``regularisation =
"gradient"`` the tensile history is driven by the nonlocal equivalent strain ē of the FEM field
"G" (ē − ℓ²∇²ē = ε_eq), the law uses the softening strain κ_s instead of the crack band, and the
update is pointwise. The result then carries ε_eq and its sensitivities (the source of the ē
equation) and dσ′/dē = −σ̃ ∂D/∂ē. Without ē (material point) ē = ε_eq (uniform-state limit).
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
from geosimux.core.tensors import I2, FloatArray, dev, outer, trace

DAMAGE_STATE = (
    StateVariable("kappa_t", (), "-", "tensile damage history κ_t"),
    StateVariable("zeta_d", (), "-", "accumulated inelastic dilation ζ"),
    StateVariable("D", (), "-", "damage D"),
    StateVariable("h_c", (), "m", "crack-band width frozen at initiation (0: not initiated)"),
    StateVariable("kappa_v", (), "-", "dilatant history max ζ̂ of the gradient mode"),
)


@dataclass(frozen=True)
class DamageParameters:
    """Damage drivers and limits; a driver is off when its parameters are None."""

    f_t: float | None = None
    g_f: float | None = None
    zeta0: float | None = None
    zeta_d: float = 1e-3
    d_v_max: float = 0.99
    h_ref: float | None = None
    d_max: float = 0.99
    b_k: float = 0.0
    band: str = "projected"
    """``"projected"`` (cell size along the strain direction) or ``"reference"`` (h = h_ref
    everywhere: no regularisation, used as the negative control of F-D1)."""
    eta_d: float = 0.0
    """Viscous (Duvaut–Lions) regularisation time [s]; 0 = rate-independent damage."""
    regularisation: str = "crack_band"
    """``"crack_band"`` or ``"gradient"`` (implicit gradient)."""
    length: float | None = None
    """Nonlocal length ℓ [m] of the gradient mode."""
    kappa_s: float | None = None
    """Softening strain κ_s [-] of the gradient mode: D_t = 1 − κ₀/κ exp(−(κ − κ₀)/κ_s)."""
    over_nonlocal: float = 2.0
    """m of the over-nonlocal dilatant driver ζ̂ = m ζ̄ + (1 − m) ζ (m ≥ 1)."""

    def __post_init__(self) -> None:
        if self.eta_d < 0.0:
            raise ValueError("eta_d must be non-negative")
        if self.band not in ("projected", "reference"):
            raise ValueError("band must be 'projected' or 'reference'")
        if self.regularisation not in ("crack_band", "gradient"):
            raise ValueError("regularisation must be 'crack_band' or 'gradient'")
        if not self.over_nonlocal >= 1.0:
            raise ValueError("over_nonlocal (m) must be >= 1")
        if self.regularisation == "gradient":
            if self.f_t is not None:
                if not self.f_t > 0.0:
                    raise ValueError("gradient damage needs f_t > 0")
                if self.g_f is not None:
                    raise ValueError("gradient damage takes kappa_s, not G_f")
                if self.kappa_s is None or not self.kappa_s > 0.0:
                    raise ValueError("gradient damage needs kappa_s > 0")
            if self.length is None or not self.length > 0.0:
                raise ValueError("gradient damage needs a length > 0")
        else:
            if self.kappa_s is not None or self.length is not None:
                raise ValueError("kappa_s and length belong to regularisation 'gradient'")
            if (self.f_t is None) != (self.g_f is None):
                raise ValueError("tensile damage needs both f_t and G_f")
            if self.f_t is not None and not (
                self.f_t > 0.0 and self.g_f is not None and self.g_f > 0
            ):
                raise ValueError("f_t and G_f must be positive")
        if self.zeta0 is not None and (self.zeta0 < 0.0 or not self.zeta_d > 0.0):
            raise ValueError("dilatant damage needs zeta0 >= 0 and zeta_D > 0")
        if not (0.0 < self.d_max < 1.0 and 0.0 < self.d_v_max <= 1.0):
            raise ValueError("D_max must lie in (0, 1) and D_v,max in (0, 1]")
        if self.h_ref is not None and not self.h_ref > 0.0:
            raise ValueError("h_ref must be positive")
        if self.f_t is None and self.zeta0 is None:
            raise ValueError("damage needs at least one driver (tensile or dilatant)")

    @property
    def tensile(self) -> bool:
        return self.f_t is not None

    @property
    def dilatant(self) -> bool:
        return self.zeta0 is not None

    @property
    def gradient(self) -> bool:
        return self.regularisation == "gradient"


def compliance(a: FloatArray, bulk: float, shear: float) -> FloatArray:
    """ℂ⁻¹:a for isotropic elasticity (bulk and shear moduli)."""
    return np.asarray(dev(a) / (2.0 * shear) + (trace(a) / (9.0 * bulk))[:, None, None] * I2)


def mazars(eps_e: FloatArray, bulk: float, shear: float) -> tuple[FloatArray, FloatArray]:
    """Mazars equivalent strain ε_eq = √Σ⟨ε_i⟩² of ``eps_e`` and ∂ε_eq/∂σ̃ (σ̃ = ℂ:ε^e).

    ∂ε_eq/∂σ̃ = ℂ⁻¹:Σ_i (⟨ε_i⟩/ε_eq) n_i⊗n_i (zero where ε_eq = 0).
    """
    w, vecs = np.linalg.eigh(eps_e)
    pos = np.maximum(w, 0.0)
    eq = np.sqrt(np.sum(pos**2, axis=1))
    safe = np.where(eq > 0.0, eq, 1.0)
    vt = np.swapaxes(vecs, 1, 2)  # rows: eigenvectors
    g = np.einsum("na,nai,naj->nij", pos / safe[:, None], vt, vt)
    return eq, compliance(g, bulk, shear)


def equivalent_strain_sensitivities(
    stress: FloatArray,
    tangent: FloatArray,
    dstress_dtemperature: FloatArray,
    dstress_dpressure: FloatArray,
    bulk: float,
    shear: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """ε_eq of ε^e = ℂ⁻¹:σ and dε_eq/dε, dε_eq/dT, dε_eq/dp by the chain rule.

    Used for the ē source in regions without gradient damage (and by the gradient mode).
    """
    eq, g = mazars(compliance(stress, bulk, shear), bulk, shear)
    return (
        eq,
        np.einsum("nij,nijkl->nkl", g, tangent),
        np.einsum("nij,nij->n", g, dstress_dtemperature),
        np.einsum("nij,nij->n", g, dstress_dpressure),
    )


def _projected_size(jac: FloatArray, m: FloatArray, kind: str) -> FloatArray:
    """Width of each cell along the unit direction m."""
    proj = np.einsum("nij,ni->nj", jac, m)  # m · J_j for each reference axis j
    if kind in ("hexahedron", "quadrilateral"):
        return np.asarray(np.sum(np.abs(proj), axis=1))
    vals = np.concatenate([np.zeros((proj.shape[0], 1)), proj], axis=1)
    return np.asarray(np.max(vals, axis=1) - np.min(vals, axis=1))


class IsotropicDamage(ConstitutiveModel):
    """Scalar isotropic damage wrapping a base level."""

    level = "damage"
    needs_cell_geometry = True
    provides_permeability_factor = True

    def __init__(self, base: ConstitutiveModel, params: DamageParameters) -> None:
        self.base = base
        self.params = params
        elastic = getattr(base, "elastic", None)
        if elastic is None:
            raise ValueError("damage needs a base level with isotropic elasticity")
        self.elastic = elastic
        k, g = elastic.bulk_modulus, elastic.shear_modulus
        self.young = 9.0 * k * g / (3.0 * k + g)
        if params.tensile:
            assert params.f_t is not None
            self.kappa0 = params.f_t / self.young
            self.h_max = (
                2.0 * self.young * params.g_f / params.f_t**2
                if params.g_f is not None
                else math.inf
            )
        else:
            self.kappa0 = math.inf
            self.h_max = math.inf
        clash = set(base.state_spec.names) & {v.name for v in DAMAGE_STATE}
        if clash:
            raise ValueError(f"state names {clash} clash with the base level")

    @property
    def base_level(self) -> str:
        return self.base.level

    def nonlocal_lengths(self) -> dict[str, float]:
        """Base channels plus ``eq`` (tensile) and ``zeta`` (dilatant) in gradient mode."""
        out = dict(self.base.nonlocal_lengths())
        p = self.params
        if p.gradient:
            assert p.length is not None
            if p.tensile:
                out["eq"] = p.length
            if p.dilatant:
                out["zeta"] = p.length
        return out

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec(self.base.state_spec.variables + DAMAGE_STATE)

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """Frozen state: D = 0, so the base level's reference."""
        return self.base.reference_creep_rate(stress, temperature)

    # ------------------------------------------------------------------ laws
    def _tensile(self, kappa: FloatArray, h: FloatArray) -> tuple[FloatArray, FloatArray]:
        p = self.params
        if not p.tensile:
            return np.zeros_like(kappa), np.zeros_like(kappa)
        k0 = self.kappa0
        if p.gradient:
            assert p.kappa_s is not None
            s: FloatArray | float = p.kappa_s  # material softening strain
        else:
            assert p.f_t is not None and p.g_f is not None
            s = p.g_f / (h * p.f_t) - 0.5 * k0  # κ_f − κ₀ (> 0 for h < h_max)
        on = kappa > k0
        safe_k = np.where(on, kappa, k0)
        e = np.exp(-(safe_k - k0) / s)
        d = np.where(on, 1.0 - k0 / safe_k * e, 0.0)
        dd = np.where(on, k0 / safe_k * e * (1.0 / safe_k + 1.0 / s), 0.0)
        return d, dd

    def _dilatant(self, zeta: FloatArray, h: FloatArray) -> tuple[FloatArray, FloatArray]:
        p = self.params
        if not p.dilatant:
            return np.zeros_like(zeta), np.zeros_like(zeta)
        assert p.zeta0 is not None
        if p.gradient:
            scale: FloatArray | float = p.zeta_d  # material scale, no crack band
        else:
            scale = p.zeta_d * (p.h_ref / h if p.h_ref is not None else 1.0)
        on = zeta > p.zeta0
        e = np.exp(-np.maximum(zeta - p.zeta0, 0.0) / scale)
        return np.where(on, p.d_v_max * (1.0 - e), 0.0), np.where(on, p.d_v_max / scale * e, 0.0)

    def _compliance(self, a: FloatArray) -> FloatArray:
        """ℂ⁻¹:a for the isotropic elasticity of the base level."""
        return compliance(a, self.elastic.bulk_modulus, self.elastic.shear_modulus)

    # ------------------------------------------------------------------ update
    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        p = self.params
        names = self.base.state_spec.names
        r = self.base.update(inputs, {k: state_n[k] for k in names})
        n = inputs.n_points
        nl = dict(inputs.nonlocal_values or {})
        sig_t = r.stress
        eps_e = self._compliance(sig_t)
        npc = max(int(inputs.points_per_cell), 1)
        if n % npc:
            npc = 1
        base_ch = set(r.dstress_dnonlocal) | set(r.dinelastic_volumetric_dnonlocal)
        zeros_n = np.zeros(n)

        def cell_mean(a: FloatArray) -> FloatArray:
            """Mean over the points of each cell, repeated to every point (element-wise D)."""
            if npc == 1:
                return a
            shp = a.shape[1:]
            m = a.reshape((n // npc, npc, *shp)).mean(axis=1)
            return np.repeat(m, npc, axis=0)

        def mazars_chain(
            eps: FloatArray,
        ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, dict[str, FloatArray]]:
            eq_, g = mazars(eps, k_el, g_el)
            dnl_ = {
                c: np.einsum("nij,nij->n", g, r.dstress_dnonlocal[c]) for c in r.dstress_dnonlocal
            }
            return (
                eq_,
                np.einsum("nij,nijkl->nkl", g, r.tangent),
                np.einsum("nij,nij->n", g, r.dstress_dtemperature),
                np.einsum("nij,nij->n", g, r.dstress_dpressure),
                dnl_,
            )

        k_el, g_el = self.elastic.bulk_modulus, self.elastic.shear_modulus
        eps_c = cell_mean(eps_e)
        w, vecs = np.linalg.eigh(eps_c)
        sources = dict(r.nonlocal_sources)

        # ---- tensile driver: value and d/d(ε, T, p, s̄)
        if p.gradient:
            eq_loc, deq_de_l, deq_dT_l, deq_dp_l, deq_dnl_l = mazars_chain(eps_e)
            if p.tensile:
                sources["eq"] = NonlocalSource(eq_loc, deq_de_l, deq_dT_l, deq_dp_l, deq_dnl_l)
            if "eq" in nl:  # ē from the FEM field: D_t depends on ē only
                eq = np.asarray(nl["eq"], dtype=float).copy()
                t_de, t_dT, t_dp = np.zeros((n, 3, 3)), zeros_n, zeros_n
                t_dnl: dict[str, FloatArray] = {"eq": np.ones(n)}
            else:  # local limit: ē ≡ ε_eq(ε)
                eq, t_de, t_dT, t_dp, t_dnl = eq_loc.copy(), deq_de_l, deq_dT_l, deq_dp_l, deq_dnl_l
        else:
            eq, t_de, t_dT, t_dp, t_dnl = mazars_chain(eps_c)  # element-wise

        kappa_n, zeta_n = state_n["kappa_t"], state_n["zeta_d"]
        d_n, h_n, kv_n = state_n["D"], state_n["h_c"], state_n["kappa_v"]
        kappa = np.maximum(kappa_n, eq)
        load_t = (eq > kappa_n) & (eq > self.kappa0) if p.tensile else np.zeros(n, dtype=bool)

        # ---- dilatant driver
        kappa_v = kv_n.copy()
        if p.gradient:
            dvin = r.inelastic_volumetric_increment
            grow = dvin > 0.0
            zeta = zeta_n + np.maximum(dvin, 0.0)
            z_de = np.where(grow[:, None, None], r.dinelastic_volumetric_dstrain, 0.0)
            z_dT = np.where(grow, r.dinelastic_volumetric_dtemperature, 0.0)
            z_dp = np.where(grow, r.dinelastic_volumetric_dpressure, 0.0)
            z_dnl = {
                c: np.where(grow, v, 0.0) for c, v in r.dinelastic_volumetric_dnonlocal.items()
            }
            if p.dilatant:
                sources["zeta"] = NonlocalSource(zeta, z_de, z_dT, z_dp, z_dnl)
            mo = p.over_nonlocal
            if "zeta" in nl:  # over-nonlocal driver ζ̂ = m ζ̄ + (1 − m) ζ
                zhat = mo * np.asarray(nl["zeta"], dtype=float) + (1.0 - mo) * zeta
                v_de, v_dT, v_dp = (1.0 - mo) * z_de, (1.0 - mo) * z_dT, (1.0 - mo) * z_dp
                v_dnl = {c: (1.0 - mo) * v for c, v in z_dnl.items()}
                v_dnl["zeta"] = np.full(n, mo)
            else:
                zhat, v_de, v_dT, v_dp, v_dnl = zeta, z_de, z_dT, z_dp, z_dnl
            if p.dilatant:
                kappa_v = np.maximum(kv_n, zhat)
                load_v = (zhat > kv_n) & (kappa_v > p.zeta0)  # type: ignore[operator]
            else:
                load_v = np.zeros(n, dtype=bool)
            v_driver = kappa_v
        else:
            dvin = cell_mean(r.inelastic_volumetric_increment)
            zeta = zeta_n + np.maximum(dvin, 0.0)
            load_v = (
                (dvin > 0.0) & (zeta > p.zeta0)  # type: ignore[operator]
                if p.dilatant
                else np.zeros(n, dtype=bool)
            )
            v_de = r.dinelastic_volumetric_dstrain
            v_dT = r.dinelastic_volumetric_dtemperature
            v_dp = r.dinelastic_volumetric_dpressure
            v_dnl = dict(r.dinelastic_volumetric_dnonlocal)
            v_driver = zeta

        # ---- band width: frozen at initiation (crack-band mode; recorded in gradient mode)
        start = (h_n <= 0.0) & (load_t | load_v)
        h = h_n.copy()
        violations = 0
        if np.any(start):
            mdir = vecs[np.arange(n), :, np.argmax(w, axis=1)]
            if inputs.cell_jacobian is not None and p.band == "projected" and not p.gradient:
                h_new = _projected_size(inputs.cell_jacobian[start], mdir[start], inputs.cell_kind)
            else:
                h_new = np.full(int(np.count_nonzero(start)), p.length or p.h_ref or 1.0)
            too_big = h_new >= self.h_max
            violations = int(np.count_nonzero(too_big))
            h[start] = np.where(too_big, 0.9 * self.h_max, h_new)
        h_eval = np.where(h > 0.0, h, p.h_ref or 1.0)

        d_t, dd_t = self._tensile(kappa, h_eval)
        d_v, dd_v = self._dilatant(v_driver, h_eval)
        dmg = 1.0 - (1.0 - d_t) * (1.0 - d_v)
        capped = dmg >= p.d_max
        dmg = np.where(capped, p.d_max, dmg)
        live = ~capped
        # viscous regularisation: D_{n+1} = (D_n + r D_static)/(1 + r), r = Δt/η_D
        visc = 1.0
        if p.eta_d > 0.0:
            r_v = inputs.dt / p.eta_d
            visc = r_v / (1.0 + r_v)
            dmg = (d_n + r_v * dmg) / (1.0 + r_v)
            live = live | (dmg < p.d_max)
        dmg = np.maximum(dmg, d_n)  # history: never decreases

        # ---- dD/d(ε, T, p, s̄_k)
        coef_t = np.where(load_t & live, visc * (1.0 - d_v) * dd_t, 0.0)
        coef_v = np.where(load_v & live, visc * (1.0 - d_t) * dd_v, 0.0)
        dd_de = coef_t[:, None, None] * t_de + coef_v[:, None, None] * v_de
        dd_dT = coef_t * t_dT + coef_v * v_dT
        dd_dp = coef_t * t_dp + coef_v * v_dp
        channels = base_ch | set(t_dnl) | set(v_dnl)
        dd_dnl = {
            c: coef_t * t_dnl.get(c, zeros_n) + coef_v * v_dnl.get(c, zeros_n) for c in channels
        }

        keep = (1.0 - dmg)[:, None, None]
        stress = keep * sig_t
        tangent = keep[:, :, :, None, None] * r.tangent - outer(sig_t, dd_de)
        dsdT = keep * r.dstress_dtemperature - sig_t * dd_dT[:, None, None]
        dsdp = keep * r.dstress_dpressure - sig_t * dd_dp[:, None, None]
        dsdnl = {
            c: keep * r.dstress_dnonlocal.get(c, np.zeros((n, 3, 3)))
            - sig_t * dd_dnl[c][:, None, None]
            for c in channels
        }

        y = 0.5 * np.einsum("nij,nij->n", sig_t, eps_e)
        dt = inputs.dt
        dissipation = (1.0 - dmg) * r.dissipation + (
            y * (dmg - d_n) / dt if dt > 0.0 else np.zeros(n)
        )
        state = dict(r.state)
        state.update({"kappa_t": kappa, "zeta_d": zeta, "D": dmg, "h_c": h, "kappa_v": kappa_v})
        return ConstitutiveResult(
            stress=stress,
            state=state,
            tangent=tangent,
            dstress_dtemperature=dsdT,
            dstress_dpressure=dsdp,
            inelastic_volumetric_increment=r.inelastic_volumetric_increment,
            dinelastic_volumetric_dstrain=r.dinelastic_volumetric_dstrain,
            dinelastic_volumetric_dtemperature=r.dinelastic_volumetric_dtemperature,
            dinelastic_volumetric_dpressure=r.dinelastic_volumetric_dpressure,
            dissipation=dissipation,
            dgamma=r.dgamma,
            recovery_increment=r.recovery_increment,
            local_iterations=r.local_iterations,
            admissibility_violations=r.admissibility_violations + violations,
            permeability_factor=np.exp(p.b_k * dmg),
            nonlocal_sources=sources,
            dstress_dnonlocal=dsdnl,
            dinelastic_volumetric_dnonlocal=dict(r.dinelastic_volumetric_dnonlocal),
        )
