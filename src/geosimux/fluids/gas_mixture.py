"""Peng–Robinson gas mixtures of real components without flash.

The gas phase of application A is a mixture of real components (CH₄ … n-C₆H₁₄, N₂, CO₂). Flow
carries two groups, the resident (or associated) gas R and the injectant I, each a fixed mole
composition over the components; the injectant mass fraction w of the gas fixes the component
mole fractions (:meth:`BinaryGas.mole_fractions`). The equation of state works on the real
components:

* Peng & Robinson (1976), with van der Waals mixing and binary parameters kᵢⱼ;
* Péneloux-type volume translation v = v_PR − Σ xᵢcᵢ (fugacities shifted consistently by
  exp(−cᵢp/RT), enthalpy by −pΣxᵢcᵢ);
* enthalpy = ideal-gas part (polynomial c*_p) + PR departure;
* Lohrenz–Bray–Clark (1964) viscosity with Stiel–Thodos dilute values and Herning–Zipperer
  mixing;
* Michelsen (1982) tangent-plane stability test (offline one-phase check).

Every function of the state is written with complex-safe operations, so derivatives come from
the complex step (:meth:`BinaryGas.evaluate`). The gas root is found in real arithmetic and
refined by Newton steps in complex arithmetic, which carries the implicit derivative of the
cubic root exactly.

Component constants are **not** typed here: they come from the data file written by
``tools/make_shale_fluid_data.py`` (CoolProp, in the Docker image), see
:func:`load_component_data`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from geosimux.core.errors import GeosimuxError
from geosimux.fluids.constants import GAS_CONSTANT

FloatArray = NDArray[np.float64]

SQRT2 = np.sqrt(2.0)
OMEGA_A = 0.45724
"""PR constant Ω_a (Peng & Robinson 1976)."""
OMEGA_B = 0.07780
"""PR constant Ω_b (Peng & Robinson 1976)."""
T_REF = 298.15
"""Reference temperature of the ideal-gas enthalpy [K] (h* = 0 at T_REF)."""
PA_PER_ATM = 101325.0
"""Pascal per standard atmosphere (exact)."""
LBC_COEFFICIENTS = (0.1023, 0.023364, 0.058533, -0.040758, 0.0093324)
"""Lohrenz–Bray–Clark (1964) polynomial in the reduced density."""

PHASE = "stable"
"""Root used for the single-phase gas: lowest Gibbs energy (after M-2c run 1)."""

DATA_FILE = Path(__file__).resolve().parent / "data" / "shale_components.json"


class GasMixtureError(GeosimuxError, ValueError):
    """Invalid gas-mixture input (unknown component, compositions not normalised, …)."""


@dataclass(frozen=True)
class ComponentData:
    """Constants of the real components (SI)."""

    names: tuple[str, ...]
    tc: FloatArray
    """Critical temperature [K]."""
    pc: FloatArray
    """Critical pressure [Pa]."""
    omega: FloatArray
    """Acentric factor [-]."""
    molar_mass: FloatArray
    """Molar mass [kg/mol]."""
    vc: FloatArray
    """Critical molar volume [m³/mol]."""
    cp_coeffs: FloatArray
    """Ideal-gas c*_p = a₀ + a₁T + a₂T² + a₃T³ [J/(mol K)], shape (n, 4)."""
    shift: FloatArray
    """Volume translation cᵢ [m³/mol]."""
    kij: FloatArray
    """Binary interaction parameters, symmetric, zero diagonal, shape (n, n)."""
    provenance: dict[str, Any] = field(default_factory=dict)

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError as exc:
            raise GasMixtureError(f"unknown component {name!r}; known: {self.names}") from exc

    def composition(self, mole_fractions: dict[str, float]) -> FloatArray:
        """Full mole-fraction vector from a {component: fraction} mapping (normalised check)."""
        z = np.zeros(len(self.names))
        for k, v in mole_fractions.items():
            z[self.index(k)] = v
        if abs(z.sum() - 1.0) > 1e-9 or np.any(z < 0.0):
            raise GasMixtureError(f"mole fractions must be ≥ 0 and sum to 1 (sum {z.sum()})")
        return z


def load_component_data(path: Path | None = None) -> ComponentData:
    """Read the component data file (written by ``tools/make_shale_fluid_data.py``)."""
    path = DATA_FILE if path is None else path
    if not path.exists():
        raise GasMixtureError(
            f"{path} not found: run tools/make_shale_fluid_data.py in the Docker image"
        )
    d = json.loads(path.read_text(encoding="utf-8"))
    comps = d["components"]
    names = tuple(comps)
    n = len(names)
    kij = np.zeros((n, n))
    for pair, value in d.get("kij", {}).items():
        a, b = pair.split("-")
        i, j = names.index(a), names.index(b)
        kij[i, j] = kij[j, i] = float(value)
    return ComponentData(
        names=names,
        tc=np.array([comps[k]["tc"] for k in names]),
        pc=np.array([comps[k]["pc"] for k in names]),
        omega=np.array([comps[k]["omega"] for k in names]),
        molar_mass=np.array([comps[k]["molar_mass"] for k in names]),
        vc=np.array([comps[k]["vc"] for k in names]),
        cp_coeffs=np.array([comps[k]["cp_coeffs"] for k in names]),
        shift=np.array([comps[k].get("shift", 0.0) for k in names]),
        kij=kij,
        provenance=d.get("provenance", {}),
    )


# ---------------------------------------------------------------------------------------------
# Peng–Robinson mixture (x has shape (n, N); p, t shape (N,); complex-safe)
# ---------------------------------------------------------------------------------------------


class PengRobinsonMixture:
    """Peng–Robinson equation of state for a mixture of the components in ``data``."""

    def __init__(self, data: ComponentData, extrapolate_kappa: bool = False) -> None:
        """``extrapolate_kappa``: apply the PR (1976) κ(ω) also above ω = 0.49, as the tuned
        pseudo-component models that were fitted with it require; the default
        refuses such components."""
        self.data = data
        r = GAS_CONSTANT
        self.ac = OMEGA_A * r**2 * data.tc**2 / data.pc
        self.bi = OMEGA_B * r * data.tc / data.pc
        w = data.omega
        if np.any(w > 0.49) and not extrapolate_kappa:
            raise GasMixtureError("PR (1976) κ(ω) used; a component has ω > 0.49")
        self.kappa = 0.37464 + 1.54226 * w - 0.26992 * w**2
        self.one_minus_k = 1.0 - data.kij

    # -- energy and co-volume parameters ------------------------------------------------------
    def _ai(self, t: Any) -> tuple[Any, Any]:
        """aᵢ(T) and daᵢ/dT, shape (n, N)."""
        tc = self.data.tc[:, None]
        sq = np.sqrt(t[None, :] / tc)
        alpha_sqrt = 1.0 + self.kappa[:, None] * (1.0 - sq)
        ai = self.ac[:, None] * alpha_sqrt**2
        dai = -self.ac[:, None] * self.kappa[:, None] * alpha_sqrt / np.sqrt(t[None, :] * tc)
        return ai, dai

    def mixture_parameters(self, t: Any, x: Any) -> tuple[Any, Any, Any, Any]:
        """(a, da/dT, b, Σⱼ xⱼ aᵢⱼ) for mole fractions x."""
        ai, dai = self._ai(t)
        sa = np.sqrt(ai)
        aij = self.one_minus_k[:, :, None] * sa[:, None, :] * sa[None, :, :]
        daij = 0.5 * aij * (dai[:, None, :] / ai[:, None, :] + dai[None, :, :] / ai[None, :, :])
        xa = np.einsum("jn,ijn->in", x, aij)
        a = np.einsum("in,in->n", x, xa)
        da = np.einsum("in,jn,ijn->n", x, x, daij)
        b = np.einsum("i,in->n", self.bi, x)
        return a, da, b, xa

    # -- cubic root -------------------------------------------------------------------------------
    @staticmethod
    def _cubic(z: Any, aa: Any, bb: Any) -> tuple[Any, Any]:
        c2 = -(1.0 - bb)
        c1 = aa - 3.0 * bb**2 - 2.0 * bb
        c0 = -(aa * bb - bb**2 - bb**3)
        f = ((z + c2) * z + c1) * z + c0
        df = (3.0 * z + 2.0 * c2) * z + c1
        return f, df

    @staticmethod
    def real_roots(aa: FloatArray, bb: FloatArray) -> FloatArray:
        """All real roots of the PR cubic in Z (shape (3, N), NaN where a root is complex)."""
        c2 = -(1.0 - bb)
        c1 = aa - 3.0 * bb**2 - 2.0 * bb
        c0 = -(aa * bb - bb**2 - bb**3)
        q = (3.0 * c1 - c2**2) / 9.0
        r = (9.0 * c2 * c1 - 27.0 * c0 - 2.0 * c2**3) / 54.0
        disc = q**3 + r**2
        roots = np.full((3, aa.size), np.nan)
        one = disc > 0.0
        if np.any(one):
            sd = np.sqrt(disc[one])
            s = np.cbrt(r[one] + sd)
            u = np.cbrt(r[one] - sd)
            roots[0, one] = s + u - c2[one] / 3.0
        three = ~one
        if np.any(three):
            qq = np.minimum(q[three], -1e-300)
            th = np.arccos(np.clip(r[three] / np.sqrt(-(qq**3)), -1.0, 1.0))
            m = 2.0 * np.sqrt(-qq)
            for k in range(3):
                roots[k, three] = m * np.cos((th + 2.0 * np.pi * k) / 3.0) - c2[three] / 3.0
        roots[roots <= bb[None, :]] = np.nan
        return roots

    def z_factor(self, p: Any, t: Any, x: Any, phase: str = "gas") -> Any:
        """Compressibility factor of the PR (untranslated) volume.

        ``phase``: ``"gas"`` (largest root), ``"liquid"`` (smallest) or ``"stable"`` (the root
        with the lowest Gibbs energy). Complex-safe: the root is refined by Newton steps in
        the arithmetic of the arguments.
        """
        a, _, b, _ = self.mixture_parameters(t, x)
        rt = GAS_CONSTANT * t
        aa = a * p / rt**2
        bb = b * p / rt
        roots = self.real_roots(np.real(aa), np.real(bb))
        if phase == "gas":
            z0 = np.nanmax(roots, axis=0)
        elif phase == "liquid":
            z0 = np.nanmin(roots, axis=0)
        elif phase == "stable":
            z0 = self._stable_root(roots, np.real(aa), np.real(bb))
        else:
            raise GasMixtureError(f"unknown phase {phase!r}")
        z = z0.astype(aa.dtype) if np.iscomplexobj(aa) else z0
        for _ in range(3):
            f, df = self._cubic(z, aa, bb)
            z = z - f / df
        return z

    @staticmethod
    def _stable_root(roots: FloatArray, aa: FloatArray, bb: FloatArray) -> FloatArray:
        zmax = np.nanmax(roots, axis=0)
        zmin = np.nanmin(roots, axis=0)

        def g(z: FloatArray) -> FloatArray:  # dimensionless residual Gibbs energy (mixture)
            return (
                z
                - 1.0
                - np.log(z - bb)
                - aa
                / (2.0 * SQRT2 * bb)
                * np.log((z + (1.0 + SQRT2) * bb) / (z + (1.0 - SQRT2) * bb))
            )

        return np.where(g(zmin) < g(zmax), zmin, zmax)

    # -- properties -------------------------------------------------------------------------------
    def molar_volume(self, p: Any, t: Any, x: Any, phase: str = "gas") -> Any:
        """Translated molar volume [m³/mol]."""
        z = self.z_factor(p, t, x, phase)
        return z * GAS_CONSTANT * t / p - np.einsum("i,in->n", self.data.shift, x)

    def ln_phi(self, p: Any, t: Any, x: Any, phase: str = "gas") -> Any:
        """ln φᵢ of the translated EOS, shape (n, N)."""
        a, _, b, xa = self.mixture_parameters(t, x)
        rt = GAS_CONSTANT * t
        aa = a * p / rt**2
        bb = b * p / rt
        z = self.z_factor(p, t, x, phase)
        lg = np.log((z + (1.0 + SQRT2) * bb) / (z + (1.0 - SQRT2) * bb))
        bi_b = self.bi[:, None] / b[None, :]
        out = (
            bi_b * (z - 1.0)
            - np.log(z - bb)[None, :]
            - (aa / (2.0 * SQRT2 * bb))[None, :] * (2.0 * xa / a[None, :] - bi_b) * lg[None, :]
        )
        return out - self.data.shift[:, None] * p[None, :] / rt[None, :]

    def ideal_enthalpy(self, t: Any) -> Any:
        """Ideal-gas molar enthalpy of each component relative to T_REF, shape (n, N)."""
        c = self.data.cp_coeffs

        def h(tt: Any) -> Any:
            return (
                c[:, 0:1] * tt
                + c[:, 1:2] * tt**2 / 2.0
                + c[:, 2:3] * tt**3 / 3.0
                + c[:, 3:4] * tt**4 / 4.0
            )

        return h(t[None, :]) - h(np.full_like(t, T_REF)[None, :])

    def departure_enthalpy(self, p: Any, t: Any, x: Any, phase: str = "gas") -> Any:
        """Molar enthalpy minus the ideal-gas enthalpy at (T, x), translated EOS [J/mol]."""
        a, da, b, _ = self.mixture_parameters(t, x)
        rt = GAS_CONSTANT * t
        bb = b * p / rt
        z = self.z_factor(p, t, x, phase)
        lg = np.log((z + (1.0 + SQRT2) * bb) / (z + (1.0 - SQRT2) * bb))
        h_pr = rt * (z - 1.0) + (t * da - a) / (2.0 * SQRT2 * b) * lg
        return h_pr - p * np.einsum("i,in->n", self.data.shift, x)

    def molar_enthalpy(self, p: Any, t: Any, x: Any, phase: str = "gas") -> Any:
        """Molar enthalpy [J/mol] (ideal part relative to T_REF plus departure)."""
        hid = np.einsum("in,in->n", x, self.ideal_enthalpy(t))
        return hid + self.departure_enthalpy(p, t, x, phase)

    def viscosity(self, p: Any, t: Any, x: Any, phase: str = "gas") -> Any:
        """Lohrenz–Bray–Clark viscosity [Pa s]."""
        d = self.data
        m_g = d.molar_mass * 1e3  # g/mol
        pc_atm = d.pc / PA_PER_ATM
        tr = t[None, :] / d.tc[:, None]
        xi_i = d.tc ** (1.0 / 6.0) / (np.sqrt(m_g) * pc_atm ** (2.0 / 3.0))
        low = 34.0e-5 * tr**0.94
        high = 17.78e-5 * (4.58 * tr - 1.67) ** 0.625
        mu_i = np.where(np.real(tr) <= 1.5, low, high) / xi_i[:, None]  # cP
        sm = np.sqrt(m_g)[:, None]
        mu0 = np.einsum("in,in->n", x, mu_i * sm) / np.einsum("in,in->n", x, sm)
        tpc = np.einsum("i,in->n", d.tc, x)
        ppc = np.einsum("i,in->n", pc_atm, x)
        mm = np.einsum("i,in->n", m_g, x)
        xi_m = tpc ** (1.0 / 6.0) / (np.sqrt(mm) * ppc ** (2.0 / 3.0))
        vc = np.einsum("i,in->n", d.vc, x)
        rho_r = vc / self.molar_volume(p, t, x, phase)
        c = LBC_COEFFICIENTS
        poly = c[0] + rho_r * (c[1] + rho_r * (c[2] + rho_r * (c[3] + rho_r * c[4])))
        mu = mu0 + (poly**4 - 1e-4) / xi_m
        return mu * 1e-3

    # -- stability --------------------------------------------------------------------------------
    def wilson_k(self, p: FloatArray, t: FloatArray) -> FloatArray:
        d = self.data
        return (d.pc[:, None] / p[None, :]) * np.exp(
            5.373 * (1.0 + d.omega[:, None]) * (1.0 - d.tc[:, None] / t[None, :])
        )

    def stability(
        self, p: float, t: float, z: FloatArray, tol: float = 1e-12, max_iter: int = 2000
    ) -> tuple[bool, float]:
        """Michelsen tangent-plane test of the feed z (shape (n,)) at (p, T).

        Returns (stable, minimum modified tangent-plane distance tm* = 1 − ΣW over the trial
        phases that did not converge to the trivial solution). ``stable`` is False when a trial
        phase has tm* < 0.
        """
        pa, ta = np.array([p]), np.array([t])
        zz = z[:, None]
        nz = z > 0.0
        di = np.full(z.shape, -np.inf)
        di[nz] = np.log(z[nz]) + self.ln_phi(pa, ta, zz, "stable")[nz, 0]
        k = self.wilson_k(pa, ta)[:, 0]
        best = np.inf
        for w0 in (z * k, z / k):
            w = np.where(nz, w0, 0.0)
            for _ in range(max_iter):
                y = w / w.sum()
                lnphi = self.ln_phi(pa, ta, y[:, None], "stable")[:, 0]
                w_new = np.where(nz, np.exp(np.where(nz, di - lnphi, 0.0)), 0.0)
                if np.max(np.abs(np.log(w_new[nz]) - np.log(w[nz]))) < tol:
                    w = w_new
                    break
                w = w_new
            y = w / w.sum()
            if np.max(np.abs(y - z)) < 1e-6:
                continue  # trivial solution
            best = min(best, 1.0 - float(w.sum()))
        return bool(best >= -1e-10), float(best)


# ---------------------------------------------------------------------------------------------
# Two-group gas (resident R + injectant I)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GasPropertyValues:
    """Value and derivatives in (p, T, w) of one property, arrays of shape (N,)."""

    value: FloatArray
    dp: FloatArray
    dt: FloatArray
    dw: FloatArray


class BinaryGas:
    """Gas of two fixed-composition groups: resident R and injectant I."""

    def __init__(
        self,
        resident: dict[str, float],
        injectant: dict[str, float],
        data: ComponentData | None = None,
        tables: Any = None,
    ) -> None:
        """``tables``: a ``fluids.gas_tables.GasPairTables`` of this pair; when given, density
        and enthalpy (and so the Joule–Thomson coefficient) come from the tables, the
        viscosity and fugacities from the Peng–Robinson model."""
        self.tables = tables
        self.data = load_component_data() if data is None else data
        self.eos = PengRobinsonMixture(self.data)
        self.z_r = self.data.composition(resident)
        self.z_i = self.data.composition(injectant)
        self.m_r = float(self.z_r @ self.data.molar_mass)
        self.m_i = float(self.z_i @ self.data.molar_mass)

    def mole_fractions(self, w: Any) -> Any:
        """Component mole fractions (n, N) for injectant mass fraction w of the gas."""
        nr = (1.0 - w) / self.m_r
        ni = w / self.m_i
        return (nr[None, :] * self.z_r[:, None] + ni[None, :] * self.z_i[:, None]) / (nr + ni)

    def molar_mass(self, w: Any) -> Any:
        """Molar mass of the gas [kg/mol]."""
        return 1.0 / ((1.0 - w) / self.m_r + w / self.m_i)

    # functions of (p, T, w), complex-safe ---------------------------------------------------------
    def _density(self, p: Any, t: Any, w: Any) -> Any:
        x = self.mole_fractions(w)
        return self.molar_mass(w) / self.eos.molar_volume(p, t, x, PHASE)

    def _enthalpy(self, p: Any, t: Any, w: Any) -> Any:
        x = self.mole_fractions(w)
        return self.eos.molar_enthalpy(p, t, x, PHASE) / self.molar_mass(w)

    def _viscosity(self, p: Any, t: Any, w: Any) -> Any:
        return self.eos.viscosity(p, t, self.mole_fractions(w), PHASE)

    def _ln_fugacity(self, p: Any, t: Any, w: Any) -> Any:
        """ln fᵢ [ln Pa] of every component, shape (n, N)."""
        x = self.mole_fractions(w)
        return np.log(x) + np.log(p)[None, :] + self.eos.ln_phi(p, t, x, PHASE)

    def group_mole_fraction(self, w: Any) -> tuple[Any, Any]:
        """(y_R, y_I): mole fractions of the two groups in the gas."""
        nr = (1.0 - w) / self.m_r
        ni = w / self.m_i
        return nr / (nr + ni), ni / (nr + ni)

    def _group_fugacity(self, p: Any, t: Any, w: Any, k: int) -> Any:
        """f_κ = y_κ p exp(Σ_i z_κ,i ln φ_i) [Pa] (exact for one-component groups)."""
        x = self.mole_fractions(w)
        lnphi = self.eos.ln_phi(p, t, x, PHASE)
        z = self.z_r if k == 0 else self.z_i
        y = self.group_mole_fraction(w)[k]
        return y * p * np.exp(np.einsum("i,in->n", z, lnphi))

    def _fug_r(self, p: Any, t: Any, w: Any) -> Any:
        return self._group_fugacity(p, t, w, 0)

    def _fug_i(self, p: Any, t: Any, w: Any) -> Any:
        return self._group_fugacity(p, t, w, 1)

    _FUNCS: ClassVar[dict[str, str]] = {
        "density": "_density",
        "enthalpy": "_enthalpy",
        "viscosity": "_viscosity",
        "fugacity_R": "_fug_r",
        "fugacity_I": "_fug_i",
    }

    def evaluate(self, name: str, p: Any, t: Any, w: Any) -> GasPropertyValues:
        """``density`` [kg/m³], ``enthalpy`` [J/kg], ``viscosity`` [Pa s] or ``fugacity_R``,
        ``fugacity_I`` [Pa] (group fugacities, Peng–Robinson) with derivatives.

        Derivatives by complex step (exact to round-off).
        """
        if self.tables is not None and name in ("density", "enthalpy"):
            out: GasPropertyValues = self.tables.evaluate(name, p, t, w)
            return out
        f = getattr(self, self._FUNCS[name])
        p = np.atleast_1d(np.asarray(p, dtype=float))
        t = np.atleast_1d(np.asarray(t, dtype=float))
        w = np.atleast_1d(np.asarray(w, dtype=float))
        p, t, w = np.broadcast_arrays(p, t, w)
        hp = 1e-20 * np.maximum(np.abs(p), 1.0)
        ht = 1e-20 * np.maximum(np.abs(t), 1.0)
        hw = 1e-20 * np.ones_like(w)
        c = complex
        fp = f(p + 1j * hp, t.astype(c), w.astype(c))
        ft = f(p.astype(c), t + 1j * ht, w.astype(c))
        fw = f(p.astype(c), t.astype(c), w + 1j * hw)
        return GasPropertyValues(np.real(fp), np.imag(fp) / hp, np.imag(ft) / ht, np.imag(fw) / hw)

    def ln_fugacity(self, p: Any, t: Any, w: Any) -> FloatArray:
        """ln fᵢ [ln Pa], shape (n, N) (values only; used by the adsorption model)."""
        p = np.atleast_1d(np.asarray(p, dtype=float))
        t = np.atleast_1d(np.asarray(t, dtype=float))
        w = np.atleast_1d(np.asarray(w, dtype=float))
        p, t, w = np.broadcast_arrays(p, t, w)
        with np.errstate(divide="ignore"):  # absent components: ln f = −∞
            out: FloatArray = np.asarray(self._ln_fugacity(p, t, w), dtype=float)
        return out

    def joule_thomson(self, p: Any, t: Any, w: Any) -> FloatArray:
        """μ_JT = (∂T/∂p)_h = −(∂h/∂p)_T/(∂h/∂T)_p [K/Pa]."""
        h = self.evaluate("enthalpy", p, t, w)
        out: FloatArray = -h.dp / h.dt
        return out

    def is_single_phase(self, p: float, t: float, w: float) -> tuple[bool, float]:
        """Stability test of the gas at (p, T, w)."""
        x = self.mole_fractions(np.array([w]))[:, 0]
        return self.eos.stability(p, t, x)
