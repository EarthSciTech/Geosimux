"""Independent references for interface benchmarks.

:class:`SawCutReference` is the semi-analytic solution of a plane-strain saw-cut triaxial sample.
A planar fault crosses the lateral faces. The sample has a lateral confining stress σ₃(t),
axial displacement control d(t) on the top platen, frictionless platens and uniform pore
pressure p(t). The stress is uniform, σ = diag(−σ₃, σ_yy, −σ₁), and the upper block translates
by the jump J. The unknowns (J_x, J_z, σ₁) solve, at every step,

    t′_law(J; committed interface state) = (σ + α_f p I)·N      (2 equations, x–z plane)
    ε_zz(σ′; committed bulk state) · L_z + J_z + d = 0            (top platen)

with the interface law evaluated by :func:`geosimux.fractures.interface.return_map_numpy` (no
UFL). The bulk is either closed-form plane-strain elasticity or a constitutive model of the
registry at one material point (mixed control: σ′_xx, σ′_zz prescribed, ε_yy = 0). Newton
iterations use central finite differences, which are exact on the affine pieces of the return
map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from geosimux.fractures.interface import InterfaceLaw, return_map_numpy


@dataclass
class ElasticPlaneStrain:
    """Plane-strain (ε_yy = 0) linear elastic bulk: ε from σ′_xx, σ′_zz."""

    E: float
    nu: float

    def strains(self, sxx: float, szz: float, dt: float) -> tuple[float, float]:
        syy = self.nu * (sxx + szz)
        exx = (sxx - self.nu * (syy + szz)) / self.E
        ezz = (szz - self.nu * (sxx + syy)) / self.E
        return exx, ezz

    def commit(self) -> None:
        return None


@dataclass
class ModelBulk:
    """A constitutive model at one point under σ′_xx, σ′_zz control with ε_yy = 0 (and no shear).

    The strains (ε_xx, ε_zz) are found by Newton with the model's consistent tangent.
    ``trial`` holds the last trial result; :meth:`commit` makes it the committed state.
    """

    model: Any
    temperature: float
    pore_pressure_for_model: float = 0.0
    committed: Any = None
    strain: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    _trial: Any = None
    _trial_strain: np.ndarray | None = None

    def __post_init__(self) -> None:
        from geosimux.constitutive.state import StateStore

        if self.committed is None:
            store = StateStore(self.model.state_spec, 1)
            self.committed = {k: np.asarray(v).copy() for k, v in store.committed_view().items()}

    def strains(self, sxx: float, szz: float, dt: float) -> tuple[float, float]:
        from geosimux.constitutive.base import ConstitutiveInputs

        e = self.strain.copy()
        for _ in range(60):
            res = self.model.update(
                ConstitutiveInputs(
                    e[None],
                    np.array([self.temperature]),
                    np.array([self.pore_pressure_for_model]),
                    dt,
                ),
                self.committed,
            )
            s = res.stress[0]
            r = np.array([s[0, 0] - sxx, s[2, 2] - szz])
            C = res.tangent[0]
            K = np.array([[C[0, 0, 0, 0], C[0, 0, 2, 2]], [C[2, 2, 0, 0], C[2, 2, 2, 2]]])
            de = np.linalg.solve(K, -r)
            e[0, 0] += de[0]
            e[2, 2] += de[1]
            if (
                np.max(np.abs(r)) <= 1e-9 * max(abs(sxx), abs(szz), 1.0)
                and np.max(np.abs(de)) < 1e-16
            ):
                break
        else:
            raise RuntimeError("material point mixed control did not converge")
        self._trial = res
        self._trial_strain = e
        return float(e[0, 0]), float(e[2, 2])

    def commit(self) -> None:
        assert self._trial is not None and self._trial_strain is not None
        self.committed = {k: np.asarray(v).copy() for k, v in self._trial.state.items()}
        self.strain = self._trial_strain.copy()


@dataclass
class SawCutReference:
    """Semi-analytic saw-cut sample (see the module docstring)."""

    law: InterfaceLaw
    bulk: Any
    height: float
    normal: np.ndarray
    """Unit fault normal in the x–z plane, (N_x, 0, N_z), pointing to the upper block."""
    alpha_bulk: float = 1.0
    sp: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gd: float = 0.0
    kappa: float = 0.0
    t0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    J: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sigma1: float = 0.0

    def _residual(
        self, v: np.ndarray, d: float, s3: float, p: float, dt: float
    ) -> tuple[np.ndarray, dict[str, Any]]:
        J = np.array([v[0], 0.0, v[1]])
        s1 = v[2]
        law = self.law
        out = return_map_numpy(
            law,
            J[None],
            self.normal[None],
            self.sp[None],
            np.array([self.gd]),
            np.array([self.kappa]),
            self.t0[None],
            dt,
        )
        sig = np.diag([-s3, 0.0, -s1])
        target = (sig + law.biot * p * np.eye(3)) @ self.normal
        if hasattr(self.bulk, "pore_pressure_for_model"):
            self.bulk.pore_pressure_for_model = p  # as the FEM bridge passes p to the model
        _, ezz = self.bulk.strains(-s3 + self.alpha_bulk * p, -s1 + self.alpha_bulk * p, dt)
        r = np.array(
            [
                out["t_eff"][0, 0] - target[0],
                out["t_eff"][0, 2] - target[2],
                law.kn * (ezz * self.height + J[2] + d),
            ]
        )
        return r, out

    def step(self, d: float, s3: float, p: float, dt: float) -> dict[str, Any]:
        """Solve one step from the committed state and commit it."""
        v = np.array([self.J[0], self.J[2], self.sigma1 if self.sigma1 else s3])
        scale = max(abs(s3), abs(self.sigma1), 1e5)
        out: dict[str, Any] = {}
        dv = np.full(3, np.inf)
        for _ in range(100):
            r, out = self._residual(v, d, s3, p, dt)
            # converged: residual at 1e-11 of the stress scale, or a round-off-sized update
            small_update = (
                np.all(np.abs(dv[:2]) <= 1e-14 * max(np.max(np.abs(v[:2])), 1e-12))
                and abs(dv[2]) <= 1e-12 * scale
            )
            if np.max(np.abs(r)) <= 1e-11 * scale or (
                small_update and np.max(np.abs(r)) <= 1e-8 * scale
            ):
                break
            jac = np.zeros((3, 3))
            hs = np.array([1e-10, 1e-10, 1e-3])
            for j in range(3):
                e = np.zeros(3)
                e[j] = hs[j]
                rp, _ = self._residual(v + e, d, s3, p, dt)
                rm, _ = self._residual(v - e, d, s3, p, dt)
                jac[:, j] = (rp - rm) / (2.0 * hs[j])
            dv = -np.linalg.solve(jac, r)
            # backtracking on |r| (all three residuals are in Pa): an undamped step can land in
            # the open-contact region, where the interface rows of the Jacobian vanish
            r_norm = float(np.linalg.norm(r))
            alpha = 1.0
            for _ in range(40):
                r_try, _ = self._residual(v + alpha * dv, d, s3, p, dt)
                if float(np.linalg.norm(r_try)) <= (1.0 - 1e-4 * alpha) * r_norm:
                    break
                alpha *= 0.5
            dv = alpha * dv
            v = v + dv
        else:
            raise RuntimeError(
                f"saw-cut reference did not converge (|r| = {np.max(np.abs(r)):.3e})"
            )
        self.bulk.commit()
        self.J = np.array([v[0], 0.0, v[1]])
        self.sigma1 = float(v[2])
        self.sp = out["sp"][0].copy()
        self.gd = float(out["gd"][0])
        self.kappa = float(out["kappa"][0])
        return {
            "sigma1": self.sigma1,
            "J": self.J.copy(),
            "mode": int(out["mode"][0]),
            "sigma_n": float(out["sigma_n"][0]),
            "tau": out["tau"][0].copy(),
            "gd": self.gd,
            "kappa": self.kappa,
            "dlam": float(out["dlam"][0]),
            "f_rel": float(out["f_trial"][0] / out["yield_scale"][0]),
            "residual": float(np.max(np.abs(r))),
        }


def fault_normal_xz(slope: float) -> np.ndarray:
    """Unit normal (pointing up) of the plane z = z_f + slope·(x − x_c)."""
    n = np.array([-slope, 0.0, 1.0])
    return n / math.sqrt(1.0 + slope**2)


def sliding_crack_slip(
    x: np.ndarray, half_length: float, driving_stress: float, E: float, nu: float
) -> np.ndarray:
    """Plane-strain slip of a straight frictional crack |x| < a sliding everywhere under the
    uniform driving stress Δτ = τ − μσ_n: 4(1−ν²)Δτ/E·√(a² − x²) = 2(1−ν)Δτ/G·√(a² − x²)
    (the shear analogue of the Sneddon opening; Pollard & Segall 1987)."""
    return sneddon_opening(x, half_length, driving_stress, E, nu)


def sneddon_opening(
    x: np.ndarray, half_length: float, net_pressure: float, E: float, nu: float
) -> np.ndarray:
    """Plane-strain opening of a pressurised crack |x| < a: 4(1−ν²)Δp/E·√(a² − x²)."""
    a = half_length
    return (
        4.0
        * (1.0 - nu**2)
        * net_pressure
        / E
        * np.sqrt(np.clip(a**2 - np.asarray(x) ** 2, 0.0, None))
    )
