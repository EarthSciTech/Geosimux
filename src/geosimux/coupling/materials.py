"""Material regions and their coefficient fields.

A :class:`Region` is a set of (local) cells with one material: a constitutive model for the
integration points and the poro-thermal properties of :class:`RockProperties`. The coupled
solver turns the regions into piecewise-constant (DG0) coefficient fields, so layered and blocky
heterogeneity enter the forms at no extra cost. Permeability and thermal conductivity may be
anisotropic: principal values times a rotation given by z–x–z Euler angles.

Derived quantities follow spec 01: α = 1 − K_d/K_s (A.3), 1/M = φ0/K_f + (α − φ0)/K_s (A.7),
β_d = φ0 β_f + (α − φ0) β_s (A.7), (ρc)_eff and λ_eff from (A.11).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from geosimux.constitutive.base import ConstitutiveModel
from geosimux.constitutive.parameters import DEFAULT_REFERENCE_TEMPERATURE

PermeabilityLaw = Literal["constant", "power", "kozeny_carman", "exponential"]


def rotation_matrix(angles_deg: Sequence[float]) -> np.ndarray:
    """Rotation R = R_z(φ₁) R_x(φ₂) R_z(φ₃) for z–x–z Euler angles in degrees."""
    a, b, c = (math.radians(float(v)) for v in angles_deg)

    def rz(t: float) -> np.ndarray:
        return np.array(
            [[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0, 0, 1]]
        )

    def rx(t: float) -> np.ndarray:
        return np.array(
            [[1, 0, 0], [0.0, math.cos(t), -math.sin(t)], [0.0, math.sin(t), math.cos(t)]]
        )

    return rz(a) @ rx(b) @ rz(c)


def principal_tensor(principal: Sequence[float], angles_deg: Sequence[float]) -> np.ndarray:
    """Symmetric tensor R diag(principal) Rᵀ (3 × 3)."""
    r = rotation_matrix(angles_deg)
    return r @ np.diag(np.asarray(principal, dtype=float)) @ r.T


@dataclass(frozen=True)
class RockProperties:
    """Poro-thermo-mechanical properties of one material (SI units).

    Mechanical parameters of the constitutive model (K_d, G, β_s, creep) live in the model; the
    values repeated here (``bulk_modulus``, ``shear_modulus``, ``beta_s``) are those the field
    equations need (compliance for the initial strain, C13, porosity).
    """

    bulk_modulus: float
    shear_modulus: float
    rho_s: float = 2600.0
    compliance_tensor: np.ndarray | None = None
    thermal_strain_tensor: np.ndarray | None = None
    """Linear thermal-expansion tensor A of the skeleton; β_s/3 I when None. Used
    for the initial thermal strain; the storage term keeps the grain β_s."""
    """Anisotropic compliance 𝕊 (3, 3, 3, 3), e.g. transverse isotropy.

    None: isotropic, from ``bulk_modulus`` and ``shear_modulus``."""
    alpha: float = 0.0
    alpha_in: float = 1.0
    phi0: float = 0.1
    K_s: float = math.inf
    beta_s: float = 0.0
    c_s: float = 900.0
    lambda_s: float = 2.0
    lambda_ratios: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lambda_angles_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    k0: float = 0.0
    k_ratios: tuple[float, float, float] = (1.0, 1.0, 1.0)
    k_angles_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    permeability_law: PermeabilityLaw = "constant"
    m_k: float = 0.0
    c_k: float = 0.0
    K_f: float = 2.2e9
    rho_f0: float = 1000.0
    mu_f0: float = 1e-3
    beta_f: float = 0.0
    c_f: float = 4180.0
    lambda_f: float = 0.6
    b_mu: float = 0.0
    t_ref: float = DEFAULT_REFERENCE_TEMPERATURE
    biot_modulus_override: float | None = None

    @property
    def storage(self) -> float:
        """1/M = φ0/K_f + (α − φ0)/K_s (or 1/M given)."""
        if self.biot_modulus_override is not None:
            return 1.0 / self.biot_modulus_override
        grain = 0.0 if math.isinf(self.K_s) else (self.alpha - self.phi0) / self.K_s
        return self.phi0 / self.K_f + grain

    @property
    def biot_modulus(self) -> float:
        return 1.0 / self.storage

    @property
    def beta_d(self) -> float:
        """Thermal pressurisation coefficient β_d = φ0 β_f + (α − φ0) β_s."""
        return self.phi0 * self.beta_f + (self.alpha - self.phi0) * self.beta_s

    @property
    def porosity_pressure_coefficient(self) -> float:
        """(α − φ0)/K_s in (B.2)."""
        return 0.0 if math.isinf(self.K_s) else (self.alpha - self.phi0) / self.K_s

    @property
    def porosity_temperature_coefficient(self) -> float:
        """(α − φ0) β_s in (B.2)."""
        return (self.alpha - self.phi0) * self.beta_s

    @property
    def rho_bulk(self) -> float:
        return (1.0 - self.phi0) * self.rho_s + self.phi0 * self.rho_f0

    def permeability_tensor(self) -> np.ndarray:
        """k₀ R diag(ratios) Rᵀ, 3 × 3 [m²]."""
        return self.k0 * principal_tensor(self.k_ratios, self.k_angles_deg)

    def conductivity_shape(self) -> np.ndarray:
        """R diag(λ ratios) Rᵀ, multiplying the porosity-weighted conductivity."""
        return principal_tensor(self.lambda_ratios, self.lambda_angles_deg)

    def compliance(self) -> np.ndarray:
        """Elastic compliance 𝕊 as a (3, 3, 3, 3) array (isotropic unless given)."""
        from geosimux.core.tensors import I4_DEV, I4_VOL

        if self.compliance_tensor is not None:
            return np.asarray(self.compliance_tensor)
        return I4_VOL / (3.0 * self.bulk_modulus) + I4_DEV / (2.0 * self.shear_modulus)

    def with_(self, **changes: Any) -> RockProperties:
        return replace(self, **changes)


def properties_from_material(material: Any, **overrides: Any) -> RockProperties:
    """:class:`RockProperties` from a validated ``MaterialConfig`` (plus explicit overrides)."""
    el = material.elastic
    values: dict[str, Any] = {
        "bulk_modulus": el.bulk_modulus,
        "shear_modulus": el.shear_modulus,
        "rho_s": material.density.rho_s,
    }
    if getattr(el, "transverse", None) is not None:
        from geosimux.constitutive.anisotropy import TransverseIsotropy

        values["compliance_tensor"] = TransverseIsotropy.from_block(el.transverse).compliance()
    if material.thermal is not None:
        th = material.thermal
        values |= {"beta_s": th.beta_s, "c_s": th.c_s, "lambda_s": th.lambda_s, "t_ref": th.T0}
        if getattr(th, "skeleton_linear", None) is not None:
            from geosimux.constitutive.registry import skeleton_thermal_strain

            values["thermal_strain_tensor"] = skeleton_thermal_strain(material)
    if material.poro is not None:
        po = material.poro
        alpha = material.biot_alpha
        k_s = (
            po.K_s
            if po.K_s is not None
            else (el.bulk_modulus / (1.0 - alpha) if alpha < 1.0 else math.inf)
        )
        perm = po.permeability
        values |= {
            "alpha": alpha,
            "alpha_in": po.alpha_in,
            "phi0": po.phi0,
            "K_s": k_s,
            "k0": perm.k0,
            "permeability_law": perm.law,
            "m_k": perm.m_k or 0.0,
            "c_k": perm.c_k or 0.0,
        }
    if material.fluid is not None:
        fl = material.fluid
        values |= {
            "K_f": fl.K_f,
            "rho_f0": fl.rho_f0,
            "mu_f0": fl.mu_f0,
            "beta_f": fl.beta_f,
            "c_f": fl.c_f,
            "lambda_f": fl.lambda_f,
            "b_mu": fl.b_mu or 0.0,
        }
    values |= overrides
    return RockProperties(**values)


@dataclass
class Region:
    """Cells (local indices, owned and ghost allowed) carrying one material."""

    name: str
    cells: np.ndarray
    model: ConstitutiveModel
    properties: RockProperties
    tag: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def owned_cells(msh: Any, cells: np.ndarray) -> np.ndarray:
    """The owned subset of ``cells`` (sorted)."""
    n_owned = msh.topology.index_map(msh.topology.dim).size_local
    c = np.unique(np.asarray(cells, dtype=np.int32))
    return c[c < n_owned]


def all_local_cells(msh: Any) -> np.ndarray:
    imap = msh.topology.index_map(msh.topology.dim)
    return np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)


def cells_where(msh: Any, predicate: Any) -> np.ndarray:
    """Local cells (owned and ghost) whose midpoint satisfies ``predicate(x)``; x is (3, n)."""
    from dolfinx import mesh as dmesh

    cells = all_local_cells(msh)
    mid = dmesh.compute_midpoints(msh, msh.topology.dim, cells)
    return cells[np.asarray(predicate(mid.T), dtype=bool)]


class CoefficientFields:
    """DG0 fields of the region properties, and their UFL combinations."""

    SCALARS = (
        "alpha",
        "alpha_in",
        "phi0",
        "storage",
        "beta_d",
        "beta_s",
        "bulk_modulus",
        "porosity_pressure_coefficient",
        "porosity_temperature_coefficient",
        "rho_s",
        "c_s",
        "lambda_s",
        "lambda_f",
        "rho_f0",
        "c_f",
        "K_f",
        "mu_f0",
        "b_mu",
        "t_ref",
        "rho_bulk",
        "m_k",
        "c_k",
        "k0_scale",
    )

    def __init__(self, msh: Any, regions: Sequence[Region]) -> None:
        import basix.ufl
        from dolfinx import default_real_type, fem

        self.msh = msh
        dim = msh.geometry.dim
        cell = msh.basix_cell()
        v0 = fem.functionspace(msh, basix.ufl.element("DG", cell, 0, dtype=default_real_type))
        t0 = fem.functionspace(
            msh, basix.ufl.element("DG", cell, 0, shape=(dim, dim), dtype=default_real_type)
        )
        self.fields: dict[str, Any] = {}
        cell_dofs = {r.name: np.asarray(v0.dofmap.list)[r.cells, 0] for r in regions}
        tensor_dofs = {r.name: np.asarray(t0.dofmap.list)[r.cells, 0] for r in regions}
        for name in self.SCALARS:
            f = fem.Function(v0, name=name)
            for region in regions:
                pr = region.properties
                value = pr.k0 if name == "k0_scale" else float(getattr(pr, name))
                if math.isinf(value):
                    raise ValueError(f"{name} is infinite in region {region.name}")
                f.x.array[cell_dofs[region.name]] = value
            f.x.scatter_forward()
            self.fields[name] = f
        laws = ("constant", "power", "kozeny_carman", "exponential")
        for law in laws:
            f = fem.Function(v0, name=f"law_{law}")
            for region in regions:
                f.x.array[cell_dofs[region.name]] = (
                    1.0 if region.properties.permeability_law == law else 0.0
                )
            f.x.scatter_forward()
            self.fields[f"law_{law}"] = f
        for name, getter in (
            ("k_shape", lambda p: principal_tensor(p.k_ratios, p.k_angles_deg)),
            ("lambda_shape", lambda p: p.conductivity_shape()),
        ):
            f = fem.Function(t0, name=name)
            arr = f.x.array.reshape(-1, dim * dim)
            for region in regions:
                arr[tensor_dofs[region.name]] = getter(region.properties)[:dim, :dim].reshape(-1)
            f.x.scatter_forward()
            self.fields[name] = f

    def __getitem__(self, name: str) -> Any:
        return self.fields[name]

    def permeability_multiplier(self, phi: Any) -> Any:
        """k(φ)/k₀ for the law of each region (spec 01 B.3a–c), as one UFL expression."""
        import ufl

        f = self.fields
        phi0 = f["phi0"]
        power = (phi / phi0) ** f["m_k"]
        kc = (phi / phi0) ** 3 * ((1.0 - phi0) / (1.0 - phi)) ** 2
        expo = ufl.exp(f["c_k"] * (phi - phi0))
        return (
            f["law_constant"] * 1.0
            + f["law_power"] * power
            + f["law_kozeny_carman"] * kc
            + f["law_exponential"] * expo
        )

    def viscosity(self, temperature: Any) -> Any:
        """μ_f(T) = μ_f0 exp[b_μ(1/T − 1/T_ref)] (spec 01 B.5)."""
        import ufl

        f = self.fields
        return f["mu_f0"] * ufl.exp(f["b_mu"] * (1.0 / temperature - 1.0 / f["t_ref"]))

    def mobility_tensor(self, phi: Any, temperature: Any, viscosity: Any = None) -> Any:
        """k(φ)/μ_f as a dim × dim UFL tensor; μ_f(T) of the region unless ``viscosity`` (a UFL
        expression, e.g. the water model) is given."""
        f = self.fields
        mu = self.viscosity(temperature) if viscosity is None else viscosity
        return f["k0_scale"] * self.permeability_multiplier(phi) / mu * f["k_shape"]

    def heat_capacity(self, phi: Any) -> Any:
        """(ρc)_eff = (1 − φ)ρ_s c_s + φ ρ_f0 c_f (spec 01 A.11)."""
        f = self.fields
        return (1.0 - phi) * f["rho_s"] * f["c_s"] + phi * f["rho_f0"] * f["c_f"]

    def conductivity_tensor(self, phi: Any) -> Any:
        """λ_eff = [(1 − φ)λ_s + φ λ_f] × anisotropy shape (spec 01 A.11)."""
        f = self.fields
        return ((1.0 - phi) * f["lambda_s"] + phi * f["lambda_f"]) * f["lambda_shape"]
