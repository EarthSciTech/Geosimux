"""Application B data: Opalinus Clay caprock and the Mont Terri main fault.

Every value carries its source; `[CHOICE]` marks a design choice inside or beside the cited
range. DOIs Crossref-verified 2026-11-10:

- Zappone et al. (2021), Solid Earth 12:319–343, doi:10.5194/se-12-319-2021 (CS-D);
- Weber et al. (2023), Sci. Rep. 13:17006, doi:10.1038/s41598-023-43231-6 (CS-D);
- Jeanne et al. (2018), JGR Solid Earth 123(2):1694–1710, doi:10.1002/2017JB015149 (FS);
- Orellana et al. (2018), JGR Solid Earth 123:157–175, doi:10.1002/2017JB014931;
- Kivi, Makhnenko & Vilarrasa (2022), Transp. Porous Media 141(3):771–798,
  doi:10.1007/s11242-022-01748-w;
- Gens et al. (2007), Géotechnique 57(2):207–228, doi:10.1680/geot.2007.57.2.207 (via the
  branch files).

The caprock's mechanical, thermal and creep data are the cited branch files
``configs/materials/clay/opa_hed_*.yaml``; this module adds the two-phase and
fault data that application D did not need.
"""

from __future__ import annotations

from dataclasses import dataclass

G = 9.81
RHO_W = 1000.0
MU_W = 1.0e-3


def transmissivity_to_permeability(t_hyd: float, thickness: float) -> float:
    """k = T μ/(ρ g b) [m²] for a hydraulic transmissivity T [m²/s] over a zone b [m]
    (water at 20 °C, μ = 1e-3 Pa s, ρ = 1000 kg/m³)."""
    return t_hyd * MU_W / (RHO_W * G * thickness)


@dataclass(frozen=True)
class CaprockTwoPhase:
    """Brooks–Corey data of the Opalinus Clay caprock."""

    entry_pressure: float = 4.0e6
    """Gas entry pressure [Pa], intact (Kivi et al. 2022)."""
    pore_size_index: float = 2.0
    """λ [-] `[CHOICE]` (Stage I)."""
    residual_liquid: float = 0.3
    """S_lr [-] `[CHOICE]` (Stage I)."""
    permeability: float = 5e-20
    """k₀ [m²], in situ (Gens et al. 2007; the branch files). Laboratory 3e-21 (Kivi) is the low
    end of the sensitivity range `[CHOICE]`."""
    permeability_lab: float = 3e-21
    """Intact laboratory permeability [m²] (Kivi et al. 2022)."""


@dataclass(frozen=True)
class ShearZoneTwoPhase:
    """Remolded Opalinus Clay as a shear-zone analogue (Kivi et al. 2022)."""

    entry_pressure: float = 2.0e6
    permeability: float = 3e-20
    pore_size_index: float = 2.0  # [CHOICE]
    residual_liquid: float = 0.3  # [CHOICE]


@dataclass(frozen=True)
class MainFaultCSD:
    """Mont Terri main fault (CS-D, FS); SI units."""

    thickness_range: tuple[float, float] = (1.5, 3.0)
    """Fault-zone thickness [m] (Zappone et al. 2021)."""
    thickness: float = 2.0
    """[m] `[CHOICE]` inside the range."""
    transmissivity_before: tuple[float, float] = (1.8e-13, 2.8e-13)
    """[m²/s] before opening (Zappone et al. 2021)."""
    transmissivity_after: float = 9.2e-12
    """[m²/s] after opening (Zappone et al. 2021; Weber et al. 2023)."""
    opening_pressure: tuple[float, float] = (4.5e6, 4.8e6)
    """[Pa] (Zappone et al. 2021)."""
    porosity_range: tuple[float, float] = (0.04, 0.11)
    """[-] (Weber et al. 2023)."""
    friction_static: float = 0.32
    friction_residual: float = 0.23
    """[-] (Jeanne et al. 2018, best fit, FS minor fault of the main-fault zone)."""
    friction_steady_range: tuple[float, float] = (0.30, 0.37)
    """[-] saturated gouge, 4–30 MPa (Orellana et al. 2018)."""
    normal_stiffness: float = 1.0e10
    """k_n [Pa/m] (Jeanne et al. 2018)."""
    shear_stiffness: float = 1.0e10
    """k_t [Pa/m] `[CHOICE]` = k_n."""
    tan_dilation_range: tuple[float, float] = (0.05, 0.45)
    """tan ψ, ψ = 5–25° (Jeanne et al. 2018 tested these; negligible effect) `[CHOICE]`."""

    def permeability_before(self) -> float:
        """Mean pre-opening transmissivity over the chosen thickness [m²]."""
        t = 0.5 * (self.transmissivity_before[0] + self.transmissivity_before[1])
        return transmissivity_to_permeability(t, self.thickness)

    def permeability_after(self) -> float:
        return transmissivity_to_permeability(self.transmissivity_after, self.thickness)


@dataclass(frozen=True)
class InSituStressFS:
    """Principal stresses at the FS site [Pa] (as used by Jeanne et al. 2018)."""

    sigma1: float = 9.4e6  # N125°, horizontal
    sigma2: float = 6.0e6  # vertical
    sigma3: float = 4.7e6  # N035°, horizontal
    azimuth_sigma1_deg: float = 125.0
    azimuth_sigma3_deg: float = 35.0


CAPROCK = CaprockTwoPhase()
SHEAR_ZONE = ShearZoneTwoPhase()
MAIN_FAULT = MainFaultCSD()
STRESS_FS = InSituStressFS()
CAPROCK_FILES = {
    "L0": "clay/opa_hed_L0.yaml",
    "L1": "clay/opa_hed_L1.yaml",
    "L2bE": "clay/opa_hed_L2bE.yaml",
}
"""Cited caprock levels: memoryless (L0 elastic, L1 Norton n = 1) and hardening
(L2b-E). Paths relative to ``configs/materials``."""

__all__ = [
    "CAPROCK",
    "CAPROCK_FILES",
    "MAIN_FAULT",
    "SHEAR_ZONE",
    "STRESS_FS",
    "CaprockTwoPhase",
    "InSituStressFS",
    "MainFaultCSD",
    "ShearZoneTwoPhase",
    "transmissivity_to_permeability",
]
