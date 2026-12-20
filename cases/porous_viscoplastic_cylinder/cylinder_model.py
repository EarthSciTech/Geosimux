"""Porous viscoplastic cylinder: frozen parameters and model factories.

Non-dimensional. Geosimux conventions: stress and strain tension-positive, pore pressure
compression-positive. Nothing here is tuned after the parameters were frozen; the rate factor
A is set once by the pilot calibration (``cylinder_point.py``) and read from ``A_FROZEN``.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from geosimux.constitutive.hardening import MultiplicativeHardening
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    CreepParameters,
    MultiplicativeHardeningParameters,
    PoroCouplingParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)

K, G = 0.6, 0.3
M_C = K + 4.0 * G / 3.0
NU = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G))
K0 = NU / (1.0 - NU)
ALPHA, ALPHA_IN = 0.9, 1.0
K_S = K / (1.0 - ALPHA)
PHI0 = 0.20
AMENDED = bool(os.environ.get("CYL_AMEND"))
"""Amended parameter set: A1 K_f = 0.5 and A2 sigma_lo = 0.010, selected with
CYL_AMEND=1; results in the sub-folder ``a2``; A re-fixed once by the unchanged pilot rule. The
frozen values stay the default so that every result with the frozen set can be reproduced."""
_KF_ENV = os.environ.get("CYL_KF")
K_F = float(_KF_ENV) if _KF_ENV else (0.5 if AMENDED else 10.0)
"""Fluid bulk modulus. Frozen value 10. Amendment A1 replaces it
by 0.5 (K_f/K_s = 1/12, a water-like ratio); until the amended set is frozen the amended
value is selected explicitly with the environment variable CYL_KF=0.5, and its results are
written to the sub-folder ``a1``. Storage and mobility follow from the unchanged rules."""
SUBDIR = "a2" if AMENDED else ("a1" if _KF_ENV else "")
STORAGE = PHI0 / K_F + (ALPHA - PHI0) / K_S
M_K = 3.0
S_HI, S_REF = 0.02, 0.02
_SLO_ENV = os.environ.get("CYL_SLO")
S_LO = float(_SLO_ENV) if _SLO_ENV else (0.010 if AMENDED else 0.002)
"""Holding load. Frozen value 0.002. CYL_SLO selects another value for exploratory diagnostics
only (closure of the verification stage); such results go to their own sub-folder."""
if _SLO_ENV:
    SUBDIR = (SUBDIR + "_" if SUBDIR else "") + "slo" + _SLO_ENV
N_EXP = 2.0
BETA_C0 = 0.5
PP_LO = S_LO * (1.0 + 2.0 * K0) / 3.0
SIGMA_C = PP_LO / 4.0
GAMMA_STAR, TAU_R = 0.003, 5.0
T_CYC, DUTY, RAMP = 1.0, 0.5, 0.1
T_REF = 293.15
TARGET_RATIO = 0.09
C_V_OVER_KAPPA = M_C / (ALPHA**2 + STORAGE * M_C)
KAPPA0 = 1.0 / C_V_OVER_KAPPA  # R^2/c_v = t_cyc with R = 1, t_cyc = 1

_FROZEN = (
    Path(__file__).resolve().parent
    / "inputs"
    / ("amended" if AMENDED else "")
    / "frozen_A.json"
)
P_BACK = float(os.environ.get("CYL_PB", "0"))
"""Back pressure for the 3D driver (demonstration of the reference-state statement, A3)."""
if P_BACK:
    SUBDIR = SUBDIR + "_pb"


def frozen_a() -> float:
    """The rate factor fixed by the Stage 0 pilot calibration."""
    return float(json.loads(_FROZEN.read_text())["A"])


def load_at(t: float, cyclic: bool = True) -> float:
    """Axial compressive load: ramp 0.1, hold to 0.5, ramp down to 0.6, low to 1 (per cycle)."""
    if not cyclic:
        return S_LO + (S_HI - S_LO) * min(max(t / RAMP, 0.0), 1.0)
    x = t % T_CYC
    if x < RAMP:
        f = x / RAMP
    elif x < DUTY:
        f = 1.0
    elif x < DUTY + RAMP:
        f = 1.0 - (x - DUTY) / RAMP
    else:
        f = 0.0
    return S_LO + (S_HI - S_LO) * f


SI_STRESS = 1.0e9
"""Stress unit [Pa] of the 3D runs. Length 1 m, time 1 s; an exact similarity scaling of the
non-dimensional problem (stiffnesses and stresses times SI_STRESS, mobility divided by it), so
that the solver's SI-based residual floors apply. All reported values are divided back."""
MU_F = 1.0e-3
K_PERM = KAPPA0 * MU_F / SI_STRESS  # intrinsic permeability [m^2] giving mobility kappa0/SI_STRESS


def volumetric(form: str = "compaction", scale: float = 1.0) -> VolumetricCouplingParameters:
    if form == "compaction":
        return VolumetricCouplingParameters(
            "compaction", beta_c0=BETA_C0, sigma_c=SIGMA_C * scale
        )
    if form == "constant":
        return VolumetricCouplingParameters("constant", beta_c=-BETA_C0)
    return VolumetricCouplingParameters()


def make_model(
    law: str, a: float, form: str = "compaction", tau_r: float = TAU_R, scale: float = 1.0
):
    """L0 (elastic), L1 (Norton), L2 (strain hardening) or L3 (with static recovery)."""
    el = ThermoElasticParameters(K * scale, G * scale, thermal_expansion=0.0, t_ref=T_REF)
    if law == "L0":
        from geosimux.constitutive.thermoelastic import ThermoElastic

        return ThermoElastic(el)
    cr = CreepParameters(rate_factor=a, stress_exponent=N_EXP, sigma_ref=S_REF * scale)
    po = PoroCouplingParameters(alpha=ALPHA, alpha_in=ALPHA_IN)
    if law == "L1":
        return NortonPerzyna(el, cr, volumetric=volumetric(form, scale), poro=po)
    iso = MultiplicativeHardeningParameters(
        1.0, GAMMA_STAR, None if law == "L2" else tau_r, form="exponential"
    )
    if law not in ("L2", "L3"):
        raise ValueError(law)
    return MultiplicativeHardening(
        el, cr, isotropic=iso, volumetric=volumetric(form, scale), poro=po
    )


def summary() -> dict[str, float]:
    return {
        "K": K, "G": G, "M_c": M_C, "nu": NU, "K0": K0, "alpha": ALPHA, "alpha_in": ALPHA_IN,
        "K_s": K_S, "K_f": K_F, "phi0": PHI0, "storage": STORAGE, "m_k": M_K,
        "sigma_hi": S_HI, "sigma_lo": S_LO, "sigma_ref": S_REF, "n": N_EXP, "beta_c0": BETA_C0,
        "pp_lo": PP_LO, "sigma_c": SIGMA_C, "gamma_star": GAMMA_STAR, "tau_R": TAU_R,
        "kappa0": KAPPA0, "t_cyc": T_CYC, "duty": DUTY, "ramp": RAMP,
        "g_at_pp_lo": PP_LO / (PP_LO + SIGMA_C), "isfinite": float(math.isfinite(SIGMA_C)),
    }
