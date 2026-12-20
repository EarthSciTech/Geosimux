"""Reedlunn (2022) back-stress/drag-stress parameter sets for WIPP salt.

Transcribed from Reedlunn (2022), "A new rock salt constitutive model with back stress and drag
stress hardening", SAND2022-2298C (OSTI 2001925), parameter table (Calibrations 1A1, 1A2, 1B,
1C). Defaults there: G₀ = E₂ 1e−10/Y₀ and zero initial back stresses; the initial drag stress is
Y₀. Elastic: E₁ = 20.67 GPa (bulk), E₂ = 12.40 GPa (shear); linear thermal expansion
A = 45e-6 1/K. 1A1 has drag hardening only (no back stress), 1C drag and two back stresses;
the four calibrations share the steady state (the same P, G₁, G₂, Y₃, Y₄, Y₅).
"""

from __future__ import annotations

from geosimux.constitutive.reedlunn_salt import ReedlunnSaltParameters

BULK_MODULUS = 20.67e9
SHEAR_MODULUS = 12.40e9
LINEAR_EXPANSION = 45e-6

_COMMON = {
    "P1": 16.39e-12,
    "P2": 2.950e3,
    "G1": 1e9,
    "G2": 5.585e3,
    "Y0": 1e6,
    "Y3": 36.00,
    "Y4": 43.50e6,
    "Y5": 5.623,
}

CAL_1A1 = ReedlunnSaltParameters(
    **_COMMON,
    G3=22.03,
    Y1=86.08e6,
    Y2=4.240,
    B11=0.0,
    B12=1e-9,
    B13=1e9,
    B21=0.0,
    B22=1e-9,
    B23=1e9,
)
CAL_1A2 = ReedlunnSaltParameters(
    **_COMMON,
    G3=14.12,
    Y1=221.6e6,
    Y2=2.138,
    B11=0.0,
    B12=1e-9,
    B13=1e9,
    B21=0.0,
    B22=1e-9,
    B23=1e9,
)
CAL_1B = ReedlunnSaltParameters(
    **_COMMON,
    G3=8.543,
    Y1=451.6e6,
    Y2=1.035,
    B11=0.0,
    B12=1e-9,
    B13=1e9,
    B21=8.303e9,
    B22=0.9420,
    B23=12.98e6,
)
CAL_1C = ReedlunnSaltParameters(
    **_COMMON,
    G3=7.973,
    Y1=496.7e6,
    Y2=0.9911,
    B11=84.63e9,
    B12=0.2910,
    B13=18.60e6,
    B21=5.445e9,
    B22=0.7090,
    B23=11.29e6,
)
SETS = {"1A1": CAL_1A1, "1A2": CAL_1A2, "1B": CAL_1B, "1C": CAL_1C}

__all__ = ["BULK_MODULUS", "CAL_1A1", "CAL_1C", "LINEAR_EXPANSION", "SETS", "SHEAR_MODULUS"]
