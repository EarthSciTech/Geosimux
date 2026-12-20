"""Munson–Dawson parameter sets for WIPP salt.

Transcribed from Reedlunn (2018), *Enhancements to the Munson–Dawson model for rock salt*,
SAND2018-12601, doi:10.2172/1481508, Tables 5.1 ("legacy clean salt", Munson et al. 1989) and
5.2 ("Calibration 3B"), which cite the source of every parameter. Elastic constants μ = 12.4 GPa
(shear), B = 20.7 GPa (bulk); linear thermal expansion 45e-6 1/K; ρ = 2 300 kg/m³ (same tables).
"""

from __future__ import annotations

from geosimux.constitutive.munson_dawson import MunsonDawsonParameters

SHEAR_MODULUS = 12.4e9
BULK_MODULUS = 20.7e9
LINEAR_EXPANSION = 45e-6
DENSITY = 2300.0
HOSFORD = {"legacy_clean": float("inf"), "cal_3b": 16.0}

LEGACY_CLEAN = MunsonDawsonParameters(
    mu=SHEAR_MODULUS,
    A=(0.0, 8.386e22, 9.672e12),
    Q_over_R=(0.0, 12580.5, 5032.2),
    n=(0.0, 5.5, 5.0),
    B=(0.0, 6.086e6, 3.034e-2),
    sigma_g=20.57e6,
    q=5335.0,
    K=(0.0, 6.275e5),
    c=(0.0, 9.198e-3),
    m=(0.0, 3.0),
    alpha_h=-17.37,
    beta_h=-7.738,
    alpha_r=0.58,
    beta_r=0.0,
)

CAL_3B = MunsonDawsonParameters(
    mu=SHEAR_MODULUS,
    A=(5.617e1, 8.386e22, 4.415e16),
    Q_over_R=(5123.0, 12580.5, 5123.0),
    n=(1.595, 5.5, 6.279),
    B=(0.0, 6.086e6, 3.034e-2),
    sigma_g=20.57e6,
    q=5335.0,
    K=(5.277e-2, 3.052e12),
    c=(8.882e-3, 8.882e-3),
    m=(0.9201, 5.282),
    alpha_h=3.367,
    beta_h=-0.6838,
    alpha_r=0.58,
    beta_r=0.0,
)

SETS = {"legacy_clean": LEGACY_CLEAN, "cal_3b": CAL_3B}
