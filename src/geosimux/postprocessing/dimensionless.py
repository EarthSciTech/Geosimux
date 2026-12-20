"""Timescales and dimensionless groups of spec 01 §12.

These are how results are reported and compared, and how hypotheses are stated:
P1 (``Π_H ~ 1``), S3 (``Π_C``) and S2 (``Π_R = τ_R / t_d``).
"""

from __future__ import annotations

from dataclasses import dataclass


def consolidation_coefficient(
    mobility: float, biot_modulus: float, alpha: float, constrained_modulus: float
) -> float:
    """c_v = (k/μ_f) / (1/M + α²/M_c) [m²/s] (spec 01 H.5)."""
    return mobility / (1.0 / biot_modulus + alpha**2 / constrained_modulus)


def hydraulic_time(length: float, c_v: float) -> float:
    """t_h = L²/c_v [s]."""
    return length**2 / c_v


def thermal_time(length: float, conductivity: float, heat_capacity_volumetric: float) -> float:
    """t_T = L²/κ_T with κ_T = λ_eff/(ρc)_eff [s]."""
    return length**2 * heat_capacity_volumetric / conductivity


def creep_relaxation_time(
    q_ref: float,
    shear_modulus: float,
    rate_factor: float,
    stress_exponent: float,
    sigma_ref: float = 1.0e6,
    theta: float = 1.0,
) -> float:
    """t_cr = q_ref / [3G A Θ (q_ref/σ_ref)ⁿ] [s]: time for creep to relax the elastic strain."""
    return q_ref / (
        3.0 * shear_modulus * rate_factor * theta * (q_ref / sigma_ref) ** stress_exponent
    )


def thermal_peclet(rho_f_c_f: float, darcy_speed: float, h: float, conductivity: float) -> float:
    """Element Péclet number ρ_f c_f |v_D| h / (2λ_eff) (spec 01 H.4)."""
    return rho_f_c_f * darcy_speed * h / (2.0 * conductivity)


@dataclass(frozen=True)
class DimensionlessGroups:
    """The groups of spec 01 §12. ``None`` where the corresponding timescale is undefined."""

    pi_h: float | None
    pi_c: float | None
    pi_t: float | None
    pi_r: float | None
    pi_x: float | None

    @classmethod
    def from_timescales(
        cls,
        *,
        t_h: float | None,
        t_cr: float | None,
        t_T: float | None,
        t_p: float,
        t_d: float | None,
        tau_R: float | None = None,
        tau_X: float | None = None,
    ) -> DimensionlessGroups:
        def ratio(a: float | None, b: float | None) -> float | None:
            return None if a is None or b is None or b == 0.0 else a / b

        return cls(
            pi_h=ratio(t_h, t_p),
            pi_c=ratio(t_cr, t_h),
            pi_t=ratio(t_T, t_p),
            pi_r=ratio(tau_R, t_d),
            pi_x=ratio(tau_X, t_d),
        )
