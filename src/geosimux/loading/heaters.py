"""Heater power schedules as wall heat fluxes.

A heater of power P(t) [W] over a borehole wall of radius r_h and heated length L delivers the
inward flux P/(2π r_h L). ``add_heat_flux`` takes the outward flux, so the boundary value is
−P(t)/(2π r_h L). In plane strain (a drift or borehole section), P is per metre of length and
L = 1 m.
"""

from __future__ import annotations

import math

from geosimux.loading.waveforms import Affine, Waveform

__all__ = ["heater_wall_flux"]


def heater_wall_flux(power: Waveform, radius: float, length: float = 1.0) -> Waveform:
    """Outward wall heat flux [W/m²] of a heater of power ``power(t)`` [W]."""
    if radius <= 0.0 or length <= 0.0:
        raise ValueError("heater radius and length must be positive")
    return Affine(power, scale=-1.0 / (2.0 * math.pi * radius * length))
