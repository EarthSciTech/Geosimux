"""Sign conventions and their single point of conversion (spec 01 §0.2).

Inside Geosimux:

* stress and strain are **tension positive**;
* pore pressure is **compression positive** (a gauge reading);
* temperatures are absolute (K).

Laboratory rock-mechanics data are almost always reported compression positive. Conversion
happens exactly once, when external data enter the code, through the functions here.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from geosimux.core.tensors import COMPONENT_INDEX, FloatArray

SignConvention = Literal["tension_positive", "compression_positive"]
INTERNAL_CONVENTION: SignConvention = "tension_positive"


def _factor(convention: SignConvention) -> float:
    if convention == "tension_positive":
        return 1.0
    if convention == "compression_positive":
        return -1.0
    raise ValueError(f"unknown sign convention {convention!r}")


def stress_to_internal(values: ArrayLike, convention: SignConvention) -> FloatArray:
    """Convert stress values (scalars or tensors) from ``convention`` to tension-positive."""
    return _factor(convention) * np.asarray(values, dtype=float)


def strain_to_internal(values: ArrayLike, convention: SignConvention) -> FloatArray:
    """Convert strain values (scalars or tensors) from ``convention`` to tension-positive."""
    return _factor(convention) * np.asarray(values, dtype=float)


def triaxial_stress_tensor(
    axial_stress: float,
    confining_pressure: float,
    *,
    axis: Literal["xx", "yy", "zz"] = "zz",
    convention: SignConvention = "compression_positive",
) -> FloatArray:
    """Build the internal (tension-positive) stress tensor of a conventional triaxial test.

    Parameters
    ----------
    axial_stress
        Total axial stress in the data's own convention [Pa].
    confining_pressure
        Confining pressure, always reported as a positive compressive value [Pa].
    axis
        Axial direction.
    convention
        Convention of ``axial_stress``.
    """
    sigma = -confining_pressure * np.eye(3)
    i, j = COMPONENT_INDEX[axis]
    sigma[i, j] = float(stress_to_internal(axial_stress, convention))
    return sigma
