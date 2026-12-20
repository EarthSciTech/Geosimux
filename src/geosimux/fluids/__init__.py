"""Fluid systems and fluid properties for multiphase–multicomponent flow.

Pure NumPy/SciPy: no FEniCSx imports, so the layer is testable anywhere (layering rule of
docs/02 §2.2; ``fluids`` may import ``core`` only).

Pressures are **absolute** [Pa] and temperatures absolute [K] throughout this package: equations
of state and solubility models need absolute values.
"""

from geosimux.fluids.constants import GAS_CONSTANT, MOLAR_MASS
from geosimux.fluids.system import Component, FluidSystem, Phase

__all__ = ["GAS_CONSTANT", "MOLAR_MASS", "Component", "FluidSystem", "Phase"]
