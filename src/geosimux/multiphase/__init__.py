"""Two-phase constitutive laws and reference solutions.

Pure NumPy/SciPy (layering rule of docs/02 §2.2: ``multiphase`` may import ``core`` only), so
the laws are testable without FEniCSx. The flow model (``coupling/flow_models``) evaluates them
per cell through the property bridge.
"""

from geosimux.multiphase.saturation import BrooksCorey, LiakopoulosLaw, SaturationLaw, VanGenuchten

__all__ = ["BrooksCorey", "LiakopoulosLaw", "SaturationLaw", "VanGenuchten"]
