"""Geosimux: coupled thermo-hydro-mechanical creep in intact and fractured rock.

Importing this package never imports FEniCSx. The FEniCSx-dependent subpackages
(:mod:`geosimux.fem`, :mod:`geosimux.geometry`, :mod:`geosimux.physics`,
:mod:`geosimux.coupling.monolithic`) import DOLFINx lazily, so the constitutive layer, the
material-point driver and the configuration system can be installed and tested without it.

Conventions (spec 01 §0.2): SI units throughout; stress and strain tension-positive; pore
pressure compression-positive; temperatures absolute (K).
"""

from geosimux._version import __version__

__all__ = ["__version__"]
