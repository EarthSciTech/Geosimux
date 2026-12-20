"""Exception hierarchy.

Every error raised deliberately by Geosimux derives from :class:`GeosimuxError`, so callers
can separate modelling/configuration failures from programming errors.
"""

from __future__ import annotations


class GeosimuxError(Exception):
    """Base class for all deliberate Geosimux errors."""


THMCreepError = GeosimuxError
"""Pre-rename name of :class:`GeosimuxError`; kept for one release."""


class UnitError(GeosimuxError, ValueError):
    """A quantity has the wrong physical dimension or an unknown unit."""


class ConfigurationError(GeosimuxError, ValueError):
    """A configuration file is malformed or internally inconsistent."""


class AdmissibilityError(ConfigurationError):
    """Parameters violate a thermodynamic or physical admissibility condition (spec 01 §F.5)."""


class LocalSolveFailure(GeosimuxError, RuntimeError):
    """The integration-point (constitutive) solve failed at one or more points.

    Raising this must trigger a global time-step cut (spec 01 §G.3 step 8); it must never be
    swallowed to return a partial result.
    """

    def __init__(self, message: str, point_indices: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.point_indices = point_indices


class StateProtocolError(GeosimuxError, RuntimeError):
    """The commit/rollback protocol for integration-point state was violated (spec 01 §G.4)."""


class TimeStepTooSmall(GeosimuxError, RuntimeError):
    """Adaptive time stepping reduced the step below the configured minimum."""
