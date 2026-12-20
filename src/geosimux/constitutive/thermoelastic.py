"""Level L0: isotropic thermoelasticity (spec 01 §D.1, eqs. C.2–C.3). No history variables."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from geosimux.constitutive.base import (
    ConstitutiveInputs,
    ConstitutiveModel,
    ConstitutiveResult,
    StateSpec,
    zero_result_fields,
)
from geosimux.constitutive.parameters import ThermoElasticParameters
from geosimux.core.tensors import I2, FloatArray, dev, isotropic_stiffness, trace


class ThermoElastic(ConstitutiveModel):
    """σ' = K_d (ε_v − β_s ΔT) I + 2G dev(ε).

    ``β_s`` is the volumetric thermal expansion coefficient, so ε^th = (β_s/3) ΔT I.
    """

    level = "L0"

    def __init__(self, elastic: ThermoElasticParameters) -> None:
        self.elastic = elastic
        self._stiffness = isotropic_stiffness(elastic.bulk_modulus, elastic.shear_modulus)

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec(())

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """No creep: the frozen-state reference rate is zero."""
        return np.zeros((np.asarray(temperature).shape[0], 3, 3))

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        e = self.elastic
        n = inputs.n_points
        eps = inputs.strain
        d_t = inputs.temperature - e.t_ref
        mean = e.bulk_modulus * (trace(eps) - e.thermal_expansion * d_t)
        stress = 2.0 * e.shear_modulus * dev(eps) + mean[:, None, None] * I2
        return ConstitutiveResult(
            stress=stress,
            state={},
            tangent=np.broadcast_to(self._stiffness, (n, 3, 3, 3, 3)).copy(),
            dstress_dtemperature=np.broadcast_to(
                -e.bulk_modulus * e.thermal_expansion * I2, (n, 3, 3)
            ).copy(),
            dissipation=np.zeros(n),
            dgamma=np.zeros(n),
            recovery_increment=np.zeros(n),
            local_iterations=np.zeros(n, dtype=np.int64),
            **zero_result_fields(n),
        )
