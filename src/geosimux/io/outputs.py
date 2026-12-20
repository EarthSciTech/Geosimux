"""Output catalogue (docs/02 §6): every field Geosimux writes, with units and location.

Locations
---------
``nodal``       FE function on its native space (u: P2 vector; p, T: P1) → VTX (ADIOS2 BP).
``quadrature``  integration-point state. Written two ways: (i) exact raw arrays per MPI rank
                in ``state/step_NNNNNN_rank_R.npz`` (restart and post-processing), and
                (ii) a volume-weighted cell average on DG0 for visualisation (VTX/XDMF).
``fracture``    fields on the fracture submesh (stage 4).
``scalar``      time series of probes and integrals → CSV.

ADIOS2 (needed by ``dolfinx.io.VTXWriter``) is optional in DOLFINx builds; the FEM writer
falls back to ``dolfinx.io.XDMFFile`` when VTX is unavailable (checked by
``geosimux-check-env``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Location = Literal["nodal", "quadrature", "fracture", "scalar"]


@dataclass(frozen=True)
class FieldSpec:
    name: str
    symbol: str
    units: str
    location: Location
    shape: str
    phase: str
    description: str


FIELD_CATALOGUE: tuple[FieldSpec, ...] = (
    FieldSpec("displacement", "u", "m", "nodal", "vector", "P3", "P2 displacement"),
    FieldSpec(
        "pore_pressure",
        "p",
        "Pa",
        "nodal",
        "scalar",
        "P4",
        "P1 pore pressure, compression positive",
    ),
    FieldSpec("temperature", "T", "K", "nodal", "scalar", "P3", "P1 absolute temperature"),
    FieldSpec("darcy_flux", "v_D", "m/s", "quadrature", "vector", "P4", "Darcy flux (A.5)"),
    FieldSpec(
        "effective_stress",
        "σ'",
        "Pa",
        "quadrature",
        "sym. tensor",
        "P3",
        "Biot effective stress, tension positive",
    ),
    FieldSpec("total_stress", "σ", "Pa", "quadrature", "sym. tensor", "P3", "σ' − αpI"),
    FieldSpec(
        "creep_strain", "ε^cr", "-", "quadrature", "sym. tensor", "P5", "irreversible creep strain"
    ),
    FieldSpec(
        "viscoelastic_strain",
        "e^ve",
        "-",
        "quadrature",
        "deviatoric tensor",
        "P1/P5",
        "Kelvin strain",
    ),
    FieldSpec(
        "equivalent_creep_strain",
        "γ",
        "-",
        "quadrature",
        "scalar",
        "P5",
        "accumulated equivalent creep strain",
    ),
    FieldSpec(
        "isotropic_hardening",
        "R_st or r",
        "Pa or -",
        "quadrature",
        "scalar",
        "P1/P5",
        "L2a stored drag / L2b variable",
    ),
    FieldSpec(
        "back_stress", "X", "Pa", "quadrature", "deviatoric tensor", "P1/P5", "kinematic hardening"
    ),
    FieldSpec("porosity", "φ", "-", "quadrature", "scalar", "P4", "incremental porosity (B.2)"),
    FieldSpec("permeability", "k", "m^2", "quadrature", "scalar", "P4", "k(φ) (B.3)"),
    FieldSpec(
        "dissipation",
        "D_int",
        "W/m^3",
        "quadrature",
        "scalar",
        "P5",
        "intrinsic dissipation (F.10)",
    ),
    FieldSpec(
        "stored_fraction",
        "f_stored",
        "-",
        "quadrature",
        "scalar",
        "P5",
        "stored inelastic work fraction (F.15)",
    ),
    FieldSpec(
        "fracture_normal_gap", "g_N", "m", "fracture", "scalar", "P9", "normal opening (J.1)"
    ),
    FieldSpec("fracture_slip", "g_T", "m", "fracture", "vector", "P9", "tangential slip (J.1)"),
    FieldSpec("mechanical_aperture", "a_m", "m", "fracture", "scalar", "P9", "(J.2)"),
    FieldSpec("hydraulic_aperture", "a_h", "m", "fracture", "scalar", "P9", "(J.2)"),
    FieldSpec(
        "fracture_transmissivity", "a_h^3/12", "m^3", "fracture", "scalar", "P9", "cubic law (J.3)"
    ),
    FieldSpec("fracture_pressure", "p_f", "Pa", "fracture", "scalar", "P9", "fracture pressure"),
    FieldSpec(
        "probe_timeseries", "-", "SI", "scalar", "table", "P3", "user probes and integrals (CSV)"
    ),
)


def field(name: str) -> FieldSpec:
    """Look up a catalogue entry by name."""
    for spec in FIELD_CATALOGUE:
        if spec.name == name:
            return spec
    raise KeyError(name)
