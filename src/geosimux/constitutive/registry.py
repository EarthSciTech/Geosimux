"""Build constitutive models from validated material configurations."""

from __future__ import annotations

import math
from typing import Any

from geosimux.config.schema import (
    AdditiveIsotropicBlock,
    MaterialConfig,
    MultiplicativeIsotropicBlock,
)
from geosimux.constitutive.anisotropic_creep import AnisotropicHardening, AnisotropicNorton
from geosimux.constitutive.base import ConstitutiveModel
from geosimux.constitutive.camclay import CamClayParameters, ModifiedCamClay
from geosimux.constitutive.creep_plasticity import CreepPlastic
from geosimux.constitutive.damage import DamageParameters, IsotropicDamage
from geosimux.constitutive.hardening import (
    AdditiveHardening,
    AdditiveKinematicHardening,
    MultiplicativeHardening,
    MultiplicativeKinematicHardening,
)
from geosimux.constitutive.mohr_coulomb import MohrCoulomb, MohrCoulombParameters
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    DEFAULT_REFERENCE_TEMPERATURE,
    AdditiveHardeningParameters,
    CreepParameters,
    KelvinParameters,
    KinematicHardeningParameters,
    MultiplicativeHardeningParameters,
    PoroCouplingParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.plasticity import (
    DruckerPragerParameters,
    ElastoPlastic,
    NortonPlastic,
)
from geosimux.constitutive.thermoelastic import ThermoElastic

LEVELS: dict[str, type[ConstitutiveModel]] = {
    "L0": ThermoElastic,
    "L1": NortonPerzyna,
    "L2a": AdditiveHardening,
    "L2b": MultiplicativeHardening,
    "L3a": AdditiveKinematicHardening,
    "L3b": MultiplicativeKinematicHardening,
    "EP": ElastoPlastic,
    "L1P": NortonPlastic,
    "MCC": ModifiedCamClay,
    "L2aP": CreepPlastic,
    "L2bP": CreepPlastic,
    "L3aP": CreepPlastic,
    "L3bP": CreepPlastic,
    "MC": MohrCoulomb,
    "L1A": AnisotropicNorton,
    "L2bA": AnisotropicHardening,
}


def _anisotropic_norton(material: MaterialConfig, elastic: ThermoElasticParameters) -> Any:
    """Level L1A: stiffness, equivalent stress and Norton parameters."""
    from geosimux.constitutive.anisotropy import TransverseIsotropy, hill_projector
    from geosimux.constitutive.equivalent_stress import EquivalentStress, Hill, Hosford, VonMises
    from geosimux.core.tensors import isotropic_stiffness

    c = material.constitutive
    assert c.creep is not None
    tr = material.elastic.transverse
    stiffness = (
        TransverseIsotropy.from_block(tr).stiffness()
        if tr is not None
        else isotropic_stiffness(elastic.bulk_modulus, elastic.shear_modulus)
    )
    measure: EquivalentStress
    if c.equivalent_stress == "hill":
        h = c.hill
        assert h is not None
        measure = Hill(hill_projector(h.F, h.G, h.H, h.L, h.M, h.N, h.axis))
    elif c.equivalent_stress == "hosford":
        assert c.hosford_exponent is not None
        measure = Hosford(c.hosford_exponent)
    else:
        measure = VonMises()
    creep = CreepParameters(c.creep.A, c.creep.n, c.creep.sigma_t, c.creep.Q)
    th = skeleton_thermal_strain(material)
    if c.level == "L2bA":
        return AnisotropicHardening(elastic, stiffness, creep, measure, _multiplicative(c), th)
    return AnisotropicNorton(elastic, stiffness, creep, measure, th)


def skeleton_thermal_strain(material: MaterialConfig) -> Any:
    """Linear thermal-expansion tensor A of the skeleton, or None (β_s/3 I)."""
    import numpy as np

    th = material.thermal
    if th is None or th.skeleton_linear is None:
        return None
    tr = material.elastic.transverse
    if tr is None:
        raise ValueError("thermal.skeleton_linear needs a transverse elastic block (its axis)")
    a = np.asarray(tr.axis, dtype=float)
    a = a / np.linalg.norm(a)
    nn = np.outer(a, a)
    sk = th.skeleton_linear
    return sk.parallel * (np.eye(3) - nn) + sk.normal * nn


def _multiplicative(c: Any) -> MultiplicativeHardeningParameters:
    """Multiplicative hardening parameters of an ``isotropic`` block (L2bA)."""
    iso = c.isotropic
    assert isinstance(iso, MultiplicativeIsotropicBlock)
    return MultiplicativeHardeningParameters(
        iso.c,
        iso.r0,
        iso.tau_R,
        iso.Q_R,
        form="exponential" if iso.form == "multiplicative_exponential" else "power",
    )


def plasticity_parameters(material: MaterialConfig) -> DruckerPragerParameters:
    """Drucker–Prager parameters from the ``constitutive.plasticity`` block."""
    b = material.constitutive.plasticity
    assert b is not None
    extra: dict[str, float | str] = {"hardening": b.hardening, "h": b.H, "c_res": b.c_res}
    if b.alpha_s is not None:
        extra["alpha_s"] = b.alpha_s
    if b.match == "direct":
        assert b.eta is not None and b.xi is not None and b.eta_bar is not None
        return DruckerPragerParameters(b.eta, b.xi, b.eta_bar, b.cohesion, **extra)  # type: ignore[arg-type]
    assert b.friction_angle_deg is not None and b.dilation_angle_deg is not None
    return DruckerPragerParameters.from_angles(
        b.friction_angle_deg, b.dilation_angle_deg, b.cohesion, b.match, **extra
    )


def elastic_parameters(material: MaterialConfig) -> ThermoElasticParameters:
    thermal = material.thermal
    return ThermoElasticParameters(
        bulk_modulus=material.elastic.bulk_modulus,
        shear_modulus=material.elastic.shear_modulus,
        thermal_expansion=thermal.beta_s if thermal else 0.0,
        t_ref=thermal.T0 if thermal else DEFAULT_REFERENCE_TEMPERATURE,
    )


def damage_parameters(material: MaterialConfig) -> DamageParameters:
    """Damage parameters from the ``constitutive.damage`` block."""
    b = material.constitutive.damage
    assert b is not None
    t, v = b.tensile, b.dilatant
    return DamageParameters(
        f_t=t.f_t if t else None,
        g_f=t.G_f if t else None,
        zeta0=v.zeta0 if v else None,
        zeta_d=v.zeta_D if v else 1e-3,
        d_v_max=v.D_max if v else 0.99,
        h_ref=(v.h_ref if v and v.h_ref is not None else b.h_ref),
        d_max=b.D_max,
        b_k=b.b_k,
        band=b.band_width,
        eta_d=b.eta_D,
        regularisation=b.regularisation,
        length=b.length,
        kappa_s=t.kappa_s if t else None,
        over_nonlocal=b.over_nonlocal,
    )


def _nonlocal_plasticity(material: MaterialConfig) -> dict[str, Any]:
    b = material.constitutive.plasticity
    assert b is not None
    if b.regularisation != "gradient":
        return {}
    return {"nonlocal_length": b.length, "over_nonlocal": b.over_nonlocal}


def build_model(material: MaterialConfig, *, require_implemented: bool = True) -> ConstitutiveModel:
    """Instantiate the model for ``material.constitutive.level``, wrapped in damage if the
    material has a ``constitutive.damage`` block."""
    model = _build_base(material, require_implemented=require_implemented)
    if material.constitutive.damage is not None:
        model = IsotropicDamage(model, damage_parameters(material))
    pe = material.constitutive.permeability_evolution
    if pe is not None:
        from geosimux.constitutive.permeability_evolution import (
            PermeabilityEvolution,
            PermeabilityEvolutionParameters,
        )

        tau = float(pe.tau_seal) if pe.tau_seal else None
        model = PermeabilityEvolution(model, PermeabilityEvolutionParameters(pe.g, tau))
    return model


def _build_base(material: MaterialConfig, *, require_implemented: bool = True) -> ConstitutiveModel:
    """Instantiate the model for ``material.constitutive.level``.

    Raises
    ------
    NotImplementedError
        If the level (or a requested option) is declared but not yet implemented and
        ``require_implemented`` is true.
    """
    c = material.constitutive
    model_cls = LEVELS[c.level]
    if require_implemented and not model_cls.implemented:
        raise NotImplementedError(
            f"constitutive level {c.level} is declared but not implemented "
            f"({getattr(model_cls, 'backlog_item', 'planned')})"
        )
    if c.equivalent_stress != "von_mises" and c.level not in ("L1A", "L2bA"):
        raise NotImplementedError(
            f"equivalent stress {c.equivalent_stress!r}: levels L1A and L2bA only"
        )
    if material.elastic.transverse is not None and c.level not in ("L1A", "L2bA"):
        raise NotImplementedError("transversely isotropic elasticity: levels L1A and L2bA only")
    th_block = material.thermal
    if (
        th_block is not None
        and th_block.skeleton_linear is not None
        and c.level not in ("L1A", "L2bA")
    ):
        raise NotImplementedError("thermal.skeleton_linear: levels L1A and L2bA only")
    elastic = elastic_parameters(material)
    if c.level in ("L1A", "L2bA"):
        return _anisotropic_norton(material, elastic)
    if c.level == "L0":
        return ThermoElastic(elastic)
    poro_ep = PoroCouplingParameters(
        alpha=material.biot_alpha,
        alpha_in=material.poro.alpha_in if material.poro else 1.0,
    )
    if c.level == "MC":
        pb = c.plasticity
        assert pb is not None
        if (
            pb.friction_angle_deg is None
            or pb.dilation_angle_deg is None
            or pb.hardening != "linear"
        ):
            raise ValueError("level MC needs friction and dilation angles and linear hardening")
        mc = MohrCoulombParameters(pb.friction_angle_deg, pb.dilation_angle_deg, pb.cohesion, pb.H)
        return MohrCoulomb(elastic, mc, poro_ep)
    if c.level == "MCC":
        b = c.camclay
        assert b is not None
        cc = (
            CamClayParameters(b.M, b.chi_value, b.p_c0)
            if b.M is not None
            else CamClayParameters.from_friction_angle(
                b.friction_angle_deg or 0.0, b.chi_value, b.p_c0
            )
        )
        if b.regularisation == "gradient":
            return ModifiedCamClay(
                elastic, cc, poro_ep, nonlocal_length=b.length, over_nonlocal=b.over_nonlocal
            )
        return ModifiedCamClay(elastic, cc, poro_ep)
    if c.level == "EP":
        return ElastoPlastic(
            elastic, plasticity_parameters(material), poro_ep, **_nonlocal_plasticity(material)
        )
    assert c.creep is not None
    creep = CreepParameters(c.creep.A, c.creep.n, c.creep.sigma_t, c.creep.Q)
    volumetric = VolumetricCouplingParameters(
        form=c.volumetric.form,
        beta_c=c.volumetric.beta_c,
        beta_c0=c.volumetric.beta_c0,
        sigma_c=c.volumetric.sigma_c if c.volumetric.sigma_c is not None else math.inf,
    )
    poro = PoroCouplingParameters(
        alpha=material.biot_alpha,
        alpha_in=material.poro.alpha_in if material.poro else 1.0,
    )
    kelvin = KelvinParameters(c.kelvin.G_K, c.kelvin.eta_K) if c.kelvin else None
    if c.level in ("L1", "L1P"):
        if kelvin is not None:
            raise NotImplementedError("Kelvin branch: planned")
        if c.level == "L1P":
            return NortonPlastic(
                elastic,
                creep,
                plasticity_parameters(material),
                volumetric,
                poro,
                **_nonlocal_plasticity(material),
            )
        return NortonPerzyna(elastic, creep, volumetric, poro)
    iso = c.isotropic
    isotropic: AdditiveHardeningParameters | MultiplicativeHardeningParameters
    if isinstance(iso, AdditiveIsotropicBlock):
        isotropic = AdditiveHardeningParameters(iso.R0, iso.R_sat, iso.h_R, iso.tau_R, iso.Q_R)
    else:
        assert isinstance(iso, MultiplicativeIsotropicBlock)
        isotropic = MultiplicativeHardeningParameters(
            iso.c,
            iso.r0,
            iso.tau_R,
            iso.Q_R,
            form="exponential" if iso.form == "multiplicative_exponential" else "power",
        )
    kinematic = (
        KinematicHardeningParameters(
            c.kinematic.C_X, c.kinematic.gamma_X, c.kinematic.tau_X, c.kinematic.Q_X
        )
        if c.kinematic
        else None
    )
    hard_cls = (
        LEVELS[c.level.removesuffix("P")]
        if c.level in ("L2aP", "L2bP", "L3aP", "L3bP")
        else model_cls
    )
    hardening_model = hard_cls(  # type: ignore[call-arg]
        elastic,
        creep,
        isotropic=isotropic,
        kinematic=kinematic,
        volumetric=volumetric,
        poro=poro,
        kelvin=kelvin,
    )
    if c.level.endswith("P"):  # Drucker–Prager in series with hardening creep
        return CreepPlastic(
            hardening_model,
            plasticity_parameters(material),
            poro,
            **_nonlocal_plasticity(material),
        )
    return hardening_model
