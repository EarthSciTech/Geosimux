"""Pressure-dependent compaction form β_c(σ''_m) (spec 01 F.13) for L1 and L2b.

Checks: reduction to the constant ratio far above σ_c; no volumetric creep and no pressure
sensitivity under tensile σ''_m; non-negative flow power on both sides; the end-of-step mean
stress solves (G.9) with (F.13); every returned derivative against complex-step and against an
independent central finite-difference ladder (the latter does not rely on analyticity).
"""

from __future__ import annotations

import numpy as np
import pytest

from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.hardening import AdditiveHardening, MultiplicativeHardening
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    AdditiveHardeningParameters,
    CreepParameters,
    MultiplicativeHardeningParameters,
    PoroCouplingParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.radial_return import compaction_return

K, G = 0.6, 0.3
ELASTIC = ThermoElasticParameters(K, G, thermal_expansion=1e-5, t_ref=293.15)
CREEP = CreepParameters(rate_factor=2.0, stress_exponent=2.0, sigma_ref=0.02)
PORO = PoroCouplingParameters(alpha=0.9, alpha_in=1.0)
BETA0, SIGMA_C = 0.5, 3e-4
COMPACTION = VolumetricCouplingParameters("compaction", beta_c0=BETA0, sigma_c=SIGMA_C)
ISO = MultiplicativeHardeningParameters(1.0, 3e-3, 5.0, form="exponential")


def l1(vol=COMPACTION):
    return NortonPerzyna(ELASTIC, CREEP, volumetric=vol, poro=PORO)


def l2b(vol=COMPACTION):
    return MultiplicativeHardening(ELASTIC, CREEP, isotropic=ISO, volumetric=vol, poro=PORO)


MODELS = [pytest.param(l1, id="L1"), pytest.param(l2b, id="L2b")]


def sample(model, n=120, seed=3, compressive=True):
    """Random strains (compression dominant or tension dominant), pressures and states."""
    rng = np.random.default_rng(seed)
    dev = rng.normal(scale=6e-3, size=(n, 3, 3))
    dev = 0.5 * (dev + dev.transpose(0, 2, 1))
    dev -= np.trace(dev, axis1=1, axis2=2)[:, None, None] / 3.0 * np.eye(3)
    vol = rng.uniform(2e-3, 2.5e-2, n) * (-1.0 if compressive else 1.0)
    eps = dev + vol[:, None, None] / 3.0 * np.eye(3)
    p = rng.uniform(0.0, 4e-3, n)
    st = {k: np.array(v, copy=True) for k, v in model.initial_state(n).items()}
    if "r" in st:
        st["r"] = rng.uniform(0.0, 4e-3, n)
    return eps, p, st


def run(model, eps, p, st, dt=0.05, temp=None):
    temp = np.full(len(p), 293.15) if temp is None else temp
    return model.update(ConstitutiveInputs(eps, temp, p, dt), st)


def test_closed_form_root_solves_the_mean_stress_equation():
    rng = np.random.default_rng(0)
    mean_trial = -rng.uniform(-2e-3, 2e-2, 400)
    shift = 0.1 * rng.uniform(0.0, 4e-3, 400)
    dgamma = rng.uniform(0.0, 5e-3, 400)
    out = compaction_return(K, BETA0, SIGMA_C, mean_trial, shift, dgamma)
    pp = -(out.mean + shift)
    g = np.where(pp > 0.0, pp / (pp + SIGMA_C), 0.0)
    assert np.allclose(out.beta_c, -BETA0 * g, rtol=1e-13, atol=1e-16)
    # (G.9): σ'_m = σ'_m,tr − K β_c Δγ
    assert np.allclose(out.mean, mean_trial - K * out.beta_c * dgamma, rtol=1e-12, atol=1e-15)
    assert np.all(out.inv_dh <= 1.0) and np.all(out.inv_dh > 0.0)
    assert np.all(out.beta_c <= 0.0)


@pytest.mark.parametrize("make", MODELS)
def test_reduces_to_constant_ratio_far_above_sigma_c(make):
    tiny = VolumetricCouplingParameters("compaction", beta_c0=BETA0, sigma_c=1e-12)
    const = VolumetricCouplingParameters("constant", beta_c=-BETA0)
    eps, p, st = sample(make())
    a, b = run(make(tiny), eps, p, st), run(make(const), eps, p, st)
    # compare where the constant-ratio state stays compressive (elsewhere the forms must differ)
    mean_b = np.trace(b.stress, axis1=1, axis2=2) / 3.0 + (PORO.alpha_in - PORO.alpha) * p
    ok = mean_b < -1e-3
    assert np.count_nonzero(ok) > 20
    assert np.allclose(a.stress[ok], b.stress[ok], rtol=1e-6, atol=1e-11)
    assert np.allclose(a.tangent[ok], b.tangent[ok], rtol=1e-5, atol=1e-8)
    assert np.allclose(
        a.inelastic_volumetric_increment[ok],
        b.inelastic_volumetric_increment[ok],
        rtol=1e-6,
        atol=1e-13,
    )


@pytest.mark.parametrize("make", MODELS)
def test_no_volumetric_creep_and_no_pressure_sensitivity_in_tension(make):
    model = make()
    eps, p, st = sample(model, compressive=False)
    out = run(model, eps, p * 0.0, st)
    assert np.all(out.dgamma > 0.0)
    assert np.all(out.inelastic_volumetric_increment == 0.0)
    assert np.all(out.dinelastic_volumetric_dpressure == 0.0)
    assert np.all(out.dstress_dpressure == 0.0)
    assert out.admissibility_violations == 0
    assert np.all(out.dissipation >= 0.0)


@pytest.mark.parametrize("make", MODELS)
@pytest.mark.parametrize("compressive", [True, False])
def test_flow_power_is_non_negative(make, compressive):
    model = make()
    eps, p, st = sample(model, n=400, seed=11, compressive=compressive)
    out = run(model, eps, p, st)
    assert out.admissibility_violations == 0
    assert np.all(out.dissipation >= -1e-18)
    if compressive:
        assert np.all(out.inelastic_volumetric_increment <= 0.0)
        assert np.any(out.inelastic_volumetric_increment < 0.0)


def test_constant_ratio_can_violate_where_the_compaction_form_cannot():
    """Tensile σ''_m beyond q/|β_c| with creep: negative flow power for the constant ratio."""
    eps = np.diag([1.2e-3, 1.0e-3, 1.0e-3])[None] * 1.0  # nearly isotropic expansion, small q
    p = np.zeros(1)
    const = l1(VolumetricCouplingParameters("constant", beta_c=-BETA0))
    assert run(const, eps, p, const.initial_state(1)).admissibility_violations == 1
    comp = l1()
    assert run(comp, eps, p, comp.initial_state(1)).admissibility_violations == 0


def test_compaction_form_is_limited_to_l1_and_l2b():
    with pytest.raises(NotImplementedError, match="planned"):
        AdditiveHardening(
            ELASTIC,
            CREEP,
            isotropic=AdditiveHardeningParameters(0.0, 0.01, 1.0, None),
            volumetric=COMPACTION,
        )
    with pytest.raises(ValueError, match="sigma_c"):
        l1(VolumetricCouplingParameters("compaction", beta_c0=0.5))


def _directional(model, eps, p, st, d_eps, d_p, d_t, dt=0.05):
    """Coded directional derivatives of σ' and Δε_v^in along (d_eps, d_p, d_T)."""
    out = run(model, eps, p, st, dt)
    d_sig = (
        np.einsum("nijkl,nkl->nij", out.tangent, d_eps)
        + out.dstress_dpressure * d_p[:, None, None]
        + out.dstress_dtemperature * d_t[:, None, None]
    )
    d_v = (
        np.einsum("nij,nij->n", out.dinelastic_volumetric_dstrain, d_eps)
        + out.dinelastic_volumetric_dpressure * d_p
        + out.dinelastic_volumetric_dtemperature * d_t
    )
    return d_sig, d_v


def _directions(n, seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3, 3))
    return 0.5 * (d + d.transpose(0, 2, 1)), rng.normal(size=n), rng.normal(size=n)


@pytest.mark.parametrize("make", MODELS)
def test_all_derivatives_against_complex_step(make):
    model = make()
    eps, p, st = sample(model)
    d_eps, d_p, d_t = _directions(len(p), 5)
    d_eps, d_p, d_t = d_eps * 1e-3, d_p * 1e-3, d_t * 1.0
    d_sig, d_v = _directional(model, eps, p, st, d_eps, d_p, d_t)
    h = 1e-30
    temp = np.full(len(p), 293.15) + 1j * h * d_t
    pert = model.update(ConstitutiveInputs(eps + 1j * h * d_eps, temp, p + 1j * h * d_p, 0.05), st)
    cs_sig = np.imag(pert.stress) / h
    cs_v = np.imag(pert.inelastic_volumetric_increment) / h
    scale = np.max(np.abs(cs_sig))
    assert np.max(np.abs(d_sig - cs_sig)) <= 1e-9 * scale
    assert np.max(np.abs(d_v - cs_v)) <= 1e-9 * np.max(np.abs(cs_v))


@pytest.mark.parametrize("make", MODELS)
def test_all_derivatives_against_finite_difference_ladder(make):
    """Independent of analyticity: central differences, Richardson-extrapolated."""
    model = make()
    eps, p, st = sample(model, n=60, seed=8)
    d_eps, d_p, d_t = _directions(len(p), 9)
    d_eps, d_p, d_t = d_eps * 1e-3, d_p * 1e-3, d_t * 1.0
    d_sig, d_v = _directional(model, eps, p, st, d_eps, d_p, d_t)

    def central(h):
        t0 = np.full(len(p), 293.15)
        up = run(model, eps + h * d_eps, p + h * d_p, st, temp=t0 + h * d_t)
        dn = run(model, eps - h * d_eps, p - h * d_p, st, temp=t0 - h * d_t)
        return (
            (up.stress - dn.stress) / (2.0 * h),
            (up.inelastic_volumetric_increment - dn.inelastic_volumetric_increment) / (2.0 * h),
        )

    best = np.inf
    for h in (1e-2, 1e-3, 1e-4):
        s1, v1 = central(h)
        s2, v2 = central(h / 2.0)
        fd_sig, fd_v = (4.0 * s2 - s1) / 3.0, (4.0 * v2 - v1) / 3.0
        err = max(
            np.max(np.abs(d_sig - fd_sig)) / np.max(np.abs(fd_sig)),
            np.max(np.abs(d_v - fd_v)) / np.max(np.abs(fd_v)),
        )
        best = min(best, err)
    assert best <= 1e-6


def test_one_sided_derivatives_at_the_tension_boundary():
    """At σ''_m = 0 the update is continuous; ∂Δε_v^in/∂ε_v jumps (C⁰, documented)."""
    model = l1()
    base = np.diag([4e-3, -2e-3, -2e-3])[None]  # pure deviator: σ''_m,tr = 0 at p = 0
    p, st = np.zeros(1), model.initial_state(1)
    h = 1e-7
    eye = np.eye(3)[None] / 3.0
    mid = run(model, base, p, st).inelastic_volumetric_increment
    comp_side = run(model, base - h * eye, p, st).inelastic_volumetric_increment
    comp_half = run(model, base - 0.5 * h * eye, p, st).inelastic_volumetric_increment
    tens_side = run(model, base + h * eye, p, st).inelastic_volumetric_increment
    assert mid[0] == 0.0 and tens_side[0] == 0.0
    # continuous: the compressive-side value vanishes linearly with the distance to the kink
    assert comp_side[0] < 0.0 and abs(comp_half[0] / comp_side[0] - 0.5) < 1e-3
    slope_comp = (mid - comp_side) / h
    slope_tens = (tens_side - mid) / h
    assert slope_tens[0] == 0.0 and slope_comp[0] > 0.0  # derivative jump
