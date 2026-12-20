"""Benchmarks B-A1 … B-A8: transverse isotropy, Hill, Hosford, levels L1A and L2bA."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from geosimux.constitutive.anisotropic_creep import AnisotropicHardening, AnisotropicNorton
from geosimux.constitutive.anisotropy import TransverseIsotropy, frame, hill_projector
from geosimux.constitutive.equivalent_stress import EquivalentStress, Hill, Hosford
from geosimux.constitutive.hardening import MultiplicativeHardening
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    CreepParameters,
    MultiplicativeHardeningParameters,
    ThermoElasticParameters,
)
from geosimux.core.tensors import (
    I4_SYM,
    contract42,
    dev,
    isotropic_stiffness,
    von_mises,
)
from geosimux.driver.material_point import ControlMode, MaterialPointDriver
from geosimux.loading.waveforms import Constant
from geosimux.verification.nonlocal_benchmarks import _update
from geosimux.verification.plasticity_benchmarks import T_REF, _run, triaxial
from geosimux.verification.result import BenchmarkResult

EL = ThermoElasticParameters(5e9, 3e9, 3e-5, T_REF)
CREEP = CreepParameters(1e-12, 3.0, 0.5e6, 40e3)
AXIS = (0.3, 0.2, 0.93)
HILL_COEF = (0.3, 0.3, 0.7, 2.0, 2.0, 2.0)
RNG_SEED = 20261107


def _rand_dev(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, 3, 3)) * 1e6
    return np.asarray(dev(0.5 * (a + np.swapaxes(a, 1, 2))))


def _fd_measure(m: EquivalentStress, xi: np.ndarray) -> tuple[float, float]:
    # Step 1e-5 of the stress scale: a 1e-3 Pa step was round-off dominated for Hosford a = 8
    # (error ∝ 1/h, 1.3e-6 at 1e-3 Pa, 1e-10 at 10 Pa); changed after the first run, 2026-11-07
    h = 1e-5 * float(np.max(np.abs(xi)))
    n_an = m.direction(xi)
    d_an = m.direction_derivative(xi)
    fd_n = np.zeros_like(n_an)
    fd_d = np.zeros_like(d_an)
    for i in range(3):
        for j in range(i, 3):
            e = np.zeros((3, 3))
            e[i, j] = e[j, i] = 0.5 * h if i != j else h
            qp, qm = m.value(xi + e), m.value(xi - e)
            # a symmetric perturbation of ξ_ij and ξ_ji probes N_ij + N_ji = 2 N_ij off-diagonal,
            # with the step halved there: the quotient is N_ij in both cases
            fd_n[:, i, j] = fd_n[:, j, i] = (qp - qm) / (2 * h)
            npl, nmi = m.direction(xi + e), m.direction(xi - e)
            fd_d[:, :, :, i, j] = fd_d[:, :, :, j, i] = (npl - nmi) / (2 * h)
    d_sym = 0.5 * (d_an + np.swapaxes(d_an, 3, 4))
    # on deviatoric inputs only the deviatoric projection of ∂N/∂ξ is probed
    from geosimux.core.tensors import I4_DEV

    d_dev = np.einsum("nijab,abkl->nijkl", d_sym, I4_DEV)
    fd_dev = np.einsum("nijab,abkl->nijkl", fd_d, I4_DEV)
    en = float(np.max(np.abs(fd_n - n_an)) / np.max(np.abs(n_an)))
    ed = float(np.max(np.abs(fd_dev - d_dev)) / np.max(np.abs(d_dev)))
    return en, ed


# ----------------------------------------------------------------------------- B-A1
def ba1_transverse_isotropy() -> BenchmarkResult:
    e, nu = 6e9, 0.25
    g = e / (2.0 * (1.0 + nu))
    iso = TransverseIsotropy(e, e, nu, nu, g, AXIS)
    c_iso = isotropic_stiffness(e / (3.0 * (1.0 - 2.0 * nu)), g)
    err_iso = float(np.max(np.abs(iso.stiffness() - c_iso)) / np.max(np.abs(c_iso)))
    ti = TransverseIsotropy(8e9, 4e9, 0.2, 0.25, 1.5e9, AXIS)
    cs = np.einsum("ijab,abkl->ijkl", ti.stiffness(), ti.compliance())
    err_inv = float(np.max(np.abs(cs - I4_SYM)))
    rng = np.random.default_rng(RNG_SEED)
    q_, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    eps = 1e-3 * np.array([[1.0, 0.2, -0.1], [0.2, -0.5, 0.3], [-0.1, 0.3, 0.7]])
    sig = contract42(ti.stiffness()[None], eps[None])[0]
    rot_axis = tuple(q_ @ frame(AXIS)[:, 2])
    ti_r = TransverseIsotropy(8e9, 4e9, 0.2, 0.25, 1.5e9, rot_axis)
    sig_r = contract42(ti_r.stiffness()[None], (q_ @ eps @ q_.T)[None])[0]
    err_rot = float(np.max(np.abs(sig_r - q_ @ sig @ q_.T)) / np.max(np.abs(sig)))
    rejected = False
    try:
        TransverseIsotropy(8e9, 1e9, 0.3, 0.6, 1e9)
    except ValueError:
        rejected = True
    err = max(err_iso, err_inv, err_rot)
    return BenchmarkResult(
        "B-A1",
        "Transverse isotropy: isotropic limit, ℂ:𝕊 = 𝕀, rotation invariance, admissibility",
        "max relative error",
        err,
        1e-12,
        bool(err <= 1e-12 and rejected),
        {"isotropic": err_iso, "inverse": err_inv, "rotation": err_rot, "rejects": rejected},
    )


# ----------------------------------------------------------------------------- B-A2
def ba2_hosford() -> BenchmarkResult:
    rng = np.random.default_rng(RNG_SEED)
    xi = _rand_dev(rng, 200)
    err_vm = float(np.max(np.abs(Hosford(2.0).value(xi) - von_mises(xi)) / von_mises(xi)))
    h8 = Hosford(8.0)
    err_hom = float(np.max(np.abs(h8.value(3.7 * xi) - 3.7 * h8.value(xi)) / h8.value(xi)))
    viol = 0
    for a in (1.0, 4.0, 8.0, 20.0):
        m = Hosford(a)
        x, y = _rand_dev(rng, 1000), _rand_dev(rng, 1000)
        viol += int(
            np.count_nonzero(m.value(0.5 * (x + y)) > 0.5 * (m.value(x) + m.value(y)) * (1 + 1e-12))
        )
    en, ed = _fd_measure(h8, _rand_dev(rng, 20))
    err = max(err_vm, err_hom)
    ok = err <= 1e-12 and viol == 0 and max(en, ed) <= 1e-6
    return BenchmarkResult(
        "B-A2",
        "Hosford: von Mises at a = 2, homogeneity, convexity, N and ∂N/∂ξ vs FD",
        "max relative error (von Mises limit, homogeneity)",
        err,
        1e-12,
        bool(ok),
        {
            "von_mises": err_vm,
            "homogeneity": err_hom,
            "convexity_violations": viol,
            "fd_direction": en,
            "fd_derivative": ed,
        },
    )


# ----------------------------------------------------------------------------- B-A3
def ba3_hill() -> BenchmarkResult:
    rng = np.random.default_rng(RNG_SEED + 1)
    xi = _rand_dev(rng, 200)
    hv = Hill(hill_projector(0.5, 0.5, 0.5, 1.5, 1.5, 1.5, AXIS))
    err_vm = float(np.max(np.abs(hv.value(xi) - von_mises(xi)) / von_mises(xi)))
    p = hill_projector(*HILL_COEF, axis=AXIS)
    err_pi = float(np.max(np.abs(np.einsum("ijkk->ij", p))))
    en, ed = _fd_measure(Hill(p), _rand_dev(rng, 20))
    err = max(err_vm, err_pi)
    return BenchmarkResult(
        "B-A3",
        "Hill: von Mises for isotropic coefficients, P:I = 0, N and ∂N/∂ξ vs FD",
        "max relative error",
        err,
        1e-12,
        bool(err <= 1e-12 and max(en, ed) <= 1e-6),
        {
            "von_mises": err_vm,
            "pressure_insensitivity": err_pi,
            "fd_direction": en,
            "fd_derivative": ed,
        },
    )


# ----------------------------------------------------------------------------- B-A4
def ba4_reduction() -> BenchmarkResult:
    iso = AnisotropicNorton(
        EL, isotropic_stiffness(5e9, 3e9), CREEP, Hill(hill_projector(0.5, 0.5, 0.5, 1.5, 1.5, 1.5))
    )
    a = triaxial(NortonPerzyna(EL, CREEP), -0.01, 100, t_end=86400.0)
    b = triaxial(iso, -0.01, 100, t_end=86400.0)
    sa, sb = a.array("effective_stress"), b.array("effective_stress")
    err = float(np.max(np.abs(sa - sb)) / np.max(np.abs(sa)))
    return BenchmarkResult(
        "B-A4",
        "L1A with isotropic stiffness and isotropic Hill equals L1",
        "max relative stress difference over a drained triaxial creep path",
        err,
        1e-10,
        err <= 1e-10,
        {"gamma_end": float(b.array("gamma")[-1])},
    )


# ----------------------------------------------------------------------------- B-A5
def ba5_tangent() -> BenchmarkResult:
    ti = TransverseIsotropy(8e9, 4e9, 0.2, 0.25, 1.5e9, AXIS)
    cases: dict[str, dict[str, float]] = {}
    for name, meas in (
        ("TI_Hill", Hill(hill_projector(*HILL_COEF, axis=AXIS))),
        ("TI_Hosford8", Hosford(8.0)),
    ):
        m = AnisotropicNorton(EL, ti.stiffness(), CREEP, meas)
        st = {"eps_cr": np.diag([1e-4, 1e-4, -2e-4]), "gamma": np.array(2e-4)}
        eps = np.diag([1e-3, -0.5e-3, -6e-3]) + 3e-4 * np.array(
            [[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]]
        )

        def up(e: np.ndarray, t: float = 330.0, mm: Any = m, ss: Any = st) -> Any:
            return _update(mm, e, ss, t, 0.0, 3600.0, None)

        b = up(eps)
        h = 1e-9
        fd = np.zeros((3, 3, 3, 3))
        for i in range(3):
            for j in range(i, 3):
                de = np.zeros((3, 3))
                de[i, j] = de[j, i] = 0.5 * h if i != j else h
                fd[:, :, i, j] = fd[:, :, j, i] = (
                    up(eps + de).stress[0] - up(eps - de).stress[0]
                ) / (2 * h)
        t_ = b.tangent[0]
        ts = 0.5 * (t_ + np.swapaxes(t_, 2, 3))
        fdt = (up(eps, 330.001).stress[0] - up(eps, 329.999).stress[0]) / 0.002
        cases[name] = {
            "tangent": float(np.max(np.abs(fd - ts)) / np.max(np.abs(ts))),
            "dstress_dT": float(
                np.max(np.abs(fdt - b.dstress_dtemperature[0]))
                / np.max(np.abs(b.dstress_dtemperature[0]))
            ),
            "creeping": float(b.dgamma[0] > 0.0),
        }
    worst = max(v for c in cases.values() for k, v in c.items() if k != "creeping")
    creeping = all(c["creeping"] > 0.0 for c in cases.values())
    return BenchmarkResult(
        "B-A5",
        "L1A tangent and dσ′/dT vs central differences (TI + Hill, TI + Hosford)",
        "max relative error",
        worst,
        1e-6,
        bool(worst <= 1e-6 and creeping),
        {"cases": cases},
    )


# ----------------------------------------------------------------------------- B-A6
def ba6_uniaxial_creep_rate() -> BenchmarkResult:
    f, g, *_ = HILL_COEF
    ti = TransverseIsotropy(8e9, 4e9, 0.2, 0.25, 1.5e9)  # axis e_z
    model = AnisotropicNorton(EL, ti.stiffness(), CREEP, Hill(hill_projector(*HILL_COEF)))
    sig = -10e6
    control: dict[str, ControlMode] = dict.fromkeys(("xx", "yy", "zz", "yz", "xz", "xy"), "stress")
    ch: dict[str, Any] = {f"stress.{c}": Constant(0.0) for c in ("xx", "yy", "yz", "xz", "xy")}
    ch["stress.zz"] = Constant(sig)
    drv = MaterialPointDriver(model, control, ch, reference_temperature=T_REF)
    times = np.linspace(0.0, 10 * 86400.0, 201)
    res = _run(drv, times)
    eps_cr = res.array("eps_cr")[:, 2, 2]
    rate_num = (eps_cr[-1] - eps_cr[-2]) / (times[-1] - times[-2])
    q = abs(sig) * math.sqrt(f + g)
    theta = 1.0  # T = T_ref
    rate_ref = (
        -CREEP.rate_factor
        * theta
        * ((q - CREEP.threshold) / CREEP.sigma_ref) ** CREEP.stress_exponent
        * (f + g)
        * abs(sig)
        / q
    )
    err = abs(rate_num - rate_ref) / abs(rate_ref)
    return BenchmarkResult(
        "B-A6",
        "L1A uniaxial stress along the axis: Hill creep rate closed form",
        "relative error of the axial creep rate",
        float(err),
        1e-8,
        bool(err <= 1e-8),
        {"rate_numeric": float(rate_num), "rate_reference": float(rate_ref)},
    )


# ----------------------------------------------------------------------------- B-A7
def ba7_l2ba_reduction() -> BenchmarkResult:
    """L2bA with isotropic stiffness and von Mises (isotropic Hill) equals L2b (both forms)."""
    errs = {}
    for form, r0 in (("power", 5e-4), ("exponential", 4e-4)):
        iso = MultiplicativeHardeningParameters(
            2.0 if form == "power" else 1.0, r0, None, form=form
        )
        hill = Hill(hill_projector(0.5, 0.5, 0.5, 1.5, 1.5, 1.5))
        a = triaxial(MultiplicativeHardening(EL, CREEP, isotropic=iso), -0.01, 100, t_end=86400.0)
        b = triaxial(
            AnisotropicHardening(EL, isotropic_stiffness(5e9, 3e9), CREEP, hill, iso),
            -0.01,
            100,
            t_end=86400.0,
        )
        sa, sb = a.array("effective_stress"), b.array("effective_stress")
        errs[form] = float(np.max(np.abs(sa - sb)) / np.max(np.abs(sa)))
    worst = max(errs.values())
    return BenchmarkResult(
        "B-A7",
        "L2bA with isotropic stiffness and isotropic Hill equals L2b (power, exponential)",
        "max relative stress difference over a drained triaxial creep path",
        worst,
        1e-8,
        worst <= 1e-8,
        {"forms": errs},
    )


# ----------------------------------------------------------------------------- B-A8
def ba8_l2ba_tangent() -> BenchmarkResult:
    ti = TransverseIsotropy(8e9, 4e9, 0.2, 0.25, 1.5e9, AXIS)
    cases: dict[str, dict[str, float]] = {}
    for form in ("power", "exponential"):
        iso = MultiplicativeHardeningParameters(
            2.0 if form == "power" else 1.0, 5e-4, None, form=form
        )
        m = AnisotropicHardening(
            EL, ti.stiffness(), CREEP, Hill(hill_projector(*HILL_COEF, axis=AXIS)), iso
        )
        st = {
            "eps_cr": np.diag([1e-4, 1e-4, -2e-4]),
            "gamma": np.array(3e-4),
            "r": np.array(3e-4),
        }
        eps = np.diag([1e-3, -0.5e-3, -6e-3]) + 3e-4 * np.array(
            [[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]]
        )

        def up(e: np.ndarray, t: float = 330.0, mm: Any = m, ss: Any = st) -> Any:
            return _update(mm, e, ss, t, 0.0, 3600.0, None)

        b = up(eps)
        h = 1e-9
        fd = np.zeros((3, 3, 3, 3))
        for i in range(3):
            for j in range(i, 3):
                de = np.zeros((3, 3))
                de[i, j] = de[j, i] = 0.5 * h if i != j else h
                fd[:, :, i, j] = fd[:, :, j, i] = (
                    up(eps + de).stress[0] - up(eps - de).stress[0]
                ) / (2 * h)
        t_ = b.tangent[0]
        ts = 0.5 * (t_ + np.swapaxes(t_, 2, 3))
        fdt = (up(eps, 330.001).stress[0] - up(eps, 329.999).stress[0]) / 0.002
        cases[form] = {
            "tangent": float(np.max(np.abs(fd - ts)) / np.max(np.abs(ts))),
            "dstress_dT": float(
                np.max(np.abs(fdt - b.dstress_dtemperature[0]))
                / np.max(np.abs(b.dstress_dtemperature[0]))
            ),
            "creeping": float(b.dgamma[0] > 0.0),
            "r_end": float(b.state["r"][0]),
        }
    worst = max(c[k] for c in cases.values() for k in ("tangent", "dstress_dT"))
    creeping = all(c["creeping"] > 0.0 for c in cases.values())
    return BenchmarkResult(
        "B-A8",
        "L2bA tangent and dσ′/dT vs central differences (TI + Hill, both forms, hardened state)",
        "max relative error",
        worst,
        1e-6,
        bool(worst <= 1e-6 and creeping),
        {"cases": cases},
    )


ANISOTROPY_REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "B-A1": ba1_transverse_isotropy,
    "B-A2": ba2_hosford,
    "B-A3": ba3_hill,
    "B-A4": ba4_reduction,
    "B-A5": ba5_tangent,
    "B-A6": ba6_uniaxial_creep_rate,
    "B-A7": ba7_l2ba_reduction,
    "B-A8": ba8_l2ba_tangent,
}
