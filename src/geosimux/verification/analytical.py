"""Closed-form reference solutions (spec 01 §11, §B.1, §H.5).

Material point (constant temperature; ``theta`` is the Arrhenius factor Θ_c):

* :func:`norton_constant_stress_gamma`       — B-01a
* :func:`linear_hardening_gamma`             — B-01b, eq. (11.1)
* :func:`multiplicative_hardening_gamma`     — B-01c, eq. (11.2)
* :func:`norton_relaxation_q`                — B-02, eq. (11.3)
* :func:`linear_kinematic_back_stress`,
  :func:`linear_kinematic_reverse_strain`    — eq. (11.4)
* :func:`linear_kinematic_piecewise`         — B-03a, the linear limit under ramped loading
* :func:`static_recovery`                    — B-03b, eq. (D.14)

Poroelasticity (signs: load magnitudes positive in compression, p compression positive):

* :func:`terzaghi_pressure`  — B-08, B-23, 1D consolidation, drained at z = 0, impermeable at z = H
* :func:`mandel_pressure`    — B-09, Mandel's problem (plane strain)
* :func:`mandel_reduced_pressure` — B-09 second reference (reduced 1D system)
* :func:`cryer_reduced_pressure` — B-10, Cryer's sphere (reduced radial system)

Elasticity and heat in 3D: :func:`lame_sphere_radial_displacement`,
:func:`lame_sphere_hoop_stress` (B-21), :func:`cube_mode_temperature` (B-22).

Kirsch circular opening (B-06): :func:`kirsch_stress_polar`,
:func:`kirsch_displacement_polar`, :func:`kirsch_stress_cartesian`. Thermo-poroelastic point
heat source (B-11): :class:`PointHeatSource`.

References: Biot (1941) doi:10.1063/1.1712886; the Mandel solution in the form given by
Abousleiman et al. (1996) and Cheng (2016, *Poroelasticity*, Springer) — to be cross-checked
against a second source before B-09 is used as a hard gate.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq

from geosimux.core.tensors import FloatArray

SIGMA_REF = 1.0e6


def norton_constant_stress_gamma(
    t: ArrayLike,
    A: float,
    n: float,
    q: float,
    sigma_t: float = 0.0,
    sigma_ref: float = SIGMA_REF,
    theta: float = 1.0,
) -> FloatArray:
    """γ(t) = A Θ ⟨(q − σ_t)/σ_ref⟩ⁿ t at constant equivalent stress."""
    over = max(q - sigma_t, 0.0) / sigma_ref
    return A * theta * over**n * np.asarray(t, dtype=float)


def linear_hardening_gamma(
    t: ArrayLike,
    A: float,
    h_R: float,
    q: float,
    sigma_ref: float = SIGMA_REF,
    theta: float = 1.0,
) -> FloatArray:
    """Eq. (11.1): n = 1, R = h_R γ, no recovery: γ = (q/h_R)[1 − exp(−AΘh_R t/σ_ref)]."""
    return q / h_R * (1.0 - np.exp(-A * theta * h_R / sigma_ref * np.asarray(t, dtype=float)))


def multiplicative_hardening_gamma(
    t: ArrayLike,
    A: float,
    n: float,
    c: float,
    r0: float,
    q: float,
    sigma_ref: float = SIGMA_REF,
    theta: float = 1.0,
) -> FloatArray:
    """Eq. (11.2): γ = r₀[(1 + (c+1)AΘ(q/σ_ref)ⁿ t / r₀)^{1/(c+1)} − 1]."""
    tt = np.asarray(t, dtype=float)
    return r0 * (
        (1.0 + (c + 1.0) * A * theta * (q / sigma_ref) ** n * tt / r0) ** (1.0 / (c + 1.0)) - 1.0
    )


def norton_relaxation_q(
    t: ArrayLike,
    q0: float,
    G: float,
    A: float,
    n: float,
    sigma_ref: float = SIGMA_REF,
    theta: float = 1.0,
) -> FloatArray:
    """Eq. (11.3): pure-shear relaxation at fixed total strain, σ_t = 0."""
    tt = np.asarray(t, dtype=float)
    if n == 1.0:
        return q0 * np.exp(-3.0 * G * A * theta * tt / sigma_ref)
    return (q0 ** (1.0 - n) + (n - 1.0) * 3.0 * G * A * theta / sigma_ref**n * tt) ** (
        1.0 / (1.0 - n)
    )


def linear_kinematic_back_stress(
    t: ArrayLike,
    sigma: float,
    A: float,
    C_X: float,
    sigma_ref: float = SIGMA_REF,
    theta: float = 1.0,
) -> FloatArray:
    """Eq. (11.4): uniaxial axial back-stress measure x(t) under constant σ from x(0) = 0."""
    tau = sigma_ref / (A * theta * C_X)
    return sigma * (1.0 - np.exp(-np.asarray(t, dtype=float) / tau))


def linear_kinematic_reverse_strain(
    t_after: ArrayLike,
    sigma_after: float,
    x_at_drop: float,
    A: float,
    C_X: float,
    sigma_ref: float = SIGMA_REF,
    theta: float = 1.0,
) -> FloatArray:
    """Creep strain accumulated a time ``t_after`` after a stress drop (negative = reverse)."""
    tau = sigma_ref / (A * theta * C_X)
    return (sigma_after - x_at_drop) / C_X * (1.0 - np.exp(-np.asarray(t_after, dtype=float) / tau))


def linear_kinematic_piecewise(
    t: ArrayLike,
    knot_times: ArrayLike,
    knot_stresses: ArrayLike,
    tau: float,
    x0: float = 0.0,
) -> FloatArray:
    """Exact solution of ẋ = (σ(t) − x)/τ with σ(t) piecewise linear through the knots.

    The linear limit of L3 (B-03a): ``x`` is the axial back-stress measure, ``x/C_X`` the axial
    creep strain. On a segment σ = a + b(t − t₀) the solution is
    ``x = a + b(t − t₀) − bτ + (x₀ − a + bτ) e^{−(t − t₀)/τ}``; for steps (zero-length ramps)
    it reduces to (11.4). ``σ`` is held constant after the last knot.
    """
    tk = np.asarray(knot_times, dtype=float)
    sk = np.asarray(knot_stresses, dtype=float)
    times = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.empty_like(times)
    for i, ti in enumerate(times):
        x, t_prev = x0, tk[0]
        for k in range(len(tk)):
            t_next = tk[k + 1] if k + 1 < len(tk) else np.inf
            a = sk[k]
            b = (sk[k + 1] - sk[k]) / (t_next - tk[k]) if k + 1 < len(tk) else 0.0
            t_stop = min(ti, t_next)
            if t_stop > t_prev:
                u = (t_stop - t_prev) / tau
                gain = -math.expm1(-u)  # 1 − e^{−u}, without cancellation
                x = x * (1.0 - gain) + a * gain + b * tau * (u - gain)
                t_prev = t_stop
            if ti <= t_next:
                break
        out[i] = x
    return out


def static_recovery(t_d: ArrayLike, R_i: float, R0: float, tau_R: float) -> FloatArray:
    """Eq. (D.14): R(t_d) = R₀ + (R_i − R₀) exp(−t_d/τ_R)."""
    return R0 + (R_i - R0) * np.exp(-np.asarray(t_d, dtype=float) / tau_R)


def l2a_steady_state(
    q: float,
    A: float,
    n: float,
    R0: float,
    R_sat: float,
    h_R: float,
    tau_R: float,
    sigma_t: float = 0.0,
    sigma_ref: float = SIGMA_REF,
    theta_c: float = 1.0,
    theta_r: float = 1.0,
) -> tuple[float, float]:
    """Eq. (D.12): L2a hardening–recovery balance at constant q, m_R = 1.

    Solves ``h_R(1 − R_st/ΔR) γ̇(R_st) = (Θ_R/τ_R) R_st`` with
    ``γ̇ = AΘ_c⟨(q − R₀ − R_st − σ_t)/σ_ref⟩ⁿ`` by bracketed root finding (independent of the
    material-point code). Returns ``(R_st,ss, γ̇_ss)``.
    """
    delta_r = R_sat - R0
    over_max = q - R0 - sigma_t
    if over_max <= 0.0:
        return 0.0, 0.0

    def rate(r_st: float) -> float:
        return A * theta_c * max((q - R0 - r_st - sigma_t) / sigma_ref, 0.0) ** n

    def balance(r_st: float) -> float:
        return h_R * (1.0 - r_st / delta_r) * rate(r_st) - theta_r / tau_R * r_st

    upper = min(delta_r, over_max)
    r_ss = float(brentq(balance, 0.0, upper, xtol=1e-12 * upper, rtol=1e-15, maxiter=500))
    return r_ss, rate(r_ss)


# ----------------------------------------------------------------------------- elasticity, heat
def lame_coefficients(pressure: float, r_inner: float, r_outer: float) -> tuple[float, float]:
    """A, B of σ_rr = A − B/r², σ_θθ = A + B/r² for internal pressure, free outer surface.

    σ_rr(r_inner) = −pressure, σ_rr(r_outer) = 0 (tension-positive stress, pressure > 0
    compressive). Lamé's thick-walled cylinder (Timoshenko & Goodier, *Theory of Elasticity*,
    3rd ed., 1970, two-dimensional problems in polar coordinates).
    """
    a2, b2 = r_inner**2, r_outer**2
    return pressure * a2 / (b2 - a2), pressure * a2 * b2 / (b2 - a2)


def lame_radial_displacement(
    r: ArrayLike, pressure: float, r_inner: float, r_outer: float, G: float, nu: float
) -> FloatArray:
    """Plane-strain radial displacement u_r = [(1 − 2ν) A r + B/r] / (2G)."""
    rr = np.asarray(r, dtype=float)
    A, B = lame_coefficients(pressure, r_inner, r_outer)
    return ((1.0 - 2.0 * nu) * A * rr + B / rr) / (2.0 * G)


def lame_hoop_stress(r: ArrayLike, pressure: float, r_inner: float, r_outer: float) -> FloatArray:
    """σ_θθ(r) = A + B/r² (tension-positive)."""
    rr = np.asarray(r, dtype=float)
    A, B = lame_coefficients(pressure, r_inner, r_outer)
    return A + B / rr**2


def slab_temperature(
    x: ArrayLike,
    t: float,
    T_initial: float,
    T_surface: float,
    thickness: float,
    diffusivity: float,
    n_terms: int = 400,
) -> FloatArray:
    """Slab 0 ≤ x ≤ L, T(0, t) = T_s for t > 0, ∂T/∂x(L, t) = 0, T(x, 0) = T_i.

    T = T_s + (T_i − T_s)·(4/π) Σ sin(k_m x)/(2m+1) · exp(−k_m² κ t), k_m = (2m+1)π/(2L)
    (Carslaw & Jaeger, *Conduction of Heat in Solids*, 2nd ed., 1959, ch. III: the slab).
    The series is the same as Terzaghi's (:func:`terzaghi_pressure`) with p₀ → T_i − T_s and
    c_v → κ.
    """
    xx = np.asarray(x, dtype=float)
    if t <= 0.0:
        return np.where(xx > 0.0, T_initial, T_surface)
    m = np.arange(n_terms)[:, None]
    k = (2 * m + 1) * math.pi / (2.0 * thickness)
    terms = np.sin(k * xx[None, :]) / (2 * m + 1) * np.exp(-(k**2) * diffusivity * t)
    return T_surface + (T_initial - T_surface) * 4.0 / math.pi * terms.sum(axis=0)


def lame_sphere_radial_displacement(
    r: ArrayLike, pressure: float, r_inner: float, r_outer: float, K: float, G: float
) -> FloatArray:
    """Hollow sphere, internal pressure, free outer surface (B-21).

    u_r = P a³/(b³ − a³) [r/(3K) + b³/(4G r²)], from u = C₁r + C₂/r² with
    σ_rr = 3KC₁ − 4GC₂/r³, σ_rr(a) = −P, σ_rr(b) = 0 (Timoshenko & Goodier 1970, §141).
    """
    rr = np.asarray(r, dtype=float)
    a3, b3 = r_inner**3, r_outer**3
    return pressure * a3 / (b3 - a3) * (rr / (3.0 * K) + b3 / (4.0 * G * rr**2))


def lame_sphere_hoop_stress(
    r: ArrayLike, pressure: float, r_inner: float, r_outer: float
) -> FloatArray:
    """σ_θθ = σ_φφ = P a³/(b³ − a³) [1 + b³/(2r³)] (tension-positive)."""
    rr = np.asarray(r, dtype=float)
    a3, b3 = r_inner**3, r_outer**3
    return pressure * a3 / (b3 - a3) * (1.0 + b3 / (2.0 * rr**3))


def cube_mode_temperature(
    x: ArrayLike, t: float, T0: float, dT: float, diffusivity: float, length: float = 1.0
) -> FloatArray:
    """T = T₀ + ΔT e^(−3π²κt/L²) sin(πx/L) sin(πy/L) sin(πz/L), T = T₀ on the cube faces (B-22).

    ``x`` has shape (3, n). The product of slab eigenmodes is an exact solution of
    ρc ∂T/∂t = λ∇²T with κ = λ/(ρc).
    """
    xx = np.asarray(x, dtype=float)
    k = math.pi / length
    mode = np.sin(k * xx[0]) * np.sin(k * xx[1]) * np.sin(k * xx[2])
    return T0 + dT * math.exp(-3.0 * k**2 * diffusivity * t) * mode


# ----------------------------------------------------------------------------- poroelasticity
def biot_undrained_parameters(K: float, G: float, alpha: float, M: float) -> dict[str, float]:
    """Undrained bulk modulus K_u, Skempton B, drained and undrained Poisson ratios."""
    k_u = K + alpha**2 * M
    return {
        "K_u": k_u,
        "B": alpha * M / k_u,
        "nu": (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G)),
        "nu_u": (3.0 * k_u - 2.0 * G) / (2.0 * (3.0 * k_u + G)),
    }


def consolidation_coefficient(mobility: float, M: float, alpha: float, M_c: float) -> float:
    """c_v = (k/μ) / (1/M + α²/M_c) [m²/s] (spec 01 H.5); ``mobility`` = k/μ_f."""
    return mobility / (1.0 / M + alpha**2 / M_c)


def mandel_consolidation_coefficient(
    mobility: float, G: float, B: float, nu: float, nu_u: float
) -> float:
    """Mandel's c = 2κB²G(1−ν)(1+ν_u)² / [9(1−ν_u)(ν_u−ν)].

    Equals :func:`consolidation_coefficient` for consistent parameters.
    """
    return (
        2.0
        * mobility
        * B**2
        * G
        * (1.0 - nu)
        * (1.0 + nu_u) ** 2
        / (9.0 * (1.0 - nu_u) * (nu_u - nu))
    )


def terzaghi_initial_pressure(load: float, alpha: float, M: float, M_c: float) -> float:
    """Undrained oedometric response to a compressive load: p₀ = αM σ_L / (M_c + α²M)."""
    return alpha * M * load / (M_c + alpha**2 * M)


def terzaghi_pressure(
    z: ArrayLike, t: float, p0: float, height: float, c_v: float, n_terms: int = 400
) -> FloatArray:
    """1D consolidation; ``z`` measured from the drained boundary (p = 0 there)."""
    zz = np.asarray(z, dtype=float)
    if t <= 0.0:
        return np.where(zz > 0.0, p0, 0.0)
    m = np.arange(n_terms)[:, None]
    k = (2 * m + 1) * math.pi / (2.0 * height)
    terms = np.sin(k * zz[None, :]) / (2 * m + 1) * np.exp(-(k**2) * c_v * t)
    return 4.0 * p0 / math.pi * terms.sum(axis=0)


def mandel_roots(nu: float, nu_u: float, n_roots: int) -> FloatArray:
    """Positive roots of tan α = [(1−ν)/(ν_u−ν)] α, one in (0, π/2) and one in (iπ, iπ+π/2)."""
    if not nu_u > nu:
        raise ValueError("Mandel's problem requires nu_u > nu")
    kk = (1.0 - nu) / (nu_u - nu)

    def g(a: float) -> float:
        return math.sin(a) - kk * a * math.cos(a)

    eps = 1e-12
    roots = [brentq(g, eps, 0.5 * math.pi - eps, xtol=1e-15, rtol=1e-15)]
    for i in range(1, n_roots):
        lo, hi = i * math.pi + eps, i * math.pi + 0.5 * math.pi - eps
        roots.append(brentq(g, lo, hi, xtol=1e-15, rtol=1e-15))
    return np.asarray(roots)


def mandel_pressure(
    x: ArrayLike,
    t: float,
    force_per_length: float,
    half_width: float,
    B: float,
    nu: float,
    nu_u: float,
    c: float,
    n_roots: int = 400,
) -> FloatArray:
    """Pore pressure in Mandel's problem; ``x`` from the centre (0 ≤ x ≤ a).

    p(x,t) = 2p₀ Σ sinαᵢ/(αᵢ − sinαᵢcosαᵢ) [cos(αᵢx/a) − cosαᵢ] exp(−αᵢ²ct/a²),
    p₀ = F B (1+ν_u)/(3a), with F the compressive force per unit length on each plate.
    """
    a = half_width
    p0 = force_per_length * B * (1.0 + nu_u) / (3.0 * a)
    xx = np.asarray(x, dtype=float)
    if t <= 0.0:
        return np.full_like(xx, p0)
    al = mandel_roots(nu, nu_u, n_roots)[:, None]
    coef = np.sin(al) / (al - np.sin(al) * np.cos(al))
    terms = coef * (np.cos(al * xx[None, :] / a) - np.cos(al)) * np.exp(-(al**2) * c * t / a**2)
    return 2.0 * p0 * terms.sum(axis=0)


def mandel_reduced_pressure(
    x: ArrayLike,
    times: ArrayLike,
    sigma0: float,
    half_width: float,
    K: float,
    G: float,
    alpha: float,
    M: float,
    mobility: float,
    n_elements: int = 2000,
) -> FloatArray:
    """Mandel pressure from the reduced 1D system, a reference independent of the series.

    Derived directly from the governing equations (spec 01 A.3, A.6) under Mandel's exact
    kinematics: rigid frictionless plate (ε_yy = ε(t) uniform), σ_xy = 0, and hence σ_xx ≡ 0
    (equilibrium in x with a traction-free face at x = a). With M_c = λ + 2G:

        ε_xx = (αp − λε)/M_c,   σ_yy = −k₂ p + k₁ ε,   k₁ = 2G(M_c + λ)/M_c,  k₂ = 2Gα/M_c,
        plate force:  k₁ a ε = −σ₀ a + k₂ ∫₀ᵃ p dx,
        mass:         C ∂p/∂t + k₂ ε̇ − κ ∂²p/∂x² = 0,   C = 1/M + α²/M_c,

    so C ṗ + (k₂²/(k₁ a)) ∫ṗ dx − κ p″ = 0 with p′(0) = 0, p(a) = 0, and the undrained start
    p(x, 0⁺) = k₂ σ₀ / (k₁ C + k₂²). Space: linear finite elements with ``n_elements`` cells.
    Time: exact, by the generalised eigen-decomposition of (K, C·M + (k₂²/(k₁a)) m mᵀ), so the
    only error is the O(h²) spatial one.

    Returns the pressure, shape (len(times), len(x)), compression-positive, for loading σ₀ > 0
    (compressive) applied at t = 0.
    """
    from scipy.linalg import eigh

    a = half_width
    lam = K - 2.0 * G / 3.0
    Mc = lam + 2.0 * G
    k1 = 2.0 * G * (Mc + lam) / Mc
    k2 = 2.0 * G * alpha / Mc
    C = 1.0 / M + alpha**2 / Mc
    p0 = k2 * sigma0 / (k1 * C + k2**2)
    n = n_elements
    h = a / n
    nodes = np.linspace(0.0, a, n + 1)
    free = n  # nodes 0..n-1 are free; node n (x = a) is the drained Dirichlet node
    mass = np.zeros((free, free))
    stiff = np.zeros((free, free))
    load = np.zeros(free)
    me = h / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
    ke = 1.0 / h * np.array([[1.0, -1.0], [-1.0, 1.0]])
    for e in range(n):
        idx = [e, e + 1]
        for i_loc, i in enumerate(idx):
            if i >= free:
                continue
            load[i] += h / 2.0
            for j_loc, j in enumerate(idx):
                if j >= free:
                    continue
                mass[i, j] += me[i_loc, j_loc]
                stiff[i, j] += ke[i_loc, j_loc]
    capacity = C * mass + (k2**2 / (k1 * a)) * np.outer(load, load)
    eigvals, vecs = eigh(mobility * stiff, capacity)
    # Undrained start p(x, 0⁺) = p0 on the whole of [0, a]. Its exact Galerkin projection keeps
    # the jump at the drained face x = a: ∫C p0 φ_i dx + (k₂²/(k₁a)) (∫φ_i dx)(∫p0 dx).
    # (Interpolating p0 at the free nodes instead would smear the jump and give O(h) error.)
    rhs = C * p0 * load + (k2**2 / (k1 * a)) * load * (p0 * a)
    coeff = vecs.T @ rhs
    tt = np.atleast_1d(np.asarray(times, dtype=float))
    values = np.exp(-np.outer(tt, eigvals)) * coeff[None, :] @ vecs.T  # (n_t, free)
    full = np.concatenate([values, np.zeros((len(tt), 1))], axis=1)
    xx = np.atleast_1d(np.asarray(x, dtype=float))
    return np.vstack([np.interp(xx, nodes, row) for row in full])


def cryer_reduced_pressure(
    r: ArrayLike,
    times: ArrayLike,
    sigma0: float,
    radius: float,
    K: float,
    G: float,
    alpha: float,
    M: float,
    mobility: float,
    n_elements: int = 2000,
) -> FloatArray:
    """Cryer's sphere: pressure from the reduced radial system, B-10 reference.

    A sphere of radius a under a compressive surface traction σ₀ applied at t = 0, drained at
    r = a. Spherical symmetry makes u irrotational, so ∇·σ = 0 gives M_c ε_v − αp = f(t)
    uniform in r (M_c = K + 4G/3). The surface conditions σ_rr(a) = −σ₀, p(a) = 0 fix
    f = −(M_c/K)σ₀ + (4Gα/(K a³)) ∫₀ᵃ p r² dr, and the fluid mass balance becomes

        C ṗ + (4Gα²/(K M_c a³)) ∫₀ᵃ ṗ r² dr − κ r⁻² (r² p′)′ = 0,  p′(0) = 0, p(a) = 0,

    with C = 1/M + α²/M_c and the undrained start p(r, 0⁺) = ασ₀/(KC + 4Gα²/(3M_c)) (= Bσ₀).
    Space: linear elements in r with weight r² (3-point Gauss, exact for these integrands).
    Time: exact, by the generalised eigen-decomposition of (κ K_w, C M_w + β m mᵀ),
    β = 4Gα²/(K M_c a³), m_i = ∫ φ_i r² dr; the undrained start is projected exactly
    (cf. :func:`mandel_reduced_pressure`).

    Returns the pressure, shape (len(times), len(r)), compression-positive.
    """
    from scipy.linalg import eigh

    a = radius
    Mc = K + 4.0 * G / 3.0
    C = 1.0 / M + alpha**2 / Mc
    beta = 4.0 * G * alpha**2 / (K * Mc * a**3)
    p0 = alpha * sigma0 / (K * C + 4.0 * G * alpha**2 / (3.0 * Mc))
    n = n_elements
    nodes = np.linspace(0.0, a, n + 1)
    free = n  # node n (r = a) is the drained Dirichlet node
    gauss_x, gauss_w = np.polynomial.legendre.leggauss(3)
    mass = np.zeros((free, free))
    stiff = np.zeros((free, free))
    load = np.zeros(free)
    for e in range(n):
        r0, r1 = nodes[e], nodes[e + 1]
        h = r1 - r0
        rq = r0 + 0.5 * h * (gauss_x + 1.0)
        wq = 0.5 * h * gauss_w * rq**2
        phi = np.stack([(r1 - rq) / h, (rq - r0) / h])  # (2, n_q)
        dphi = np.array([-1.0 / h, 1.0 / h])
        me = (phi * wq) @ phi.T
        ke = np.outer(dphi, dphi) * wq.sum()
        le = phi @ wq
        for i_loc, i in enumerate((e, e + 1)):
            if i >= free:
                continue
            load[i] += le[i_loc]
            for j_loc, j in enumerate((e, e + 1)):
                if j >= free:
                    continue
                mass[i, j] += me[i_loc, j_loc]
                stiff[i, j] += ke[i_loc, j_loc]
    capacity = C * mass + beta * np.outer(load, load)
    eigvals, vecs = eigh(mobility * stiff, capacity)
    # exact projection of the uniform undrained start (keeps the jump at r = a)
    rhs = C * p0 * load + beta * load * (p0 * a**3 / 3.0)
    coeff = vecs.T @ rhs
    tt = np.atleast_1d(np.asarray(times, dtype=float))
    values = np.exp(-np.outer(tt, eigvals)) * coeff[None, :] @ vecs.T
    full = np.concatenate([values, np.zeros((len(tt), 1))], axis=1)
    rr = np.atleast_1d(np.asarray(r, dtype=float))
    return np.vstack([np.interp(rr, nodes, row) for row in full])


def cryer_undrained_pressure(sigma0: float, K: float, G: float, alpha: float, M: float) -> float:
    """Undrained start of the reduced Cryer system, ασ₀/(KC + 4Gα²/(3M_c)) (equals Bσ₀)."""
    Mc = K + 4.0 * G / 3.0
    C = 1.0 / M + alpha**2 / Mc
    return alpha * sigma0 / (K * C + 4.0 * G * alpha**2 / (3.0 * Mc))


# ----------------------------------------------------------------------------- Kirsch (B-06)
def kirsch_stress_polar(
    r: ArrayLike, theta: ArrayLike, sigma_inf: float, a: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """(σ_rr, σ_θθ, σ_rθ) around a traction-free hole of radius ``a`` under a far-field
    uniaxial stress ``sigma_inf`` along x (tension positive; Kirsch 1898)."""
    r = np.asarray(r, dtype=float)
    c2, s2 = np.cos(2.0 * np.asarray(theta)), np.sin(2.0 * np.asarray(theta))
    q2, q4 = (a / r) ** 2, (a / r) ** 4
    h = 0.5 * sigma_inf
    srr = h * (1.0 - q2) + h * (1.0 - 4.0 * q2 + 3.0 * q4) * c2
    stt = h * (1.0 + q2) - h * (1.0 + 3.0 * q4) * c2
    srt = -h * (1.0 + 2.0 * q2 - 3.0 * q4) * s2
    return srr, stt, srt


def kirsch_displacement_polar(
    r: ArrayLike, theta: ArrayLike, sigma_inf: float, a: float, G: float, nu: float
) -> tuple[FloatArray, FloatArray]:
    """Plane-strain (u_r, u_θ) of the Kirsch problem, κ = 3 − 4ν.

    Zero at no point: the far-field part grows linearly in r (uniform far-field strain).
    """
    r = np.asarray(r, dtype=float)
    kap = 3.0 - 4.0 * nu
    c2, s2 = np.cos(2.0 * np.asarray(theta)), np.sin(2.0 * np.asarray(theta))
    f = sigma_inf / (8.0 * G * r)
    ur = f * (
        (kap - 1.0) * r**2 + 2.0 * a**2 + 2.0 * (r**2 + (kap + 1.0) * a**2 - a**4 / r**2) * c2
    )
    ut = -f * 2.0 * (r**2 + (kap - 1.0) * a**2 + a**4 / r**2) * s2
    return ur, ut


def kirsch_stress_cartesian(
    x: ArrayLike, y: ArrayLike, sigma_inf: float, a: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """(σ_xx, σ_yy, σ_xy) of the Kirsch field at Cartesian points."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    r, th = np.hypot(x, y), np.arctan2(y, x)
    srr, stt, srt = kirsch_stress_polar(r, th, sigma_inf, a)
    c, s = np.cos(th), np.sin(th)
    sxx = srr * c**2 + stt * s**2 - 2.0 * srt * s * c
    syy = srr * s**2 + stt * c**2 + 2.0 * srt * s * c
    sxy = (srr - stt) * s * c + srt * (c**2 - s**2)
    return sxx, syy, sxy


# ----------------------------------------------------------------------------- B-11
class PointHeatSource:
    """Booker–Savvidou point heat source in a linear thermo-poroelastic medium.

    Variables of the L0 blocks: ΔT, excess pore pressure p (compression positive), radial
    displacement u_r (tension-positive stress convention, outward positive). Conduction only.

        S_c = 1/M + α²/K_v,  b = β_d − αKβ_s/K_v,  c = κ_h/S_c,  κ_T = λ/(ρc),
        ΔT = F_{κ_T},  p = b/(S_c(1 − c/κ_T)) (F_{κ_T} − F_c),
        F_D = Q/(4πλR) erfc(R/(2√(Dt))),  ε_v = (α p + Kβ_s ΔT)/K_v,
        u_r = R⁻² ∫₀^R ε_v r² dr.

    Parameters are SI: K, G [Pa], α, M [Pa], mobility κ_h [m²/(Pa s)], β_s, β_d [1/K],
    rho_c [J/(m³ K)], conductivity λ [W/(m K)], Q [W].
    """

    def __init__(
        self,
        *,
        K: float,
        G: float,
        alpha: float,
        M: float,
        mobility: float,
        beta_s: float,
        beta_d: float,
        rho_c: float,
        conductivity: float,
        power: float,
    ) -> None:
        self.K, self.G, self.alpha, self.M = K, G, alpha, M
        self.mobility, self.beta_s, self.beta_d = mobility, beta_s, beta_d
        self.rho_c, self.conductivity, self.power = rho_c, conductivity, power
        self.k_v = K + 4.0 * G / 3.0
        self.s_c = 1.0 / M + alpha**2 / self.k_v
        self.b = beta_d - alpha * K * beta_s / self.k_v
        self.c = mobility / self.s_c
        self.kappa_t = conductivity / rho_c
        if math.isclose(self.c, self.kappa_t, rel_tol=1e-9):
            raise ValueError("PointHeatSource: c = κ_T is a removable singularity not handled")
        self.amp_p = self.b / (self.s_c * (1.0 - self.c / self.kappa_t))

    def _f(self, r: FloatArray, t: float, d: float) -> FloatArray:
        from scipy.special import erfc

        return np.asarray(
            self.power
            / (4.0 * math.pi * self.conductivity * r)
            * erfc(r / (2.0 * math.sqrt(d * t)))
        )

    def temperature(self, r: ArrayLike, t: float) -> FloatArray:
        """ΔT(R, t)."""
        return self._f(np.asarray(r, dtype=float), t, self.kappa_t)

    def pressure(self, r: ArrayLike, t: float) -> FloatArray:
        """Excess pore pressure p(R, t)."""
        r = np.asarray(r, dtype=float)
        return np.asarray(self.amp_p * (self._f(r, t, self.kappa_t) - self._f(r, t, self.c)))

    def volumetric_strain(self, r: ArrayLike, t: float) -> FloatArray:
        """ε_v = (α p + Kβ_s ΔT)/K_v."""
        return np.asarray(
            (self.alpha * self.pressure(r, t) + self.K * self.beta_s * self.temperature(r, t))
            / self.k_v
        )

    @staticmethod
    def _int_r_erfc(r: FloatArray, s: float) -> FloatArray:
        """∫₀^R ρ erfc(ρ/s) dρ in closed form."""
        from scipy.special import erf, erfc

        return np.asarray(
            0.5 * r**2 * erfc(r / s)
            + 0.25 * s**2 * erf(r / s)
            - s * r / (2.0 * math.sqrt(math.pi)) * np.exp(-((r / s) ** 2))
        )

    def radial_displacement(self, r: ArrayLike, t: float) -> FloatArray:
        """u_r(R, t) = R⁻² ∫₀^R ε_v ρ² dρ."""
        r = np.asarray(r, dtype=float)
        g = self.power / (4.0 * math.pi * self.conductivity)
        s_t, s_c = 2.0 * math.sqrt(self.kappa_t * t), 2.0 * math.sqrt(self.c * t)
        coef_t = self.K * self.beta_s + self.alpha * self.amp_p
        coef_c = -self.alpha * self.amp_p
        integral = g * (coef_t * self._int_r_erfc(r, s_t) + coef_c * self._int_r_erfc(r, s_c))
        return np.asarray(integral / (self.k_v * r**2))
