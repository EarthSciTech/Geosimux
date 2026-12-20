# Geosimux — Mathematical Specification (Milestone 0 formulation document)

**Version:** 1.0
**Date:** 2026-10-17
**Status:** M0 gate deliverable. Complete formulation; no solver code.
**Supersedes:** nothing. **Depends on:** (scientific direction..).

---

## 0. Scope, conventions and symbols

### 0.1 What this document is

An implementation-ready mathematical specification for the core Geosimux solver: the
balance equations, the two-way couplings, a nested family of four constitutive laws, their
thermodynamic admissibility, their implicit integration and consistent tangents, the
variational forms, the finite element spaces, and the boundary conditions needed for
continuous and cyclic loading.

Every equation is tagged:

| Tag | Meaning |
| --- | --- |
| `[EST]` | Established theory, reproduced here with a citation. Not a contribution. |
| `[CHOICE]` | A modelling choice among established alternatives. Defensible, must be stated, reversible. |
| `[HYP]` | Newly hypothesised for this project, or an established form applied to a material where it has not been tested. Requires falsification tests. |

### 0.2 Sign and unit conventions — fixed now, globally

**Decision (this document).**

| Quantity | Convention | Rationale |
| --- | --- | --- |
| Total stress `σ`, effective stress `σ'`, strain `ε` | **Tension positive** | Matches continuum mechanics, UFL, and every FEniCSx elasticity demo. Avoids sign errors in `sym(grad(u))`. |
| Pore fluid pressure `p` | **Compression positive** (`p > 0` is a compressive fluid pressure) | Universal in hydrogeology and reservoir engineering; `p` is what a gauge reads. |
| Volumetric strain `ε_v = tr(ε)` | Positive in **extension** | Follows from tension-positive `ε`. **Compaction is negative.** |
| Temperature `T` | Absolute, kelvin | Required by Arrhenius terms. |
| Gravity `g` | Vector, `g = (0, -9.80665)` m/s² in 2D | — |

> **Input-boundary warning.** Virtually all rock-mechanics laboratory data (triaxial creep,
> Munson–Dawson calibrations, salt and claystone literature) is reported **compression
> positive**. Conversion must happen exactly once, at the data-ingest boundary, and must be
> unit-tested. A `sign_convention` field is mandatory in every material parameter file.

All quantities are SI. No non-dimensionalisation inside the solver; non-dimensional groups
(§12) are diagnostics computed from SI inputs.

### 0.3 Symbol table

**Fields and kinematics**

| Symbol | Meaning | Units |
| --- | --- | --- |
| `u` | displacement | m |
| `p` | pore fluid pressure (compression positive) | Pa |
| `T` | absolute temperature | K |
| `T₀` | reference absolute temperature | K |
| `ε` | total small strain tensor, `sym(∇u)` | – |
| `ε_v` | `tr(ε)` | – |
| `e` | deviatoric strain, `ε − (ε_v/3)I` | – |
| `σ` | total Cauchy stress | Pa |
| `σ'` | Biot effective stress | Pa |
| `s` | deviatoric effective stress, `dev(σ')` | Pa |
| `σ'_m` | mean effective stress, `tr(σ')/3` | Pa |
| `v_D` | Darcy flux (volume per area per time) | m/s |

**Poromechanical properties**

| Symbol | Meaning | Units |
| --- | --- | --- |
| `K_d` | drained bulk modulus of skeleton | Pa |
| `G` | shear modulus | Pa |
| `M_c` | constrained (oedometric) modulus `K_d + 4G/3` | Pa |
| `K_s` | bulk modulus of solid grains | Pa |
| `K_f` | bulk modulus of fluid | Pa |
| `α` | Biot coefficient, `1 − K_d/K_s` | – |
| `M` | Biot modulus | Pa |
| `φ`, `φ₀` | porosity, reference porosity | – |
| `k` | intrinsic permeability tensor | m² |
| `μ_f` | fluid dynamic viscosity | Pa·s |
| `ρ_s`, `ρ_f`, `ρ_b` | solid, fluid, bulk density | kg/m³ |

**Thermal properties**

| Symbol | Meaning | Units |
| --- | --- | --- |
| `β_s`, `β_f` | **volumetric** thermal expansion of solid, fluid | 1/K |
| `β_d` | fluid-content thermal expansion `φ₀β_f + (α − φ₀)β_s` | 1/K |
| `λ_s`, `λ_f`, `λ_eff` | thermal conductivity | W/(m·K) |
| `c_s`, `c_f` | specific heat capacity | J/(kg·K) |
| `(ρc)_eff` | effective volumetric heat capacity | J/(m³·K) |

> Note: `β` denotes **volumetric** expansion throughout. The linear coefficient is `β/3`.
> Mixing the two is a frequent factor-of-three error; the parameter file uses the key
> `beta_volumetric` explicitly.

**Constitutive / internal variables**

| Symbol | Meaning | Units |
| --- | --- | --- |
| `ε^e, ε^ve, ε^cr, ε^p, ε^th` | elastic, viscoelastic, creep, plastic, thermal strain | – |
| `γ` | accumulated equivalent creep strain | – |
| `γ̇` | equivalent creep strain rate | 1/s |
| `X` | deviatoric back stress (kinematic hardening) | Pa |
| `‖X‖` | equivalent back stress `√(3/2 X:X)` | Pa |
| `R` | isotropic hardening (drag) stress | Pa |
| `ξ` | shifted deviator `s − X` | Pa |
| `q` | equivalent driving stress `√(3/2 ξ:ξ)` | Pa |
| `σ_t` | creep threshold stress | Pa |
| `A` | creep rate pre-factor | 1/s |
| `σ_ref` | normalising stress (fixed at 1 MPa) | Pa |
| `n` | stress exponent | – |
| `Q, Q_R, Q_X` | activation energies | J/mol |
| `R_gas` | universal gas constant, 8.314462618 | J/(mol·K) |
| `h_R`, `R_sat` | isotropic hardening modulus, saturation value | Pa |
| `r_R`, `m_R` | isotropic static recovery rate, exponent | Pa^(1−m_R)/s, – |
| `C_X`, `γ_X` | kinematic hardening modulus, dynamic recovery | Pa, – |
| `r_X`, `m_X` | kinematic static recovery rate, exponent | Pa^(1−m_X)/s, – |
| `β_c` | creep volumetric coupling (compaction/dilatancy) | – |
| `τ_R`, `τ_X` | static recovery time constants | s |

---

## A. Governing balance equations

### A.1 Modelling assumptions, stated before the equations

| # | Assumption | Validity / when it breaks |
| --- | --- | --- |
| A1 | Small strain, `ε = sym(∇u)`; geometric linearity | Cavern convergence over decades can exceed 5% strain → finite-strain needed for the salt branch. Out of scope for M0. |
| A2 | Quasi-static: inertia neglected | Loading period (≥ hours) ≫ wave transit time (≤ s). Always valid here. |
| A3 | Single fluid phase, fully saturated | Fails for unsaturated claystone and for gas–brine systems. §J.2 gives the Bishop-stress extension. |
| A4 | Local thermal equilibrium: one temperature for solid and fluid | Fails only at very high Darcy velocities (not reached at these permeabilities). |
| A5 | Fluid density and viscosity weakly variable; Boussinesq-type linearisation | Fails for compressible gas (H₂, CO₂ near critical). §J.1. |
| A6 | Isotropic elasticity in the core; transversely isotropic available per material | Shale and claystone are strongly anisotropic — must be enabled for those branches. |
| A7 | Porosity remains ≫ 0 and `φ < 1` | Guard with runtime assertion; the permeability law is singular at `φ → 0`. |

### A.2 Momentum balance `[EST]`

$$
\nabla\cdot\boldsymbol{\sigma} + \rho_b\,\mathbf{g} = \mathbf{0}
\qquad\text{in }\Omega
\tag{A.1}
$$

$$
\rho_b = (1-\phi)\rho_s + \phi\rho_f
\tag{A.2}
$$

with the Biot effective-stress decomposition (tension-positive `σ`, compression-positive `p`):

$$
\boldsymbol{\sigma} = \boldsymbol{\sigma}' - \alpha\,p\,\mathbf{I},
\qquad
\alpha = 1 - \frac{K_d}{K_s}
\tag{A.3}
$$

Sanity check on signs: at `σ = 0` and `p > 0`, (A.3) gives `σ' = αpI > 0`, i.e. tensile
effective stress — the fluid pushes the skeleton apart. Correct.

Limiting cases: `K_s → ∞ ⇒ α → 1` (Terzaghi, incompressible grains). `K_d → K_s ⇒ α → 0`
(no poromechanical coupling; the salt limit, §J.1).

Reference: Biot (1941), doi:10.1063/1.1712886; Coussy, *Poromechanics* (2004).

### A.3 Fluid mass balance `[EST]`

Fluid mass per unit bulk volume `m_f = ρ_f φ`. Mass conservation:

$$
\frac{\partial m_f}{\partial t} + \nabla\cdot(\rho_f \mathbf{v}_D) = \rho_{f0}\, q_f
\tag{A.4}
$$

with Darcy's law `[EST]`

$$
\mathbf{v}_D = -\frac{\mathbf{k}}{\mu_f}\left(\nabla p - \rho_f\,\mathbf{g}\right)
\tag{A.5}
$$

Linearising the fluid-content increment `ζ = (m_f − m_{f0})/ρ_{f0}` about the reference
state gives the working form used by the solver:

$$
\boxed{\;
\underbrace{\frac{1}{M}\frac{\partial p}{\partial t}}_{\text{storage}}
+\underbrace{\alpha\frac{\partial \varepsilon_v^{\,\mathrm{e,th}}}{\partial t}
+\alpha_{in}\frac{\partial \varepsilon_v^{\,\mathrm{in}}}{\partial t}}_{\text{mechanical coupling}}
-\underbrace{\beta_d\frac{\partial T}{\partial t}}_{\text{thermal pressurisation}}
+\;\nabla\cdot\mathbf{v}_D \;=\; q_f
\;}
\tag{A.6}
$$

with

$$
\frac{1}{M} = \frac{\phi_0}{K_f} + \frac{\alpha - \phi_0}{K_s},
\qquad
\beta_d = \phi_0\beta_f + (\alpha-\phi_0)\beta_s
\tag{A.7}
$$

and the split of total volumetric strain

$$
\varepsilon_v = \underbrace{\varepsilon_v^{\,\mathrm{e}} + \varepsilon_v^{\,\mathrm{th}}}_{\varepsilon_v^{\,\mathrm{e,th}}} + \underbrace{\varepsilon_v^{\,\mathrm{ve}} + \varepsilon_v^{\,\mathrm{cr}} + \varepsilon_v^{\,\mathrm{p}}}_{\varepsilon_v^{\,\mathrm{in}}}
\tag{A.8}
$$

**Why two coupling coefficients.** The classical Biot coefficient `α` multiplies *reversible*
skeleton volume change. Inelastic volume change occurs by rearrangement of the grain
assembly at (approximately) constant grain volume, so it maps into porosity with a
different coefficient:

$$
\alpha_{in} = 1 \quad\text{(grain-volume-preserving inelastic deformation)}
\tag{A.9}\;\;\texttt{[CHOICE]}
$$

Setting `α_in = α` recovers the usual single-coefficient form and is what most codes do
implicitly; it is only correct when `α ≈ 1` or when inelastic flow is purely deviatoric.
**For shale, where creep is accommodated by pore compaction and `α < 1`, the two differ and
the distinction is load-bearing for this project** — it is the term through which creep
reaches the hydraulic field. This implements.

Verification of signs in (A.6): heat the sample at constant `p` and `ε_v`. Then
`−β_d ∂T/∂t + ∇·v_D = 0`, so `∇·v_D = β_d ∂T/∂t > 0`: fluid is expelled. Correct, since
`β_f ≫ β_s` makes `β_d > 0`.

### A.4 Energy balance `[EST]`

With assumption A4 (one temperature):

$$
\boxed{\;
(\rho c)_{\mathrm{eff}}\frac{\partial T}{\partial t}
+ \rho_f c_f\,\mathbf{v}_D\cdot\nabla T
- \nabla\cdot\!\left(\boldsymbol{\lambda}_{\mathrm{eff}}\nabla T\right)
+ \underbrace{T_0\,\beta_s K_d \frac{\partial \varepsilon_v^{\,\mathrm{e}}}{\partial t}
- T_0\,\beta_d\frac{\partial p}{\partial t}}_{\text{reversible thermo-mechanical coupling}}
= Q_T + \mathcal{D}_{\mathrm{int}}
\;}
\tag{A.10}
$$

$$
(\rho c)_{\mathrm{eff}} = (1-\phi)\rho_s c_s + \phi\rho_f c_f,
\qquad
\boldsymbol{\lambda}_{\mathrm{eff}} = (1-\phi)\lambda_s\mathbf{I} + \phi\lambda_f\mathbf{I}
\tag{A.11}
$$

`D_int` is the **intrinsic mechanical dissipation**, derived in §F.4. It is a true heat
source in W/m³.

> **Correctness trap — no Taylor–Quinney factor.** It is common to write the heat source as
> `χ σ:ε̇^p` with `χ ≈ 0.9`. That is wrong here. `σ:ε̇^cr` includes the part of the work
> stored in the hardening variables, which is *not* dissipated. Equation (F.12) computes the
> dissipation **after** subtracting the stored energy, so the correct multiplier is **1**.
> Using `χ σ:ε̇^cr` double-counts the stored energy and violates the energy balance. See §F.4.

**Term-retention decision `[CHOICE]`.** The two reversible coupling terms in (A.10) are
`O(10⁻³)` of the conduction term for geological heating rates and are **off by default**
(`config.thermal.reversible_coupling = false`), but implemented and switchable, because
they are not negligible in rapid undrained thermal loading. The *forward* coupling
(thermal pressurisation, the `β_d ∂T/∂t` term in A.6) is **always on** — it is first-order
and drives the thermal-stress response the project cares about.

---

## B. The two-way couplings, derived explicitly

The project requires genuinely bidirectional coupling. This section enumerates every
coupling term, its direction, its equation of origin, and whether it is retained.

| # | Coupling | Direction | Appears in | Mechanism | Retained |
| --- | --- | --- | --- | --- | --- |
| C1 | Effective stress | H → M | (A.3) | `p` reduces skeleton load | **always** |
| C2 | Volumetric coupling | M → H | (A.6) `α ∂ε_v^e/∂t` | skeleton dilation draws fluid in | **always** |
| C3 | Inelastic volumetric coupling | M → H | (A.6) `α_in ∂ε_v^in/∂t` | **creep compaction expels fluid** | **always** `[HYP]` for shale |
| C4 | Porosity evolution | M → H | (B.1) | strain changes pore volume | always |
| C5 | Permeability evolution | H ↔ M | (B.3) | porosity changes transmissivity | always |
| C6 | Thermal strain | T → M | (C.5) | solid expansion | always |
| C7 | Thermal pressurisation | T → H | (A.6) `β_d ∂T/∂t` | fluid expands more than pores | always |
| C8 | Heat advection | H → T | (A.10) `ρ_f c_f v_D·∇T` | fluid carries enthalpy | always (SUPG) |
| C9 | Temperature-dependent creep | T → M | (D.4) Arrhenius | thermally activated flow | always |
| C10 | Temperature-dependent static recovery | T → M | (D.7), (D.9) | thermal annihilation of hardening | always `[HYP]` |
| C11 | Temperature-dependent fluid properties | T → H | (B.5) | `μ_f(T)`, `ρ_f(T)` | optional, default on |
| C12 | Mechanical dissipation heating | M → T | (A.10) `D_int` | creep work → heat | optional, default on |
| C13 | Thermoelastic cooling | M → T | (A.10) `T₀β_sK_d ε̇_v^e` | reversible | optional, default **off** |
| C14 | Porosity-dependent thermal properties | M → T | (A.11) | `λ_eff(φ)`, `(ρc)_eff(φ)` | always |

**The feedback loop the project exists to study** is the composition
`C9 → C3 → C4 → C5 → C1 → C9`:

```
   creep rate  γ̇  ──C9──>  ε̇_v^cr = γ̇ β_c   (creep compaction)
        ^                        │
        │                       C3,C4
       C1                        v
   effective stress σ'      porosity  φ
        ^                        │
        │                       C5
        └───── pore pressure p <──  permeability k
```

If any one of C3, C4, C5 is omitted the loop is open and the project's central question
cannot be posed. This is the formal statement.

### B.1 Porosity evolution `[EST]` structure, `[CHOICE]` for the inelastic term

$$
\phi = \phi_0
+ \alpha\,\varepsilon_v^{\,\mathrm{e,th}}
+ \frac{\alpha - \phi_0}{K_s}\,p
- (\alpha-\phi_0)\,\beta_s\,\Delta T
+ \alpha_{in}\,\varepsilon_v^{\,\mathrm{in}}
\tag{B.1}
$$

Limiting-case checks:
- Incompressible grains (`K_s → ∞`, `α → 1`): `φ = φ₀ + ε_v`. All volume change is pore
  volume. ✓
- Raise `p` at fixed `ε_v`, `T`: `Δφ = (α−φ₀)p/K_s > 0`. Grains compress, pore space grows. ✓
- Heat at fixed `ε_v`, `p`: `Δφ = −(α−φ₀)β_sΔT < 0`. Solid expands into the pores. ✓
- Creep compaction (`ε_v^in < 0`): `Δφ < 0`. ✓

Runtime guard: `assert 1e-4 < φ < 1 − 1e-4`, raise a recoverable error that triggers a
time-step cut (§G.6).

### B.2 Incremental form used by the solver

Because `ε_v^in` is path-dependent, (B.1) is evaluated incrementally at integration points:

$$
\phi_{n+1} = \phi_n
+ \alpha\,\Delta\varepsilon_v^{\,\mathrm{e,th}}
+ \frac{\alpha-\phi_0}{K_s}\Delta p
- (\alpha-\phi_0)\beta_s\,\Delta T
+ \alpha_{in}\,\Delta\varepsilon_v^{\,\mathrm{in}}
\tag{B.2}
$$

`φ` is a committed state variable (§G.5), not recomputed from total strain.

### B.3 Permeability evolution `[EST]`, selectable law

Three pluggable forms, all reducing to `k = k₀` at `φ = φ₀`:

$$
\textbf{Power law: }\quad \mathbf{k} = \mathbf{k}_0\left(\frac{\phi}{\phi_0}\right)^{m_k}
\tag{B.3a}
$$

$$
\textbf{Kozeny–Carman: }\quad \mathbf{k} = \mathbf{k}_0
\left(\frac{\phi}{\phi_0}\right)^{3}
\left(\frac{1-\phi_0}{1-\phi}\right)^{2}
\tag{B.3b}
$$

$$
\textbf{Exponential: }\quad \mathbf{k} = \mathbf{k}_0\exp\!\big[c_k(\phi-\phi_0)\big]
\tag{B.3c}
$$

`[CHOICE]` Defaults: Kozeny–Carman (B.3b) for shale and sandstone; exponential (B.3c) for
claystone, following common Andra/Mont Terri practice; `k ≡ k₀` for intact salt, where the
H field is near-vacuous (§J.1).

**Sensitivity warning.** With (B.3b), `d ln k / d ln φ ≈ 3 + 2φ/(1−φ) ≈ 3.2` at `φ = 0.1`.
A 10% porosity reduction from creep compaction gives a ~29% permeability reduction (exact: 28.7%). The
loop C3→C5 is therefore **not** a second-order effect, and the exponent is a first-class
calibration parameter, not a constant to be buried in the code.

### B.4 Temperature-dependent creep `[EST]`

All rate terms carry Arrhenius factors; see (D.4), (D.7), (D.9). Written once as

$$
\Theta_\bullet(T) = \exp\!\left[-\frac{Q_\bullet}{R_{gas}}\left(\frac{1}{T}-\frac{1}{T_0}\right)\right]
\tag{B.4}\;\;\texttt{[CHOICE]}
$$

The *normalised* form (B.4) is used rather than `exp(−Q/R_gasT)` so that the pre-factor `A`
is the creep rate **at the reference temperature `T₀`**, which is what laboratory
calibration reports and keeps `A` at `O(1)` magnitudes instead of `O(10^20)`. This matters
numerically: the un-normalised form routinely overflows in single precision.

### B.5 Temperature-dependent fluid properties `[EST]`, optional

$$
\rho_f(p,T) = \rho_{f0}\left[1 + \frac{p-p_0}{K_f} - \beta_f (T-T_0)\right],
\qquad
\mu_f(T) = \mu_{f0}\exp\!\left[b_\mu\left(\frac{1}{T}-\frac{1}{T_0}\right)\right]
\tag{B.5}
$$

For water, `μ_f` falls by roughly a factor of 3 between 20 °C and 80 °C. In a repository
near-field this changes the hydraulic diffusivity by the same factor and must not be
omitted; for isothermal benchmarks it is switched off to preserve the analytical solution.

---

## C. Strain decomposition

### C.1 Additive split `[EST]` (small strain)

$$
\boldsymbol{\varepsilon}
= \boldsymbol{\varepsilon}^{\mathrm{e}}
+ \boldsymbol{\varepsilon}^{\mathrm{ve}}
+ \boldsymbol{\varepsilon}^{\mathrm{cr}}
+ \boldsymbol{\varepsilon}^{\mathrm{p}}
+ \boldsymbol{\varepsilon}^{\mathrm{th}}
\tag{C.1}
$$

$$
\boldsymbol{\sigma}' = \mathbb{C} : \boldsymbol{\varepsilon}^{\mathrm{e}}
= \mathbb{C} : \left(\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}^{\mathrm{ve}} - \boldsymbol{\varepsilon}^{\mathrm{cr}} - \boldsymbol{\varepsilon}^{\mathrm{p}} - \boldsymbol{\varepsilon}^{\mathrm{th}}\right),
\qquad
\boldsymbol{\sigma} = \boldsymbol{\sigma}' - \alpha p\mathbf{I}
\tag{C.2}
$$

Isotropic case: `C = 3K_d 𝕀_vol + 2G 𝕀_dev`, where `𝕀_vol = (1/3) I⊗I` and
`𝕀_dev = 𝕀ˢʸᵐ − 𝕀_vol`. Transversely isotropic `C` (five constants) is a material-level
option and changes nothing else in this document except that `K_d` in (A.10), (B.1) and the
tangent is replaced by the appropriate projection.

### C.2 Definitions that make the components operationally distinct

The distinction is not semantic. Each component must be **separately identifiable from a
laboratory test**, otherwise it is not a model component but a fitting degree of freedom.

| Component | Time-dependent? | Recoverable at zero load? | Recovered magnitude scales with | Sign on load reversal | Identifying test |
| --- | --- | --- | --- | --- | --- |
| `ε^e` elastic | no | yes, instantly | current stress | follows stress | unload/reload slope |
| `ε^ve` viscoelastic | yes | yes, as `t → ∞` | **linearly** with the stress carried: `≤ ‖s‖/2G_K` | follows stress | recovered strain proportional to prior stress level |
| `ε^cr` creep | yes | only the part driven back by `X` | stored back stress, which **saturates** at `C_X/γ_X` independent of stress level | can reverse **only if** a back stress exists (§E.2) | stress-level series, load reversal, temperature-varied dwell |
| `ε^p` plastic | no | no | — | follows yield surface | rate-jump test shows no rate sensitivity |
| `ε^th` thermal | follows `T` | yes | `ΔT` | follows `T` | free thermal expansion |

**The identifiability problem flagged in the feasibility report (S5) is sharper than that
report stated.** In the linear limit — stress exponent `n = 1`, no threshold, no dynamic
recovery (`γ_X = 0`), no static recovery — the back-stress model is **mathematically
isomorphic to a Kelvin–Voigt element**: uniaxially, `ε̇^cr = (A/σ_ref)(σ − x)` with
`ẋ = C_X ε̇^cr` is exactly `η ε̇ = σ − Eε` with `η = σ_ref/A`, `E = C_X` (proof in §11,
benchmark B-03a). In that limit the "creep" strain is fully recoverable and no experiment can
tell the two apart. Discrimination therefore rests entirely on the **nonlinear** features:

1. **Stress-level scaling.** Kelvin recovery scales linearly with the stress carried before
   unloading. Back-stress recovery saturates once `‖X‖ → C_X/γ_X`, independent of further
   increases in stress. A series of creep–unload tests at increasing stress separates them.
2. **Load reversal** (compression → extension): back stress adds to the driving stress
   (§E.3) and produces a transient whose size depends on `‖X‖`, not on the new stress.
3. **Temperature-varied dwell.** Static recovery of `X` is Arrhenius-activated (D.9) with its
   own `Q_X`; Kelvin retardation has no recovery term at zero load other than `τ_K`.

Corrected prediction P4′: L3 and Kelvin calibrated to identical stress-drop data diverge
under reversal **only if** `n > 1` or `γ_X > 0`; with both linear, they are identical. A
calibration that returns `n ≈ 1, γ_X ≈ 0` means the data cannot distinguish the two and the
viscoelastic interpretation (fewer assumptions) is preferred.

### C.3 Thermal strain `[EST]`

$$
\boldsymbol{\varepsilon}^{\mathrm{th}} = \frac{\beta_s}{3}\,(T - T_0)\,\mathbf{I}
\tag{C.3}
$$

`β_s` volumetric; the `1/3` converts to linear expansion.

### C.4 Viscoelastic strain — Kelvin–Voigt element `[EST]`, deviatoric only

$$
\eta_K\,\dot{\mathbf{e}}^{\mathrm{ve}} = \mathbf{s} - 2G_K\,\mathbf{e}^{\mathrm{ve}},
\qquad
\tau_K = \frac{\eta_K}{2G_K}
\tag{C.4}
$$

| Parameter | Units | Meaning |
| --- | --- | --- |
| `G_K` | Pa | Kelvin shear stiffness; asymptotic viscoelastic compliance `1/(2G_K)` |
| `η_K` | Pa·s | Kelvin viscosity |
| `τ_K` | s | retardation time |

The Kelvin element sees the full deviator `s`, not the shifted `ξ = s − X`: it is a
separate mechanism in series with the creep mechanism. Volumetric viscoelasticity is not
included `[CHOICE]`; it is not supported by the shale, salt or claystone data retrieved.

A chain of `N_K` Kelvin elements (generalised Kelvin) is a trivial extension; one element is
the M0 default because more cannot be identified from the available data.

### C.5 Rate-independent plasticity `ε^p` — interface placeholder

Off in the M0 build. The interface reserves the slot. Note that the Perzyna creep law (D.4)
with `σ_t = σ_y` and `A → ∞` *is* the rate-independent limit, so a separate plasticity
module is only needed for non-smooth yield surfaces (Mohr–Coulomb corners, caps).

---

## D. The constitutive family

### D.1 Structure: a nested family, not a single model

Decision commits to a nested family so that the project's central hypothesis can be
**tested by model selection rather than assumed**. Each level adds exactly one mechanism.

| Level | Name | State variables | Adds | Status |
| --- | --- | --- | --- | --- |
| L0 | Thermoelastic | — | baseline | `[EST]` |
| L1 | Norton–Perzyna | — | rate-dependent flow, threshold | `[EST]` |
| L2 | Isotropic hardening + recovery | `r` (or `R`) | strain hardening, saturation, **static recovery** | `[EST]` form; static recovery in these rocks `[HYP]` |
| L3 | L2 + kinematic hardening + recovery | `r`, `X` | directionality, reverse creep, Bauschinger | `[EST]` form; in shale/claystone `[HYP]` |

All four share the same flow rule (D.2), the same volumetric coupling (D.3) and the same
rate function (D.4). Higher levels are obtained by switching on terms, so lower levels are
exact special cases of higher levels — which is what makes likelihood-ratio and
information-criterion comparison legitimate.

### D.2 Flow rule `[EST]`

$$
\dot{\boldsymbol{\varepsilon}}^{\mathrm{cr}}
= \dot{\gamma}\left[\mathbf{N} + \frac{\beta_c}{3}\mathbf{I}\right],
\qquad
\mathbf{N} = \frac{\partial q}{\partial \boldsymbol{\xi}} = \frac{3}{2}\frac{\boldsymbol{\xi}}{q}
\tag{D.1}
$$

$$
\boldsymbol{\xi} = \mathbf{s} - \mathbf{X},
\qquad
q = \sqrt{\tfrac{3}{2}\,\boldsymbol{\xi}:\boldsymbol{\xi}}
\tag{D.2}
$$

`N` is deviatoric with `N:N = 3/2`, so `γ̇` is exactly the von Mises equivalent rate of the
deviatoric creep strain: `√(2/3 ε̇^cr,dev : ε̇^cr,dev) = γ̇`.

**Equivalent-stress function is pluggable `[CHOICE]`.** Von Mises (D.2) is the default.
For rock salt the Hosford measure was calibrated against true-triaxial hollow-cylinder tests
(Reedlunn 2018 SAND report) and should be used on the salt branch; its flow direction
`N = ∂q/∂ξ` is computed from principal values and is non-smooth when two principal values
coincide (Itasca recommends Hosford exponent `a ≥ 4` to avoid the singularity). The
interface therefore requires each `q(ξ)` implementation to supply `q`, `∂q/∂ξ` and
`∂²q/∂ξ²`.

### D.3 Volumetric creep coupling `[HYP]` for shale and claystone; `β_c = 0` for salt

$$
\dot{\varepsilon}_v^{\,\mathrm{cr}} = \beta_c\,\dot{\gamma}
\tag{D.3}
$$

| `β_c` | Meaning | Material |
| --- | --- | --- |
| `0` | isochoric creep | rock salt below the dilatancy boundary `[EST]` |
| `< 0` | **creep compaction** (tension-positive: volume decreases) | shale, claystone `[HYP]` |
| `> 0` | creep dilatancy | salt above the dilatancy boundary; damage onset |

Physical basis: Sone & Zoback (2013, doi:10.1190/geo2013-0051.1) observed sample volume
reduction during shale creep and attributed it to pore compaction. That supports `β_c < 0`
qualitatively. The constant-`β_c` form is a **first hypothesis**; a mean-stress-dependent
`β_c(σ'_m)` is the obvious refinement and is *required* by the dissipation inequality
outside the compressive regime (§F.5). Through (A.6) and (B.1), (D.3) is the term that
puts creep into the hydraulic field.

### D.4 Rate function `[EST]`

**Additive drag form (L1, L2a, L3a)**

$$
\dot{\gamma} = A\,\Theta_c(T)\left\langle \frac{q - R - \sigma_t}{\sigma_{ref}} \right\rangle^{n}
\tag{D.4}
$$

`⟨x⟩ = max(x, 0)`. With `σ_t = 0` and `R = 0` this is Norton; with `σ_t > 0` it is Perzyna
overstress. One expression covers both traditions in feasibility-report §6.

| Parameter | Units | Typical role |
| --- | --- | --- |
| `A` | 1/s | creep rate at `T₀` and unit normalised overstress |
| `σ_ref` | Pa | fixed at 1 MPa; makes `A` and `n` independent |
| `n` | – | stress exponent; ~3–7 salt, ~1 shale (creep linear in stress, Sone & Zoback) |
| `σ_t` | Pa | 0 for salt; > 0 for claystone (e.g. 4.79 MPa reported for Opalinus, preprint) |
| `Q` | J/mol | activation energy in `Θ_c` |

**Multiplicative strain-hardening form (L2b, L3b)** — required for shale, see §D.7

$$
\dot{\gamma} = A\,\Theta_c(T)\left\langle \frac{q - \sigma_t}{\sigma_{ref}} \right\rangle^{n}
\left(\frac{r_0 + r}{r_0}\right)^{-c}
\tag{D.5}
$$

`r` is a dimensionless hardening variable (§D.5), `c ≥ 0` the hardening exponent, `r₀ > 0`
the strain scale at which hardening becomes significant. It also removes the infinite initial
rate of the pure power law, but it is **not** merely a regularisation: it controls the apparent
time exponent over any realistic duration (§11, note under 11.2).

### D.5 Isotropic hardening variable with dynamic and static recovery

The hardening state is carried by a strain-like scalar `r` (dimensionless). Its evolution:

$$
\dot{r} = \dot{\gamma} - \dot{r}_{\mathrm{static}}
\tag{D.6}
$$

**Additive (L2a): Voce hardening with static recovery.** `R` is a function of `r`:

$$
R(r) = R_0 + (R_{sat} - R_0)\left(1 - e^{-b\,r}\right),
\qquad b = \frac{h_R}{R_{sat} - R_0}
\tag{D.7a}
$$

which, differentiated with `ṙ = γ̇`, gives the familiar rate form

$$
\dot{R} = h_R\left(1 - \frac{R - R_0}{R_{sat}-R_0}\right)\dot{\gamma}
\;-\; r_R\,\Theta_R(T)\,\big\langle R - R_0 \big\rangle^{m_R}
\tag{D.7}
$$

`[EST]` dynamic part (Voce; Chaboche 2008). `[HYP]` static part as applied to rock in a
coupled THM framework.

| Parameter | Units | Meaning |
| --- | --- | --- |
| `R₀` | Pa | fully annealed (recovered) drag; floor of static recovery |
| `R_sat` | Pa | saturated drag under monotone loading |
| `h_R` | Pa | initial hardening modulus `dR/dγ` at `R = R₀` |
| `r_R` | Pa^(1−m_R)/s | static recovery rate at `T₀` |
| `m_R` | – | static recovery exponent (`m_R = 1` gives exponential recovery) |
| `Q_R` | J/mol | activation energy of static recovery |

**Multiplicative (L2b): power-law strain hardening with static recovery.** `r` enters only
the rate function (D.5); there is no stored hardening energy (§F.3). Static recovery acts on
`r` directly:

$$
\dot{r}_{\mathrm{static}} = r_r\,\Theta_R(T)\,\langle r \rangle^{m_R}
\tag{D.8}
$$

with `r_r` in 1/s for `m_R = 1`.

### D.6 Kinematic hardening (L3) — Armstrong–Frederick with static recovery `[EST]` form

$$
\dot{\mathbf{X}} = \tfrac{2}{3}C_X\,\dot{\boldsymbol{\varepsilon}}^{\mathrm{cr,dev}}
- \gamma_X\,\dot{\gamma}\,\mathbf{X}
- r_X\,\Theta_X(T)\,\|\mathbf{X}\|^{m_X-1}\,\mathbf{X},
\qquad
\|\mathbf{X}\| = \sqrt{\tfrac{3}{2}\mathbf{X}:\mathbf{X}}
\tag{D.9}
$$

Substituting (D.1), `(2/3) C_X ε̇^cr,dev = (2/3) C_X γ̇ N`.

| Parameter | Units | Meaning |
| --- | --- | --- |
| `C_X` | Pa | initial kinematic hardening modulus |
| `γ_X` | – | dynamic recovery; saturation back stress `‖X‖_sat = C_X/γ_X` |
| `r_X` | Pa^(1−m_X)/s | static recovery rate at `T₀` |
| `m_X` | – | static recovery exponent |
| `Q_X` | J/mol | activation energy |

`[EST]`: Armstrong–Frederick with Chaboche static recovery is standard in metals
(Chaboche 2008). Back-stress hardening in rock salt is published (Reedlunn 2022,
doi:10.1201/9781003295808-1). `[HYP]`: its use in shale and claystone, and its embedding in
coupled THM.

Several back-stress components `X = Σ X_i` (Chaboche decomposition) are a trivial extension
and are **not** in the M0 build, for the same identifiability reason as the Kelvin chain.

### D.7 Correction to the feasibility report: what the shale data actually require

Working through the mapping of Rassouli & Zoback's power law onto this family exposes an
error, which must be corrected before the
hypotheses are used.

The shale law is `ε = σ B tⁿᵗ` with `n_t < 1` (here `n_t` denotes the *time* exponent, to
avoid collision with the stress exponent `n`). Eliminating `t` gives the equivalent
strain-hardening form:

$$
\dot{\varepsilon} = n_t\,(\sigma B)^{1/n_t}\,\varepsilon^{\,1 - 1/n_t}
\tag{D.10}
$$

This is a **state-variable law** — the state is the accumulated creep strain — with a rate
that decreases as strain accumulates. It is exactly (D.5) with `r = γ`, `r₀ → 0` and

$$
c = \frac{1}{n_t} - 1
\tag{D.11}
$$

Consequences:

1. **L1 (no state variable) cannot fit shale at all.** Norton gives constant creep rate at
   constant stress; shale shows strongly decaying primary creep. The feasibility report's
   prediction P5 ("model selection picks the no-state-variable model for shale") is
   therefore wrong as written.
2. **What Rassouli & Zoback actually showed** is that creep resumed after unload–recover
   periods of 3 h to 4 weeks *exactly where it stopped*. In this family that means: the
   hardening state `r` **does not statically recover** over 4 weeks at room temperature,
   i.e. `τ_R ≫ 4 weeks`, so `r_r ≈ 0`; and nothing kinematic is detectable under repeated
   same-direction loading (which, by §E.2, could not detect it anyway).
3. Their tests used one stress level per sample, so they **cannot distinguish time
   hardening from strain hardening** — both predict the same result at constant stress.
   A stress-step test would.
4. (D.11) holds only asymptotically (`γ ≫ r₀`); in practice `r₀` and `c` are fitted
   jointly — see the note under (11.2).

**Corrected statements (supersede feasibility report S1 and P5):**

> **S1′.** For clay-rich shale under same-direction total-stress cycling, creep is fully
> described by isotropic strain hardening with **no** static recovery on timescales up to 4
> weeks at room temperature (L2b with `r_r = 0`), and no kinematic component. Cyclic loading
> has no effect beyond the accumulated creep strain it produces.

> **P5′.** Model selection on held-out cycles selects L2b with `r_r = 0` for shale, and L3a
> (with `r_X > 0`) for salt. Falsified if shale selects `r_r > 0` or a kinematic term, or
> salt selects a level without a back stress.

The central hypothesis H0 survives with one sharpened clause: apparent history dependence
at structure scale is predominantly structural **beyond what monotone strain hardening
predicts**. Recorded as.

### D.8 Limiting cases of the family

| Setting | Recovers |
| --- | --- |
| `A = 0` | L0 thermoelasticity |
| `h_R = C_X = r_R = r_X = 0`, `R₀ = 0`, `σ_t = 0` | Norton power law |
| `σ_t = σ_y`, `A → ∞` | rate-independent von Mises plasticity |
| `r_R = r_X = 0` | strain hardening with saturation, no dwell effect (Munson–Dawson-like transient) |
| `h_R = 0`, `R(0) > R₀`, `γ̇ = 0` | pure static recovery: `R → R₀` with time constant `τ_R` |
| `C_X = 0` | L2 (no directionality) |
| `γ_X = 0`, `r_X = 0` | linear (Prager) kinematic hardening; with `n = 1` and `σ_t = 0` this is **isomorphic to a Kelvin–Voigt element** (§C.2, B-03a) |
| L2b with `r₀ → 0`, `r_r = 0`, constant `q` | time-power-law creep `γ ∝ t^{1/(1+c)}` — the shale law |
| `β_c = 0` | isochoric creep, H field decoupled from creep |

### D.9 Steady-state creep as a hardening–recovery balance `[EST]` concept

With static recovery switched on, L2a at constant `q` and `T` has a true steady state where
dynamic hardening balances static recovery (the Bailey–Orowan picture):

$$
h_R\left(1 - \frac{R_{ss}-R_0}{R_{sat}-R_0}\right)\dot{\gamma}_{ss}
= r_R\,\Theta_R\,(R_{ss}-R_0)^{m_R},
\qquad
\dot{\gamma}_{ss} = A\,\Theta_c\left(\frac{q - R_{ss} - \sigma_t}{\sigma_{ref}}\right)^{n}
\tag{D.12}
$$

Two equations for `(R_ss, γ̇_ss)`. Without static recovery, `R → R_sat` and creep either
stops (`q ≤ R_sat + σ_t`, exhaustion creep) or continues at a Norton rate with offset
`R_sat`. **This is a structural prediction that distinguishes L2a with and without static
recovery from a single long creep test**: static recovery is what makes "secondary creep"
a genuine steady state rather than a saturated offset.

### D.10 Recovery time constants — the link to hypothesis S2

At zero creep rate (`γ̇ = 0`, e.g. during a dwell at low load), (D.7) reduces to

$$
\dot{R} = -r_R\,\Theta_R\,(R - R_0)^{m_R}
\tag{D.13}
$$

For `m_R = 1`:

$$
R(t_d) = R_0 + (R_i - R_0)\,e^{-t_d/\tau_R},
\qquad
\tau_R = \frac{1}{r_R\,\Theta_R(T)}
\tag{D.14}
$$

For `m_R ≠ 1`, linearising about a state `R*` gives `τ_R = 1/[m_R r_R Θ_R (R*−R₀)^{m_R−1}]`.
Identical expressions hold for `X` with `r_X`, `m_X`, `Θ_X`.

(D.14) **is prediction P2** of the feasibility report in closed form: post-dwell hardening
decays exponentially with dwell duration `t_d`, with a single, temperature-dependent time
constant. It is also benchmark B-03b (§11).

---

## E. Isotropic versus kinematic hardening: is a scalar enough?

### E.1 Short answer

**A scalar hardening variable is sufficient for proportional, same-direction loading,
including repeated identical cycles. It is provably insufficient for (i) reverse creep and
(ii) transients after a change in loading direction.** Both are central to cyclic storage,
where the deviator at a cavern wall or a caprock reverses sign between injection and
withdrawal.

### E.2 Theorem: scalar hardening cannot produce reverse creep

*Claim.* If `X ≡ 0`, then for any scalar hardening variable(s) and any rate function
`γ̇ ≥ 0`:

$$
\mathbf{s} : \dot{\boldsymbol{\varepsilon}}^{\mathrm{cr,dev}} = \dot{\gamma}\,q \;\geq\; 0
\tag{E.1}
$$

*Proof.* With `X = 0`, `ξ = s` and `N = (3/2)s/q`. Then
`s : ε̇^cr,dev = γ̇ s : (3/2)s/q = γ̇ (3/2)(s:s)/q = γ̇ (3/2)(2/3)q²/q = γ̇ q ≥ 0`. ∎

So the deviatoric creep strain rate always does non-negative work on the **current**
deviator. Reverse creep — straining against the applied deviator after a stress drop — is
`s : ε̇^cr,dev < 0`, which (E.1) forbids. A scalar model can at most **arrest** creep
(`γ̇ → 0` when `q ≤ R + σ_t`).

*With a back stress*, `ξ = s − X` and

$$
\mathbf{s} : \dot{\boldsymbol{\varepsilon}}^{\mathrm{cr,dev}}
= \tfrac{3}{2}\,\frac{\dot{\gamma}}{q}\;\mathbf{s}:(\mathbf{s}-\mathbf{X})
\tag{E.2}
$$

which is negative whenever `s:X > s:s`, i.e. after a stress drop that leaves the stored back
stress larger than the new deviator in the same direction. The creep strain then runs
**backwards**. This is the mechanism behind reverse creep, and it explains Reedlunn's
finding that only combined drag + back stress reproduced it,
rather than merely citing it.

Note that Munson–Dawson's implementation explicitly clamps negative transient rates
(Sierra/SM documentation) — consistent with this theorem: a scalar transient variable
*cannot* represent reverse creep, so the implementation forbids it.

### E.3 Non-proportional paths

Consider a deviator that rotates at constant `q` (a circular path in the deviatoric plane).

- **L2 (scalar):** `γ̇` depends only on `q`, so the creep rate is identical to proportional
  loading at the same `q`. No transient on direction change.
- **L3 (back stress):** `X` lags behind `s`. After a direction change, `ξ = s − X` is larger
  than in proportional loading, so `q` and `γ̇` jump, then decay as `X` re-aligns. The extreme
  case is reversal (`s → −s`), where `‖ξ‖` approaches `‖s‖ + ‖X‖`.

The axisymmetric compression → extension switch in Reedlunn's salt simulations is a
reversal of this kind, and is exactly where L2 and L3 diverge most. **That is the experiment
that discriminates them (P4), and it is precisely what repeated same-direction cycling
(Rassouli & Zoback) cannot do.**

### E.4 Additional non-proportional hardening `[HYP]`, not in M0

Metals show *extra* isotropic hardening under 90° out-of-phase paths, which neither L2 nor
L3 captures. The standard remedy is a non-proportionality measure that raises `R_sat`:

$$
\Phi_{np} = 1 - \left(\hat{\mathbf{X}} : \hat{\mathbf{N}}\right)^2,
\qquad
R_{sat}^{\,\mathrm{eff}} = R_{sat}\,(1 + \eta_{np}\,\bar{\Phi}_{np})
\tag{E.3}
$$

where hats denote unit tensors and `Φ̄_np` a relaxed (lagged) version of `Φ_np`.
**Recommendation: do not implement.** Calibrating `η_np` needs true-triaxial
non-proportional creep data, which we did not find for any of the three rock classes.
Reserve the interface hook; implement only if such data appear.

### E.5 Decision summary for E

| Loading class | Scalar (L2) sufficient? | Needs back stress (L3)? |
| --- | --- | --- |
| Monotone creep, one direction | yes | no |
| Repeated identical cycles, same direction | yes | no — and such data **cannot** detect L3 |
| Stress drop with reverse creep | **no** (Theorem E.2) | yes |
| Load reversal (injection ↔ withdrawal at a wall) | **no** | yes |
| Rotating principal axes, non-proportional | **no** (no transient) | yes for transient; extra hardening needs (E.3) |

---

## F. Thermodynamic framework

### F.1 Approach

Coleman–Noll procedure for a saturated porous skeleton (Coussy 2004, ch. 3–4). We do **not**
require the model to be a generalised standard material: Armstrong–Frederick hardening and
non-associated volumetric creep are not derivable from a single convex potential. We require
only that the Clausius–Duhem inequality holds for every admissible process, and we prove it
term by term.

### F.2 Skeleton work and the stress that drives inelastic flow `[EST]`

For the porous skeleton, the rate of work supplied per unit reference volume is
(Coussy 2004):

$$
\dot{W} = \boldsymbol{\sigma}:\dot{\boldsymbol{\varepsilon}} + p\,\dot{\phi}
\tag{F.1}
$$

Splitting `φ` into a reversible part and an inelastic part `φ^in = α_in ε_v^in` (B.1), the
work done on inelastic strain is

$$
\boldsymbol{\sigma}:\dot{\boldsymbol{\varepsilon}}^{\mathrm{in}} + p\,\alpha_{in}\,\dot{\varepsilon}_v^{\,\mathrm{in}}
= \left(\boldsymbol{\sigma} + \alpha_{in}\,p\,\mathbf{I}\right):\dot{\boldsymbol{\varepsilon}}^{\mathrm{in}}
\equiv \boldsymbol{\sigma}'':\dot{\boldsymbol{\varepsilon}}^{\mathrm{in}}
\tag{F.2}
$$

**Consequence `[EST]`:** the stress conjugate to inelastic strain is the *inelastic* effective
stress `σ'' = σ + α_in p I`, not Biot's `σ' = σ + α p I`. With `α_in = 1` it is Terzaghi's
effective stress. This is the thermodynamic reason the literature finds inelastic behaviour
governed by Terzaghi effective stress while elastic deformation follows Biot.

Their deviators coincide (`dev σ'' = dev σ' = s`), so `q` and the flow direction `N` are
unaffected. Only the mean stress differs:

$$
\sigma''_m = \sigma'_m + (\alpha_{in} - \alpha)\,p
\tag{F.3}
$$

**Implementation rule:** any volumetric creep term (`β_c`, and any mean-stress dependence of
the rate function) uses `σ''_m`, not `σ'_m`.

### F.3 Helmholtz free energy

Per unit reference volume, decomposed into independent contributions:

$$
\psi = \psi^{\mathrm{tpe}}(\boldsymbol{\varepsilon}^{\mathrm{e}}, p, T)
+ \psi^{\mathrm{ve}}(\mathbf{e}^{\mathrm{ve}})
+ \psi^{R}(\alpha)
+ \psi^{X}(\mathbf{a})
\tag{F.4}
$$

**Thermo-poroelastic part `[EST]`.** The standard linear thermo-poroelastic potential of
Coussy (2004), whose derivatives return `σ'`, the fluid-content relation underlying (A.6),
and the entropy. It is fully reversible and contributes nothing to the intrinsic
dissipation; it is not reproduced here.

**Viscoelastic part `[EST]`:**

$$
\psi^{\mathrm{ve}} = G_K\,\mathbf{e}^{\mathrm{ve}}:\mathbf{e}^{\mathrm{ve}},
\qquad
\frac{\partial \psi^{\mathrm{ve}}}{\partial \mathbf{e}^{\mathrm{ve}}} = 2G_K\,\mathbf{e}^{\mathrm{ve}}
\tag{F.5}
$$

**Isotropic hardening, additive L2a `[EST]` (resolving O-1).** `R₀` is a
dissipative threshold, not stored energy; only the increment `R_st = R − R₀` is stored. The
stored energy is quadratic (Chaboche type) in an energetic internal variable `α`:

$$
\psi^{R}(\alpha) = \tfrac{1}{2}\,h_R\,\alpha^2 = \frac{R_{st}^2}{2h_R},
\qquad
R_{st} \equiv \frac{\partial\psi^R}{\partial \alpha} = h_R\,\alpha,
\qquad
\dot{\alpha} = \dot{\gamma}\Big(1 - \frac{R_{st}}{\Delta R}\Big) - \dot{\alpha}_{\mathrm{static}}
\tag{F.6}
$$

with `ΔR = R_sat − R₀`. Multiplying the `α` law by `h_R` reproduces (D.7) exactly, so the
mechanical response (Δγ, R_st, stress, tangent) is the one of (D.7). `ψ^R` is bounded by
`ΔR²/(2h_R)`. The part `h_R γ̇ R_st/ΔR` of the drag growth (dynamic recovery) is dissipated,
not stored, so the stored fraction (F.15) tends to zero at saturation.

*Rejected alternative.* Defining `ψ^R` on the accumulated strain `r` of (D.6), with
`∂ψ^R/∂r = R_st`, stores `R_st γ̇` for ever: `ψ^R` grows without bound after saturation and
the stored fraction tends to `ΔR/q`, contradicting §F.7 (Errata O-1).

Storing `R₀` as energy instead would subtract `R₀ γ̇` from the dissipation and can make it
negative for small overstress — a real error seen in implementations.

**Isotropic hardening, multiplicative L2b `[CHOICE]`.** `ψ^R ≡ 0`. `r` is a history variable
that parametrises the rate function (D.5) but has no thermodynamic conjugate. This is
admissible (the inequality only requires `D ≥ 0`); the physical consequence is that **no
energy is stored in hardening**, so *all* inelastic work is dissipated as heat.

**Kinematic hardening L3 `[EST]`** (strain-like variable `a`):

$$
\psi^{X} = \tfrac{1}{3}\,C_X\,\mathbf{a}:\mathbf{a},
\qquad
\mathbf{X} = \frac{\partial\psi^X}{\partial\mathbf{a}} = \tfrac{2}{3}C_X\,\mathbf{a},
\qquad
\dot{\mathbf{a}} = \frac{3}{2C_X}\dot{\mathbf{X}}
\tag{F.7}
$$

**Neglected `[CHOICE]`:** temperature dependence of the *stored-energy* parameters
(`R_sat`, `C_X`, `G_K`). If they depend on `T`, latent-heat-like terms
`−T ∂²ψ/∂T∂r · ṙ` appear in the energy equation. Rates may depend on `T` freely (Arrhenius);
stored-energy parameters are held constant in M0.

### F.4 Intrinsic dissipation `[EST]` procedure; the evaluation for this family is new

$$
\mathcal{D}_{\mathrm{int}}
= \boldsymbol{\sigma}'':\dot{\boldsymbol{\varepsilon}}^{\mathrm{cr}}
+ \mathbf{s}:\dot{\mathbf{e}}^{\mathrm{ve}}
- \frac{\partial\psi^{\mathrm{ve}}}{\partial\mathbf{e}^{\mathrm{ve}}}:\dot{\mathbf{e}}^{\mathrm{ve}}
- R_{st}\,\dot{\alpha}
- \mathbf{X}:\dot{\mathbf{a}}
\;\geq\; 0
\tag{F.8}
$$

Evaluate each term with the evolution laws of §D.

*Creep work.* With (D.1), `σ'':ε̇^cr = γ̇ s:N + γ̇ β_c σ''_m`.

*Back-stress term.* From (D.9) and (F.7), using `X:X = (2/3)‖X‖²`:

$$
\mathbf{X}:\dot{\mathbf{a}}
= \dot{\gamma}\,\mathbf{X}:\mathbf{N}
- \frac{\gamma_X}{C_X}\,\dot{\gamma}\,\|\mathbf{X}\|^2
- \frac{r_X\Theta_X}{C_X}\,\|\mathbf{X}\|^{m_X+1}
\tag{F.9}
$$

*Combining the deviatoric terms.* `γ̇ s:N − γ̇ X:N = γ̇ ξ:N = γ̇ (3/2) ξ:ξ / q = γ̇ q`.

*Isotropic term.* With (F.6), `R_st α̇ = γ̇ R_st(1 − R_st/ΔR) − R_st α̇_static`.

Result:

$$
\boxed{\;
\mathcal{D}_{\mathrm{int}}
= \underbrace{\dot{\gamma}\Big[\Big(q - R_{st} + \frac{R_{st}^2}{\Delta R}\Big) + \beta_c\,\sigma''_m\Big]}_{\text{flow}}
+ \underbrace{\frac{\gamma_X}{C_X}\dot{\gamma}\|\mathbf{X}\|^2}_{\text{dyn. recovery of }X}
+ \underbrace{\frac{r_X\Theta_X}{C_X}\|\mathbf{X}\|^{m_X+1}}_{\text{static recovery of }X}
+ \underbrace{R_{st}\,\dot{\alpha}_{\mathrm{static}}}_{\text{static recovery of }R}
+ \underbrace{\eta_K\,\dot{\mathbf{e}}^{\mathrm{ve}}:\dot{\mathbf{e}}^{\mathrm{ve}}}_{\text{viscoelastic}}
\;}
\tag{F.10}
$$

For L2b set `R_st = 0` in the flow term and drop the `R_st α̇_static` term.

For L2a, the static recovery written in `R`-space in (D.7) maps to `α`-space as

$$
\dot{\alpha}_{\mathrm{static}} = \frac{r_R\,\Theta_R\,R_{st}^{\,m_R}}{h_R} \;\geq\; 0,
\qquad
R_{st}\,\dot{\alpha}_{\mathrm{static}} = \frac{r_R\,\Theta_R\,R_{st}^{\,m_R+1}}{h_R}
\quad\text{for } R_0 \le R < R_{sat}
\tag{F.11}
$$

(with `m_R = 1` and `r_R = 1/τ_R` in the Phase 1 implementation).

### F.5 Admissibility conditions

Every term in (F.10) except one is non-negative under simple sign conditions on parameters:

| Term | Non-negative if | Enforced at |
| --- | --- | --- |
| `γ̇ (q − R_st + R_st²/ΔR)` | `γ̇ > 0 ⇒ q − R_st > R₀ + σ_t`; so need `R₀ ≥ 0`, `σ_t ≥ 0` | parameter load |
| dynamic recovery of `X` | `C_X > 0`, `γ_X ≥ 0` | parameter load |
| static recovery of `X` | `r_X ≥ 0` | parameter load |
| static recovery of `R` | `r_R ≥ 0`, `R₀ ≤ R < R_sat` | parameter load + state assertion |
| viscoelastic | `η_K > 0` | parameter load |
| **volumetric creep `γ̇ β_c σ''_m`** | **not sign-definite** | **runtime, pointwise** |

**The volumetric term is the one place the dissipation inequality can fail.** Compaction
(`β_c < 0`) under *tensile* `σ''_m` gives a negative contribution; so does dilatancy
(`β_c > 0`) under *compressive* `σ''_m`. The general condition is

$$
\beta_c\,\sigma''_m \;\geq\; -\Big(q - R_{st} + \frac{R_{st}^2}{\Delta R}\Big)
\qquad\text{whenever } \dot\gamma > 0
\tag{F.12}
$$

the creep analogue of the requirement that dilatancy angle not exceed friction angle.

**Recommended compaction form `[HYP]`, admissible by construction:**

$$
\beta_c(\sigma''_m) = -\beta_{c0}\,\frac{\langle -\sigma''_m\rangle}{\langle -\sigma''_m\rangle + \sigma_c},
\qquad \beta_{c0} \ge 0,\;\sigma_c > 0
\tag{F.13}
$$

Then `β_c σ''_m = β_c0 ⟨−σ''_m⟩² / (⟨−σ''_m⟩ + σ_c) ≥ 0` always: compaction occurs only under
compressive mean stress, saturates at `β_c0` for `|σ''_m| ≫ σ_c`, and vanishes in tension.
(F.13) is the **default for shale and claystone**. Constant `β_c` is retained only for
verification; dilatancy (`β_c > 0`, salt above the dilatancy boundary) is out of M0 scope and,
when added, requires the runtime check (F.12).

**Runtime check.** After each accepted step, evaluate `D_int` at every quadrature point and
record `min(D_int)`. A value below `−10⁻¹⁰ × max(|σ''|·|ε̇^cr|)` is a bug or an inadmissible
parameter set, and is logged as an error in the solver diagnostics.

### F.6 Thermal and hydraulic dissipation `[EST]`

$$
\mathcal{D}_{\mathrm{th}} = \frac{1}{T}\nabla T\cdot\boldsymbol{\lambda}_{\mathrm{eff}}\nabla T \geq 0,
\qquad
\mathcal{D}_{\mathrm{f}} = (\nabla p - \rho_f\mathbf{g})\cdot\frac{\mathbf{k}}{\mu_f}(\nabla p - \rho_f\mathbf{g}) \geq 0
\tag{F.14}
$$

Both are non-negative iff `λ_eff` and `k/μ_f` are positive semi-definite — checked at
parameter load for anisotropic tensors (eigenvalues ≥ 0). `D_f` is **not** added as a heat
source `[CHOICE]`: it is `O(10⁻⁶)` of conduction at these permeabilities.

### F.7 Heat source and the stored-energy fraction

The source in (A.10) is `D_int` from (F.10), multiplied by a switch `χ_D ∈ {0, 1}`, **not**
by a Taylor–Quinney factor. The fraction of inelastic work stored is then a model output:

$$
f_{\mathrm{stored}} = 1 - \frac{\mathcal{D}_{\mathrm{int}}}{\boldsymbol{\sigma}'':\dot{\boldsymbol{\varepsilon}}^{\mathrm{cr}} + \mathbf{s}:\dot{\mathbf{e}}^{\mathrm{ve}}}
\tag{F.15}
$$

It is zero for L1 and L2b, positive and decreasing towards zero at saturation for L2a (with
the potential (F.6)) and L3.
This is itself a testable prediction: for L2b, every joule of creep work heats the rock.

---

## G. Implicit time integration and the integration-point algorithm

### G.1 Global time discretisation `[CHOICE]`

Backward Euler for all three fields, monolithic Newton. Backward Euler is L-stable, which
matters because creep with `n ≈ 5` is extremely stiff, and is first-order accurate, which is
managed by step-size control (§G.6). Second-order schemes (BDF2, θ = 1/2) are not used in M0:
Crank–Nicolson is not L-stable and produces oscillations in the stiff creep variables after
load jumps — exactly the cyclic-loading situation.

### G.2 Inputs and outputs of the local update

At each quadrature point, for a global Newton iterate:

| Inputs | Committed state at `t_n` | Outputs at `t_{n+1}` |
| --- | --- | --- |
| `ε_{n+1}` (from `u`), `p_{n+1}`, `T_{n+1}`, `Δt` | `ε^cr_n`, `e^ve_n`, `R_st,n` or `r_n`, `X_n`, `φ_n`, `γ_n` | `σ_{n+1}`, all trial state, `D_int`, and the tangents of §G.5 |

**Plane strain and axisymmetry.** Strain and stress at quadrature points are stored as **full
3D tensors** (4 independent components in plane strain: xx, yy, zz, xy; 4 in axisymmetry with
θθ in place of zz). In plane strain `ε_zz = 0` but `σ_zz ≠ 0` and **`ε^cr_zz ≠ 0`**. Storing
only the in-plane components silently violates incompressibility of the creep flow and is a
common bug.

### G.3 Algorithm (L3a with Kelvin, `m_R = m_X = 1` — the M0 default)

**Step 1 — thermal strain.** `ε^th_{n+1} = (β_s/3)(T_{n+1} − T₀) I`.

**Step 2 — Kelvin element absorbed into a modified shear modulus `[EST]` (algorithmic).**
Backward Euler on (C.4) gives

$$
\mathbf{e}^{\mathrm{ve}}_{n+1} = \tilde{\mathbf{e}}^{\mathrm{ve}}_n + \omega\,\mathbf{s}_{n+1},
\qquad
\tilde{\mathbf{e}}^{\mathrm{ve}}_n = \frac{\mathbf{e}^{\mathrm{ve}}_n}{1 + \Delta t/\tau_K},
\qquad
\omega = \frac{\Delta t/\eta_K}{1 + \Delta t/\tau_K}
\tag{G.1}
$$

Substituting into `s = 2G(e − e^ve − e^cr)` and solving for `s_{n+1}`:

$$
\mathbf{s}_{n+1} = \tilde{\mathbf{s}}^{\,tr} - 2\tilde{G}\,\Delta\gamma\,\mathbf{N},
\qquad
\tilde{G} = \frac{G}{1 + 2G\omega},
\qquad
\tilde{\mathbf{s}}^{\,tr} = 2\tilde{G}\left(\mathbf{e}_{n+1} - \tilde{\mathbf{e}}^{\mathrm{ve}}_n - \mathbf{e}^{\mathrm{cr}}_n\right)
\tag{G.2}
$$

The radial-return structure is preserved with `G → G̃`. Checks: `Δt → 0 ⇒ G̃ → G`;
`η_K → ∞ ⇒ G̃ → G`; `Δt → ∞ ⇒ G̃ → G G_K/(G + G_K)` (springs in series). ✓

**Step 3 — recovery denominators** (explicit in `Δγ` for `m = 1`):

$$
D_X = 1 + \gamma_X\Delta\gamma + \Delta t\,r_X\Theta_X,
\qquad
D_R = 1 + \frac{h_R\,\Delta\gamma}{R_{sat}-R_0} + \Delta t\,r_R\Theta_R
\tag{G.3}
$$

**Step 4 — hardening updates as functions of `Δγ`.**

$$
\mathbf{X}_{n+1} = \frac{\mathbf{X}_n + \tfrac{2}{3}C_X\Delta\gamma\,\mathbf{N}}{D_X},
\qquad
R_{st,n+1} = \frac{R_{st,n} + h_R\,\Delta\gamma}{D_R}
\tag{G.4}
$$

**Step 5 — direction and magnitude.** Since `ξ_{n+1} = s_{n+1} − X_{n+1}` and every correction
is parallel to `N`:

$$
\boldsymbol{\xi}^* = \tilde{\mathbf{s}}^{\,tr} - \frac{\mathbf{X}_n}{D_X},
\qquad
q^* = \sqrt{\tfrac{3}{2}\boldsymbol{\xi}^*:\boldsymbol{\xi}^*},
\qquad
\mathbf{N} = \frac{3}{2}\frac{\boldsymbol{\xi}^*}{q^*}
\tag{G.5}
$$

$$
q_{n+1}(\Delta\gamma) = q^*(\Delta\gamma) - 3\tilde{G}\,\Delta\gamma - \frac{C_X\,\Delta\gamma}{D_X}
\tag{G.6}
$$

(`q*` depends on `Δγ` only through `D_X`, and only when `γ_X > 0`.)

**Step 6 — the scalar residual.** For L3a/L2a (additive drag):

$$
F(\Delta\gamma) = \Delta\gamma - \Delta t\,A\,\Theta_c\left\langle\frac{q_{n+1} - R_0 - R_{st,n+1} - \sigma_t}{\sigma_{ref}}\right\rangle^{n} = 0
\tag{G.7a}
$$

For L2b/L3b (multiplicative), with `r_{n+1} = (r_n + Δγ)/(1 + Δt r_r Θ_R)`:

$$
F(\Delta\gamma) = \Delta\gamma - \Delta t\,A\,\Theta_c\left\langle\frac{q_{n+1} - \sigma_t}{\sigma_{ref}}\right\rangle^{n}\left(\frac{r_0 + r_{n+1}}{r_0}\right)^{-c} = 0
\tag{G.7b}
$$

**Well-conditioned form for large `n` `[CHOICE]`.** For `n ≳ 3` and long steps, (G.7) is
badly scaled. Solve instead the equivalent overstress form

$$
\tilde{F}(\Delta\gamma) = \frac{q_{n+1} - R_0 - R_{st,n+1} - \sigma_t}{\sigma_{ref}} - \left(\frac{\Delta\gamma}{\Delta t\,A\,\Theta_c}\right)^{1/n} = 0
\tag{G.8}
$$

which has the same root but bounded derivatives.

**Step 7 — the static-recovery-only step.** Evaluate the overstress at `Δγ = 0` **with
static recovery already applied** (G.3–G.6 with `Δγ = 0`). If it is `≤ 0`, set `Δγ = 0` and
**still commit the recovered `X_{n+1} = X_n/D_X`, `R_st,n+1 = R_st,n/D_R`.**

> **This is the most consequential implementation detail in the document.** Standard
> return-mapping codes treat "no flow" as "no state change" and skip the update. That deletes
> static recovery during every dwell — exactly the mechanism hypotheses S2 and P2 test. A
> regression test (B-03b) must fail if this branch skips the update.

**Step 8 — root finding with guaranteed convergence.** `F(0) ≤ 0` always. As `Δγ` grows,
`q_{n+1}` falls at least as fast as `3G̃Δγ` while `q*` stays bounded, so the overstress becomes
zero at a finite `Δγ_ub` where `F(Δγ_ub) = Δγ_ub > 0`. A root is therefore **bracketed** in
`[0, Δγ_ub]`. Use safeguarded Newton: a Newton step that leaves the bracket or fails to reduce
`|F|` by half is replaced by bisection. Find `Δγ_ub` from
`(q*₀ − R₀ − R_st,n/D_R − σ_t)/(3G̃)` and double it until the overstress is non-positive.

`F` is strictly monotone when `γ_X = 0` or `X_n ∥ s̃^tr`. Otherwise `dq*/dΔγ` has indefinite
sign and uniqueness is not guaranteed in pathological states; bisection still returns a root.

Initial guess (following Reedlunn's finding that the guess dominates robustness):
`Δγ⁰ = min(Δt A Θ_c ⟨overstress(0)/σ_ref⟩ⁿ, ½ Δγ_ub)`.

Tolerances: `|F̃| < 10⁻¹²` relative, max 50 iterations; on failure, raise
`LocalSolveFailure`, which triggers a global time-step cut (§G.6), never a silent partial
result.

**Step 9 — volumetric and final updates.**

$$
\sigma'_{m,n+1} = K_d\left(\varepsilon_{v,n+1} - \varepsilon^{\mathrm{cr}}_{v,n} - \beta_c\,\Delta\gamma - \beta_s(T_{n+1}-T_0)\right)
\tag{G.9}
$$

With the admissible form (F.13), `β_c` depends on `σ''_m`, which depends on `Δγ` through
(G.9). This adds one scalar unknown; solve `(Δγ, σ''_m)` jointly with a 2×2 Newton, or nest a
fixed-point on `σ''_m` (contracting because `|K_d Δγ ∂β_c/∂σ''_m| < 1` for admissible
parameters at practical `Δγ`; verify at runtime).

Then:

$$
\begin{aligned}
\Delta\boldsymbol{\varepsilon}^{\mathrm{cr}} &= \Delta\gamma\left(\mathbf{N} + \tfrac{\beta_c}{3}\mathbf{I}\right), &
\mathbf{e}^{\mathrm{ve}}_{n+1} &= \tilde{\mathbf{e}}^{\mathrm{ve}}_n + \omega\,\mathbf{s}_{n+1},\\
\boldsymbol{\sigma}'_{n+1} &= \mathbf{s}_{n+1} + \sigma'_{m,n+1}\mathbf{I}, &
\boldsymbol{\sigma}_{n+1} &= \boldsymbol{\sigma}'_{n+1} - \alpha\,p_{n+1}\mathbf{I},\\
\gamma_{n+1} &= \gamma_n + \Delta\gamma, &
\phi_{n+1} &\text{ from (B.2)}, \quad \mathcal{D}_{\mathrm{int}} \text{ from (F.10)}.
\end{aligned}
\tag{G.10}
$$

### G.4 State-commit protocol

Two copies of every state variable live at quadrature points: `state_n` (committed) and
`state_trial` (written by every call of the local update).

| Event | Action |
| --- | --- |
| Global Newton iteration | local update reads **only** `state_n`, writes **only** `state_trial` |
| Global Newton converges and step accepted by error control | `state_n ← state_trial` (single array copy) |
| Newton diverges / `LocalSolveFailure` / error estimate too large | discard `state_trial`; `Δt ← Δt/2`; retry from `state_n` |

`state_n` is never written during iterations. Benchmark B-15 checks bit-identical restoration
after a forced rejection.

### G.5 Consistent tangent

**General statement — implicit function theorem `[EST]`.** Let the local unknowns be `z`
(here `z = Δγ`, or `(Δγ, σ''_m)` with F.13), satisfying `F(z; ε, p, T) = 0`, and let
`σ_{n+1} = Σ(z; ε, p, T)`. Then

$$
\frac{d\boldsymbol{\sigma}}{d\bullet}
= \frac{\partial\boldsymbol{\Sigma}}{\partial\bullet}
- \frac{\partial\boldsymbol{\Sigma}}{\partial z}\left(\frac{\partial F}{\partial z}\right)^{-1}\frac{\partial F}{\partial\bullet},
\qquad \bullet \in \{\boldsymbol{\varepsilon}, p, T\}
\tag{G.11}
$$

This is the formula to implement, generically, for every level of the family. Analytical
closed forms are given below for verification.

**Closed form, L1 with Kelvin and constant `β_c` (verification reference).** Define the
algorithmic rate sensitivity

$$
\kappa = \Delta t\,A\,\Theta_c\,\frac{n}{\sigma_{ref}}\left(\frac{q - \sigma_t}{\sigma_{ref}}\right)^{n-1}
\quad[\mathrm{Pa}^{-1}]
\tag{G.12}
$$

Then, with `q^tr = q*` and `N` evaluated at the solution,

$$
\mathbb{C}^{\mathrm{alg}}
= 3K_d\,\mathbb{I}_{\mathrm{vol}}
+ 2\tilde{G}\left(1 - \frac{3\tilde{G}\Delta\gamma}{q^{tr}}\right)\mathbb{I}_{\mathrm{dev}}
+ 4\tilde{G}^2\left(\frac{\Delta\gamma}{q^{tr}} - \frac{\kappa}{1 + 3\tilde{G}\kappa}\right)\mathbf{N}\otimes\mathbf{N}
- \frac{2\tilde{G}K_d\,\beta_c\,\kappa}{1 + 3\tilde{G}\kappa}\,\mathbf{I}\otimes\mathbf{N}
\tag{G.13}
$$

*Checks.* `κ → 0` (no creep): `C^alg → 3K_d 𝕀_vol + 2G̃ 𝕀_dev`. `κ → ∞`, `β_c = 0`,
`G̃ = G`: with `N⊗N = (3/2) n̂⊗n̂` the last-but-one term becomes
`−2G(1 − 3GΔγ/q^tr) n̂⊗n̂`, the Simo–Hughes perfectly-plastic radial-return tangent. ✓

**L2a extension.** Replace `3G̃κ` by `κ(3G̃ + H_R)` in both denominators, where

$$
H_R = \frac{d R_{st,n+1}}{d\Delta\gamma} = \frac{h_R}{D_R}\left(1 - \frac{R_{st,n+1}}{R_{sat} - R_0}\right) \geq 0
\tag{G.14}
$$

**Non-symmetry.** The `I⊗N` term makes `C^alg` **non-symmetric whenever `β_c ≠ 0`**. The
global Jacobian is non-symmetric anyway (advection, coupling), so this adds no new
requirement — but any attempt to use CG or a symmetric factorisation must be rejected at
configuration time.

**Coupling tangents required by the monolithic Newton.**

$$
\frac{\partial\boldsymbol{\sigma}}{\partial p} = -\alpha\,\mathbf{I} + (\text{terms from }\beta_c(\sigma''_m)\text{ via F.3})
\tag{G.15}
$$

$$
\frac{\partial\boldsymbol{\sigma}}{\partial T}
= -K_d\,\beta_s\,\mathbf{I}
- \left(2\tilde{G}\mathbf{N} + K_d\beta_c\mathbf{I}\right)\frac{d\Delta\gamma}{dT},
\qquad
\frac{d\Delta\gamma}{dT} = \frac{\Delta\gamma\,Q/(R_{gas}T^2)}{1 + \kappa(3\tilde{G} + H_R)}
\tag{G.16}
$$

(G.16) is written for L1/L2a without static recovery. With `r_R, r_X > 0`, `D_R` and `D_X` also depend on `T` through `Θ_R`, `Θ_X`, contributing further terms to `∂F/∂T`; these are produced automatically by the generic form (G.11) and are a reason to implement (G.11) rather than closed forms.

The Arrhenius term in (G.16) is routinely omitted. Without it Newton loses quadratic
convergence whenever creep is temperature-sensitive — which is every application here.
The hydraulic equation also needs `∂Δε_v^cr/∂{ε, p, T} = β_c ∂Δγ/∂{ε, p, T}` (plus
`∂β_c/∂σ''_m` terms under F.13).

**Verification of every tangent** (B-04): compare against complex-step derivatives of the
local update, `Im[f(x + ih)]/h` with `h = 10⁻³⁰`, at randomly sampled states. Pass criterion:
relative error `< 10⁻⁸`.

### G.6 Adaptive time stepping `[CHOICE]`

A step is rejected and halved if any of the following holds; otherwise the next step may grow
by at most ×1.5:

| Criterion | Threshold (default) | Purpose |
| --- | --- | --- |
| Global Newton not converged | > 12 iterations | robustness |
| `LocalSolveFailure` anywhere | — | robustness |
| `max Δγ` over quadrature points | > `Δγ_tol = 10⁻³` | creep accuracy for first-order BE |
| `max Δt r Θ` (both recovery terms) | > 0.2 | **resolve static recovery** — BE smears exponential decay; P2 is quantitative |
| local error estimate `‖Δγ_BE − ½Δt(γ̇_n + γ̇_{n+1})‖` | > `e_tol` | temporal accuracy |
| porosity bound violated (A7) | — | physical admissibility |

**Load-history breakpoints.** Every corner of the loading waveform (§I.3) is a mandatory
step endpoint. The stepper truncates `Δt` to land exactly on the next breakpoint and resets
`Δt` to `Δt_min_after_jump` immediately after a load jump, where the creep rate is
discontinuous.

**Convergence check — per block, never combined `[CHOICE]`.** Converged iff for each
`i ∈ {u, p, T}`: `‖R_i‖ ≤ rtol_i ‖R_i⁰‖ + atol_i` **and** `‖δx_i‖ ≤ stol_i ‖x_i‖`. A single
combined norm is dominated by whichever block has the largest natural scale (usually the
momentum residual in N), and can declare convergence while the thermal residual is still
large.

---

## H. Weak forms, finite element spaces and stability

### H.1 Function spaces `[CHOICE]`

| Field | Space | Element | Reason |
| --- | --- | --- | --- |
| `u` | `V_u ⊂ [H¹(Ω)]^d` | continuous Lagrange **P2** (vector) | with P1 pressure forms the Taylor–Hood pair |
| `p` | `V_p ⊂ H¹(Ω)` | continuous Lagrange **P1** | Taylor–Hood partner; LBB-stable |
| `T` | `V_T ⊂ H¹(Ω)` | continuous Lagrange **P1** | no saddle-point constraint on `T`; SUPG if advective |
| state | quadrature space | `basix.ufl.quadrature_element`, degree `q_deg = 2` | internal variables live at integration points |

**Why Taylor–Hood rather than stabilised equal-order.** In the undrained, incompressible
limit (`1/M → 0`, `k → 0`, `Δt → 0`) the u–p block has saddle-point structure identical to
Stokes and requires the inf–sup (LBB) condition. P2–P1 satisfies it without stabilisation
parameters, removing a confounder from verification. Equal-order P1–P1 with pressure
stabilisation is cheaper and is the planned 3D option, introduced only after its own
Mandel benchmark.

Taylor–Hood on triangles is stable provided no element has all its vertices on the boundary;
Gmsh corner elements can violate this and must be checked or split at mesh generation.

**Quadrature consistency.** Every form that touches a quadrature-space function must use the
same quadrature rule: `metadata={"quadrature_degree": q_deg, "quadrature_scheme": "default"}`.
Mismatched degrees do not raise an error in UFL — they silently interpolate the state.

### H.2 Residual forms

Unknowns at `t_{n+1}`: `(u, p, T) ∈ V_u × V_p × V_T`. Tests: `(w, ψ, θ)`. All terms below
are evaluated at `t_{n+1}` unless subscripted `n`. `σ'` is the quadrature-space stress returned
by the local update (§G).

**Momentum `[EST]`:**

$$
\mathcal{R}_u = \int_\Omega \big(\boldsymbol{\sigma}' - \alpha p\,\mathbf{I}\big) : \nabla^{s}\mathbf{w}\,\mathrm{d}x
- \int_\Omega \rho_b\,\mathbf{g}\cdot\mathbf{w}\,\mathrm{d}x
- \int_{\Gamma_t}\bar{\mathbf{t}}\cdot\mathbf{w}\,\mathrm{d}s = 0
\tag{H.1}
$$

**Fluid mass `[EST]`, multiplied through by `Δt`:**

$$
\begin{aligned}
\mathcal{R}_p = \int_\Omega \Big[&\tfrac{1}{M}(p - p_n)
+ \alpha\,\nabla\!\cdot(\mathbf{u} - \mathbf{u}_n)
+ (\alpha_{in} - \alpha)\,\Delta\varepsilon_v^{\,\mathrm{in}}
- \beta_d\,(T - T_n)\Big]\psi\,\mathrm{d}x \\
&+ \Delta t\int_\Omega \frac{\mathbf{k}(\phi)}{\mu_f(T)}\big(\nabla p - \rho_f\mathbf{g}\big)\cdot\nabla\psi\,\mathrm{d}x
- \Delta t\int_\Omega q_f\,\psi\,\mathrm{d}x
+ \Delta t\int_{\Gamma_q}\bar{q}\,\psi\,\mathrm{d}s = 0
\end{aligned}
\tag{H.2}
$$

The mechanical coupling is written as `α ∇·Δu + (α_in − α)Δε_v^in`, which equals
`α Δε_v^{e,th} + α_in Δε_v^in` from (A.6) and needs only the total displacement plus one
quadrature scalar. `q̄` is the prescribed **outward** normal Darcy flux (`q̄ > 0` = outflow).

**Energy `[EST]`, multiplied through by `Δt`:**

$$
\begin{aligned}
\mathcal{R}_T = \int_\Omega &(\rho c)_{\mathrm{eff}}(T - T_n)\,\theta\,\mathrm{d}x
+ \Delta t\int_\Omega \rho_f c_f\,(\mathbf{v}_D\cdot\nabla T)\,\theta\,\mathrm{d}x
+ \Delta t\int_\Omega \boldsymbol{\lambda}_{\mathrm{eff}}\nabla T\cdot\nabla\theta\,\mathrm{d}x \\
&- \Delta t\int_\Omega \big(Q_T + \chi_D\,\mathcal{D}_{\mathrm{int}}\big)\theta\,\mathrm{d}x
+ \Delta t\int_{\Gamma_{qT}}\bar{q}_T\,\theta\,\mathrm{d}s
+ \Delta t\int_{\Gamma_{R}} h_T\,(T - T_\infty)\,\theta\,\mathrm{d}s
+ \mathcal{R}_T^{\mathrm{SUPG}} + \mathcal{R}_T^{\mathrm{rev}} = 0
\end{aligned}
\tag{H.3}
$$

with `v_D` from (A.5) evaluated with the current `p`, `k(φ)`, `μ_f(T)` — this is what makes
the H→T coupling implicit. `R_T^rev` holds the two optional reversible terms of (A.10).

**SUPG `[EST]`** (Brooks & Hughes 1982, doi:10.1016/0045-7825(82)90071-8), with the
transient stabilisation parameter:

$$
\mathcal{R}_T^{\mathrm{SUPG}} = \Delta t\sum_{K}\int_K \tau_s\,(\mathbf{a}\cdot\nabla\theta)\;r_T\,\mathrm{d}x,
\qquad
\mathbf{a} = \frac{\rho_f c_f}{(\rho c)_{\mathrm{eff}}}\mathbf{v}_D,
\qquad
\tau_s = \left[\left(\frac{2}{\Delta t}\right)^2 + \left(\frac{2|\mathbf{a}|}{h_K}\right)^2 + \left(\frac{4\kappa_T}{h_K^2}\right)^2\right]^{-1/2}
\tag{H.4}
$$

where `κ_T = λ_eff/(ρc)_eff` and `r_T` is the strong-form residual of (A.10) itself, in W/m³
(the diffusion term vanishes element-wise for P1). *Corrected 2026-10-21 (erratum E5): the
first version divided `r_T` by `(ρc)_eff`, which is dimensionally inconsistent.* The element Péclet number
`Pe = ρ_f c_f |v_D| h_K / (2λ_eff)` is reported as a diagnostic. In intact low-permeability
rock `Pe ≪ 1` and SUPG is inactive; it matters near wells and, later, in fractures.

### H.3 Jacobian and how the quadrature tangents enter

UFL cannot differentiate through the local return map. The Jacobian is therefore assembled
from tangent fields stored on the quadrature space and returned by §G.5:

| Jacobian block | Quadrature field used | Source |
| --- | --- | --- |
| `∂R_u/∂u` | `C^alg` (4th-order, Voigt 4×4 in 2D) | (G.11)/(G.13) |
| `∂R_u/∂p` | `−αI` + `∂σ'/∂p` | (G.15) |
| `∂R_u/∂T` | `∂σ'/∂T` | (G.16) |
| `∂R_p/∂u` | `α I` + `(α_in − α) ∂Δε_v^in/∂ε` | (H.2), §G.5 |
| `∂R_p/∂p` | `1/M` + `∂k/∂φ · ∂φ/∂p` terms | (B.2), (B.3) |
| `∂R_p/∂T` | `−β_d` + `(α_in − α)∂Δε_v^in/∂T` + `∂μ_f/∂T` | (A.6), (B.5) |
| `∂R_T/∂u` | `∂D_int/∂ε`, `∂(ρc)_eff/∂φ` | (F.10) |
| `∂R_T/∂p` | `∂v_D/∂p` in advection | (A.5) |
| `∂R_T/∂T` | standard + `∂D_int/∂T` | (F.10) |

**Candidate mechanism: external operators.** Latyshev, Bleyer, Maurini & Hale (2025,
*JTCAM*, doi:10.46298/jtcam.14449) express constitutive models outside UFL — implemented
in Numba or JAX — and supply stress and tangent to FEniCSx variational forms, with JAX
automatic differentiation removing hand-derived tangents. Their examples are elastoplastic
(von Mises with isotropic hardening; Mohr–Coulomb); **viscoplasticity and coupled THM
tangents are not demonstrated**. A spike in M1 must confirm the mechanism handles the
off-diagonal coupling tangents in the table above before it is adopted.

**Permitted simplifications, each a documented `[CHOICE]` with a switch:**
- Lagging `k(φ_n)` (Picard in permeability): stable, loses quadratic convergence. Default for
  first coupled runs; full Newton thereafter.
- Lagging `D_int` in the heat source: removes `∂R_T/∂u`, negligible accuracy loss because
  `D_int` is small in absolute terms.

### H.4 Stability conditions

**(S-1) Inf–sup.** Satisfied by Taylor–Hood P2–P1, subject to the mesh condition in H.1.

**(S-2) Minimum time step for consolidation.** Even LBB-stable discretisations show spurious
pore-pressure oscillations when the first step after a load jump is too short for diffusion
to cross one element. Vermeer & Verruijt (1981) give

$$
\Delta t \;\geq\; \frac{h^2}{6\,c_v},
\qquad
c_v = \frac{k/\mu_f}{1/M + \alpha^2/M_c}
\tag{H.5}
$$

with `h` the element size at the drainage boundary. In the incompressible-constituent limit
`c_v = k M_c/μ_f`, which reproduces the form quoted in the Abaqus Benchmarks Manual §1.15.1
(`Δt ≥ γ_w h²/(6Ek)` in hydraulic-conductivity units); the constant was checked against that
manual's worked example, which gives ~0.05 s from its stated inputs. Original: Vermeer &
Verruijt, *Int. J. Numer. Anal. Methods Geomech.* 5, 1–14 (1981) — **DOI not verified**.
The constant is for linear elements; the effective constant for P2–P1 is to be measured in
benchmark B-08.

**Conflict with §G.6.** Creep accuracy wants *small* steps after a load jump; (S-2) wants
steps *no smaller than* `h²/(6c_v)`. The resolution is spatial: refine `h` near drainage
boundaries until `h²/(6c_v) ≤ Δt_min_after_jump`. Both bounds are evaluated at setup and a
configuration in which they cannot be reconciled is rejected with an explicit message.

**(S-3) Advection.** SUPG (H.4) when `Pe > 1`.

**(S-4) Local solve.** Unconditionally convergent by the bracketing argument of §G.3 step 8.

**(S-5) Time integration.** Backward Euler, L-stable, no step restriction for stability —
only for accuracy (§G.6).

### H.5 Linear solver `[CHOICE]`

M0 (2D): direct LU (MUMPS) on the full monolithic system. Robust, removes preconditioner
design as a confounder during verification. Later (3D): GMRES with a block preconditioner
whose u–p block uses the fixed-stress approximation as a *preconditioner*, not as a splitting
scheme — the system remains monolithic.

**Residual scaling.** Block residuals have different units (N, m³, J). Scale each block by a
characteristic value before forming the Newton update norm — `u_c = σ_c L/E`, `p_c`, `T_c`
from the problem's boundary data — and store the scales in the run diagnostics. Scaling
affects the conditioning of the linear solve, not the converged solution.

---

## I. Boundary conditions for continuous and cyclic loading

### I.1 Boundary partitions

`∂Ω` is partitioned independently for each field:

| Field | Dirichlet | Neumann | Robin |
| --- | --- | --- | --- |
| Mechanical | `Γ_u`: `u = ū(t)` (or one component, e.g. roller) | `Γ_t`: `σ n = t̄(t)` | — |
| Hydraulic | `Γ_p`: `p = p̄(t)` (drained) | `Γ_q`: `v_D·n = q̄(t)`; `q̄ = 0` impermeable | leaky wall: `v_D·n = c_L (p − p_w(t))` |
| Thermal | `Γ_T`: `T = T̄(t)` | `Γ_qT`: `−λ∇T·n = q̄_T(t)` | `Γ_R`: `−λ∇T·n = h_T (T − T_∞(t))` |

Tension-positive: a **compressive** applied normal load of magnitude `σ_L > 0` is
`t̄ = −σ_L n`. A fluid pressure `p_w > 0` acting on a boundary is `t̄ = −p_w n`.

### I.2 Pressure-controlled versus stress-controlled loading

**Stress-controlled.** Total traction `t̄(t)` prescribed on `Γ_t`, hydraulic condition chosen
independently. Laboratory and far-field loading.

**Pressure-controlled at a fluid-filled boundary** (cavern wall, borehole, open fracture
face). One physical pressure `p_w(t)` enters **all three** fields consistently:

$$
\boldsymbol{\sigma}\mathbf{n} = -p_w(t)\,\mathbf{n},
\qquad
\begin{cases}
p = p_w(t) & \text{permeable wall}\\
\mathbf{v}_D\cdot\mathbf{n} = 0 & \text{impermeable wall (intact salt, lined)}\\
\mathbf{v}_D\cdot\mathbf{n} = c_L\,(p - p_w(t)) & \text{skin / partial seal}
\end{cases},
\qquad
-\boldsymbol{\lambda}\nabla T\cdot\mathbf{n} = h_T\big(T - T_{w}(t)\big)
\tag{I.1}
$$

For a permeable wall the effective normal traction is `σ'n·n = −(1 − α)p_w`: the skeleton
carries only the fraction `(1 − α)` of the wall pressure. Applying `t̄ = −p_w n` with a no-flux
hydraulic condition when the wall is in fact permeable is a common inconsistency that
overstates the effective load by a factor `1/(1 − α)`.

`T_w(t)` (gas or fluid temperature) is prescribed as a time series in M0. Coupling to a cavern
thermodynamics model (adiabatic compression/expansion) is out of scope.

**Pore-pressure cycling versus total-stress cycling.** Hypothesis S1′ predicts that the two
are *not* equivalent for shale even at equal effective-stress amplitude. The BC module must
therefore support two designs that produce the same `Δσ'` history:
(i) cycle `t̄` at constant `p̄`; (ii) cycle `p̄` at constant `t̄`.

### I.3 Cyclic waveform — a single parametrised definition

Every time-dependent boundary value is `b(t) = b_min + (b_max − b_min) L(t)` with a
dimensionless trapezoidal cycle `L(t) ∈ [0, 1]`:

| Phase | Duration | `L(t)` |
| --- | --- | --- |
| ramp up | `t_r` | linear 0 → 1 |
| hold (high) | `t_h` | 1 |
| ramp down | `t_u` | linear 1 → 0 |
| **dwell (low)** | **`t_d`** | **0** |

Period `t_p = t_r + t_h + t_u + t_d`; repeated `N_c` times after an initial spin-up stage
(§I.4). Continuous loading is the special case `N_c = 1`, `t_h → ∞`. The ordered list of phase
corners is exported to the time stepper as mandatory breakpoints (§G.6).

`t_d` is deliberately a first-class parameter: it is the control variable of hypothesis S2
and of the dimensionless group `Π_R = τ_R/t_d` (§12).

Optional: sinusoidal `L(t) = ½[1 − cos(2πt/t_p)]` for comparison with fatigue literature;
it has no breakpoints and no dwell, so it **cannot** test S2.

### I.4 Initial conditions and the initial internal state

**Fields.** Geostatic total stress `σ₀(z)`, hydrostatic `p₀(z) = p_atm + ρ_f g |z|`, geothermal
`T₀(z)`. These must satisfy (A.1) with the boundary conditions at `t = 0`. Displacements are
measured from this state (`u = 0` at `t = 0`); `σ'₀ = σ₀ + α p₀ I` is stored as the initial
quadrature stress.

**Internal variables — a modelling decision with first-order consequences.** In-situ deviatoric
stress is non-zero in shale and claystone, so the creep law is active at `t = 0`. The initial
hardening state determines whether a **spurious primary-creep transient** appears at the
start of operation:

| Option | `R_st(0)`, `r(0)`, `X(0)` | Consequence |
| --- | --- | --- |
| (a) virgin | 0, 0, 0 | a primary-creep transient at `t = 0` that will be **misattributed to the operation** |
| (b) in-situ steady state | solution of (D.12) under `σ'₀`; `X(0)` aligned with `s₀` at its saturated value | no artificial transient; assumes the rock has crept under in-situ stress for geological time |
| (c) user-specified | from data | — |

**Default for field cases: (b).** Option (a) is the default only for laboratory simulations,
where samples genuinely start near-virgin (after the "seasoning" cycle). This choice sits
squarely on hypothesis H0: a wrong initial state manufactures exactly the kind of apparent
history dependence the project aims to separate from constitutive memory. For L2b with
`r_r = 0` there is no steady state (creep decays forever); option (b) is replaced by
`r(0) = γ_geo`, an assumed geological creep strain, which becomes an explicit uncertain
parameter.

**Spin-up stage.** Before cycling: hold all boundary values at their initial values for
`t_spin` with creep active, and verify that displacement rates have decayed below a stated
threshold. The spin-up output is discarded from the analysis but saved in diagnostics.

### I.5 The material-point driver: mixed control and drainage

Calibration data are stress-controlled triaxial tests, so the standalone material-point
driver must handle mixed control. Partition the six strain
components into a strain-controlled set `E` and a stress-controlled set `S`. Given prescribed
`ε_E(t)` and `σ_S(t)`, solve for the unknown `ε_S` by Newton on

$$
\mathbb{C}^{\mathrm{alg}}_{SS}\,\delta\boldsymbol{\varepsilon}_S = \bar{\boldsymbol{\sigma}}_S - \boldsymbol{\sigma}_S
\tag{I.2}
$$

using the same local update and tangent as the FE code — so the driver also tests the tangent.

Drainage at a material point:
- **drained**: `p(t)` prescribed;
- **undrained**: no flux, so from (A.6)
  `Δp = −M[α Δε_v + (α_in − α) Δε_v^in − β_d ΔT]`, solved simultaneously with (I.2).

---

## J. What changes for salt caverns, claystone and fractured domains

The core above is written for a **saturated, isotropic, intact, clay-rich shale or caprock** —
the opening application chosen. Each other setting changes specific terms;
nothing else changes. That is the test of whether the interface is right.

### J.1 Rock salt and cavern storage

| Item | Change | Status |
| --- | --- | --- |
| Processes solved | **Drop the H field**: solve `(u, T)` only. Intact salt `k` is effectively zero and `α → 0`; keeping `p` adds an ill-conditioned block that carries no physics | `[CHOICE]` |
| Volumetric creep | `β_c = 0` below the dilatancy boundary | `[EST]` |
| Threshold | `σ_t = 0` | `[EST]` |
| Equivalent stress | Hosford `q_H = [½(|σ₁−σ₂|^a + |σ₂−σ₃|^a + |σ₃−σ₁|^a)]^{1/a}` applied to `ξ`, `a ≥ 4` | `[EST]` (Reedlunn 2018) |
| Rate function | **sum of mechanisms**: `γ̇ = Σ_i γ̇_i` (dislocation climb, glide, pressure solution with `n ≈ 1`) sharing one flow direction | `[EST]` (Munson–Dawson; pressure-solution EGU 2026 abstract) |
| Hardening level | L3a; back stress needed for reverse creep and cavern cycling (Theorem E.2; Reedlunn 2022) | `[EST]` for salt |
| Wall BC | traction `−p_gas(t) n`, impermeable, Robin thermal with `T_gas(t)` — (I.1) | `[EST]` |
| Tensile check | post-processing: maximum principal `σ'` at the wall vs tensile strength (Böttcher et al. show thermal tension at high gas-temperature amplitude) | `[EST]` |
| Dilatancy, damage, healing | needed where wall pressure is low; Lux/Hou CDM, Günther–Salzer families | **out of M0**; `[EST]` elsewhere |
| Kinematics | cavern convergence over decades can exceed small-strain validity (A1) | **out of M0** — finite strain required for production salt work |

The interface consequence: `processes` must be a configuration set, the rate function must
accept a list of mechanisms, and `q(ξ)` must be pluggable. All three are already required by
§D.2; salt requires no change to the global architecture.

### J.2 Claystone (Opalinus, Callovo-Oxfordian) and repository near-field

| Item | Change | Status |
| --- | --- | --- |
| Threshold | `σ_t > 0` (Opalinus 4.79 MPa reported in a preprint; treat as calibration target, not a value) | `[EST]` form |
| Anisotropy | transversely isotropic `C`; Hill-type anisotropic equivalent stress `q = √(ξ:ℍ:ξ)` in place of (D.2) | `[EST]` |
| Volumetric creep | (F.13) compaction | `[HYP]` |
| Permeability | exponential law (B.3c); in the EDZ, damage-dependent `k` | `[EST]` form; EDZ out of M0 |
| Desaturation | Bishop effective stress `σ = σ' − α[χ p_w + (1 − χ)p_g]I`, `χ = S_r(s)`, van Genuchten retention, relative permeability; storage gains `φ ∂S_r/∂t` | `[EST]`; **separate milestone** |
| Temperature | repository heating to ~90 °C: `μ_f(T)` (B.5) and thermal pressurisation (A.6) are first-order; Arrhenius creep active | `[EST]` |
| Neglected | thermo-osmosis, chemo-osmosis, swelling | `[CHOICE]`, documented |

### J.3 Fractured domains (stage 4 — specification only)

**Representation `[CHOICE]`.** Fractures are lower-dimensional surfaces `Γ_f` conforming to the
mesh. Displacement is discontinuous across `Γ_f` (duplicated nodes, "cut mesh"); fracture
pressure `p_f` and temperature `T_f` live on a codimension-1 submesh. This stays within
finite elements, as the project instructions require; PorePy's finite-volume machinery
(Stefansson et al. 2021, doi:10.1016/j.cma.2021.114122) is the reference for verification,
not for reuse. DOLFINx mixed-dimensional (submesh) support must be verified against the
current API before stage 4 starts.

**Kinematics `[EST]`.** Jump `⟦u⟧ = u⁺ − u⁻`, fracture normal `n_f`:

$$
g_N = \llbracket\mathbf{u}\rrbracket\cdot\mathbf{n}_f\;(>0\text{ opening}),
\qquad
\mathbf{g}_T = (\mathbf{I} - \mathbf{n}_f\otimes\mathbf{n}_f)\llbracket\mathbf{u}\rrbracket
\tag{J.1}
$$

**Apertures `[EST]` forms, `[CHOICE]` of law.**

$$
a_m = \max\!\big(a_{res},\; a_0 + g_N + \tan\psi_d\,\|\mathbf{g}_T\|\big),
\qquad
a_h = f_h(a_m)
\tag{J.2}
$$

`a_res > 0` (residual aperture) is mandatory: it keeps transmissivity finite and is what makes
the creep–aperture loop **self-limiting at full closure** (S3). `ψ_d` is the dilation angle.
`a_h = f_h(a_m)` is pluggable (constant ratio, or Barton's JRC relation); the mapping is stated
explicitly because the novelty claim of Direction 2 runs through it.

**Contact and friction `[EST]`.** Effective normal traction on the fracture
`σ'_N = σ_N + α_f p_f` (`α_f ≈ 1`). Normal closure follows a hyperbolic (Barton–Bandis-type)
law until contact; tangential behaviour obeys Coulomb friction
`‖τ‖ ≤ μ_fr ⟨−σ'_N⟩ + c_f`, enforced by Nitsche or augmented Lagrangian with a semismooth
Newton active set.

**Fracture flow `[EST]`** (cubic law, lower-dimensional mass balance):

$$
\frac{\partial a_m}{\partial t} + a_m c_{f}\frac{\partial p_f}{\partial t}
+ \nabla_\Gamma\cdot\left(-\frac{a_h^3}{12\,\mu_f}\nabla_\Gamma p_f\right) = q_{mf}
\tag{J.3}
$$

with matrix–fracture exchange `q_mf` equal to the jump in normal Darcy flux across `Γ_f`, and
`p = p_f` on `Γ_f` (no skin) or a Robin exchange with coefficient `c_mf` (skinned walls).
`c_f` here is fluid compressibility `1/K_f`.

**The loop in the fractured case.** Matrix creep displaces the fracture walls → `g_N` falls
→ `a_m`, `a_h` fall → transmissivity `a_h³/12` falls by the cube → `p_f`, `p` redistribute →
`σ'` changes → creep rate changes. This closure is automatic once (J.1)–(J.3) are coupled to
the creeping matrix of §D. An additional **interface creep** law for asperity/proppant
embedment, `ġ_N^cr = −A_f ⟨−σ'_N/σ_ref⟩^{n_f} (a_m − a_res)/a₀`, is `[HYP]` and is to be
tested only against the bulk-driven mechanism, not assumed.

**Scope guard.** Fracture propagation stays out.

### J.4 Summary of switches

| Switch | Shale / caprock (core) | Salt | Claystone | Fractured |
| --- | --- | --- | --- | --- |
| `processes` | u, p, T | **u, T** | u, p, T (+ S_r later) | u, p, T, p_f, T_f |
| level | L2b (L3b for test) | L3a | L2a/L3a | as matrix |
| `q(ξ)` | von Mises / Hill | **Hosford** | **Hill** | as matrix |
| `σ_t` | 0 | 0 | **> 0** | as matrix |
| `β_c` | **(F.13)** | 0 | **(F.13)** | as matrix |
| rate function | single | **sum of mechanisms** | single | + interface creep `[HYP]` |
| `k(φ)` | Kozeny–Carman | constant / none | exponential | + cubic law |
| elasticity | TI | isotropic | TI | as matrix |

---

## 11. Limiting cases and exact solutions for verification

Every row is an executable benchmark.

**B-01a — L1, constant stress, pure shear.** `γ(t) = A Θ_c ⟨(q − σ_t)/σ_ref⟩ⁿ t`.

**B-01b — L2a, linear hardening, `n = 1`.** Set `R_sat → ∞` so `R_st = h_R γ`, `R₀ = σ_t = 0`,
no static recovery, constant `q`:

$$
\gamma(t) = \frac{q}{h_R}\left[1 - \exp\!\left(-\frac{A\,\Theta_c\,h_R}{\sigma_{ref}}\,t\right)\right]
\tag{11.1}
$$

**B-01c — L2b, the shale law.** Constant `q`, `σ_t = 0`, `r_r = 0`:

$$
\gamma(t) = r_0\left[\left(1 + \frac{(c+1)\,A\,\Theta_c\,(q/\sigma_{ref})^{n}}{r_0}\,t\right)^{1/(c+1)} - 1\right]
\tag{11.2}
$$

For `r₀ → 0`, `γ ∝ t^{1/(c+1)}`, recovering the time power law with `n_t = 1/(c+1)` (D.11).

**`r₀` is a physical parameter for shale, not a regularisation.** The asymptote `γ ∝ t^{1/(c+1)}`
holds only once `γ ≫ r₀`. Because `1/(c+1)` is small for shale, `γ` grows so slowly that this
regime is effectively never reached. Numerical check of (11.2) with `c = 9`
(`n_t = 0.1`), `r₀ = 10⁻⁶`: the local exponent `d ln γ / d ln t` is 0.140 at `γ/r₀ ≈ 2`,
0.113 at `γ/r₀ ≈ 7`, and still 0.102 at `γ/r₀ ≈ 50` — the last requiring `t ≈ 10¹⁷ s`.
Consequences: (i) `r₀` and `c` must be **calibrated jointly** against the full primary-creep
curve, not `c` from (D.11) with `r₀` set to a small number; (ii) `r₀` has the meaning of the
creep strain at which hardening becomes significant, and should be reported with that
interpretation; (iii) a fit that drives `r₀` to its lower bound indicates the data cannot
constrain it, and the parameter correlation must be reported.

**B-02 — L1 stress relaxation, pure shear at fixed total strain.** `q̇ = −3G A Θ_c (q/σ_ref)ⁿ`:

$$
n = 1:\; q(t) = q_0\,e^{-3G A\Theta_c t/\sigma_{ref}};
\qquad
n \neq 1:\; q(t)^{1-n} = q_0^{1-n} + (n-1)\,\frac{3GA\Theta_c}{\sigma_{ref}^{\,n}}\,t
\tag{11.3}
$$

**B-03a — L3, linear limit, stress drop and reverse creep.** Uniaxial, `n = 1`, `σ_t = 0`,
`γ_X = r_X = 0`, no isotropic hardening. With `x` the axial back-stress measure
(`X₁₁ = (2/3)x`), `ẋ = C_X ε̇^cr`. Under constant `σ₁` from `t = 0`:

$$
\sigma_1 - x(t) = \sigma_1\,e^{-t/\tau_k},
\qquad
\tau_k = \frac{\sigma_{ref}}{A\,\Theta_c\,C_X}
\tag{11.4}
$$

Drop to `σ₂ < x(t₁)` at `t₁`: the creep rate is
`ε̇^cr = (AΘ_c/σ_ref)(σ₂ − x(t₁)) e^{−(t−t₁)/τ_k} < 0` — **reverse creep**, total reverse
strain `(σ₂ − x(t₁))/C_X`. This is exactly a Kelvin–Voigt element with `η = σ_ref/(AΘ_c)`,
`E = C_X`, which is the isomorphism stated in §C.2.

**B-03b — static recovery during dwell.** `γ̇ = 0`, `m_R = 1`: (D.14),
`R(t_d) = R₀ + (R_i − R₀)e^{−t_d/τ_R}`. The implementation must reproduce this **including the
"no-flow" branch of §G.3 step 7**; a code that skips the state update returns `R(t_d) = R_i`
and fails.

**B-03c — L2a steady state.** Solve (D.12) independently (scalar root-finding) and compare
with the long-time limit of the material-point driver.

**B-03d — Theorem E.2 as a test.** For L2 under any stress path, assert
`s : Δε^cr,dev ≥ 0` at every step; for L3 after a large stress drop, assert it becomes negative.

**Pre-implementation numerical checks (2026-10-17).** The following were verified with a
standalone NumPy/SciPy script before this document was committed (script not part of the
package): the L1 + Kelvin + constant-`β_c` return map with the overstress form (G.8), and its
closed-form tangent (G.13) against central finite differences — max relative error 2.6 × 10⁻⁹;
the Kelvin modified modulus (G.2) in both limits; (11.1) and (11.2) against high-accuracy ODE
integration — relative errors 2 × 10⁻¹³ and 2 × 10⁻¹¹; (11.4) reverse strain — agreement to the
integration window (`1 − e⁻⁵`); Theorem E.2 on 2000 random states — `s:N > 0` always without
back stress, negative values reached with it; (F.13) — `β_c σ''_m ≥ 0` over ±50 MPa. These are
checks of the mathematics, not of any solver; they become formal tests in M1/M3.

**Global checks.** `min D_int ≥ 0` at every step (§F.5). In an adiabatic, impermeable,
mechanically loaded test: external work = Δ(stored energy) + ∫D_int dt to solver tolerance.

---

## 12. Dimensionless groups

Computed from SI inputs at setup and written to every run's diagnostics; they are how results
are reported and compared, and how hypotheses S2 and S3 are stated quantitatively.

| Timescale | Definition | Units |
| --- | --- | --- |
| hydraulic diffusion | `t_h = L²/c_v`, `c_v` from (H.5) | s |
| thermal diffusion | `t_T = L²/κ_T`, `κ_T = λ_eff/(ρc)_eff` | s |
| creep relaxation | `t_cr = q_ref / [3G A Θ_c (q_ref/σ_ref)ⁿ]` (time for creep to relax the elastic strain at `q_ref`) | s |
| loading period, dwell | `t_p`, `t_d` (§I.3) | s |
| static recovery | `τ_R`, `τ_X` (D.14) | s |

| Group | Definition | Regimes | Hypothesis |
| --- | --- | --- | --- |
| `Π_H` | `t_h / t_p` | ≪1 drained, ≫1 undrained | **P1**: structural memory peaks at `Π_H ~ 1` |
| `Π_C` | `t_cr / t_h` | ≫1 creep slow vs drainage | **S3**: loop self-limiting for `Π_C ≫ 1`, accelerating for `Π_C ≪ 1` |
| `Π_T` | `t_T / t_p` | thermal penetration per cycle | thermal-stress cycling depth |
| `Π_R` | `τ_R / t_d` | ≪1 full recovery each dwell; ≫1 none | **S2**; shale (S1′) requires `Π_R ≫ 1` at `t_d = 4` weeks |
| `Π_X` | `τ_X / t_d` | same, for back stress | reverse-creep amplitude after dwell |
| `Pe` | `ρ_f c_f |v_D| h / (2λ_eff)` | >1 needs SUPG | numerical |
| `Π_K` | `K_n s_f / M_c` (fracture normal stiffness × spacing / matrix modulus) | fracture-dominated vs matrix-dominated compliance | stage 4 |

---

## 13. Parameter specification

No numerical values are asserted here except physical constants and the few literature values
already cited; every material value is to be calibrated or taken from a cited source and
recorded with its provenance in the parameter file.

### 13.1 Parameter file schema (per material)

Mandatory metadata: `material_id`, `sign_convention` (`"tension_positive"`), `source` (DOI or
dataset id per parameter), `level` (`L0`–`L3b`), `processes`.

| Group | Parameters | Required for | Admissibility (checked at load) |
| --- | --- | --- | --- |
| Elastic | `K_d, G` or TI set; `ρ_s` | all | `K_d > 0`, `G > 0`; TI positive-definite |
| Poro | `K_s, α` (or derive), `φ₀`, `k₀`, `k_law`, law params | H active | `0 ≤ φ₀ < 1`, `φ₀ ≤ α ≤ 1`, `k₀` PSD |
| Fluid | `K_f, ρ_f0, μ_f0, β_f, c_f, λ_f`, `b_μ` | H active | positive |
| Thermal | `β_s` (volumetric), `c_s, λ_s` (or tensor), `T₀` | T active | `λ` PSD, `T₀ > 0` |
| Creep L1 | `A, n, σ_t, Q`; `σ_ref = 1e6` fixed; `q_type` | ≥ L1 | `A ≥ 0`, `n ≥ 1`, `σ_t ≥ 0`, `Q ≥ 0` |
| Volumetric | `β_c0, σ_c` (F.13) or `β_c` const (verification only) | shale, claystone | `β_c0 ≥ 0`, `σ_c > 0` |
| Iso L2a | `R₀, R_sat, h_R, r_R, m_R, Q_R` | L2a, L3a | `0 ≤ R₀ < R_sat`, `h_R ≥ 0`, `r_R ≥ 0` |
| Iso L2b | `c, r₀, r_r, m_R, Q_R` | L2b, L3b | `c ≥ 0`, `r₀ > 0`, `r_r ≥ 0`; **`r₀` is calibrated, not a numerical constant** (§11) |
| Kinematic | `C_X, γ_X, r_X, m_X, Q_X` | L3 | `C_X > 0`, `γ_X ≥ 0`, `r_X ≥ 0` |
| Kelvin | `G_K, η_K` | optional | `G_K > 0`, `η_K > 0` |
| Initial state | option (a)/(b)/(c) of §I.4; `γ_geo` for L2b | field cases | — |

### 13.2 Reference constants

| Constant | Value | Units |
| --- | --- | --- |
| `R_gas` | 8.314462618 | J/(mol·K) |
| `g` | 9.80665 | m/s² |
| `σ_ref` | 1.0 × 10⁶ | Pa |

Reference fluid properties (water) are taken from a named equation of state at run time, not
hard-coded.

### 13.3 Literature values available so far

| Quantity | Value | Material | Source | Status |
| --- | --- | --- | --- | --- |
| creep strain vs differential stress | ~linear (`n ≈ 1`) | gas shales | Sone & Zoback 2013, doi:10.1190/geo2013-0051.1 | peer-reviewed |
| no creep memory across 3 h – 4 weeks rest | `τ_R ≫ 4 weeks` at 22 °C | Haynesville, Eagle Ford | Rassouli & Zoback 2018, doi:10.1007/s00603-018-1444-y | peer-reviewed; interpretation is ours (§D.7) |
| creep threshold | 4.79 MPa | Opalinus Clay | arXiv 2608.02207 | **preprint** |
| viscoplastic rate coefficient | 9.69 × 10⁻⁶ MPa⁻ⁿ day⁻¹ | Opalinus Clay | arXiv 2608.02207 | **preprint**; different model form, not directly transferable |
| Hosford exponent | `a ≥ 4` recommended | rock salt | Reedlunn 2018 SAND; Itasca docs | report |

---

## 14. Implementation map

### 14.1 Equation → module

| Module | Equations |
| --- | --- |
| `core.units`, `core.config` | §0.2 conventions; sign-convention conversion at ingest |
| `materials` | §13 schema, admissibility checks, `k(φ)`, `μ_f(T)`, `ρ_f(p,T)` |
| `constitutive.base` | interface: `update(ε, p, T, Δt, state_n) → (σ', state_trial, tangents, D_int)` |
| `constitutive.equivalent_stress` | von Mises, Hosford, Hill: `q`, `∂q/∂ξ`, `∂²q/∂ξ²` |
| `constitutive.levels` | L0, L1, L2a, L2b, L3a, L3b; Kelvin branch |
| `constitutive.return_map` | §G.3 steps 1–9; safeguarded Newton; static-recovery-only branch |
| `constitutive.tangent` | (G.11) generic; (G.13)–(G.16) closed forms as test oracles |
| `constitutive.driver` | material-point driver, mixed control (I.2), drained/undrained |
| `physics.mechanics` | (H.1) |
| `physics.hydraulics` | (H.2), (B.2), (B.3) |
| `physics.thermal` | (H.3), (H.4) |
| `coupling.monolithic` | block assembly, Jacobian table §H.3, scaling |
| `solvers.time` | §G.6 control, breakpoints, state-commit protocol §G.4 |
| `bcs` | §I.1–I.3, waveform `L(t)`, pressure-controlled wall (I.1) |
| `initial` | §I.4 options, spin-up |
| `verification` | §11 benchmarks, §F.5 dissipation check |
| `diagnostics` | §12 groups, Newton histories, `min D_int`, `f_stored` |

### 14.2 Quadrature state layout (2D plane strain; 4-component tensors)

| Field | Components | Committed + trial |
| --- | --- | --- |
| `σ'` | 4 | yes |
| `ε^cr` | 4 | yes |
| `e^ve` | 4 | yes |
| `X` | 4 | yes |
| `R_st` or `r` | 1 | yes |
| `γ` | 1 | yes |
| `φ` | 1 | yes |
| `Δε_v^in` (step increment) | 1 | trial only |
| `D_int` | 1 | trial only |
| `C^alg` | 16 (4×4, non-symmetric) | trial only |
| `∂σ'/∂T`, `∂σ'/∂p` | 4 + 4 | trial only |
| `∂Δε_v^in/∂ε`, `/∂T`, `/∂p` | 4 + 1 + 1 | trial only |

### 14.3 One time step (algorithmic summary — specification, not code)

1. Set `Δt` from §G.6, truncated to the next breakpoint.
2. Update time-dependent BCs to `t_{n+1}`.
3. Newton loop on `(u, p, T)`:
   a. At every quadrature point, call the local update with `state_n` → `state_trial`, `σ'`,
      tangents, `D_int`.
   b. Assemble `R_u, R_p, R_T` (H.1–H.3) and the Jacobian (§H.3).
   c. Solve, update, check per-block convergence (§G.6).
4. On failure: discard `state_trial`, halve `Δt`, go to 2.
5. On convergence: evaluate the error criteria of §G.6; if rejected, as 4.
6. Accept: `state_n ← state_trial`; check `min D_int`; write diagnostics; advance.

### 14.4 Completion criteria for the M0 gate

M0 closes when:
- [ ] this specification is reviewed and the open questions in §15 are resolved or deferred
      with a recorded decision;
- the errata to the feasibility report are accepted;
- [ ] the benchmark register lists an exact or semi-analytical reference for every level of
      the family (§11), with tolerances;
- [ ] the external-operator mechanism (§H.3) has been confirmed in a spike, or an alternative
      chosen.

---

## 15. Open questions requiring a decision

| # | Question | Default if undecided | Consequence |
| --- | --- | --- | --- |
| Q1 | Taylor–Hood throughout M0, or equal-order + stabilisation from the start? | Taylor–Hood | cost vs. a confounder-free verification |
| Q2 | Implement tangents by JAX AD via external operators, or hand-derived closed forms? | AD for production, closed forms as test oracles | dependency on JAX; speed |
| Q3 | Shale opening material: which formation and which dataset is obtainable? | Haynesville / Eagle Ford (Rassouli & Zoback) pending data access | everything in P5′ |
| Q4 | Accept the L2b multiplicative form for shale, or require the additive L2a for uniformity? | accept L2b | L2a cannot reproduce `t^{n_t}` primary creep |
| Q5 | Is constant `T₀` Arrhenius normalisation acceptable for field cases with geothermal gradients? | yes, `T₀` per material | `A` interpretation |

---

## 16. References cited in this document

All DOIs below were verified from a publisher or repository page during this project unless
marked.

- Biot, M. A. (1941). General theory of three-dimensional consolidation. *J. Appl. Phys.* 12, 155–164. doi:10.1063/1.1712886
- Coussy, O. (2004). *Poromechanics*. Wiley. (book; no DOI cited)
- Brooks, A. N. & Hughes, T. J. R. (1982). Streamline upwind/Petrov–Galerkin formulations. *CMAME* 32, 199–259. doi:10.1016/0045-7825(82)90071-8
- Chaboche, J.-L. (2008). A review of some plasticity and viscoplasticity constitutive theories. *Int. J. Plasticity* 24, 1642–1693. — *DOI unverified*
- Latyshev, A., Bleyer, J., Maurini, C. & Hale, J. (2025). Expressing general constitutive models in FEniCSx using external operators and algorithmic automatic differentiation. *J. Theor. Comput. Appl. Mech.* doi:10.46298/jtcam.14449
- Reedlunn, B. (2018). *Enhancements to the Munson–Dawson model for rock salt.* SAND report.
- Reedlunn, B. (2022). A new rock salt constitutive model with back stress and drag stress hardening. *Mechanical Behaviour of Salt X*. doi:10.1201/9781003295808-1
- Rassouli, F. S. & Zoback, M. D. (2018). *Rock Mech. Rock Eng.* 51, 1995–2014. doi:10.1007/s00603-018-1444-y
- Sone, H. & Zoback, M. D. (2013). Part 2: ductile creep… *Geophysics* 78(5), D393–D402. doi:10.1190/geo2013-0051.1
- Stefansson, I., Berre, I. & Keilegavlen, E. (2021). *CMAME* 386, 114122. doi:10.1016/j.cma.2021.114122
- Vermeer, P. A. & Verruijt, A. (1981). An accuracy condition for consolidation by finite elements. *Int. J. Numer. Anal. Methods Geomech.* 5, 1–14. — *DOI not verified; criterion checked against Abaqus Benchmarks Manual §1.15.1*
- Simo, J. C. & Hughes, T. J. R. (1998). *Computational Inelasticity*. Springer. (radial-return tangent used as the check in §G.5; book)
- Opalinus Clay TBM tunnel THM study. arXiv 2608.02207 — **preprint**

---

## Errata and open issues

### O-1 (2026-10-17, found in Phase 1): F.6 and F.7 disagree on the stored energy of L2a — **resolved 2026-10-17**

(F.6) defines ψ^R as a function of the strain-like variable r with ṙ = γ̇ − ṙ_static, so
∂ψ^R/∂r = R_st. The stored power is therefore R_st·γ̇ in monotone loading. It stays at
(R_sat − R₀)·γ̇ after R_st saturates, so ψ^R grows without bound, and the stored fraction
(F.15) tends to ΔR/q, **not to zero**. (F.7) states that f_stored is "positive and
decreasing towards zero at saturation for L2a". With (F.6) that statement is false. The
Phase 1 experiments measure f_stored = 0.43 after 20 days of continuous creep (E2).

**What is and is not affected.** The mechanical response is not affected: Δγ, R_st, the
stresses and the tangent depend only on the evolution law (D.7), not on ψ^R. The
dissipation remains non-negative under either reading. Only the split of inelastic work into
stored energy and heat (the F.7 heat source) differs.

**Alternative that satisfies F.7.** Use a Chaboche-type quadratic potential in an internal
variable α with R_st = h_R α and α̇ = γ̇(1 − R_st/ΔR) − (static part). This gives the same
R_st evolution (D.7), a bounded ψ^R = R_st²/(2h_R) ≤ ΔR²/(2h_R), and the dissipation

D = γ̇(q − R_st + R_st²/ΔR) + (Θ_R/τ_R)R_st²/h_R ≥ 0,

so f_stored → 0 at saturation, as (F.7) says.

**Status. Resolved 2026-10-17:** the quadratic potential is adopted and is
now (F.6), with (F.8), (F.10), (F.11), (F.12) and the §F.5 table updated to match. The text
above describes the superseded form, kept as the record of why the change was made. The
code (`AdditiveHardening`), the test `test_stored_fraction_vanishes_at_saturation` and
B-19a (energy closure on four grids, first-order convergence) implement and check it.

### E5 (2026-10-21, found in B-35): SUPG residual in (H.4) divided by (ρc)_eff — **corrected**

(H.4) first said that `r_T` is "the strong-form residual of (A.10) divided by `(ρc)_eff`". The
weak energy residual (H.3) has units of J/m³ per unit test function; `Δt τ_s (a·∇θ) r_T` has
those units only if `r_T` is the strong residual itself (W/m³): `Δt` [s] · `τ_s` [s] ·
`a·∇θ` [1/s] · W/m³ = J/m³. Divided by `(ρc)_eff` (~2.5·10⁶ J/(m³ K)) the term is in kelvin and
about six orders of magnitude too weak, so the stabilisation does nothing. B-35's first run
exposed it (SUPG error 0.135 against the exact profile). Fixed in the text above and in
`coupling/thm_problem.py`; B-35's amended criterion passes. Numbering
continues the errata (E1, E2); E3 and E4 are not used. The same run also showed
that `h_K` should be the smallest edge length rather than the cell diameter on hexahedra (a
choice the spec leaves open; recorded).
