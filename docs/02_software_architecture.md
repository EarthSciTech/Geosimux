# Geosimux — Software architecture

Document 02, version 0.1.0, 2026-10-17. Status: **scaffold + Phase 1 constitutive engine**. This document translates
`docs/01_mathematical_specification.md` (spec 01) into a package design. It states what exists
now, what is interface-only, and what each later backlog phase must add.

Every implemented claim in this document is backed by a test in `tests/`. Where code exists but
has not been executed (the FEniCSx-facing layer), this is stated explicitly.

---

## 1. Design principles

1. **One constitutive code path.** The material-point driver and the FEM solver call the same
   vectorised `ConstitutiveModel.update` and use the same tangents. A model verified at a
   material point is the model used in the FEM solve (spec 01 §I.5).
2. **The integration-point state has one owner.** `StateStore` holds committed and trial
   buffers. DOLFINx quadrature functions only *mirror* the store, so nothing written during a
   failed Newton iteration or a rejected step can survive (§3).
3. **One time loop.** `solvers.time_control.integrate` drives anything that satisfies the
   `StepDriver` protocol (`try_step` / `commit` / `rollback`). It drives the material point
   today and the coupled FEM problem later. Accept/reject logic, breakpoint snapping and
   predictive step control are written and tested once.
4. **Units at the boundary only.** YAML quantities carry units. They are converted to SI floats
   and dimension-checked at validation. Nothing downstream handles units (§5).
5. **FEniCSx is a leaf dependency.** Every DOLFINx, UFL, Basix, PETSc and Gmsh import is
   inside a function. The core layer (`core`, `config`, `constitutive`, `materials`,
   `loading`, `solvers`, `driver`, `verification`, …) installs and runs without FEniCSx,
   including on native Windows. An architecture test enforces this
   (`tests/unit/test_architecture.py`).
6. **Declared before implemented.** Levels L3a/L3b, anisotropic equivalent stresses, the
   Kelvin branch and the compaction volumetric form are *declared*: their schemas, parameter
   classes and state variables exist. They raise `NotImplementedError` naming their backlog
   item, so configurations can be written and validated before the physics exists, and an
   unfinished feature cannot be run by mistake.
7. **Monolithic first**. One mixed u–p–T space, one SNES Newton, a direct solver
   (MUMPS). Staggered schemes are allowed only after B-09 passes with the monolithic scheme,
   and only with their own verification.

---

## 2. Package structure and interfaces

### 2.1 Repository layout

```
Geosimux/
├── pyproject.toml             package metadata, deps, pytest/ruff/mypy configuration
├── environment.yml            conda-forge environment (FEniCSx 0.11 stack)
├── docker/Dockerfile          image on dolfinx/dolfinx:v0.11.0
├── .devcontainer/             VS Code devcontainer using that image
├── .github/workflows/ci.yml   core / fenicsx / benchmarks jobs
├── Makefile                   convenience targets (all plain commands)
├── CONTRIBUTING.md            coding standards and the milestone protocol
├── CITATION.cff
├── docs/
│   ├── 01_mathematical_specification.md
│   ├── 02_software_architecture.md      (this document)
│   └── INSTALL.md
├── configs/
│   ├── materials/             synthetic_verification (L1), synthetic_poroelastic (L0), TEMPLATE
│   └── cases/                 mp_norton_creep, mp_norton_cyclic, fem_* (status: design)
├── benchmarks/
│   ├── README.md
│   └── results/               committed benchmark baseline (JSON)
├── cases/                     runnable case folders (one README per folder)
├── tools/                     property-table generators and helper scripts
├── examples/
│   ├── material_point/triaxial_creep_check.py
│   └── fem2d/README.md
├── src/geosimux/              the package (§2.2)
└── tests/
    ├── conftest.py
    ├── unit/                  per-module tests, architecture rules
    ├── verification/          analytical solutions, benchmarks, CLI, examples
    └── fenicsx/               smoke tests (marker `fenicsx`, auto-skip without DOLFINx)
```

### 2.2 Subpackages and layering

| Subpackage | Responsibility | Status | May import |
| --- | --- | --- | --- |
| `core` | units, tensors (Voigt/Mandel), sign conventions, errors, provenance | implemented | — |
| `config` | Pydantic v2 schemas, quantity types, YAML loader | implemented | core |
| `materials` | Arrhenius factors, permeability laws, linearised fluid | implemented | core |
| `constitutive` | model interface, `StateStore`, shared radial return, L0, L1, L2a, L2b, declared L3a/L3b, registry | L0–L2b implemented (v0.1.0) | core, materials, config (registry only) |
| `loading` | waveforms (constant, piecewise linear, trapezoidal cycle, sinusoid, step sequence) | implemented | core |
| `bcs` | primitive BC records, fluid-wall expansion (spec I.1), conflict checks | implemented (data layer) | core, loading |
| `solvers` | time-step policy and controller, generic step loop, block convergence, PETSc option sets | implemented | core |
| `driver` | material-point solver and `geosimux-mp` CLI; configuration-driven coupled FEM runs (`fem3d.py`, `geosimux-thm`) | implemented | core, config, constitutive, io, loading, solvers, materials; coupling, geometry (fem3d, lazily) |
| `io` | output catalogue, run manifest, JSON-lines diagnostics | implemented (catalogue, manifest, diagnostics) | core |
| `verification` | analytical references, benchmark registries (material point, FEM, coupled THM), `geosimux-benchmarks` | implemented | core, constitutive, driver, loading, solvers, materials, config, coupling, geometry, physics, fem, io |
| `experiments` | triaxial loading programs, metrics, Phase 1 suite and figures (`geosimux-phase1`) | implemented (v0.1.0) | core, constitutive, driver, loading, solvers, postprocessing |
| `calibration` | information criteria, grouped calibration/validation splits | implemented (utilities) | core |
| `validation` | dataset registry that enforces calibration/validation separation | implemented | core |
| `postprocessing` | dimensionless groups, CSV/JSON export with units, static plotting | implemented | core |
| `fractures` | aperture/transmissivity relations, contact-law interface | partial / interface | core |
| `fem` | THM function spaces, quadrature spaces, quadrature mirror | **written, unexecuted** | core, constitutive |
| `geometry` | Gmsh models, mesh construction with named tags | **written, unexecuted** | core, config |
| `physics` | `PhysicsBlock` interface | interface | core, constitutive, fem |
| `coupling` | coupling-term inventory (C1–C14); linear `FieldProblem`; coupled THM-creep `THMProblem`; fixed-stress comparison | implemented | core, solvers, physics, constitutive, fem, bcs, io, loading |
| `environment` | `geosimux-check-env`: version pins + FEniCSx smoke tests | **written, unexecuted** | core, config, fem, geometry, solvers |

The "may import" column is enforced by `test_subpackage_dependencies_follow_layering`. Two
further rules: no module imports FEniCSx at module level, and `constitutive` touches `config`
only through `registry.py`, the single factory that turns a validated `MaterialConfig` into a
model.

### 2.3 Material models (`constitutive.base`)

```python
@dataclass(frozen=True)
class ConstitutiveInputs:            # n integration points at t_{n+1}
    strain: FloatArray               # (n, 3, 3) total small strain [-]
    temperature: FloatArray          # (n,) absolute [K]
    pore_pressure: FloatArray        # (n,) compression positive [Pa]
    dt: float                        # t_{n+1} - t_n [s]; dt = 0 → elastic update, no flow

class ConstitutiveModel(ABC):
    level: ClassVar[str]             # "L0" … "L3b"
    implemented: ClassVar[bool]
    @property
    @abstractmethod
    def state_spec(self) -> StateSpec: ...
    @abstractmethod
    def update(self, inputs: ConstitutiveInputs,
               state_n: Mapping[str, FloatArray]) -> ConstitutiveResult: ...
    def initial_state(self, n_points: int) -> dict[str, FloatArray]: ...
```

`ConstitutiveResult` returns, for every point:

- effective stress σ′ and the new state;
- the algorithmic tangent ∂σ′/∂ε, shape (n, 3, 3, 3, 3);
- the coupling sensitivities ∂σ′/∂T and ∂σ′/∂p;
- the inelastic volumetric increment Δε_v^in with its derivatives with respect to ε, T and p
  (these enter the fluid-mass residual, coupling C3);
- intrinsic dissipation D_int (≥ 0 check, B-18; heat source, B-19);
- Δγ and the recovery increment (step control);
- local iteration counts;
- an admissibility-violation count (spec F.12).

This is exactly the set of quantities the Jacobian table of spec 01 §H.3 needs, so no global
assembly step ever has to differentiate through a return map.

Models are pure functions of `(inputs, state_n)`. They never write to `state_n`, which is
read-only (§3). Every model is vectorised over points. A local solve that fails raises
`LocalSolveFailure(point_indices)`, which the step driver turns into a step cut.

| Level | Class | State variables | Status |
| --- | --- | --- | --- |
| L0 | `ThermoElastic` | — | implemented |
| L1 | `NortonPerzyna` | `eps_cr` (3,3), `gamma` | implemented: BE radial return (G.8), bracketed Newton, consistent tangent (G.13), ∂σ′/∂T (G.16) |
| L2a | `AdditiveHardening` | + `R_st` | **implemented v0.1.0**: Voce drag + Arrhenius static recovery, tangent by G.11 |
| L2b | `MultiplicativeHardening` | + `r` | **implemented v0.1.0** |
| L3a / L3b | `Additive…/MultiplicativeKinematicHardening` | + `X` (3,3) | declared |
| Kelvin branch | any level | + `e_ve` (3,3) | declared |

The equivalent-stress measure is a separate strategy (`EquivalentStress`: `value`,
`direction`, `direction_derivative`). Only von Mises is implemented. Hosford and Hill
are declared for the anisotropic shale and claystone branches.

### 2.4 Constitutive state (`constitutive.base`, `constitutive.state`)

`StateVariable(name, shape, units, description, initial)` declares one history variable.
`StateSpec` is an ordered, duplicate-free tuple of them. `StateStore(spec, n_points)` owns the
arrays; §3 gives the protocol. The declared shapes and units drive allocation, output headers
(units in every CSV column) and the quadrature mirror. Nothing else hard-codes a state layout.

### 2.5 Meshes, loading histories and boundary conditions

**Meshes** (`geometry`). `gmsh_models.rectangle_model` and `quarter_annulus_model` build
models with **named physical groups**. Boundary names (`left`, `right`, `bottom`, `top`;
`inner`, `outer`, `x_axis`, `y_axis`) are the names case files use. `meshes.build_mesh`
generates on rank 0 and calls `dolfinx.io.gmsh.model_to_mesh(model, comm, 0, gdim=2)`
(DOLFINx 0.11 name). It returns a `MeshBundle(mesh, cell_tags, facet_tags,
boundary_ids, region_ids)`. Meshes are generated in memory. Reading `.msh` files from
external tools is a later addition behind the same `MeshBundle`.

**Loading histories** (`loading.waveforms`). A `Waveform` is a function of time with
`value(t)`, `values(t_array)` and `breakpoints()`. The time controller lands steps exactly on
breakpoints (merged over all channels by `merge_breakpoints`), so ramps, hold starts and dwell
starts are resolved without relying on step-size luck. Ramps must have non-zero duration
. Cycle-aware waveforms report `(cycle, phase, time-in-phase)` for post-processing
per cycle.

**Boundary conditions** (`config.schema` → `bcs.definitions`). The case schema accepts
`displacement`, `roller`, `normal_compressive_load`, `pore_pressure`, `fluid_flux`,
`temperature`, `heat_flux`, `convective` and the composite `fluid_pressure_wall`. The last of
these models a cavern or borehole wall. It is permeable, impermeable or leaky, and is expanded
by `expand_fluid_wall` into primitive conditions per spec 01 eq. I.1: a mechanical traction
equal to the fluid pressure, plus a Dirichlet, zero-flux or Robin hydraulic condition, plus an
optional convective thermal condition. `check_conflicts` rejects two essential conditions on
the same field and boundary. The FEM layer (P3/P4) only ever sees primitive BCs.

### 2.6 Global physics (`physics.base`)

```python
class PhysicsBlock(ABC):
    field: Literal["M", "H", "T"]
    def residual(self, ctx: FieldContext) -> ufl.Form: ...
    def jacobian(self, ctx: FieldContext, wrt: FieldName) -> ufl.Form | None: ...
    @property
    def required_quadrature_fields(self) -> tuple[str, ...]: ...
```

`FieldContext` carries:

- the current iterate, the committed fields and the test functions per field;
- the quadrature mirrors (σ′, tangents, Δε_v^in, D_int, φ);
- `dt` as a `fem.Constant`, so forms are not recompiled when Δt changes;
- the measures (`dx` with the quadrature degree of spec 01 §H.1, and `ds` with facet tags).

Each block owns one balance law: momentum (H.1), fluid mass (H.2) or energy (H.3). The
Jacobian is built block by block from the constitutive tangents (spec 01 §H.3), because UFL
cannot differentiate through the return map. Implementations are P3 (mechanics, heat) and P4
(fluid mass).

### 2.7 Coupling (`coupling`)

`coupling.terms.COUPLING_TERMS` is the inventory of every retained coupling term, C1–C14. Each
entry gives the direction (H→M, M→H, …), the spec equation, and whether the term is always on
or switched by a `coupling:` flag. `active_terms(processes, flags)` gives the set a run uses. The FEM
driver writes it into the run manifest, so the project instruction "document all
retained and neglected coupling terms" is met per run, not once per paper.

`coupling.monolithic.CoupledProblem(StepDriver)` is the interface of the monolithic u–p–T
problem. The P4/P5 implementation wraps `dolfinx.fem.petsc.NonlinearProblem` (SNES) and adds:

- a pre-residual hook that runs the vectorised constitutive update at all points, writes
  trial state and refreshes the quadrature mirrors;
- the block-wise convergence test of `solvers.convergence` (per-field absolute and relative
  residual norms);
- the same `try_step` / `commit` / `rollback` contract as the material point.

### 2.8 Time integration (`solvers.time_control`)

```python
class StepDriver(Protocol):
    def try_step(self, t_n: float, t_np1: float) -> StepOutcome: ...  # never commits
    def commit(self, t_np1: float) -> None: ...
    def rollback(self) -> None: ...

def integrate(driver, controller, on_accept=None) -> IntegrationReport
```

The `TimeStepPolicy` defaults come from spec 01 §G.6:

- growth 1.5, cut 0.5, target 6 Newton iterations, maximum 12;
- Δγ ≤ 1e-3 and recovery increment ≤ 0.2 per step;
- an optional local-error limit;
- a snap factor of 1.25 (a step that would end within 25% of a breakpoint is stretched or
  shrunk onto it);
- a separate Δt immediately after each breakpoint.

`TimeController.propose` lands steps on breakpoints. `assess` accepts or rejects a converged
step on these limits. `accept` grows the step **predictively**: the next Δt is at most
0.9 × Δt_taken × limit/value for each limited quantity, so a step that will violate a limit is
usually not attempted at all. `reject` cuts the step and raises `TimeStepTooSmall` below
`dt_min`. With the synthetic L1 material, the example cases run with **0 rejected steps**
(61 steps for one week of creep; 471 steps for five cycles).

---

## 3. Integration-point history: update, commit, rollback

The rule from the project instructions — *never permanently update committed history values
during an unsuccessful Newton iteration or a rejected time step* — is enforced by data
structure, not by convention.

```
              ┌──────────── committed (t_n) ─────────────┐   read-only views to models
StateStore    │ eps_cr, gamma, R_st, X, …                │
              └──────────────────────────────────────────┘
              ┌──────────── trial (t_{n+1}^{(k)}) ───────┐   overwritten every iteration k
              │ same variables                           │
              └──────────────────────────────────────────┘
```

| Event | Call | Effect |
| --- | --- | --- |
| Newton iteration *k* | `res = model.update(inputs, store.committed_view())` then `store.write_trial(res.state)` | trial overwritten; committed untouched (the views are `MappingProxyType` over arrays with `writeable=False`) |
| step accepted | `store.commit()` | trial copied into committed; trial cleared |
| Newton diverged, local solve failed, or step rejected by the controller | `store.rollback()` | trial discarded |
| `commit()` without a new trial | — | `StateProtocolError` (would silently re-commit stale state) |
| `write_trial` with an unknown name, wrong shape or non-finite value | — | `StateProtocolError` |

Every update starts from **committed** state, never from the previous iterate. This is the
standard backward-Euler return map: the iteration history cannot leak into the solution, and a
re-try with a smaller Δt starts from exactly the same state. `checksum()` (SHA-256 over all
committed arrays) makes this testable: benchmark B-15 rejects a step and checks that the
committed state is **bit-identical** and still read-only. `save` / `load` write and read
committed state as one compressed `.npz` per MPI rank, which is the restart format.

**FEM layer** (`fem.quadrature.QuadratureMirror`). UFL forms read DOLFINx `Function`s on
quadrature spaces. They are mirrors: `push("trial")` copies the trial buffer into them before
residual/Jacobian assembly, and `push("committed")` restores them after a rollback.

- Store points are ordered (owned cell, quadrature point), matching
  `space.dofmap.list[:n_owned_cells]`. Ghost values come from `x.scatter_forward()`.
- Tensors are stored as 4-component plane-strain Mandel vectors (`to_mandel4`, an isometry,
  so `A:B` is preserved).
- The quadrature degree of the mirror must equal the `dx` metadata degree in every form
  (spec 01 §H.1). The mirror checks the point count against the mesh on construction.

The mirror is written against DOLFINx 0.11 but **has not been executed**.

---

## 4. Dependencies and installation

### 4.1 Pinned versions

| Component | Pin | Source of the pin |
| --- | --- | --- |
| DOLFINx | 0.11.0 | latest release; Docker `dolfinx/dolfinx:v0.11.0` (2026-06-11), the same image as `stable` at the time of checking |
| Basix | `>=0.11.0,<0.12.0` | DOLFINx 0.11.0 `python/pyproject.toml` |
| FFCx | `>=0.11.0,<0.12.0` | same |
| UFL | `>=2026.1.0,<2026.2.0` | same |
| PETSc / petsc4py | conda-forge or image build; must be **real float64 with MUMPS** | checked at run time by `geosimux-check-env` |
| Gmsh | 4.15.x (4.15.2 in the image) | PyPI `gmsh`, conda-forge `python-gmsh` |
| dolfinx-external-operator | 0.11.0 (optional extra `extop`) | matches the DOLFINx minor version; JTCAM paper doi:10.46298/jtcam.14449 |
| Python | ≥ 3.12 | NumPy 2.5 type stubs require 3.12; the SPEC 0 support window; the 0.11 image ships 3.12 |
| NumPy, SciPy, Pydantic, PyYAML | `>=2.0`, `>=1.11`, `>=2.7,<3`, `>=6.0` | pure-Python layer |

FEniCSx is deliberately **not** a pip dependency in `pyproject.toml`. Its packages must come
from one consistent source (conda-forge or the Docker image), and `pip install` of Geosimux
must never pull in a second, mismatched UFL or Basix.

### 4.2 Installation routes

`docs/INSTALL.md` gives the exact commands.

- **A. conda-forge** (`environment.yml`) on Linux, macOS or WSL2 Ubuntu.
- **B. Docker / devcontainer** (`docker/Dockerfile` on `dolfinx/dolfinx:v0.11.0`).
- **C. Core only**: any Python ≥ 3.12, including native Windows, where conda-forge FEniCSx
  is beta and has no PETSc.

After the first successful `geosimux-check-env --strict`, freeze the solve
(`conda list --explicit`) and the image digest. Neither exists yet: no FEniCSx environment was
available where this scaffold was written.

### 4.3 DOLFINx 0.11 API adaptations

The code was written against the 0.11 documentation and demos (Stokes, Cahn–Hilliard,
hyperelasticity), not against legacy FEniCS:

| Topic | DOLFINx 0.11 usage in Geosimux | Legacy form not to copy |
| --- | --- | --- |
| Nonlinear solve | `dolfinx.fem.petsc.NonlinearProblem(F, u, bcs=..., J=..., petsc_options_prefix=..., petsc_options=...)`; `problem.solve()`; converged iff `problem.solver.getConvergedReason() > 0` | `dolfinx.nls.petsc.NewtonSolver` (deprecated in 0.10) |
| Linear solve | `fem.petsc.LinearProblem(a, L, bcs=..., petsc_options_prefix=..., petsc_options=...)` — the prefix is mandatory | prefix-less constructor |
| Gmsh import | `dolfinx.io.gmsh.model_to_mesh(...)` → `MeshData(mesh, cell_tags, facet_tags, ridge_tags, peak_tags, physical_groups)` | `dolfinx.io.gmshio` returning a tuple |
| Elements | `basix.ufl.element("Lagrange", msh.basix_cell(), 2, shape=(2,), dtype=...)`, `basix.ufl.mixed_element([...])`, `basix.ufl.quadrature_element(cell, value_shape=..., scheme="default", degree=q)` | `ufl.VectorElement`, `ufl.FiniteElement`, `("Lagrange", 2)` tuples for mixed spaces |
| Spaces | `fem.functionspace(msh, element)` | `FunctionSpace(...)` class |
| Output | `dolfinx.io.VTXWriter` (needs ADIOS2) with `XDMFFile` fallback; explicit `close()` | legacy `File("*.pvd")` |

`solvers.petsc_options` holds the option sets: `newtonls` with line search `none`, MUMPS LU
(`ksp_type preonly`, `pc_type lu`), and SNES tolerances zeroed when the custom per-block
convergence test is installed. It also builds a unique options prefix per case.

---

## 5. Configuration schemas and SI-unit validation

**Two document kinds**, both with `schema_version: 1`:

- **Material** (`MaterialConfig`) contains:
  - `material_id`, a description, `synthetic: bool` and `provenance`;
  - the blocks `elastic` (`K_d`+`G` or `E`+`nu`), `density`, `poro` (`K_s` or `alpha`,
    `phi0`, `alpha_in`, permeability law), `fluid` and `thermal`;
  - `constitutive`, holding the level plus its `creep`, `volumetric`, `isotropic`,
    `kinematic` and `kelvin` blocks;
  - `initial_state`.
- **Case**: either `MaterialPointCase` (`kind: material_point`: control mode per tensor
  component, load channels, time, output) or `FemCase` (`kind: fem`: processes, geometry,
  regions → materials, boundary conditions, initial conditions, coupling flags, solver
  settings, time, output, and `status: design | runnable`).

**Quantities.** Every dimensional field accepts any of

```yaml
K_d: 10 GPa                 # value-and-unit string (preferred)
K_d: {value: 10, unit: GPa}
K_d: 1.0e10                 # bare number = SI; rejected under --strict-units
```

`core.units` parses unit expressions with the following rules:

- products by space or `*`; powers by `^` or `**`; left-associative division with brackets,
  e.g. `W/(m K)`;
- prefixes and named units: `MPa`, `mD`, `cP`, `%`, `min`, `h`, `day`, `week`, `yr`;
- the result is checked against the field's dimension vector over (m, kg, s, K, mol).

Temperature is handled explicitly. A bare `degC` is absolute (+273.15 K). Inside a compound
unit, such as `1/degC`, it is a difference with no offset. The `temperature_kind` argument
handles bare differences.

After validation every quantity is a plain SI float. Schemas forbid unknown keys (`extra =
forbid`), which catches misspellings.

**Validation beyond types** (spec 01 §13.1 admissibility):

- consistency between Biot α and `K_d`/`K_s`, and `phi0 ≤ α ≤ 1`;
- level ↔ block requirements (for example, L2b requires the `multiplicative_power` block,
  and L0 forbids `creep`);
- an activation energy requires a `thermal` block;
- the compaction volumetric form requires `sigma_c`;
- zero-duration ramps are rejected;
- in a material-point case, the control mode of all six components must match its load
  channels;
- in an FEM case, BCs must lie on active processes and on boundaries the geometry generator
  produces, `fluid_pressure_wall` must be consistent, and there must be no conflicting
  essential BCs.

Errors are reported per field with the YAML path.

`configs/materials/TEMPLATE_material.yaml` lists every key with `null` values. It is
**intentionally rejected** by the loader until filled. A test keeps it that way, so a
half-filled template can never run.

---

## 6. Output formats

The catalogue lives in `io/outputs.py` (`FIELD_CATALOGUE`, `field(name)`). Every field has a
symbol, SI units, location, shape and the phase that first produces it.

| Location | Fields | Format |
| --- | --- | --- |
| nodal | displacement u (P2 vector), pore pressure p (P1), temperature T (P1) | `dolfinx.io.VTXWriter` → ADIOS2 `.bp` (ParaView); `XDMFFile` (`.xdmf` + `.h5`) when ADIOS2 is absent |
| quadrature, exact | σ′, σ, ε^cr, e^ve, γ, R_st or r, X, φ, k, D_int, f_stored, Darcy flux | `state/step_NNNNNN_rank_R.npz`: raw integration-point arrays per MPI rank; doubles as the restart format |
| quadrature, visual | the same fields | volume-weighted cell average on DG0, written with the nodal fields |
| fracture (stage 4) | slip, mechanical/hydraulic aperture, fracture pressure, transmissivity | submesh functions, same writers |
| scalar | probes, integrals, per-cycle metrics | CSV with **units in every header** (`t[s]`, `stress_zz[Pa]`, `gamma[-]`) |
| run record | run id, UTC time, config as given and its SHA-256, SHA-256 of the case and material files, package (and FEniCSx) versions, git commit, platform, plus run-specific `extra` (accepted/rejected steps now; active coupling terms) | `manifest.json` |
| solver diagnostics | one JSON object per line. Material point (now): t, Δγ and Newton iterations per accepted step, and the reason for each rejection. FEM: adds Δt, per-block residual norms, max recovery increment, local iterations and admissibility violations per attempted step | `diagnostics.jsonl` (`io.diagnostics.read_diagnostics`) |

The material-point CLI writes `history.csv`, `manifest.json` and `diagnostics.jsonl` today.
The FEM writers are P3 work.

---

## 7. Standards, testing, CI and benchmark tracking

### 7.1 Coding standards

These are given in full in `CONTRIBUTING.md`:

- ruff format and lint at line length 100; mypy over `src` (clean at the time of writing);
- NumPy-style docstrings that cite the spec equation each function implements;
- SI units and the tension-positive convention everywhere inside the package;
- named constants only;
- project exception types;
- vectorised constitutive code;
- pre-commit hooks.

### 7.2 Tests

| Suite | Count (2026-10-17) | Runs without FEniCSx |
| --- | --- | --- |
| `tests/unit` | units, tensors/conventions, config, state store, waveforms, time control, constitutive, registry/driver, support modules, architecture | yes |
| `tests/verification` | analytical references (series convergence, limits), registered benchmarks, CLI end-to-end, benchmark baseline comparison, the material-point example | yes |
| `tests/fenicsx` | pinned versions, 5 smoke tests (Gmsh mesh, spaces, patch test, SNES, output) | auto-skip |

At the time of writing, 122 tests pass and the FEniCSx module skips. This was measured in the
authoring container with a minimal pytest-compatible runner, because pytest itself could not
be installed there. Run the real pytest after installation (INSTALL §5).

`pyproject.toml` sets `--strict-markers --strict-config` and turns `RuntimeWarning` from
Geosimux code into errors.

### 7.3 Continuous integration (`.github/workflows/ci.yml`)

1. **core**: Ubuntu 24.04, Python 3.12 and 3.13. Runs ruff check, ruff format --check, mypy
   and `pytest -m "not fenicsx"`.
2. **fenicsx**: in the container `dolfinx/dolfinx:v0.11.0` plus Gmsh 4.15.2. Runs
   `geosimux-check-env --strict`, `pytest -m fenicsx -rs`, then the full suite.
3. **benchmarks**: `geosimux-benchmarks --baseline benchmarks/results/summary.json`, with the
   JSON uploaded as an artifact per commit.

### 7.4 Benchmark result tracking

Every benchmark is registered three times, and the three must agree:

1. a row (gate milestone, tolerance, status);
2. a function in `verification.benchmarks.REGISTRY` returning a `BenchmarkResult` (metric,
   value, tolerance, pass/fail, details, wall time);
3. a committed result in `benchmarks/results/` (the baseline).

`geosimux-benchmarks --baseline` compares a run with the baseline:

- a pass→fail change is always fatal;
- new, missing and changed-metric benchmarks are listed;
- values moving by more than `--drift-rtol` (default 1e-6) are reported as `DRIFT`, and are
  fatal only with `--fail-on-drift`, because round-off-level metrics move between BLAS builds.

Baselines are regenerated deliberately (`make baseline`) and committed with the change that
moved them.

---

## 8. Material-point solver and initial 2D FEM examples

### 8.1 Material-point solver (implemented)

`driver.material_point.MaterialPointDriver(model, control, channels, biot_alpha,
reference_temperature)` is a single integration point under **mixed control**:

- each of the six tensor components is either stress- or strain-controlled;
- temperature and pore pressure are prescribed channels.

Stress-controlled components are solved by Newton iteration on the **total** stress
σ = σ′ − α p I, because laboratory confining pressure is a total stress (spec 01 I.2). The
Jacobian is the algorithmic tangent restricted to the stress-controlled block. Shear entries
use C_ijkm + C_ijmk because tensor shear strain enters twice.

The driver implements `StepDriver`, so it uses the shared time loop, breakpoint snapping and
rollback. `initialise` performs a Δt = 0 elastic solve at t₀.

Cases and the CLI:

```bash
geosimux-mp configs/cases/mp_norton_creep.yaml  --out build/mp_creep
geosimux-mp configs/cases/mp_norton_cyclic.yaml --out build/mp_cyclic --strict-units
```

Exit status 2 on configuration errors. Outputs are listed in §6.

Verification performed (material point, synthetic L1, all automated):

| Check | Result |
| --- | --- |
| B-01a: constant-stress creep vs closed form | rel. error 1.0e-13 |
| B-02: BE relaxation, observed order (finest pair) | 0.997 (orders 0.989 / 0.994 / 0.997) |
| B-04: consistent tangent and ∂σ′/∂T vs central FD | max rel. error 2.6e-8 |
| Local Δγ solve vs `scipy.optimize.brentq` | 2.6e-16 |
| B-03d: no reverse creep without back stress (Theorem E.2) | min s:Δε^cr = 958 Pa > 0 |
| B-15: rollback bit-identical, committed state read-only | pass |
| B-18: D_int ≥ 0 for admissible L1; F.12 violations detected | min 1.6 W/m³ |
| Example 1: axial creep rate after ramp vs `−A(q/σ_ref)^n` | rel. error 4.9e-15 |
| Example 2: hold creep rate identical over 5 cycles (memoryless L1) | spread 1.3e-13 |

**Drained only.** Undrained material-point tests, where p is solved from the fluid-mass
balance at the point, are.

### 8.2 Initial 2D FEM examples (configured, `status: design`)

| Case | Physics | Benchmark | Backlog | Acceptance |
| --- | --- | --- | --- | --- |
| `fem_lame_quarter_annulus` | M, L0 | B-05 Lamé | | radial displacement vs closed form; observed L² order ≥ 1.9 on the affine mesh |
| `fem_terzaghi_column` | M+H, L0 | B-08 Terzaghi | | p(z, t) vs 400-term series; Vermeer–Verruijt minimum Δt measured |
| `fem_mandel` | M+H, L0 | **B-09 Mandel (hard gate M2)** | | centre pressure rises above its initial value (Mandel–Cryer), matches the series |
| `fem_cyclic_caprock_column` | M+H+T, L1 → L3b | numerical experiment | | identical cycles across levels; structural vs constitutive memory separated |

The three benchmark cases use the L0 twin material `synthetic_poroelastic.yaml`, because their
closed forms assume no creep. A test enforces this. Analytical references for B-08 and B-09
(`terzaghi_pressure`, `mandel_roots`, `mandel_pressure`) are implemented and tested now, so
the FEM phases are judged against references fixed beforehand.

---
