"""Executable form of the layering rules in docs/02 §2.2 and CONTRIBUTING.md §2."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "geosimux"
FENICSX = {"dolfinx", "ufl", "basix", "ffcx", "petsc4py", "mpi4py", "gmsh"}

# Allowed intra-package dependencies (subpackage -> subpackages it may import).
ALLOWED: dict[str, set[str]] = {
    "core": {"_version"},
    # fluid systems and properties: NumPy/SciPy only
    "fluids": {"core"},
    # two-phase laws and references: NumPy/SciPy only
    "multiphase": {"core"},
    "config": {"core"},
    "materials": {"core"},
    "loading": {"core"},
    "solvers": {"core"},
    "io": {"core"},
    # constitutive: material-point references for the interface benchmarks (references.py,
    # lazy imports)
    "fractures": {"core", "constitutive"},
    "validation": {"core"},
    "calibration": {"core"},
    "postprocessing": {"core"},
    "bcs": {"core", "loading"},
    "constitutive": {"core", "materials", "config"},  # config only via registry.py
    "physics": {"core", "constitutive", "fem"},
    # loading: waveforms of time-dependent boundary data
    # fractures: interface geometry and laws in the coupled residual
    "coupling": {
        "core",
        "solvers",
        "physics",
        "constitutive",
        "fem",
        "bcs",
        "io",
        "loading",
        "fractures",
        "fluids",  # property bridge and flow models
        "multiphase",  # saturation laws of the compositional flow model
    },
    "fem": {"core", "constitutive"},
    "geometry": {"core", "config"},
    # coupling, geometry: the configuration-driven FEM driver fem3d.py (lazy imports)
    "driver": {
        "core",
        "config",
        "constitutive",
        "io",
        "loading",
        "solvers",
        "materials",
        "coupling",
        "geometry",
        "fractures",  # faults block of fem3d cases
    },
    # FEM baselines (fem_benchmarks.py) drive the FEM layer; imports are lazy (inside functions).
    "verification": {
        "core",
        "constitutive",
        "driver",
        "loading",
        "solvers",
        "materials",
        "config",
        "coupling",
        "geometry",
        "physics",
        "fem",
        "io",
        "fractures",
        "fluids",
        "multiphase",
        # Stage K: calibration utilities and the creep-test forward models
        "calibration",
        "experiments",
    },
    "experiments": {"core", "constitutive", "driver", "loading", "solvers", "postprocessing"},
    # application cases: build on the coupled solver; reuse the material loaders and
    # property sets of the verification drivers (lazy imports) until a shared case library
    # exists (known limitation, Stage I)
    "applications": {
        "core",
        "config",
        "materials",  # application B data (materials/co2_caprock_b.py)
        "constitutive",
        "coupling",
        "fractures",
        "fluids",
        "multiphase",
        "verification",
        # the Stage J cavern case: mapped mesh and the adaptive step policy
        "geometry",
        "solvers",
    },
    "environment": {"core", "config", "fem", "geometry", "solvers"},
    "__init__": {"_version"},
}


def _modules():
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC)
        yield (rel.parts[0] if len(rel.parts) > 1 else rel.stem), rel, ast.parse(path.read_text())


def test_no_module_level_fenicsx_imports():
    # FEniCSx is imported lazily inside functions so the core layer imports without it.
    offenders = []
    for _, rel, tree in _modules():
        for node in tree.body:
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            offenders += [f"{rel}: {n}" for n in names if n in FENICSX]
    assert not offenders, offenders


def test_subpackage_dependencies_follow_layering():
    violations = []
    for pkg, rel, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("geosimux."):
                dep = node.module.split(".")[1]
                if dep != pkg and dep not in ALLOWED.get(pkg, set()):
                    violations.append(f"{rel} imports geosimux.{dep}")
    assert not violations, violations


def test_constitutive_reaches_config_only_through_the_registry():
    for pkg, rel, tree in _modules():
        if pkg != "constitutive" or rel.name == "registry.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("geosimux.config"), rel
