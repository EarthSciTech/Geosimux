"""Provenance: software versions, git commit and content hashes for reproducibility."""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from geosimux._version import __version__

PYTHON_PACKAGES = ("numpy", "scipy", "pydantic", "yaml")
FENICSX_PACKAGES = ("dolfinx", "basix", "ufl", "ffcx", "petsc4py", "mpi4py", "gmsh")


def package_version(module_name: str) -> str | None:
    """Return ``module.__version__`` or ``None`` if the module is not importable."""
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else "unknown"


def collect_versions(*, include_fenicsx: bool = True) -> dict[str, str | None]:
    """Versions of Python, Geosimux and its scientific dependencies."""
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "geosimux": __version__,
    }
    for name in PYTHON_PACKAGES:
        versions[name] = package_version(name)
    if include_fenicsx:
        for name in FENICSX_PACKAGES:
            versions[name] = package_version(name)
    return versions


def git_commit(path: str | Path = ".") -> str | None:
    """Current git commit hash (with ``-dirty`` suffix if uncommitted changes), or ``None``."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=path,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{sha}-dirty" if dirty else sha


def sha256_of_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_of_mapping(data: Mapping[str, Any]) -> str:
    """SHA-256 of a mapping serialised as canonical JSON (sorted keys, no whitespace)."""
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def platform_summary() -> dict[str, str]:
    """Operating system and interpreter description."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "executable": sys.executable,
    }
