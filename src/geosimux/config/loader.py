"""Load and validate YAML configuration files.

Material paths inside case files are resolved relative to the case file. Validation errors
are re-raised as :class:`geosimux.core.errors.ConfigurationError` with the file name and the
offending field path, so that a user sees *which* line of *which* file is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from geosimux.config.schema import FemCase, MaterialConfig, MaterialPointCase
from geosimux.core.errors import ConfigurationError


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML mapping; reject empty documents and non-mapping roots."""
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except OSError as exc:
        raise ConfigurationError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"{path}: top level must be a mapping")
    return data


def _validate(model: type[BaseModel], data: dict[str, Any], source: str, strict: bool) -> Any:
    try:
        return model.model_validate(data, context={"strict_units": strict})
    except ValidationError as exc:
        lines = [f"{source}: {exc.error_count()} validation error(s)"]
        for err in exc.errors():
            loc = ".".join(str(x) for x in err["loc"]) or "<root>"
            lines.append(f"  - {loc}: {err['msg']}")
        raise ConfigurationError("\n".join(lines)) from exc


def load_material(path: str | Path, *, strict_units: bool = False) -> MaterialConfig:
    """Load and validate a material file."""
    return _validate(MaterialConfig, read_yaml(path), str(path), strict_units)


@dataclass(frozen=True)
class LoadedCase:
    """A validated case with its materials keyed by region (``"point"`` for material points)."""

    path: Path
    case: MaterialPointCase | FemCase
    materials: dict[str, MaterialConfig]
    raw: dict[str, Any]


def load_case(path: str | Path, *, strict_units: bool = False) -> LoadedCase:
    """Load a case file and every material it references."""
    path = Path(path).resolve()
    raw = read_yaml(path)
    kind = raw.get("kind")
    if kind == "material_point":
        case: MaterialPointCase | FemCase = _validate(
            MaterialPointCase, raw, str(path), strict_units
        )
        assert isinstance(case, MaterialPointCase)
        materials = {"point": load_material(path.parent / case.material, strict_units=strict_units)}
    elif kind == "fem":
        case = _validate(FemCase, raw, str(path), strict_units)
        assert isinstance(case, FemCase)
        materials = {
            region.region: load_material(path.parent / region.material, strict_units=strict_units)
            for region in case.regions
        }
    else:
        raise ConfigurationError(f"{path}: 'kind' must be 'material_point' or 'fem', got {kind!r}")
    return LoadedCase(path=path, case=case, materials=materials, raw=raw)
