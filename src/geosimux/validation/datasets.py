"""Experimental dataset records and the calibration/validation separation guard.

Rules enforced (validation register):

* a physical sample used for calibration may never be used for validation;
* every dataset declares its sign convention, converted once at ingest;
* field cases lacking observed quantities, boundary histories, geometry or material
  properties can only have the role ``demonstration``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from geosimux.core.conventions import SignConvention
from geosimux.core.errors import ConfigurationError

Role = Literal["calibration", "validation", "demonstration"]


@dataclass(frozen=True)
class DatasetRecord:
    dataset_id: str
    material: str
    role: Role
    sample_ids: tuple[str, ...]
    sign_convention: SignConvention
    source: str
    doi: str | None = None
    field_case: bool = False
    has_observations: bool = True
    has_boundary_history: bool = True
    has_geometry: bool = True
    has_material_properties: bool = True

    def __post_init__(self) -> None:
        complete = all(
            (
                self.has_observations,
                self.has_boundary_history,
                self.has_geometry,
                self.has_material_properties,
            )
        )
        if self.field_case and self.role == "validation" and not complete:
            raise ConfigurationError(
                f"{self.dataset_id}: incomplete field data can only be a 'demonstration', "
                "not validation"
            )


@dataclass
class DatasetRegistry:
    records: dict[str, DatasetRecord] = field(default_factory=dict)

    def add(self, record: DatasetRecord) -> None:
        if record.dataset_id in self.records:
            raise ConfigurationError(f"duplicate dataset id {record.dataset_id}")
        for other in self.records.values():
            shared = set(record.sample_ids) & set(other.sample_ids)
            roles = {record.role, other.role}
            if shared and roles == {"calibration", "validation"}:
                cal, val = (other, record) if other.role == "calibration" else (record, other)
                raise ConfigurationError(
                    f"samples {sorted(shared)} used for calibration ({cal.dataset_id}) "
                    f"and validation ({val.dataset_id})"
                )
        self.records[record.dataset_id] = record

    def by_role(self, role: Role) -> list[DatasetRecord]:
        return [r for r in self.records.values() if r.role == role]
