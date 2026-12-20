"""The record every benchmark returns (kept apart from the registries to avoid import cycles)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BenchmarkResult:
    benchmark_id: str
    title: str
    metric: str
    value: float
    tolerance: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
