"""Calibration/validation splitting by whole cycles (validation register separation rules).

Holding out scattered points leaks information across the very history dependence being
tested; hold out whole cycles (or whole stress levels / temperatures) instead.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Split:
    calibration: NDArray[np.bool_]
    validation: NDArray[np.bool_]


def split_by_group(group_ids: ArrayLike, validation_groups: Iterable[int]) -> Split:
    """Boolean masks that keep every group (cycle, stress level) entirely on one side."""
    ids = np.asarray(group_ids)
    held = set(validation_groups)
    if not held:
        raise ValueError("at least one validation group is required")
    missing = held - set(np.unique(ids).tolist())
    if missing:
        raise ValueError(f"validation groups not present in data: {sorted(missing)}")
    val = np.isin(ids, list(held))
    if val.all():
        raise ValueError("no calibration data left")
    return Split(calibration=~val, validation=val)
